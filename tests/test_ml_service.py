"""Unit and integration tests for ML service and Tornado web application."""

import io
import json
import os
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
from tornado.testing import AsyncHTTPTestCase

from app import make_app, resolve_server_binding
from ml_service import MLService, ValidationError

BASE_DIR = Path(__file__).resolve().parent.parent


def _build_multipart(fields: dict[str, str], file_field: str, filename: str, content: bytes) -> tuple[str, bytes]:
    boundary = "----MLUASTestBoundary7MA4YWxkTrZu0gW"
    parts: list[bytes] = []
    for key, val in fields.items():
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{val}\r\n".encode("utf-8")
        )
    parts.append(
        (
            f"--{boundary}\r\n"
            f"Content-Disposition: form-data; name=\"{file_field}\"; filename=\"{filename}\"\r\n"
            f"Content-Type: text/csv\r\n\r\n"
        ).encode("utf-8")
        + content
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return f"multipart/form-data; boundary={boundary}", b"".join(parts)


class TestMLService(unittest.TestCase):
    """Tests for core clustering and classification services."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.service = MLService(BASE_DIR)

    def test_overview_contains_real_artifact_metrics(self) -> None:
        overview = self.service.get_overview()
        self.assertEqual(overview["clustering"]["n_customers"], 4338)
        self.assertEqual(overview["clustering"]["parameters"]["linkage"], "ward")
        self.assertEqual(overview["clustering"]["parameters"]["n_clusters"], 4)
        self.assertAlmostEqual(overview["clustering"]["metrics"]["silhouette_score"], 0.28, places=3)
        self.assertEqual(overview["classification"]["clean_rows_deduplicated"], 1348)
        self.assertAlmostEqual(overview["classification"]["test_metrics"]["accuracy"], 1.0, places=4)
        self.assertEqual(len(overview["clustering"]["segments"]), 4)
        self.assertEqual(len(overview["classification"]["feature_importance"]), 4)
        pca_clusters = {p["cluster"] for p in overview["clustering"]["pca_preview"]["points"]}
        self.assertEqual(pca_clusters, {0, 1, 2, 3})

    def test_nearest_centroid_assignment_expected_segments(self) -> None:
        vip = self.service.assign_single_customer(recency=5, frequency=25, monetary=15000.0)
        self.assertEqual(vip["cluster_id"], 3)
        self.assertEqual(vip["segment"], "Champions / VIP Loyal")
        self.assertIn("Nearest Centroid", vip["method_note"])

        hib = self.service.assign_single_customer(recency=210, frequency=1, monetary=180.0)
        self.assertEqual(hib["cluster_id"], 0)
        self.assertEqual(hib["segment"], "Hibernating / Low-Value")

    def test_nearest_centroid_rejects_invalid_values(self) -> None:
        for kwargs in (
            {"recency": -1, "frequency": 2, "monetary": 100.0},
            {"recency": 10, "frequency": 0, "monetary": 100.0},
            {"recency": 10, "frequency": 2, "monetary": 0.0},
            {"recency": float("inf"), "frequency": 2, "monetary": 100.0},
            {"recency": True, "frequency": 2, "monetary": 100.0},
        ):
            with self.assertRaises(ValidationError):
                self.service.assign_single_customer(**kwargs)

    def test_batch_clustering_rfm_unique_labels_across_linkages_and_k(self) -> None:
        sample_csv = self.service.get_sample_rfm_csv(n_rows=60).encode("utf-8")
        for linkage_method in ("ward", "complete", "average", "single"):
            result = self.service.run_batch_clustering(
                file_bytes=sample_csv,
                filename="sample_rfm.csv",
                n_clusters=4,
                linkage_method=linkage_method,
            )
            labels = [c["segment"] for c in result["clusters"]]
            self.assertEqual(len(set(labels)), 4, f"Duplicate labels for linkage={linkage_method}: {labels}")

        res_k5 = self.service.run_batch_clustering(sample_csv, "sample_rfm.csv", n_clusters=5, linkage_method="ward")
        self.assertEqual(len(res_k5["clusters"]), 5)
        self.assertEqual(len({c["segment"] for c in res_k5["clusters"]}), 5)

    def test_batch_clustering_raw_transactions_and_csv_injection_safe(self) -> None:
        rows = [
            {"InvoiceNo": "50001", "Quantity": 10, "InvoiceDate": "2011-12-01 10:00:00", "UnitPrice": 5.0, "CustomerID": "=CMD|calc!A0"},
            {"InvoiceNo": "50002", "Quantity": 5, "InvoiceDate": "2011-12-05 11:00:00", "UnitPrice": 12.0, "CustomerID": "+2+3"},
            {"InvoiceNo": "C50003", "Quantity": -2, "InvoiceDate": "2011-12-06 11:00:00", "UnitPrice": 12.0, "CustomerID": "1001"},
            {"InvoiceNo": "50004", "Quantity": 2, "InvoiceDate": "2011-08-01 09:00:00", "UnitPrice": 4.0, "CustomerID": "1002"},
            {"InvoiceNo": "50005", "Quantity": 20, "InvoiceDate": "2011-12-08 12:00:00", "UnitPrice": 15.0, "CustomerID": "1003"},
            {"InvoiceNo": "50006", "Quantity": 1, "InvoiceDate": "2011-06-15 14:00:00", "UnitPrice": 2.5, "CustomerID": "1004"},
            {"InvoiceNo": "50007", "Quantity": 8, "InvoiceDate": "2011-11-10 15:00:00", "UnitPrice": 6.0, "CustomerID": "1005"},
        ]
        buf = io.StringIO()
        pd.DataFrame(rows).to_csv(buf, index=False)
        result = self.service.run_batch_clustering(
            file_bytes=buf.getvalue().encode("utf-8"),
            filename="raw_tx.csv",
            n_clusters=3,
            linkage_method="ward",
        )
        self.assertEqual(result["input_mode"], "raw_transactions")
        self.assertEqual(result["n_customers"], 6)
        self.assertIn("'=CMD|calc!A0", result["result_csv"])
        self.assertIn("'+2+3", result["result_csv"])

    def test_batch_clustering_rejects_inf_bad_ext_and_bool_k(self) -> None:
        inf_csv = b"CustomerID,Recency,Frequency,Monetary\n1,inf,2,100\n2,10,1,50\n3,20,2,80\n"
        with self.assertRaises(ValidationError):
            self.service.run_batch_clustering(inf_csv, "inf.csv", n_clusters=2, linkage_method="ward")

        valid_csv = self.service.get_sample_rfm_csv(n_rows=20).encode("utf-8")
        with self.assertRaises(ValidationError):
            self.service.run_batch_clustering(valid_csv, "payload.exe", n_clusters=3, linkage_method="ward")
        with self.assertRaises(ValidationError):
            self.service.run_batch_clustering(valid_csv, "sample.csv", n_clusters=True, linkage_method="ward")
        with self.assertRaises(ValidationError):
            self.service.run_batch_clustering(b"", "empty.csv", n_clusters=3, linkage_method="ward")

    def test_classification_single_and_headerless_batch_and_inf_filter(self) -> None:
        authentic = self.service.predict_banknote(3.6216, 8.6661, -2.8073, -0.4470)
        self.assertEqual(authentic["predicted_class"], 0)
        fake = self.service.predict_banknote(-2.8500, -6.2000, 5.4000, -1.1000)
        self.assertEqual(fake["predicted_class"], 1)

        headerless = b"3.6216,8.6661,-2.8073,-0.4470\n-2.85,-6.2,5.4,-1.1\ninf,1.0,1.0,1.0\n"
        result = self.service.predict_banknote_batch(headerless, "raw.txt")
        self.assertEqual(result["total_samples"], 2)
        self.assertEqual(result["authentic_count"], 1)
        self.assertEqual(result["counterfeit_count"], 1)

        with self.assertRaises(ValidationError):
            self.service.predict_banknote_batch(b"fake", "bad.xlsx")

    def test_pickle_fallback_rebuilds_identical_models(self) -> None:
        with mock.patch("ml_service.joblib.load", side_effect=RuntimeError("simulated version mismatch")):
            rebuilt = MLService(BASE_DIR)
        vip = rebuilt.assign_single_customer(recency=5, frequency=25, monetary=15000.0)
        self.assertEqual(vip["cluster_id"], 3)
        self.assertAlmostEqual(vip["nearest_distance"], 0.8690, places=3)
        auth = rebuilt.predict_banknote(3.6216, 8.6661, -2.8073, -0.4470)
        fake = rebuilt.predict_banknote(-2.8500, -6.2000, 5.4000, -1.1000)
        self.assertEqual(auth["predicted_class"], 0)
        self.assertEqual(fake["predicted_class"], 1)


class TestWebAPI(AsyncHTTPTestCase):
    """Integration tests for Tornado REST endpoints and security controls."""

    def get_app(self):
        return make_app(MLService(BASE_DIR))

    def test_index_and_security_headers(self) -> None:
        resp = self.fetch("/")
        self.assertEqual(resp.code, 200)
        self.assertIn(b"Analisis Machine Learning", resp.body)
        self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(resp.headers.get("X-Frame-Options"), "DENY")
        self.assertIn("default-src 'self'", resp.headers.get("Content-Security-Policy", ""))

        health = self.fetch("/healthz")
        self.assertEqual(health.code, 200)
        self.assertEqual(json.loads(health.body)["data"]["status"], "ok")

        head_health = self.fetch("/healthz", method="HEAD")
        self.assertEqual(head_health.code, 200)

        head_index = self.fetch("/", method="HEAD")
        self.assertEqual(head_index.code, 200)

        with mock.patch.dict(os.environ, {"SPACE_ID": "ADMSSS/ml-uas"}):
            hf_resp = self.fetch("/")
            self.assertEqual(hf_resp.code, 200)
            self.assertIsNone(hf_resp.headers.get("X-Frame-Options"))
            self.assertIn("frame-ancestors 'self' https://huggingface.co", hf_resp.headers.get("Content-Security-Policy", ""))

    def test_resolve_server_binding_local_and_cloud_env(self) -> None:
        self.assertEqual(resolve_server_binding({}), ("127.0.0.1", 8501))
        self.assertEqual(resolve_server_binding({"PORT": "10000"}), ("0.0.0.0", 10000))
        self.assertEqual(resolve_server_binding({"PORT": "10000", "APP_PORT": "9000"}), ("0.0.0.0", 10000))
        self.assertEqual(resolve_server_binding({"PORT": "10000", "APP_HOST": "127.0.0.1"}), ("127.0.0.1", 10000))
        self.assertEqual(
            resolve_server_binding({"APP_HOST": "0.0.0.0", "APP_PORT": "9000"}),
            ("0.0.0.0", 9000),
        )
        for bad_env in ({"PORT": "not-a-port"}, {"PORT": "0"}, {"PORT": "-1"}, {"PORT": "70000"}):
            with self.assertRaises(ValueError):
                resolve_server_binding(bad_env)

    def test_api_validation_and_malformed_json(self) -> None:
        bad_json = self.fetch("/api/clustering/assign", method="POST", body="{broken")
        self.assertEqual(bad_json.code, 400)

        bad_k = self.fetch(
            "/api/clustering/batch",
            method="POST",
            body=json.dumps({"use_sample": True, "n_clusters": "abc", "linkage": "ward"}),
        )
        self.assertEqual(bad_k.code, 400)

        cross_origin = self.fetch(
            "/api/classification/predict",
            method="POST",
            headers={"Origin": "https://evil.example"},
            body=json.dumps({"variance": 1, "skewness": 1, "curtosis": 1, "entropy": 1}),
        )
        self.assertEqual(cross_origin.code, 400)

        cross_scheme = self.fetch(
            "/api/classification/predict",
            method="POST",
            headers={"Origin": f"https://127.0.0.1:{self.get_http_port()}"},
            body=json.dumps({"variance": 1, "skewness": 1, "curtosis": 1, "entropy": 1}),
        )
        self.assertEqual(cross_scheme.code, 400)

        same_origin_ok = self.fetch(
            "/api/classification/predict",
            method="POST",
            headers={"Origin": f"http://127.0.0.1:{self.get_http_port()}"},
            body=json.dumps({"variance": 3.6216, "skewness": 8.6661, "curtosis": -2.8073, "entropy": -0.447}),
        )
        self.assertEqual(same_origin_ok.code, 200)

    def test_multipart_uploads_and_endpoints(self) -> None:
        service = MLService(BASE_DIR)
        rfm_bytes = service.get_sample_rfm_csv(n_rows=40).encode("utf-8")
        ct, body = _build_multipart({"n_clusters": "3", "linkage": "ward"}, "file", "rfm.csv", rfm_bytes)
        resp_cl = self.fetch("/api/clustering/batch", method="POST", headers={"Content-Type": ct}, body=body)
        self.assertEqual(resp_cl.code, 200)
        self.assertEqual(json.loads(resp_cl.body)["data"]["n_customers"], 40)

        bn_bytes = service.get_sample_banknote_csv(n_rows=12).encode("utf-8")
        ct2, body2 = _build_multipart({}, "file", "banknote.csv", bn_bytes)
        resp_cf = self.fetch("/api/classification/batch", method="POST", headers={"Content-Type": ct2}, body=body2)
        self.assertEqual(resp_cf.code, 200)
        self.assertEqual(json.loads(resp_cf.body)["data"]["total_samples"], 12)

        customers = self.fetch("/api/clustering/customers?segment=Champions%20%2F%20VIP%20Loyal&q=United&limit=5")
        self.assertEqual(customers.code, 200)
        bad_limit = self.fetch("/api/clustering/customers?limit=abc")
        self.assertEqual(bad_limit.code, 400)


if __name__ == "__main__":
    unittest.main()
