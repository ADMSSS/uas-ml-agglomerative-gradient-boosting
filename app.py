"""Tornado web application serving the ML UAS Clustering & Classification dashboard."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import tornado.web

from ml_service import MAX_UPLOAD_BYTES, MLService, ValidationError

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"


class SecurityHeadersMixin:
    """Applies baseline defensive HTTP security headers on every response."""

    def apply_security_headers(self) -> None:
        self.set_header("X-Content-Type-Options", "nosniff")
        self.set_header("Referrer-Policy", "same-origin")
        allow_hf_frame = bool(os.environ.get("SPACE_ID") or os.environ.get("ALLOW_HF_IFRAME"))
        if allow_hf_frame:
            frame_ancestors = "frame-ancestors 'self' https://huggingface.co https://*.hf.space;"
        else:
            self.set_header("X-Frame-Options", "DENY")
            frame_ancestors = "frame-ancestors 'none';"
        self.set_header(
            "Content-Security-Policy",
            f"default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; img-src 'self' data:; {frame_ancestors}",
        )


class BaseApiHandler(SecurityHeadersMixin, tornado.web.RequestHandler):
    """Base JSON handler with consistent ApiResponse envelope and error handling."""

    def initialize(self, ml_service: MLService) -> None:
        self.ml_service = ml_service

    def set_default_headers(self) -> None:
        self.apply_security_headers()
        self.set_header("Content-Type", "application/json; charset=utf-8")

    def verify_same_origin(self) -> None:
        """Reject cross-origin or cross-scheme POST requests when Origin header is present."""
        origin = self.request.headers.get("Origin")
        if not origin:
            return
        parsed = urlparse(origin)
        if parsed.scheme not in {"http", "https"}:
            raise ValidationError("Permintaan lintas-origin tidak diizinkan.")
        origin_host = _normalize_host(parsed.netloc, parsed.scheme)
        request_host = _normalize_host(self.request.host or "", self.request.protocol)
        if not origin_host or not request_host or origin_host != request_host:
            raise ValidationError("Permintaan lintas-origin tidak diizinkan.")
        if self.request.protocol in {"http", "https"} and parsed.scheme != self.request.protocol:
            raise ValidationError("Permintaan lintas-origin tidak diizinkan.")

    def write_ok(self, data: Any) -> None:
        self.set_status(200)
        self.finish(json.dumps({"success": True, "data": data}, ensure_ascii=False, allow_nan=False))

    def write_error_json(self, status_code: int, message: str) -> None:
        self.set_status(status_code)
        self.finish(json.dumps({"success": False, "error": message}, ensure_ascii=False, allow_nan=False))

    def parse_json_body(self) -> dict[str, Any]:
        if not self.request.body:
            return {}
        try:
            parsed = json.loads(self.request.body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValidationError("Format body JSON tidak valid.") from exc
        if not isinstance(parsed, dict):
            raise ValidationError("Payload JSON harus berupa objek.")
        return parsed


class IndexHandler(SecurityHeadersMixin, tornado.web.RequestHandler):
    """Serves the single-page web application shell."""

    def set_default_headers(self) -> None:
        self.apply_security_headers()
        self.set_header("Content-Type", "text/html; charset=utf-8")

    def get(self) -> None:
        self.finish((WEB_DIR / "index.html").read_text(encoding="utf-8"))

    def head(self) -> None:
        self.set_status(200)
        self.finish()


class SecureStaticFileHandler(SecurityHeadersMixin, tornado.web.StaticFileHandler):
    """Static file handler with security headers."""

    def set_default_headers(self) -> None:
        self.apply_security_headers()


class OverviewHandler(BaseApiHandler):
    """GET /api/overview."""

    def get(self) -> None:
        try:
            self.write_ok(self.ml_service.get_overview())
        except Exception:
            logger.exception("Failed building overview response")
            self.write_error_json(500, "Gagal memuat ringkasan artefak model.")


class ClusteringCustomersHandler(BaseApiHandler):
    """GET /api/clustering/customers."""

    def get(self) -> None:
        try:
            segment = self.get_query_argument("segment", default="ALL")
            query = self.get_query_argument("q", default="")
            try:
                limit = int(self.get_query_argument("limit", default="20"))
            except ValueError as exc:
                raise ValidationError("Parameter limit harus berupa angka.") from exc
            self.write_ok(self.ml_service.get_customers(segment=segment, query=query, limit=limit))
        except ValidationError as exc:
            self.write_error_json(400, str(exc))
        except Exception:
            logger.exception("Failed fetching customers list")
            self.write_error_json(500, "Gagal memuat data pelanggan.")


class ClusteringAssignHandler(BaseApiHandler):
    """POST /api/clustering/assign."""

    def post(self) -> None:
        try:
            self.verify_same_origin()
            payload = self.parse_json_body()
            result = self.ml_service.assign_single_customer(
                recency=payload.get("recency"),
                frequency=payload.get("frequency"),
                monetary=payload.get("monetary"),
            )
            self.write_ok(result)
        except ValidationError as exc:
            self.write_error_json(400, str(exc))
        except Exception:
            logger.exception("Internal error during nearest centroid assignment")
            self.write_error_json(500, "Terjadi kesalahan internal saat menghitung estimasi cluster.")


class ClusteringBatchHandler(BaseApiHandler):
    """POST /api/clustering/batch."""

    def initialize(
        self, ml_service: MLService, batch_lock: asyncio.Semaphore | None = None
    ) -> None:
        super().initialize(ml_service)
        self.batch_lock = batch_lock

    async def post(self) -> None:
        try:
            self.verify_same_origin()
            content_type = self.request.headers.get("Content-Type", "")
            if "multipart/form-data" in content_type:
                files = self.request.files.get("file")
                if not files:
                    raise ValidationError("Unggah berkas CSV atau XLSX terlebih dahulu.")
                uploaded = files[0]
                n_clusters: Any = self.get_body_argument("n_clusters", default="4")
                linkage_method = self.get_body_argument("linkage", default="ward")
                file_bytes = uploaded["body"]
                filename = uploaded["filename"]
            else:
                payload = self.parse_json_body()
                if not payload.get("use_sample"):
                    raise ValidationError("Kirim berkas unggahan atau aktifkan mode sampel.")
                n_clusters = payload.get("n_clusters", 4)
                linkage_method = str(payload.get("linkage", "ward"))
                file_bytes = self.ml_service.get_sample_rfm_csv(n_rows=120).encode("utf-8")
                filename = "sampel_rfm_120_pelanggan.csv"

            if self.batch_lock is not None:
                async with self.batch_lock:
                    result = await asyncio.to_thread(
                        self.ml_service.run_batch_clustering,
                        file_bytes,
                        filename,
                        n_clusters,
                        linkage_method,
                    )
            else:
                result = await asyncio.to_thread(
                    self.ml_service.run_batch_clustering,
                    file_bytes,
                    filename,
                    n_clusters,
                    linkage_method,
                )
            self.write_ok(result)
        except ValidationError as exc:
            self.write_error_json(400, str(exc))
        except Exception:
            logger.exception("Internal error during batch clustering")
            self.write_error_json(500, "Terjadi kesalahan internal saat menjalankan batch clustering.")


class ClusteringSampleCsvHandler(SecurityHeadersMixin, tornado.web.RequestHandler):
    """GET /api/clustering/sample-csv."""

    def initialize(self, ml_service: MLService) -> None:
        self.ml_service = ml_service

    def set_default_headers(self) -> None:
        self.apply_security_headers()

    def get(self) -> None:
        csv_text = self.ml_service.get_sample_rfm_csv(n_rows=120)
        self.set_header("Content-Type", "text/csv; charset=utf-8")
        self.set_header("Content-Disposition", 'attachment; filename="sampel_rfm_120_pelanggan.csv"')
        self.finish(csv_text)


class ClassificationPredictHandler(BaseApiHandler):
    """POST /api/classification/predict."""

    def post(self) -> None:
        try:
            self.verify_same_origin()
            payload = self.parse_json_body()
            result = self.ml_service.predict_banknote(
                variance=payload.get("variance"),
                skewness=payload.get("skewness"),
                curtosis=payload.get("curtosis"),
                entropy=payload.get("entropy"),
            )
            self.write_ok(result)
        except ValidationError as exc:
            self.write_error_json(400, str(exc))
        except Exception:
            logger.exception("Internal error during banknote prediction")
            self.write_error_json(500, "Terjadi kesalahan internal saat menjalankan klasifikasi.")


class ClassificationBatchHandler(BaseApiHandler):
    """POST /api/classification/batch."""

    async def post(self) -> None:
        try:
            self.verify_same_origin()
            content_type = self.request.headers.get("Content-Type", "")
            if "multipart/form-data" in content_type:
                files = self.request.files.get("file")
                if not files:
                    raise ValidationError("Unggah berkas CSV terlebih dahulu.")
                uploaded = files[0]
                file_bytes = uploaded["body"]
                filename = uploaded["filename"]
            else:
                payload = self.parse_json_body()
                if not payload.get("use_sample"):
                    raise ValidationError("Kirim berkas CSV atau gunakan data sampel.")
                file_bytes = self.ml_service.get_sample_banknote_csv(n_rows=24).encode("utf-8")
                filename = "sampel_banknote_24_data.csv"

            result = await asyncio.to_thread(
                self.ml_service.predict_banknote_batch,
                file_bytes,
                filename,
            )
            self.write_ok(result)
        except ValidationError as exc:
            self.write_error_json(400, str(exc))
        except Exception:
            logger.exception("Internal error during batch classification")
            self.write_error_json(500, "Terjadi kesalahan internal saat klasifikasi batch.")


class ClassificationSampleCsvHandler(SecurityHeadersMixin, tornado.web.RequestHandler):
    """GET /api/classification/sample-csv."""

    def initialize(self, ml_service: MLService) -> None:
        self.ml_service = ml_service

    def set_default_headers(self) -> None:
        self.apply_security_headers()

    def get(self) -> None:
        csv_text = self.ml_service.get_sample_banknote_csv(n_rows=24)
        self.set_header("Content-Type", "text/csv; charset=utf-8")
        self.set_header("Content-Disposition", 'attachment; filename="sampel_banknote_24_data.csv"')
        self.finish(csv_text)


class HealthHandler(BaseApiHandler):
    """GET/HEAD /healthz — lightweight readiness probe for cloud hosting."""

    def get(self) -> None:
        self.write_ok({"status": "ok"})

    def head(self) -> None:
        self.set_status(200)
        self.finish()


def _normalize_host(host_value: str, scheme: str = "") -> str:
    """Lowercase host and strip default HTTP/HTTPS ports for reliable comparison."""
    host = host_value.strip().lower()
    if scheme == "https" and host.endswith(":443"):
        return host[:-4]
    if scheme == "http" and host.endswith(":80"):
        return host[:-3]
    return host


def resolve_server_binding(env: Mapping[str, str] | None = None) -> tuple[str, int]:
    """Resolve bind host and port with cloud PORT support and safe local defaults."""
    source = os.environ if env is None else env
    cloud_port = source.get("PORT", "").strip()
    raw_port = cloud_port or source.get("APP_PORT", "").strip() or "8501"
    try:
        port = int(raw_port)
    except ValueError as exc:
        raise ValueError(f"Port server tidak valid: {raw_port!r}") from exc
    if port < 1 or port > 65535:
        raise ValueError(f"Port server harus berada pada rentang 1-65535, diterima: {port}")

    explicit_host = source.get("APP_HOST", "").strip()
    host = explicit_host or ("0.0.0.0" if cloud_port else "127.0.0.1")
    return host, port


def make_app(ml_service: MLService | None = None) -> tornado.web.Application:
    """Create and configure the Tornado web application."""
    service = ml_service or MLService(BASE_DIR)
    dep = {"ml_service": service}
    batch_dep = {"ml_service": service, "batch_lock": asyncio.Semaphore(1)}
    return tornado.web.Application(
        [
            (r"/", IndexHandler),
            (r"/healthz", HealthHandler, dep),
            (r"/api/overview", OverviewHandler, dep),
            (r"/api/clustering/customers", ClusteringCustomersHandler, dep),
            (r"/api/clustering/assign", ClusteringAssignHandler, dep),
            (r"/api/clustering/batch", ClusteringBatchHandler, batch_dep),
            (r"/api/clustering/sample-csv", ClusteringSampleCsvHandler, dep),
            (r"/api/classification/predict", ClassificationPredictHandler, dep),
            (r"/api/classification/batch", ClassificationBatchHandler, dep),
            (r"/api/classification/sample-csv", ClassificationSampleCsvHandler, dep),
            (r"/static/(.*)", SecureStaticFileHandler, {"path": str(WEB_DIR)}),
        ]
    )


async def run_server() -> None:
    """Start HTTP listener with proxy header support and graceful shutdown."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    host, port = resolve_server_binding()
    trust_proxy = bool(os.environ.get("PORT") or os.environ.get("TRUST_PROXY_HEADERS"))
    app = make_app()
    server = app.listen(
        port,
        address=host,
        max_body_size=MAX_UPLOAD_BYTES + 1024 * 1024,
        xheaders=trust_proxy,
    )
    logger.info("Aplikasi Web ML UAS aktif pada http://%s:%d (xheaders=%s)", host, port, trust_proxy)

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    try:
        await stop_event.wait()
    finally:
        server.stop()
        await server.close_all_connections()


if __name__ == "__main__":
    asyncio.run(run_server())
