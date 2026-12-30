"""Core machine learning service for Online Retail clustering and Banknote classification."""

from __future__ import annotations

import io
import json
import logging
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

RFM_FEATURES = ["Recency", "Frequency", "Monetary"]
BANKNOTE_FEATURES = ["variance", "skewness", "curtosis", "entropy"]
VALID_LINKAGES = ("ward", "complete", "average", "single")
CLUSTERING_EXTENSIONS = frozenset({".csv", ".xlsx"})
CLASSIFICATION_EXTENSIONS = frozenset({".csv", ".txt"})

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_UPLOAD_ROWS = 50_000
MAX_CLUSTERING_CUSTOMERS = 5_000
CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

SEGMENT_RECOMMENDATIONS: dict[str, str] = {
    "Champions / VIP Loyal": (
        "Pertahankan dengan program loyalitas eksklusif, prioritas layanan, "
        "dan penawaran grosir khusus karena segmen ini menyumbang 52,65% omzet."
    ),
    "Active Loyal Customers": (
        "Dorong kenaikan nilai belanja lewat bundling produk, upselling, dan "
        "program poin agar naik ke segmen Champions."
    ),
    "At-Risk / Potential Loyalists": (
        "Jalankan kampanye reaktivasi (win-back email dan voucher terbatas) "
        "untuk mengajak transaksi ulang sebelum pelanggan berhenti berbelanja."
    ),
    "Hibernating / Low-Value": (
        "Gunakan otomasi promosi berbiaya rendah atau survei umpan balik; "
        "hindari alokasi biaya pemasaran tinggi pada segmen bernilai rendah."
    ),
}


class ValidationError(ValueError):
    """Raised when user-provided payload or uploaded file fails validation."""


def _parse_finite_float(value: Any, field_name: str) -> float:
    """Validate and convert an arbitrary value into a finite float."""
    if value is None or isinstance(value, bool):
        raise ValidationError(f"Nilai '{field_name}' wajib diisi dengan angka.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Nilai '{field_name}' harus berupa angka valid.") from exc
    if not math.isfinite(parsed):
        raise ValidationError(f"Nilai '{field_name}' tidak boleh NaN atau tak hingga.")
    return parsed


def _parse_cluster_count(n_clusters: Any) -> int:
    """Validate n_clusters strictly without accepting booleans."""
    if isinstance(n_clusters, bool) or n_clusters is None:
        raise ValidationError("Jumlah cluster (k) harus berupa bilangan bulat antara 2 hingga 6.")
    try:
        k_val = int(n_clusters)
    except (TypeError, ValueError) as exc:
        raise ValidationError("Jumlah cluster (k) harus berupa bilangan bulat.") from exc
    if k_val < 2 or k_val > 6:
        raise ValidationError("Jumlah cluster (k) harus berada pada rentang 2 hingga 6.")
    return k_val


def _sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula prefixes (CWE-1236) on text cells."""
    if isinstance(value, str) and value.lstrip().startswith(CSV_FORMULA_PREFIXES):
        return f"'{value}"
    return value


def _dataframe_to_safe_csv(df: pd.DataFrame) -> str:
    """Serialize DataFrame to CSV while neutralizing formula-like string cells."""
    safe = df.copy()
    for col in safe.select_dtypes(include=["object", "string"]).columns:
        safe[col] = safe[col].map(_sanitize_csv_cell)
    buf = io.StringIO()
    safe.to_csv(buf, index=False)
    return buf.getvalue()


def _read_tabular_bytes(
    file_bytes: bytes, filename: str, allowed_exts: frozenset[str]
) -> tuple[pd.DataFrame, str]:
    """Read uploaded CSV/XLSX bytes with extension allowlist and row caps."""
    if not file_bytes:
        raise ValidationError("Berkas yang diunggah kosong.")
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise ValidationError("Ukuran berkas melebihi batas 15 MB.")

    safe_name = Path(filename or "upload.csv").name
    suffix = Path(safe_name).suffix.lower()
    if suffix not in allowed_exts:
        allowed_str = ", ".join(sorted(allowed_exts))
        raise ValidationError(f"Ekstensi berkas tidak didukung. Gunakan: {allowed_str}.")

    buffer = io.BytesIO(file_bytes)
    try:
        if suffix == ".xlsx":
            df = pd.read_excel(buffer, engine="openpyxl")
        else:
            df = pd.read_csv(buffer)
    except Exception:
        logger.exception("Failed parsing uploaded tabular file %s", safe_name)
        raise ValidationError("Berkas tidak dapat dibaca. Pastikan format CSV atau XLSX valid.")

    if len(df) > MAX_UPLOAD_ROWS:
        raise ValidationError(
            f"Jumlah baris ({len(df):,}) melebihi batas maksimum {MAX_UPLOAD_ROWS:,} baris."
        )
    return df, safe_name


def _label_dynamic_clusters(profile_df: pd.DataFrame) -> dict[int, str]:
    """Assign strictly unique, deterministic segment names ordered by Monetary mean."""
    sorted_df = profile_df.sort_values(
        ["Monetary_Mean", "Frequency_Mean", "Recency_Mean"],
        ascending=[False, False, True],
    )
    ordered_ids = [int(cid) for cid in sorted_df["Cluster"].tolist()]

    if len(ordered_ids) == 4:
        rank_labels = [
            "Champions / VIP Loyal",
            "Active Loyal Customers",
            "At-Risk / Potential Loyalists",
            "Hibernating / Low-Value",
        ]
        # Preserve semantic distinction between middle two ranks by Recency
        mid_a, mid_b = ordered_ids[1], ordered_ids[2]
        rec_a = float(profile_df.loc[profile_df["Cluster"] == mid_a, "Recency_Mean"].iloc[0])
        rec_b = float(profile_df.loc[profile_df["Cluster"] == mid_b, "Recency_Mean"].iloc[0])
        active_id, at_risk_id = (mid_a, mid_b) if rec_a <= rec_b else (mid_b, mid_a)
        return {
            ordered_ids[0]: rank_labels[0],
            active_id: rank_labels[1],
            at_risk_id: rank_labels[2],
            ordered_ids[3]: rank_labels[3],
        }

    rank_names = [
        "Prioritas Utama (High Value)",
        "Pelanggan Aktif / Menengah-Atas",
        "Potensial / Perlu Retensi",
        "Berisiko / Frekuensi Rendah",
        "Pasif / Nilai Rendah",
        "Dormant / Sangat Rendah",
    ]
    return {
        cid: rank_names[idx] if idx < len(rank_names) else f"Segmen {idx + 1}"
        for idx, cid in enumerate(ordered_ids)
    }


def _clean_rfm_table(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate and clean an already-aggregated RFM table."""
    work = raw_df.copy()
    for col in RFM_FEATURES:
        work[col] = pd.to_numeric(work[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    raw_count = len(work)
    work = work.dropna(subset=RFM_FEATURES)
    work = work[(work["Recency"] >= 0) & (work["Frequency"] >= 1) & (work["Monetary"] > 0)]
    if "CustomerID" not in work.columns:
        work = work.reset_index(drop=True)
        work["CustomerID"] = [str(i) for i in range(1, len(work) + 1)]
    else:
        work["CustomerID"] = work["CustomerID"].fillna("UNKNOWN").astype(str)
    work = work[["CustomerID", "Recency", "Frequency", "Monetary"]].reset_index(drop=True)
    return work, {
        "raw_rows": int(raw_count),
        "clean_rows": int(len(work)),
        "dropped_rows": int(raw_count - len(work)),
    }


def _clean_raw_transactions(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw Online Retail transactions and aggregate to customer RFM."""
    raw_count = len(raw_df)
    clean = raw_df.dropna(subset=["CustomerID"]).copy()
    clean = clean[~clean["InvoiceNo"].astype(str).str.startswith("C")]
    clean["Quantity"] = pd.to_numeric(clean["Quantity"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    clean["UnitPrice"] = pd.to_numeric(clean["UnitPrice"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    clean["InvoiceDate"] = pd.to_datetime(clean["InvoiceDate"], errors="coerce")
    clean = clean.dropna(subset=["Quantity", "UnitPrice", "InvoiceDate"])
    clean = clean[(clean["Quantity"] > 0) & (clean["UnitPrice"] > 0)].drop_duplicates()
    if clean.empty:
        raise ValidationError("Tidak ada baris transaksi valid setelah pembersihan.")

    clean["TotalPrice"] = clean["Quantity"] * clean["UnitPrice"]
    snapshot = clean["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = (
        clean.groupby("CustomerID")
        .agg(
            Recency=("InvoiceDate", lambda s: int((snapshot - s.max()).days)),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("TotalPrice", "sum"),
        )
        .reset_index()
    )
    rfm["CustomerID"] = rfm["CustomerID"].astype(str)
    return rfm, {
        "raw_rows": int(raw_count),
        "clean_rows": int(len(clean)),
        "dropped_rows": int(raw_count - len(clean)),
        "snapshot_date": str(snapshot),
    }


def _build_batch_pca_points(
    scaled: np.ndarray, clustered: pd.DataFrame
) -> tuple[list[float], list[dict[str, Any]]]:
    """Compute 2D PCA projection capped at 400 sampled points for smooth SVG rendering."""
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(scaled)
    limit = min(len(clustered), 400)
    indices = np.linspace(0, len(clustered) - 1, limit, dtype=int)
    points = [
        {
            "pc1": round(float(coords[i, 0]), 3),
            "pc2": round(float(coords[i, 1]), 3),
            "cluster": int(clustered.iloc[i]["Cluster"]),
            "segment": str(clustered.iloc[i]["Segment"]),
        }
        for i in indices
    ]
    explained = [round(float(v) * 100.0, 2) for v in pca.explained_variance_ratio_]
    return explained, points


class MLService:
    """Loads exported notebook artifacts and executes clustering and classification tasks."""

    def __init__(self, base_dir: Path | str) -> None:
        self.base_dir = Path(base_dir)
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        clustering_dir = self.base_dir / "artifacts" / "clustering"
        classification_dir = self.base_dir / "artifacts" / "classification"

        with (clustering_dir / "clustering_metadata.json").open("r", encoding="utf-8") as fh:
            self._clustering_meta: dict[str, Any] = json.load(fh)
        with (classification_dir / "classification_metrics.json").open("r", encoding="utf-8") as fh:
            self._classification_meta: dict[str, Any] = json.load(fh)

        self._cluster_summary = pd.read_csv(clustering_dir / "cluster_summary.csv")
        self._rfm_clustered = pd.read_csv(clustering_dir / "rfm_clustered.csv")
        self._feature_importance = pd.read_csv(classification_dir / "feature_importance.csv")

        try:
            self._rfm_scaler = joblib.load(clustering_dir / "rfm_scaler.joblib")
            centroid_bundle = joblib.load(clustering_dir / "cluster_centroids.joblib")
            self._cluster_centroids: pd.DataFrame = centroid_bundle["centroids"]
            self._segment_map: dict[int, str] = {
                int(k): str(v) for k, v in centroid_bundle["segment_map"].items()
            }
        except Exception:
            logger.warning("Falling back to rebuilding RFM scaler/centroids from CSV artifact.")
            self._rebuild_clustering_state()

        try:
            self._gb_model = joblib.load(classification_dir / "gb_banknote_model.joblib")
        except Exception:
            logger.warning("Falling back to retraining deterministic GradientBoosting model from dataset.")
            self._gb_model = self._rebuild_banknote_model()

        self._pca_preview = self._build_reference_pca_preview()

    def _rebuild_clustering_state(self) -> None:
        """Rebuild exact RFM StandardScaler and centroids from rfm_clustered.csv if pickle differs."""
        scaler = StandardScaler()
        scaled = scaler.fit_transform(np.log1p(self._rfm_clustered[RFM_FEATURES]))
        scaled_df = pd.DataFrame(scaled, columns=RFM_FEATURES)
        scaled_df["Cluster"] = self._rfm_clustered["Cluster"].astype(int).values
        self._rfm_scaler = scaler
        self._cluster_centroids = scaled_df.groupby("Cluster")[RFM_FEATURES].mean()
        self._segment_map = {
            int(k): str(v) for k, v in self._clustering_meta["segment_map"].items()
        }

    def _rebuild_banknote_model(self) -> GradientBoostingClassifier:
        """Rebuild deterministic GradientBoostingClassifier matching notebook config if pickle differs."""
        src_path = self.base_dir / "data_banknote_authentication.txt"
        df = pd.read_csv(src_path, names=BANKNOTE_FEATURES + ["class"]).drop_duplicates().reset_index(drop=True)
        split_cfg = self._classification_meta["split"]
        params = self._classification_meta["best_params"]
        X_train, _, y_train, _ = train_test_split(
            df[BANKNOTE_FEATURES],
            df["class"],
            test_size=float(split_cfg["test_size"]),
            random_state=int(split_cfg["random_state"]),
            stratify=df["class"],
        )
        model = GradientBoostingClassifier(
            learning_rate=float(params["learning_rate"]),
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            random_state=int(params["random_state"]),
        )
        model.fit(X_train, y_train)
        return model

    def _build_reference_pca_preview(self) -> dict[str, Any]:
        """Project reference 4,338 RFM customers to 2D PCA and stratify-sample for charts."""
        scaled = self._rfm_scaler.transform(np.log1p(self._rfm_clustered[RFM_FEATURES]))
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(scaled)
        frame = pd.DataFrame(
            {
                "pc1": np.round(coords[:, 0], 3),
                "pc2": np.round(coords[:, 1], 3),
                "cluster": self._rfm_clustered["Cluster"].astype(int),
                "segment": self._rfm_clustered["Segment"].astype(str),
            }
        )
        sampled_parts = [
            grp.sample(min(len(grp), 110), random_state=42)
            for _, grp in frame.groupby("cluster", sort=True)
        ]
        sampled = pd.concat(sampled_parts, ignore_index=True)
        return {
            "explained_variance_pct": [round(float(v) * 100.0, 2) for v in pca.explained_variance_ratio_],
            "total_explained_pct": round(float(pca.explained_variance_ratio_.sum()) * 100.0, 2),
            "points": sampled.to_dict(orient="records"),
        }

    def _serialize_segments(self) -> list[dict[str, Any]]:
        segments = []
        for _, row in self._cluster_summary.iterrows():
            cid = int(row["Cluster"])
            seg_name = str(row["Segmen_Bisnis"])
            centroid_row = self._cluster_centroids.loc[cid]
            segments.append(
                {
                    "cluster_id": cid,
                    "segment": seg_name,
                    "customers": int(row["Jumlah_Pelanggan"]),
                    "customer_pct": round(float(row["Persentase_Pelanggan (%)"]), 2),
                    "recency_mean": round(float(row["Recency_Mean"]), 2),
                    "recency_median": round(float(row["Recency_Median"]), 1),
                    "frequency_mean": round(float(row["Frequency_Mean"]), 2),
                    "frequency_median": round(float(row["Frequency_Median"]), 1),
                    "monetary_mean": round(float(row["Monetary_Mean"]), 2),
                    "monetary_median": round(float(row["Monetary_Median"]), 2),
                    "revenue_pct": round(float(row["Kontribusi_Pendapatan (%)"]), 2),
                    "pct_uk": round(float(row["Pct_UK"]), 2),
                    "centroid_z": {
                        "Recency": round(float(centroid_row["Recency"]), 3),
                        "Frequency": round(float(centroid_row["Frequency"]), 3),
                        "Monetary": round(float(centroid_row["Monetary"]), 3),
                    },
                    "recommendation": SEGMENT_RECOMMENDATIONS.get(seg_name, ""),
                }
            )
        return segments

    def get_overview(self) -> dict[str, Any]:
        """Return immutable snapshot of both models, metrics, segments, and reference charts."""
        feature_imp = [
            {
                "feature": str(row["feature"]),
                "importance": round(float(row["importance"]), 4),
                "importance_pct": round(float(row["importance"]) * 100.0, 2),
            }
            for _, row in self._feature_importance.iterrows()
        ]
        return {
            "clustering": {
                **self._clustering_meta,
                "segments": self._serialize_segments(),
                "pca_preview": self._pca_preview,
            },
            "classification": {
                **self._classification_meta,
                "feature_importance": feature_imp,
            },
        }

    def get_customers(self, segment: str = "", query: str = "", limit: int = 20) -> dict[str, Any]:
        """Filter and return reference clustered customer rows."""
        capped_limit = max(1, min(int(limit), 100))
        subset = self._rfm_clustered
        if segment and segment != "ALL":
            subset = subset[subset["Segment"] == segment]
        if query.strip():
            q = query.strip().lower()
            mask = (
                subset["CustomerID"].astype(str).str.contains(q, regex=False)
                | subset["Country"].astype(str).str.lower().str.contains(q, regex=False)
            )
            subset = subset[mask]

        total_matching = int(len(subset))
        preview = subset.sort_values("Monetary", ascending=False).head(capped_limit)
        records = [
            {
                "CustomerID": int(row["CustomerID"]),
                "Recency": int(row["Recency"]),
                "Frequency": int(row["Frequency"]),
                "Monetary": round(float(row["Monetary"]), 2),
                "Country": str(row["Country"]),
                "Cluster": int(row["Cluster"]),
                "Segment": str(row["Segment"]),
            }
            for _, row in preview.iterrows()
        ]
        return {"total_matching": total_matching, "rows": records}

    def assign_single_customer(self, recency: Any, frequency: Any, monetary: Any) -> dict[str, Any]:
        """Estimate segment for 1 customer via Nearest Centroid in standardized log1p space."""
        r_val = _parse_finite_float(recency, "Recency")
        f_val = _parse_finite_float(frequency, "Frequency")
        m_val = _parse_finite_float(monetary, "Monetary")

        if r_val < 0:
            raise ValidationError("Recency (hari sejak belanja terakhir) tidak boleh negatif.")
        if f_val < 1:
            raise ValidationError("Frequency (jumlah faktur) minimal bernilai 1.")
        if m_val <= 0:
            raise ValidationError("Monetary (total belanja) harus lebih besar dari 0.")

        input_df = pd.DataFrame([[r_val, f_val, m_val]], columns=RFM_FEATURES)
        scaled_point = self._rfm_scaler.transform(np.log1p(input_df))[0]

        distances = sorted(
            (
                {
                    "cluster_id": int(cid),
                    "segment": self._segment_map[int(cid)],
                    "distance": round(
                        float(np.linalg.norm(scaled_point - self._cluster_centroids.loc[cid, RFM_FEATURES].values)),
                        4,
                    ),
                }
                for cid in self._cluster_centroids.index
            ),
            key=lambda item: item["distance"],
        )
        nearest = distances[0]
        segment_name = nearest["segment"]

        return {
            "input": {"Recency": r_val, "Frequency": f_val, "Monetary": m_val},
            "z_scores": {
                "Recency": round(float(scaled_point[0]), 4),
                "Frequency": round(float(scaled_point[1]), 4),
                "Monetary": round(float(scaled_point[2]), 4),
            },
            "cluster_id": nearest["cluster_id"],
            "segment": segment_name,
            "nearest_distance": nearest["distance"],
            "distances": distances,
            "recommendation": SEGMENT_RECOMMENDATIONS.get(segment_name, ""),
            "method_note": (
                "Pendekatan Nearest Centroid pada ruang log1p + StandardScaler "
                "(AgglomerativeClustering tidak memiliki fungsi .predict() bawaan)."
            ),
        }

    def _prepare_batch_rfm(self, raw_df: pd.DataFrame) -> tuple[pd.DataFrame, str, dict[str, Any]]:
        cols = set(raw_df.columns)
        if {"Recency", "Frequency", "Monetary"}.issubset(cols):
            rfm, summary = _clean_rfm_table(raw_df)
            return rfm, "rfm_table", summary
        if {"InvoiceNo", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID"}.issubset(cols):
            rfm, summary = _clean_raw_transactions(raw_df)
            return rfm, "raw_transactions", summary
        raise ValidationError(
            "Kolom berkas tidak sesuai. Gunakan kolom RFM (Recency, Frequency, Monetary) "
            "atau kolom transaksi mentah (InvoiceNo, Quantity, InvoiceDate, UnitPrice, CustomerID)."
        )

    def run_batch_clustering(
        self,
        file_bytes: bytes,
        filename: str,
        n_clusters: Any = 4,
        linkage_method: str = "ward",
    ) -> dict[str, Any]:
        """Run full AgglomerativeClustering.fit_predict() pipeline on an uploaded batch dataset."""
        linkage_clean = str(linkage_method or "").strip().lower()
        if linkage_clean not in VALID_LINKAGES:
            raise ValidationError(f"Metode linkage harus salah satu dari: {', '.join(VALID_LINKAGES)}.")
        k_val = _parse_cluster_count(n_clusters)

        raw_df, safe_name = _read_tabular_bytes(file_bytes, filename, CLUSTERING_EXTENSIONS)
        rfm_df, input_mode, cleaning_summary = self._prepare_batch_rfm(raw_df)

        if len(rfm_df) <= k_val:
            raise ValidationError(
                f"Jumlah pelanggan bersih ({len(rfm_df)}) harus lebih besar dari k={k_val}."
            )
        if len(rfm_df) > MAX_CLUSTERING_CUSTOMERS:
            raise ValidationError(
                f"Jumlah pelanggan bersih ({len(rfm_df):,}) melebihi batas batch {MAX_CLUSTERING_CUSTOMERS:,} "
                "pelanggan untuk menjaga stabilitas memori Agglomerative O(n^2)."
            )

        scaled = StandardScaler().fit_transform(np.log1p(rfm_df[RFM_FEATURES]))
        labels = AgglomerativeClustering(n_clusters=k_val, linkage=linkage_clean).fit_predict(scaled)
        clustered = rfm_df.copy()
        clustered["Cluster"] = labels.astype(int)

        profile = (
            clustered.groupby("Cluster")
            .agg(
                Jumlah_Pelanggan=("CustomerID", "count"),
                Recency_Mean=("Recency", "mean"),
                Frequency_Mean=("Frequency", "mean"),
                Monetary_Mean=("Monetary", "mean"),
                Total_Monetary=("Monetary", "sum"),
            )
            .reset_index()
        )
        label_map = _label_dynamic_clusters(profile)
        clustered["Segment"] = clustered["Cluster"].map(label_map)
        total_revenue = float(clustered["Monetary"].sum()) or 1.0
        total_customers = len(clustered)

        clusters_out = [
            {
                "cluster_id": int(row["Cluster"]),
                "segment": label_map[int(row["Cluster"])],
                "customers": int(row["Jumlah_Pelanggan"]),
                "customer_pct": round(float(row["Jumlah_Pelanggan"]) / total_customers * 100.0, 2),
                "recency_mean": round(float(row["Recency_Mean"]), 2),
                "frequency_mean": round(float(row["Frequency_Mean"]), 2),
                "monetary_mean": round(float(row["Monetary_Mean"]), 2),
                "revenue_pct": round(float(row["Total_Monetary"]) / total_revenue * 100.0, 2),
            }
            for _, row in profile.sort_values("Monetary_Mean", ascending=False).iterrows()
        ]
        explained_pct, pca_points = _build_batch_pca_points(scaled, clustered)

        return {
            "filename": safe_name,
            "input_mode": input_mode,
            "cleaning_summary": cleaning_summary,
            "n_customers": int(total_customers),
            "parameters": {"n_clusters": k_val, "linkage": linkage_clean, "metric": "euclidean"},
            "metrics": {
                "silhouette_score": round(float(silhouette_score(scaled, labels)), 4),
                "davies_bouldin_index": round(float(davies_bouldin_score(scaled, labels)), 4),
                "calinski_harabasz_index": round(float(calinski_harabasz_score(scaled, labels)), 2),
            },
            "clusters": clusters_out,
            "pca_explained_pct": explained_pct,
            "pca_points": pca_points,
            "result_csv": _dataframe_to_safe_csv(clustered),
        }

    def predict_banknote(
        self, variance: Any, skewness: Any, curtosis: Any, entropy: Any
    ) -> dict[str, Any]:
        """Predict authenticity for a single banknote feature vector."""
        values = {
            "variance": _parse_finite_float(variance, "variance"),
            "skewness": _parse_finite_float(skewness, "skewness"),
            "curtosis": _parse_finite_float(curtosis, "curtosis"),
            "entropy": _parse_finite_float(entropy, "entropy"),
        }
        frame = pd.DataFrame([values], columns=BANKNOTE_FEATURES)
        pred_class = int(self._gb_model.predict(frame)[0])
        probs = self._gb_model.predict_proba(frame)[0]
        prob_auth, prob_fake = float(probs[0]), float(probs[1])
        label = self._classification_meta["label_map"][str(pred_class)]

        return {
            "input": values,
            "predicted_class": pred_class,
            "label": label,
            "prob_authentic": round(prob_auth, 4),
            "prob_counterfeit": round(prob_fake, 4),
            "prob_authentic_pct": round(prob_auth * 100.0, 2),
            "prob_counterfeit_pct": round(prob_fake * 100.0, 2),
            "confidence_pct": round(max(prob_auth, prob_fake) * 100.0, 2),
        }

    def _extract_banknote_features(self, file_bytes: bytes, raw_df: pd.DataFrame) -> pd.DataFrame:
        lower_map = {str(c).strip().lower(): c for c in raw_df.columns}
        if all(feat in lower_map for feat in BANKNOTE_FEATURES):
            work = pd.DataFrame(
                {
                    feat: pd.to_numeric(raw_df[lower_map[feat]], errors="coerce")
                    for feat in BANKNOTE_FEATURES
                }
            )
        elif raw_df.shape[1] >= 4:
            first_row_numeric = pd.to_numeric(pd.Series(raw_df.columns[:4]), errors="coerce").notna().all()
            if not first_row_numeric:
                raise ValidationError("Kolom berkas harus memuat: variance, skewness, curtosis, entropy.")
            raw_no_hdr = pd.read_csv(io.BytesIO(file_bytes), header=None)
            work = raw_no_hdr.iloc[:, :4].apply(pd.to_numeric, errors="coerce")
            work.columns = BANKNOTE_FEATURES
        else:
            raise ValidationError(
                "Berkas CSV minimal harus memiliki 4 kolom fitur: variance, skewness, curtosis, entropy."
            )

        work = work.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
        if work.empty:
            raise ValidationError("Tidak ada baris numerik valid yang dapat diprediksi.")
        return work

    def predict_banknote_batch(self, file_bytes: bytes, filename: str) -> dict[str, Any]:
        """Run batch Gradient Boosting predictions on an uploaded CSV/TXT file."""
        raw_df, safe_name = _read_tabular_bytes(file_bytes, filename, CLASSIFICATION_EXTENSIONS)
        work = self._extract_banknote_features(file_bytes, raw_df)

        preds = self._gb_model.predict(work[BANKNOTE_FEATURES]).astype(int)
        probs = self._gb_model.predict_proba(work[BANKNOTE_FEATURES])

        out_df = work.copy()
        out_df["predicted_class"] = preds
        out_df["label"] = [self._classification_meta["label_map"][str(p)] for p in preds]
        out_df["prob_asli_pct"] = np.round(probs[:, 0] * 100.0, 2)
        out_df["prob_palsu_pct"] = np.round(probs[:, 1] * 100.0, 2)

        auth_count = int((preds == 0).sum())
        fake_count = int((preds == 1).sum())
        preview_limit = 50
        rows = [
            {
                "index": idx + 1,
                "variance": round(float(r["variance"]), 4),
                "skewness": round(float(r["skewness"]), 4),
                "curtosis": round(float(r["curtosis"]), 4),
                "entropy": round(float(r["entropy"]), 4),
                "predicted_class": int(r["predicted_class"]),
                "label": str(r["label"]),
                "prob_asli_pct": float(r["prob_asli_pct"]),
                "prob_palsu_pct": float(r["prob_palsu_pct"]),
            }
            for idx, (_, r) in enumerate(out_df.head(preview_limit).iterrows())
        ]

        return {
            "filename": safe_name,
            "total_samples": int(len(out_df)),
            "preview_limit": preview_limit,
            "authentic_count": auth_count,
            "counterfeit_count": fake_count,
            "authentic_pct": round(auth_count / len(out_df) * 100.0, 2),
            "counterfeit_pct": round(fake_count / len(out_df) * 100.0, 2),
            "rows": rows,
            "result_csv": _dataframe_to_safe_csv(out_df),
        }

    def get_sample_rfm_csv(self, n_rows: int = 120) -> str:
        """Return a stratified real sample of Online Retail RFM customers as CSV text."""
        per_cluster = max(5, n_rows // 4)
        parts = [
            grp.sample(min(len(grp), per_cluster), random_state=42)
            for _, grp in self._rfm_clustered.groupby("Cluster", sort=True)
        ]
        sample = pd.concat(parts, ignore_index=True)
        return _dataframe_to_safe_csv(sample[["CustomerID", "Recency", "Frequency", "Monetary"]])

    def get_sample_banknote_csv(self, n_rows: int = 24) -> str:
        """Return a balanced real sample of Banknote Authentication features as CSV text."""
        src_path = self.base_dir / "data_banknote_authentication.txt"
        df = pd.read_csv(src_path, names=BANKNOTE_FEATURES + ["class"]).drop_duplicates()
        half = max(2, n_rows // 2)
        part0 = df[df["class"] == 0].sample(min(half, len(df[df["class"] == 0])), random_state=42)
        part1 = df[df["class"] == 1].sample(min(half, len(df[df["class"] == 1])), random_state=42)
        combined = pd.concat([part0, part1], ignore_index=True).sample(frac=1.0, random_state=42)
        return _dataframe_to_safe_csv(combined[BANKNOTE_FEATURES])
