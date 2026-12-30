"""Streamlit Community Cloud dashboard for ML UAS Clustering & Classification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from ml_service import MLService, VALID_LINKAGES, ValidationError

BASE_DIR = Path(__file__).resolve().parent

SEGMENT_COLORS: dict[str, str] = {
    "Champions / VIP Loyal": "#047857",
    "Active Loyal Customers": "#1d4ed8",
    "At-Risk / Potential Loyalists": "#b45309",
    "Hibernating / Low-Value": "#64748b",
}
FALLBACK_PALETTE = ["#047857", "#1d4ed8", "#b45309", "#64748b", "#7c3aed", "#be123c"]


@st.cache_resource(show_spinner="Memuat artefak model...")
def load_service() -> MLService:
    """Load MLService once and share across Streamlit sessions."""
    return MLService(BASE_DIR)


def _plot_segment_revenue(segments: list[dict[str, Any]]) -> plt.Figure:
    labels = [s["segment"] for s in segments]
    cust_pct = [s["customer_pct"] for s in segments]
    rev_pct = [s["revenue_pct"] for s in segments]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    bars1 = ax.bar(x - width / 2, cust_pct, width, label="Proporsi Pelanggan (%)", color="#1d4ed8")
    bars2 = ax.bar(x + width / 2, rev_pct, width, label="Kontribusi Omzet (%)", color="#047857")

    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                (bar.get_x() + bar.get_width() / 2, h),
                ha="center",
                va="bottom",
                fontsize=8,
                xytext=(0, 3),
                textcoords="offset points",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=16, ha="right", fontsize=8.5)
    ax.set_ylabel("Persentase (%)")
    ax.set_ylim(0, max(max(cust_pct), max(rev_pct)) + 12)
    ax.set_title("Proporsi Pelanggan vs Kontribusi Pendapatan per Segmen", fontsize=10.5, pad=10)
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def _plot_pca_scatter(points: list[dict[str, Any]], explained_pct: list[float], title: str) -> plt.Figure:
    df_pts = pd.DataFrame(points)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for idx, (seg, grp) in enumerate(df_pts.groupby("segment", sort=False)):
        color = SEGMENT_COLORS.get(str(seg), FALLBACK_PALETTE[idx % len(FALLBACK_PALETTE)])
        ax.scatter(grp["pc1"], grp["pc2"], s=28, alpha=0.72, label=str(seg), color=color, edgecolors="white", linewidths=0.3)

    pc1_var = explained_pct[0] if len(explained_pct) > 0 else 0.0
    pc2_var = explained_pct[1] if len(explained_pct) > 1 else 0.0
    ax.set_xlabel(f"PC1 ({pc1_var:.1f}% varians)")
    ax.set_ylabel(f"PC2 ({pc2_var:.1f}% varians)")
    ax.set_title(title, fontsize=10.5, pad=10)
    ax.legend(frameon=False, fontsize=8, loc="best")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def _plot_feature_importance(items: list[dict[str, Any]]) -> plt.Figure:
    ordered = sorted(items, key=lambda d: d["importance_pct"])
    names = [d["feature"] for d in ordered]
    vals = [d["importance_pct"] for d in ordered]

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    bars = ax.barh(names, vals, color="#047857", height=0.55)
    for bar, val in zip(bars, vals):
        ax.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=9)
    ax.set_xlim(0, max(vals) + 14)
    ax.set_xlabel("Kontribusi Fitur (%)")
    ax.set_title("Feature Importance Gradient Boosting", fontsize=10.5, pad=10)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def _plot_confusion_matrices(cm_test: list[list[int]], cm_oof: list[list[int]]) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6))
    specs = [
        (axes[0], np.array(cm_test), "Data Uji 80:20 (n = 270)", "Blues"),
        (axes[1], np.array(cm_oof), "Out-of-Fold 5-Fold CV (n = 1.348)", "Oranges"),
    ]
    labels = ["Asli (0)", "Palsu (1)"]
    for ax, matrix, title, cmap in specs:
        ax.imshow(matrix, cmap=cmap)
        thresh = matrix.max() / 2.0
        for r in range(2):
            for c in range(2):
                val = int(matrix[r, c])
                ax.text(c, r, f"{val}", ha="center", va="center", fontsize=11, fontweight="bold",
                        color="white" if val > thresh else "#141b24")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        ax.set_title(title, fontsize=9.8, pad=8)
    fig.tight_layout()
    return fig


def render_home_tab(overview: dict[str, Any]) -> None:
    cl = overview["clustering"]
    cf = overview["classification"]

    st.subheader("Ringkasan Pemodelan & Artefak Proyek")
    st.write(
        "Dashboard ini memuat artefak terlatih dari eksperimen notebook UAS Machine Learning: "
        "segmentasi pelanggan RFM pada dataset Online Retail menggunakan Agglomerative Clustering, "
        "serta deteksi keaslian uang kertas pada dataset Banknote Authentication menggunakan Gradient Boosting."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Pelanggan RFM (Online Retail)", f"{cl['n_customers']:,}".replace(",", "."))
    k2.metric("Silhouette Score (Ward, k=4)", f"{cl['metrics']['silhouette_score']:.4f}")
    k3.metric("Akurasi Uji Banknote (80:20)", f"{cf['test_metrics']['accuracy'] * 100:.2f}%")
    k4.metric("Akurasi OOF 5-Fold CV", f"{cf['cv_5fold_oof_metrics']['oof_accuracy'] * 100:.2f}%")

    col_left, col_right = st.columns(2)
    with col_left:
        with st.container(border=True):
            st.markdown("#### Bagian 1: Clustering (Online Retail)")
            st.write(
                f"Dataset transaksi dibersihkan dari {cl['raw_rows']:,} baris menjadi {cl['clean_rows']:,} transaksi valid "
                f"lalu diagregasi menjadi {cl['n_customers']:,} pelanggan dengan fitur Recency, Frequency, dan Monetary."
            )
            st.markdown(
                f"- **Algoritma**: `{cl['algorithm']}` (`linkage='{cl['parameters']['linkage']}'`, "
                f"`n_clusters={cl['parameters']['n_clusters']}`, `metric='{cl['parameters']['metric']}'`)\n"
                f"- **Metrik Internal**: Silhouette `{cl['metrics']['silhouette_score']:.4f}` | "
                f"DBI `{cl['metrics']['davies_bouldin_index']:.4f}` | "
                f"CHI `{cl['metrics']['calinski_harabasz_index']:,.2f}` | Noise `{cl['metrics']['noise_count']}`\n"
                f"- **Preprocessing**: pembersihan transaksi, agregasi RFM, `np.log1p`, dan `StandardScaler`"
            )

    with col_right:
        with st.container(border=True):
            st.markdown("#### Bagian 2: Classification (Banknote Authentication)")
            st.write(
                f"Dataset berisi {cf['raw_rows']:,} sampel 4 fitur Wavelet numerik. Sebanyak {cf['duplicates_removed']} baris duplikat "
                f"dihapus sebelum pembagian data (tersisa {cf['clean_rows_deduplicated']:,} sampel unik) untuk mencegah data leakage."
            )
            bp = cf["best_params"]
            sp = cf["split"]
            st.markdown(
                f"- **Algoritma**: `{cf['algorithm']}` (`learning_rate={bp['learning_rate']}`, "
                f"`n_estimators={bp['n_estimators']}`, `max_depth={bp['max_depth']}`)\n"
                f"- **Pembagian Data**: Split `80:20` ({sp['train_size']} latih / {sp['test_samples']} uji, "
                f"`stratify=True`, `random_state={sp['random_state']}`)\n"
                f"- **Evaluasi**: Accuracy `{cf['test_metrics']['accuracy']*100:.2f}%`, "
                f"ROC-AUC `{cf['test_metrics']['roc_auc']:.4f}`, OOF 5-Fold CV `{cf['cv_5fold_oof_metrics']['oof_accuracy']*100:.2f}%` "
                f"({cf['cv_5fold_oof_metrics']['oof_errors']} False Positive, 0 False Negative)"
            )


def render_clustering_tab(service: MLService, overview: dict[str, Any]) -> None:
    cl = overview["clustering"]
    segments = cl["segments"]

    st.subheader("Profil 4 Segmen Referensi (Agglomerative Ward, k = 4)")
    seg_df = pd.DataFrame(
        [
            {
                "Cluster": s["cluster_id"],
                "Segmen Bisnis": s["segment"],
                "Pelanggan": s["customers"],
                "Porsi (%)": s["customer_pct"],
                "Recency Mean (hari)": s["recency_mean"],
                "Frequency Mean": s["frequency_mean"],
                "Monetary Mean (£)": s["monetary_mean"],
                "Kontribusi Omzet (%)": s["revenue_pct"],
                "Rekomendasi": s["recommendation"],
            }
            for s in segments
        ]
    )
    st.dataframe(seg_df, use_container_width=True, hide_index=True)

    ch1, ch2 = st.columns(2)
    with ch1:
        fig_rev = _plot_segment_revenue(segments)
        st.pyplot(fig_rev)
        plt.close(fig_rev)
    with ch2:
        pca = cl["pca_preview"]
        fig_pca = _plot_pca_scatter(
            pca["points"],
            pca["explained_variance_pct"],
            f"Proyeksi PCA 2D ({pca['total_explained_pct']:.2f}% Total Varians)",
        )
        st.pyplot(fig_pca)
        plt.close(fig_pca)

    st.divider()
    st.subheader("Mode Batch Clustering Ulang (Agglomerative fit_predict)")
    st.caption(
        "Unggah berkas CSV/XLSX berisi tabel RFM (Recency, Frequency, Monetary) atau data transaksi mentah Online Retail "
        "(InvoiceNo, Quantity, InvoiceDate, UnitPrice, CustomerID). Sistem menjalankan pembersihan, log1p + StandardScaler, dan fit_predict() ulang."
    )

    c_left, c_mid, c_right = st.columns([2, 1, 1])
    with c_left:
        uploaded_cl = st.file_uploader("Unggah CSV atau XLSX (maks. 15 MB)", type=["csv", "xlsx"], key="cl_upload")
    with c_mid:
        k_val = st.slider("Jumlah cluster (k)", min_value=2, max_value=6, value=4, key="cl_k")
    with c_right:
        linkage_val = st.selectbox("Metode linkage", list(VALID_LINKAGES), index=0, key="cl_linkage")

    b1, b2, b3 = st.columns([1.2, 1.4, 1.4])
    run_upload = b1.button("Jalankan Batch File", type="primary", use_container_width=True)
    run_sample = b2.button("Uji Sampel 120 Pelanggan", use_container_width=True)
    b3.download_button(
        "Unduh Sampel RFM (CSV)",
        data=service.get_sample_rfm_csv(n_rows=120),
        file_name="sampel_rfm_120_pelanggan.csv",
        mime="text/csv",
        use_container_width=True,
    )

    if run_upload or run_sample:
        try:
            if run_sample:
                file_bytes = service.get_sample_rfm_csv(n_rows=120).encode("utf-8")
                fname = "sampel_rfm_120_pelanggan.csv"
            else:
                if uploaded_cl is None:
                    raise ValidationError("Pilih berkas CSV atau XLSX terlebih dahulu, atau klik tombol Uji Sampel 120 Pelanggan.")
                file_bytes = uploaded_cl.getvalue()
                fname = uploaded_cl.name

            with st.spinner("Menjalankan AgglomerativeClustering.fit_predict()..."):
                batch_res = service.run_batch_clustering(file_bytes, fname, n_clusters=k_val, linkage_method=linkage_val)
            st.session_state["last_cl_batch"] = batch_res
        except ValidationError as exc:
            st.error(str(exc))

    if "last_cl_batch" in st.session_state:
        res = st.session_state["last_cl_batch"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Pelanggan Diproses", f"{res['n_customers']:,}".replace(",", "."))
        m2.metric("Silhouette Score", f"{res['metrics']['silhouette_score']:.4f}")
        m3.metric("Davies-Bouldin (DBI)", f"{res['metrics']['davies_bouldin_index']:.4f}")
        m4.metric("Calinski-Harabasz (CHI)", f"{res['metrics']['calinski_harabasz_index']:,.2f}")

        bc1, bc2 = st.columns([1.25, 1])
        with bc1:
            st.dataframe(pd.DataFrame(res["clusters"]), use_container_width=True, hide_index=True)
            st.download_button(
                "Unduh Hasil Clustering (CSV)",
                data=res["result_csv"],
                file_name=f"clustered_{Path(res['filename']).stem}.csv",
                mime="text/csv",
            )
        with bc2:
            fig_bpca = _plot_pca_scatter(
                res["pca_points"],
                res["pca_explained_pct"],
                f"Sebaran PCA 2D Batch ({res['parameters']['linkage']}, k={res['parameters']['n_clusters']})",
            )
            st.pyplot(fig_bpca)
            plt.close(fig_bpca)

    st.divider()
    st.subheader("Estimasi 1 Pelanggan (Pendekatan Tambahan Nearest Centroid)")
    st.info(
        "Catatan metodologi: AgglomerativeClustering tidak memiliki fungsi .predict() bawaan untuk satu data baru. "
        "Fitur ini menaksir segmen 1 profil pelanggan dengan menghitung jarak Euclidean terdekat ke 4 centroid cluster historis "
        "pada ruang log1p + StandardScaler."
    )

    st.session_state.setdefault("nc_r", 12.0)
    st.session_state.setdefault("nc_f", 5.0)
    st.session_state.setdefault("nc_m", 1600.0)

    p1, p2, p3 = st.columns(3)
    if p1.button("Contoh: Pelanggan VIP", use_container_width=True):
        st.session_state.update({"nc_r": 5.0, "nc_f": 25.0, "nc_m": 15000.0})
    if p2.button("Contoh: Pelanggan Aktif", use_container_width=True):
        st.session_state.update({"nc_r": 12.0, "nc_f": 5.0, "nc_m": 1600.0})
    if p3.button("Contoh: Pelanggan Pasif", use_container_width=True):
        st.session_state.update({"nc_r": 210.0, "nc_f": 1.0, "nc_m": 180.0})

    with st.form("nearest_centroid_form"):
        i1, i2, i3 = st.columns(3)
        rec = i1.number_input("Recency (hari sejak belanja terakhir)", min_value=0.0, step=1.0, key="nc_r")
        freq = i2.number_input("Frequency (jumlah faktur unik)", min_value=1.0, step=1.0, key="nc_f")
        mon = i3.number_input("Monetary (total belanja, GBP)", min_value=0.01, step=50.0, key="nc_m")
        submitted_nc = st.form_submit_button("Hitung Segmen Terdekat", type="primary")

    if submitted_nc:
        try:
            est = service.assign_single_customer(rec, freq, mon)
            st.success(
                f"Estimasi Segmen (Nearest Centroid): **Cluster {est['cluster_id']} — {est['segment']}** "
                f"(Jarak Euclidean terdekat: `{est['nearest_distance']:.4f}`)"
            )
            st.write(f"**Rekomendasi bisnis**: {est['recommendation']}")
            st.dataframe(pd.DataFrame(est["distances"]), use_container_width=True, hide_index=True)
        except ValidationError as exc:
            st.error(str(exc))

    with st.expander("Eksplorasi Tabel 4.338 Pelanggan RFM"):
        fc1, fc2, fc3 = st.columns([1.5, 1.5, 1])
        seg_filter = fc1.selectbox("Filter segmen", ["ALL"] + [s["segment"] for s in segments])
        query_text = fc2.text_input("Cari CustomerID atau Negara", placeholder="Mis. 14646 atau United Kingdom")
        row_limit = fc3.selectbox("Jumlah baris", [20, 50, 100], index=0)
        cust_res = service.get_customers(segment=seg_filter, query=query_text, limit=row_limit)
        st.caption(f"Menampilkan {len(cust_res['rows'])} dari {cust_res['total_matching']:,} pelanggan yang cocok.")
        st.dataframe(pd.DataFrame(cust_res["rows"]), use_container_width=True, hide_index=True)


def render_classification_tab(service: MLService, overview: dict[str, Any]) -> None:
    cf = overview["classification"]

    st.subheader("Prediksi Keaslian 1 Sampel Uang Kertas (Gradient Boosting)")
    st.session_state.setdefault("bn_v", 3.6216)
    st.session_state.setdefault("bn_s", 8.6661)
    st.session_state.setdefault("bn_c", -2.8073)
    st.session_state.setdefault("bn_e", -0.4470)

    b1, b2, b3 = st.columns(3)
    if b1.button("Contoh: Pola Khas Uang Asli", use_container_width=True):
        st.session_state.update({"bn_v": 3.6216, "bn_s": 8.6661, "bn_c": -2.8073, "bn_e": -0.4470})
    if b2.button("Contoh: Pola Khas Uang Palsu", use_container_width=True):
        st.session_state.update({"bn_v": -2.8500, "bn_s": -6.2000, "bn_c": 5.4000, "bn_e": -1.1000})
    if b3.button("Contoh: Dekat Batas Keputusan", use_container_width=True):
        st.session_state.update({"bn_v": 0.1500, "bn_s": 1.8000, "bn_c": 0.9000, "bn_e": -0.5000})

    with st.form("banknote_predict_form"):
        f1, f2, f3, f4 = st.columns(4)
        var = f1.number_input("variance", format="%.4f", key="bn_v")
        skw = f2.number_input("skewness", format="%.4f", key="bn_s")
        crt = f3.number_input("curtosis", format="%.4f", key="bn_c")
        ent = f4.number_input("entropy", format="%.4f", key="bn_e")
        submitted_bn = st.form_submit_button("Prediksi Keaslian Uang", type="primary")

    if submitted_bn:
        try:
            pred = service.predict_banknote(var, skw, crt, ent)
            if pred["predicted_class"] == 0:
                st.success(f"Hasil Prediksi: **{pred['label']} (Kelas 0)** | Tingkat keyakinan: `{pred['confidence_pct']:.2f}%`")
            else:
                st.error(f"Hasil Prediksi: **{pred['label']} (Kelas 1)** | Tingkat keyakinan: `{pred['confidence_pct']:.2f}%`")
            pc1, pc2 = st.columns(2)
            pc1.metric("Probabilitas Uang Asli (Kelas 0)", f"{pred['prob_authentic_pct']:.2f}%")
            pc1.progress(min(max(pred["prob_authentic"], 0.0), 1.0))
            pc2.metric("Probabilitas Uang Palsu (Kelas 1)", f"{pred['prob_counterfeit_pct']:.2f}%")
            pc2.progress(min(max(pred["prob_counterfeit"], 0.0), 1.0))
        except ValidationError as exc:
            st.error(str(exc))

    st.divider()
    st.subheader("Prediksi Batch CSV / TXT Multi-Sampel")
    st.caption("Mendukung berkas CSV ber-header (variance, skewness, curtosis, entropy) maupun format UCI .txt tanpa header.")
    uploaded_bn = st.file_uploader("Unggah CSV atau TXT Banknote (maks. 15 MB)", type=["csv", "txt"], key="bn_upload")

    bb1, bb2, bb3 = st.columns([1.2, 1.4, 1.4])
    run_bn_file = bb1.button("Prediksi Batch File", type="primary", use_container_width=True)
    run_bn_sample = bb2.button("Uji Sampel 24 Data Banknote", use_container_width=True)
    bb3.download_button(
        "Unduh Sampel Banknote (CSV)",
        data=service.get_sample_banknote_csv(n_rows=24),
        file_name="sampel_banknote_24_data.csv",
        mime="text/csv",
        use_container_width=True,
    )

    if run_bn_file or run_bn_sample:
        try:
            if run_bn_sample:
                b_bytes = service.get_sample_banknote_csv(n_rows=24).encode("utf-8")
                b_name = "sampel_banknote_24_data.csv"
            else:
                if uploaded_bn is None:
                    raise ValidationError("Pilih berkas CSV/TXT terlebih dahulu, atau klik tombol Uji Sampel 24 Data Banknote.")
                b_bytes = uploaded_bn.getvalue()
                b_name = uploaded_bn.name
            st.session_state["last_bn_batch"] = service.predict_banknote_batch(b_bytes, b_name)
        except ValidationError as exc:
            st.error(str(exc))

    if "last_bn_batch" in st.session_state:
        bres = st.session_state["last_bn_batch"]
        bm1, bm2, bm3 = st.columns(3)
        bm1.metric("Total Sampel Valid", bres["total_samples"])
        bm2.metric("Terdeteksi Asli (Kelas 0)", f"{bres['authentic_count']} ({bres['authentic_pct']:.1f}%)")
        bm3.metric("Terdeteksi Palsu (Kelas 1)", f"{bres['counterfeit_count']} ({bres['counterfeit_pct']:.1f}%)")
        st.dataframe(pd.DataFrame(bres["rows"]), use_container_width=True, hide_index=True)
        st.download_button(
            "Unduh Hasil Prediksi Batch (CSV)",
            data=bres["result_csv"],
            file_name=f"prediksi_{Path(bres['filename']).stem}.csv",
            mime="text/csv",
        )

    st.divider()
    st.subheader("Evaluasi Model Referensi & Feature Importance")
    tm = cf["test_metrics"]
    oof = cf["cv_5fold_oof_metrics"]
    em1, em2, em3, em4, em5 = st.columns(5)
    em1.metric("Accuracy (80:20)", f"{tm['accuracy']*100:.2f}%")
    em2.metric("Precision", f"{tm['precision']:.4f}")
    em3.metric("Recall", f"{tm['recall']:.4f}")
    em4.metric("ROC-AUC", f"{tm['roc_auc']:.4f}")
    em5.metric("OOF 5-Fold CV", f"{oof['oof_accuracy']*100:.2f}%")

    ec1, ec2 = st.columns(2)
    with ec1:
        fig_fi = _plot_feature_importance(cf["feature_importance"])
        st.pyplot(fig_fi)
        plt.close(fig_fi)
    with ec2:
        fig_cm = _plot_confusion_matrices(tm["confusion_matrix"], oof["oof_confusion_matrix"])
        st.pyplot(fig_cm)
        plt.close(fig_cm)


def main() -> None:
    st.set_page_config(
        page_title="Workbench ML UAS — Agglomerative & Gradient Boosting",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    st.title("Workbench Analisis Machine Learning — UAS")
    st.caption(
        "Segmentasi Pelanggan Online Retail (Agglomerative Clustering) dan Deteksi Keaslian Uang Kertas "
        "Banknote Authentication (Gradient Boosting)"
    )

    service = load_service()
    overview = service.get_overview()

    tab_home, tab_clustering, tab_classification = st.tabs(
        ["Beranda", "Clustering RFM (Online Retail)", "Classification Banknote"]
    )
    with tab_home:
        render_home_tab(overview)
    with tab_clustering:
        render_clustering_tab(service, overview)
    with tab_classification:
        render_classification_tab(service, overview)


if __name__ == "__main__":
    main()
