"use strict";

const SEGMENT_COLORS = {
  "Champions / VIP Loyal": "#1d4ed8",
  "Active Loyal Customers": "#047857",
  "At-Risk / Potential Loyalists": "#b45309",
  "Hibernating / Low-Value": "#64748b",
};

const CLUSTER_PALETTE = ["#1d4ed8", "#047857", "#b45309", "#64748b", "#7c3aed", "#be123c"];

const state = {
  overview: null,
  lastBatchClusterCsv: "",
  lastBatchClassificationCsv: "",
  customerReqToken: 0,
};

const fmtInt = (val) => Number(val).toLocaleString("id-ID");
const fmtFloat = (val, digits = 2) =>
  Number(val).toLocaleString("id-ID", { minimumFractionDigits: digits, maximumFractionDigits: digits });

function escapeHtml(raw) {
  return String(raw)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

async function fetchJson(url, options = {}) {
  const resp = await fetch(url, options);
  const ct = resp.headers.get("content-type") || "";
  if (!ct.includes("application/json")) {
    throw new Error(`Respons server tidak valid (HTTP ${resp.status}).`);
  }
  const payload = await resp.json();
  if (!resp.ok || !payload.success) {
    throw new Error(payload.error || `Permintaan gagal (HTTP ${resp.status}).`);
  }
  return payload.data;
}

function setBanner(text, mode = "hidden") {
  const el = document.getElementById("global-status");
  if (!el) return;
  el.textContent = text;
  el.className = "status-banner";
  if (mode === "hidden") el.classList.add("is-hidden");
  if (mode === "error") el.classList.add("is-error");
  if (mode === "loading") el.classList.add("is-loading");
}

function showFeedback(elId, message, type = "error") {
  const el = document.getElementById(elId);
  if (!el) return;
  if (!message) {
    el.hidden = true;
    el.textContent = "";
    return;
  }
  el.hidden = false;
  el.className = `feedback-box is-${type}`;
  el.setAttribute("role", type === "error" ? "alert" : "status");
  el.textContent = message;
}

function downloadCsv(filename, csvContent) {
  if (!csvContent) return;
  const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

/* Tab Navigation */
function activateTab(targetName) {
  document.querySelectorAll(".nav-tab").forEach((tab) => {
    const active = tab.dataset.target === targetName;
    tab.classList.toggle("is-active", active);
    tab.setAttribute("aria-selected", active ? "true" : "false");
    tab.tabIndex = active ? 0 : -1;
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    const active = panel.id === `panel-${targetName}`;
    panel.hidden = !active;
    panel.classList.toggle("is-active", active);
  });
  window.scrollTo({ top: 0, behavior: "auto" });
}

function initTabs() {
  const tabs = Array.from(document.querySelectorAll(".nav-tab"));
  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => activateTab(tab.dataset.target));
    tab.addEventListener("keydown", (event) => {
      let nextIdx = -1;
      if (event.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
      else if (event.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
      else if (event.key === "Home") nextIdx = 0;
      else if (event.key === "End") nextIdx = tabs.length - 1;
      if (nextIdx >= 0) {
        event.preventDefault();
        tabs[nextIdx].focus();
        activateTab(tabs[nextIdx].dataset.target);
      }
    });
  });
  document.querySelectorAll("[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.dataset.jump));
  });
}

/* Inline SVG Chart Builders */
function renderRevenueBarChart(containerId, segments) {
  const host = document.getElementById(containerId);
  if (!host || !segments.length) return;

  const width = 540;
  const height = 250;
  const pad = { top: 28, right: 16, bottom: 48, left: 42 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const peak = Math.max(...segments.flatMap((s) => [s.customer_pct, s.revenue_pct]), 10);
  const maxVal = Math.min(100, Math.ceil((peak + 8) / 10) * 10);

  let gridSvg = "";
  const step = maxVal <= 60 ? 15 : 20;
  for (let tick = 0; tick <= maxVal; tick += step) {
    const y = pad.top + plotH - (tick / maxVal) * plotH;
    gridSvg += `<line x1="${pad.left}" y1="${y}" x2="${width - pad.right}" y2="${y}" stroke="#ddd9ce" stroke-dasharray="3,3" />`;
    gridSvg += `<text x="${pad.left - 8}" y="${y + 4}" text-anchor="end" font-size="10.5" fill="#5a6675">${tick}%</text>`;
  }

  const groupW = plotW / segments.length;
  const barW = Math.min(34, groupW * 0.34);
  const barsSvg = segments
    .map((seg, idx) => {
      const cx = pad.left + groupW * idx + groupW / 2;
      const hCust = (seg.customer_pct / maxVal) * plotH;
      const hRev = (seg.revenue_pct / maxVal) * plotH;
      const yCust = pad.top + plotH - hCust;
      const yRev = pad.top + plotH - hRev;
      const shortName = seg.segment.split("/")[0].trim();
      return `
        <rect x="${cx - barW - 3}" y="${yCust}" width="${barW}" height="${hCust}" rx="3" fill="#64748b" />
        <text x="${cx - barW / 2 - 3}" y="${yCust - 5}" text-anchor="middle" font-size="10" font-weight="600" fill="#334155">${seg.customer_pct.toFixed(1)}%</text>
        <rect x="${cx + 3}" y="${yRev}" width="${barW}" height="${hRev}" rx="3" fill="#1d4ed8" />
        <text x="${cx + barW / 2 + 3}" y="${yRev - 5}" text-anchor="middle" font-size="10" font-weight="600" fill="#1e40af">${seg.revenue_pct.toFixed(1)}%</text>
        <text x="${cx}" y="${height - 20}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#141b24">${escapeHtml(shortName)}</text>
      `;
    })
    .join("");

  host.innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Perbandingan proporsi pelanggan dan pendapatan per segmen">
      <rect x="${pad.left}" y="6" width="11" height="11" rx="2" fill="#64748b" />
      <text x="${pad.left + 16}" y="15" font-size="10.5" fill="#435061">Proporsi Pelanggan (%)</text>
      <rect x="${pad.left + 165}" y="6" width="11" height="11" rx="2" fill="#1d4ed8" />
      <text x="${pad.left + 181}" y="15" font-size="10.5" fill="#435061">Kontribusi Pendapatan (%)</text>
      ${gridSvg}
      <line x1="${pad.left}" y1="${pad.top + plotH}" x2="${width - pad.right}" y2="${pad.top + plotH}" stroke="#94a3b8" />
      ${barsSvg}
    </svg>
  `;
}

function renderPcaScatter(containerId, points, explainedPct) {
  const host = document.getElementById(containerId);
  if (!host || !points.length) return;

  const width = 540;
  const height = 225;
  const pad = { top: 14, right: 16, bottom: 32, left: 46 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const xs = points.map((p) => p.pc1);
  const ys = points.map((p) => p.pc2);
  const minX = Math.min(...xs) - 0.3;
  const maxX = Math.max(...xs) + 0.3;
  const minY = Math.min(...ys) - 0.3;
  const maxY = Math.max(...ys) + 0.3;

  const sx = (x) => pad.left + ((x - minX) / (maxX - minX || 1)) * plotW;
  const sy = (y) => pad.top + plotH - ((y - minY) / (maxY - minY || 1)) * plotH;

  // Key clusters by unique cluster ID so distinct clusters never collapse
  const clusterEntries = new Map();
  points.forEach((p) => {
    if (!clusterEntries.has(p.cluster)) {
      const color = SEGMENT_COLORS[p.segment] || CLUSTER_PALETTE[clusterEntries.size % CLUSTER_PALETTE.length];
      clusterEntries.set(p.cluster, { cluster: p.cluster, segment: p.segment, color });
    }
  });

  const dotsSvg = points
    .map((p) => {
      const col = clusterEntries.get(p.cluster).color;
      return `<circle cx="${sx(p.pc1).toFixed(1)}" cy="${sy(p.pc2).toFixed(1)}" r="3.2" fill="${col}" fill-opacity="0.72" />`;
    })
    .join("");

  const legendHtml = Array.from(clusterEntries.values())
    .map(
      (entry) => `
      <span class="chart-legend-item">
        <span class="legend-swatch" style="background:${entry.color}" aria-hidden="true"></span>
        <span>C${entry.cluster}: ${escapeHtml(entry.segment)}</span>
      </span>
    `
    )
    .join("");

  const pc1Label = explainedPct ? `PC1 (${explainedPct[0]}%)` : "PC1";
  const pc2Label = explainedPct ? `PC2 (${explainedPct[1]}%)` : "PC2";

  host.innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Sebaran cluster pelanggan pada proyeksi PCA 2 dimensi">
      <rect x="${pad.left}" y="${pad.top}" width="${plotW}" height="${plotH}" fill="#ffffff" stroke="#ddd9ce" />
      <line x1="${sx(0).toFixed(1)}" y1="${pad.top}" x2="${sx(0).toFixed(1)}" y2="${pad.top + plotH}" stroke="#e2e8f0" stroke-dasharray="3,3" />
      <line x1="${pad.left}" y1="${sy(0).toFixed(1)}" x2="${pad.left + plotW}" y2="${sy(0).toFixed(1)}" stroke="#e2e8f0" stroke-dasharray="3,3" />
      ${dotsSvg}
      <text x="${pad.left + plotW / 2}" y="${height - 8}" text-anchor="middle" font-size="10.5" fill="#435061">${pc1Label}</text>
      <text x="14" y="${pad.top + plotH / 2}" text-anchor="middle" font-size="10.5" fill="#435061" transform="rotate(-90 14 ${pad.top + plotH / 2})">${pc2Label}</text>
    </svg>
    <div class="chart-legend">${legendHtml}</div>
  `;
}

function renderFeatureImportanceChart(containerId, items) {
  const host = document.getElementById(containerId);
  if (!host || !items.length) return;

  const width = 520;
  const height = 210;
  const pad = { top: 14, right: 64, bottom: 20, left: 86 };
  const plotW = width - pad.left - pad.right;
  const rowH = (height - pad.top - pad.bottom) / items.length;
  const maxPct = Math.max(...items.map((i) => i.importance_pct), 10) * 1.12;

  const bars = items
    .map((item, idx) => {
      const y = pad.top + idx * rowH + 8;
      const barH = Math.max(20, rowH - 16);
      const w = Math.max(4, (item.importance_pct / maxPct) * plotW);
      return `
        <text x="${pad.left - 10}" y="${y + barH / 2 + 4}" text-anchor="end" font-size="12" font-weight="600" fill="#141b24">${escapeHtml(item.feature)}</text>
        <rect x="${pad.left}" y="${y}" width="${plotW}" height="${barH}" rx="4" fill="#eceae2" />
        <rect x="${pad.left}" y="${y}" width="${w.toFixed(1)}" height="${barH}" rx="4" fill="#047857" />
        <text x="${(pad.left + w + 8).toFixed(1)}" y="${y + barH / 2 + 4}" font-size="11.5" font-weight="700" fill="#065f46">${item.importance_pct.toFixed(2)}%</text>
      `;
    })
    .join("");

  host.innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Grafik tingkat kepentingan fitur Gradient Boosting">${bars}</svg>`;
}

function renderConfusionMatrices(testCm, oofCm, testSamples, cleanRows) {
  const host = document.getElementById("cf-cm-container");
  if (!host) return;

  const buildBox = (title, cm) => `
    <div class="cm-box">
      <p class="cm-title">${escapeHtml(title)}</p>
      <div class="cm-grid">
        <div class="cm-hdr"></div>
        <div class="cm-hdr">Pred Asli</div>
        <div class="cm-hdr">Pred Palsu</div>
        <div class="cm-hdr">Akt Asli</div>
        <div class="cm-cell cm-tp">${cm[0][0]}</div>
        <div class="cm-cell ${cm[0][1] > 0 ? "cm-err" : "cm-zero"}">${cm[0][1]}</div>
        <div class="cm-hdr">Akt Palsu</div>
        <div class="cm-cell ${cm[1][0] > 0 ? "cm-err" : "cm-zero"}">${cm[1][0]}</div>
        <div class="cm-cell cm-tp">${cm[1][1]}</div>
      </div>
    </div>
  `;

  host.innerHTML =
    buildBox(`Data Uji Split 80:20 (n=${fmtInt(testSamples)})`, testCm) +
    buildBox(`Out-of-Fold 5-Fold CV (n=${fmtInt(cleanRows)})`, oofCm);
}

/* Hydrate Overview & Static Metadata from JSON */
function renderOverviewData(data) {
  const cl = data.clustering;
  const cf = data.classification;

  document.getElementById("ov-cl-algo").textContent = `${cl.algorithm} (${cl.parameters.linkage}, k=${cl.parameters.n_clusters})`;
  document.getElementById("ov-cl-ds").textContent = `${cl.dataset} (${fmtInt(cl.n_customers)} pelanggan)`;
  document.getElementById("ov-cf-algo").textContent = `${cf.algorithm} (lr=${cf.best_params.learning_rate}, est=${cf.best_params.n_estimators})`;
  document.getElementById("ov-cf-ds").textContent = `${cf.dataset} (${fmtInt(cf.clean_rows_deduplicated)} sampel unik)`;

  document.getElementById("tag-cl-params").textContent = `linkage: ${cl.parameters.linkage}, k=${cl.parameters.n_clusters}`;
  document.getElementById("tag-cf-params").textContent =
    `lr=${cf.best_params.learning_rate}, est=${cf.best_params.n_estimators}, depth=${cf.best_params.max_depth}`;
  document.getElementById("cl-hdr-model").textContent = `${cl.parameters.linkage}, k=${cl.parameters.n_clusters}`;
  document.getElementById("cl-hdr-noise").textContent = String(cl.metrics.noise_count);
  document.getElementById("cf-hdr-model").textContent =
    `lr=${cf.best_params.learning_rate}, n_est=${cf.best_params.n_estimators}, depth=${cf.best_params.max_depth}`;
  document.getElementById("cf-hdr-oof").textContent = `${fmtFloat(cf.cv_5fold_oof_metrics.oof_accuracy * 100, 2)}%`;

  document.getElementById("cmp-cl-ds").textContent = cl.dataset;
  document.getElementById("cmp-cf-ds").textContent = cf.dataset;
  document.getElementById("cmp-cl-rows").textContent =
    `${fmtInt(cl.raw_rows)} transaksi -> ${fmtInt(cl.clean_rows)} bersih -> ${fmtInt(cl.n_customers)} pelanggan`;
  document.getElementById("cmp-cf-rows").textContent =
    `${fmtInt(cf.raw_rows)} sampel -> ${fmtInt(cf.clean_rows_deduplicated)} unik (${fmtInt(cf.duplicates_removed)} duplikat dihapus)`;
  document.getElementById("cmp-cl-feats").textContent = cl.features.join(", ");
  document.getElementById("cmp-cf-feats").textContent = cf.features.join(", ");

  document.getElementById("kpi-cl-customers").textContent = fmtInt(cl.n_customers);
  document.getElementById("kpi-cl-sil").textContent = fmtFloat(cl.metrics.silhouette_score, 4);
  document.getElementById("kpi-cl-dbi").textContent = fmtFloat(cl.metrics.davies_bouldin_index, 4);
  document.getElementById("kpi-cl-chi").textContent = fmtFloat(cl.metrics.calinski_harabasz_index, 2);

  document.getElementById("kpi-cf-acc").textContent = `${fmtFloat(cf.test_metrics.accuracy * 100, 2)}%`;
  document.getElementById("kpi-cf-auc").textContent = fmtFloat(cf.test_metrics.roc_auc, 4);
  document.getElementById("kpi-cf-oof").textContent = `${fmtFloat(cf.cv_5fold_oof_metrics.oof_accuracy * 100, 2)}%`;
  document.getElementById("kpi-cf-top-feat").textContent =
    `${cf.feature_importance[0].feature} (${cf.feature_importance[0].importance_pct.toFixed(1)}%)`;
  document.getElementById("cf-fi-note").textContent =
    `Catatan: Fitur ${cf.feature_importance[0].feature} (${cf.feature_importance[0].importance_pct.toFixed(2)}%) ` +
    `dan ${cf.feature_importance[1].feature} (${cf.feature_importance[1].importance_pct.toFixed(2)}%) ` +
    `menjadi penentu utama pemisahan kelas pada ensemble pohon keputusan.`;

  document.getElementById("cl-segment-tbody").innerHTML = cl.segments
    .map(
      (s) => `
      <tr>
        <td class="mono">${s.cluster_id}</td>
        <td><strong>${escapeHtml(s.segment)}</strong></td>
        <td class="num">${fmtInt(s.customers)}</td>
        <td class="num">${fmtFloat(s.customer_pct, 2)}%</td>
        <td class="num">${fmtFloat(s.recency_mean, 2)} hari</td>
        <td class="num">${fmtFloat(s.frequency_mean, 2)}x</td>
        <td class="num">&pound;${fmtFloat(s.monetary_mean, 2)}</td>
        <td class="num"><strong>${fmtFloat(s.revenue_pct, 2)}%</strong></td>
      </tr>
    `
    )
    .join("");

  renderRevenueBarChart("chart-cl-revenue", cl.segments);
  renderPcaScatter("chart-cl-pca", cl.pca_preview.points, cl.pca_preview.explained_variance_pct);
  renderFeatureImportanceChart("chart-cf-fi", cf.feature_importance);
  renderConfusionMatrices(
    cf.test_metrics.confusion_matrix,
    cf.cv_5fold_oof_metrics.oof_confusion_matrix,
    cf.split.test_samples,
    cf.clean_rows_deduplicated
  );
}

/* Customer Explorer */
async function loadCustomers() {
  const token = ++state.customerReqToken;
  const segment = document.getElementById("cl-filter-segment").value;
  const query = document.getElementById("cl-filter-search").value.trim();
  const params = new URLSearchParams({ segment, q: query, limit: "15" });
  const tbody = document.getElementById("cl-customers-tbody");
  const countEl = document.getElementById("cl-customer-count");

  try {
    const { total_matching, rows } = await fetchJson(`/api/clustering/customers?${params.toString()}`);
    if (token !== state.customerReqToken) return;
    countEl.textContent = `Menampilkan ${rows.length} dari ${fmtInt(total_matching)} pelanggan yang cocok (diurutkan berdasarkan Monetary tertinggi).`;
    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">Tidak ada pelanggan yang sesuai dengan filter pencarian.</td></tr>`;
      return;
    }
    tbody.innerHTML = rows
      .map(
        (r) => `
        <tr>
          <td class="mono">${r.CustomerID}</td>
          <td>${escapeHtml(r.Country)}</td>
          <td class="num">${fmtInt(r.Recency)}</td>
          <td class="num">${fmtInt(r.Frequency)}</td>
          <td class="num">&pound;${fmtFloat(r.Monetary, 2)}</td>
          <td>${escapeHtml(r.Segment)}</td>
        </tr>
      `
      )
      .join("");
  } catch (err) {
    if (token === state.customerReqToken) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">${escapeHtml(err.message)}</td></tr>`;
    }
  }
}

/* Clustering Actions */
function setGroupDisabled(selector, disabled) {
  document.querySelectorAll(selector).forEach((el) => {
    el.disabled = disabled;
  });
}

async function runSingleClusterAssign(event) {
  if (event) event.preventDefault();
  showFeedback("cl-single-error", "");
  const btn = document.getElementById("btn-cl-single-run");
  btn.disabled = true;
  setGroupDisabled("[data-cl-preset]", true);
  btn.textContent = "Menghitung...";

  try {
    const res = await fetchJson("/api/clustering/assign", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        recency: document.getElementById("cl-recency").value,
        frequency: document.getElementById("cl-frequency").value,
        monetary: document.getElementById("cl-monetary").value,
      }),
    });
    document.getElementById("cl-single-empty").hidden = true;
    document.getElementById("cl-single-result").hidden = false;
    document.getElementById("cl-res-segment").textContent = `Cluster ${res.cluster_id}: ${res.segment}`;
    document.getElementById("cl-res-meta").textContent =
      `Z-Score -> R=${res.z_scores.Recency}, F=${res.z_scores.Frequency}, M=${res.z_scores.Monetary} | Jarak terdekat: ${res.nearest_distance}`;
    document.getElementById("cl-res-rec").textContent = res.recommendation;
    document.getElementById("cl-res-dist-tbody").innerHTML = res.distances
      .map(
        (d, idx) => `
        <tr>
          <td class="mono">${d.cluster_id}</td>
          <td>${idx === 0 ? `<strong>${escapeHtml(d.segment)}</strong>` : escapeHtml(d.segment)}</td>
          <td class="num">${fmtFloat(d.distance, 4)}</td>
        </tr>
      `
      )
      .join("");
  } catch (err) {
    showFeedback("cl-single-error", err.message, "error");
  } finally {
    btn.disabled = false;
    setGroupDisabled("[data-cl-preset]", false);
    btn.textContent = "Hitung Estimasi Segmen";
  }
}

function renderBatchClusteringResult(res) {
  state.lastBatchClusterCsv = res.result_csv;
  document.getElementById("cl-batch-empty").hidden = true;
  document.getElementById("cl-batch-results").hidden = false;

  const modeLabel = res.input_mode === "raw_transactions" ? "Transaksi Mentah -> Agregasi RFM" : "Tabel RFM Langsung";
  document.getElementById("cl-batch-summary-text").textContent =
    `Berkas: ${res.filename} | Mode: ${modeLabel} | Parameter: linkage=${res.parameters.linkage}, k=${res.parameters.n_clusters}`;
  document.getElementById("batch-kpi-n").textContent = fmtInt(res.n_customers);
  document.getElementById("batch-kpi-sil").textContent = fmtFloat(res.metrics.silhouette_score, 4);
  document.getElementById("batch-kpi-dbi").textContent = fmtFloat(res.metrics.davies_bouldin_index, 4);
  document.getElementById("batch-kpi-chi").textContent = fmtFloat(res.metrics.calinski_harabasz_index, 2);

  document.getElementById("cl-batch-tbody").innerHTML = res.clusters
    .map(
      (c) => `
      <tr>
        <td class="mono">${c.cluster_id}</td>
        <td><strong>${escapeHtml(c.segment)}</strong></td>
        <td class="num">${fmtInt(c.customers)} (${fmtFloat(c.customer_pct, 1)}%)</td>
        <td class="num">${fmtFloat(c.recency_mean, 1)}</td>
        <td class="num">${fmtFloat(c.frequency_mean, 2)}</td>
        <td class="num">&pound;${fmtFloat(c.monetary_mean, 2)}</td>
      </tr>
    `
    )
    .join("");
  renderPcaScatter("chart-cl-batch-pca", res.pca_points, res.pca_explained_pct);
}

async function executeBatchClustering(useSample = false) {
  const btnRun = document.getElementById("btn-cl-batch-run");
  const btnSample = document.getElementById("btn-cl-batch-sample");
  const kVal = document.getElementById("cl-batch-k").value;
  const linkageVal = document.getElementById("cl-batch-linkage").value;

  btnRun.disabled = true;
  btnSample.disabled = true;
  showFeedback("cl-batch-feedback", "Menjalankan preprocessing RFM dan AgglomerativeClustering.fit_predict()...", "info");

  try {
    let options;
    if (useSample) {
      options = {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ use_sample: true, n_clusters: Number(kVal), linkage: linkageVal }),
      };
    } else {
      const fileInput = document.getElementById("cl-batch-file");
      if (!fileInput.files || !fileInput.files.length) {
        throw new Error("Pilih berkas CSV atau XLSX terlebih dahulu, atau gunakan tombol sampel.");
      }
      const fd = new FormData();
      fd.append("file", fileInput.files[0]);
      fd.append("n_clusters", kVal);
      fd.append("linkage", linkageVal);
      options = { method: "POST", body: fd };
    }
    const res = await fetchJson("/api/clustering/batch", options);
    showFeedback("cl-batch-feedback", "");
    renderBatchClusteringResult(res);
  } catch (err) {
    showFeedback("cl-batch-feedback", err.message, "error");
  } finally {
    btnRun.disabled = false;
    btnSample.disabled = false;
  }
}

/* Classification Actions */
async function runSingleClassification(event) {
  if (event) event.preventDefault();
  showFeedback("cf-single-error", "");
  const btn = document.getElementById("btn-cf-single-run");
  btn.disabled = true;
  setGroupDisabled("[data-cf-preset]", true);
  btn.textContent = "Memprediksi...";

  try {
    const res = await fetchJson("/api/classification/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        variance: document.getElementById("cf-variance").value,
        skewness: document.getElementById("cf-skewness").value,
        curtosis: document.getElementById("cf-curtosis").value,
        entropy: document.getElementById("cf-entropy").value,
      }),
    });
    document.getElementById("cf-single-empty").hidden = true;
    document.getElementById("cf-single-result").hidden = false;

    const verdictBox = document.getElementById("cf-verdict-box");
    verdictBox.className = `verdict-banner ${res.predicted_class === 0 ? "is-authentic" : "is-counterfeit"}`;
    document.getElementById("cf-verdict-label").textContent = `${res.label} (Kelas ${res.predicted_class})`;
    document.getElementById("cf-verdict-conf").textContent = `Keyakinan ${fmtFloat(res.confidence_pct, 2)}%`;

    document.getElementById("cf-prob-auth-text").textContent = `${fmtFloat(res.prob_authentic_pct, 2)}%`;
    document.getElementById("cf-prob-fake-text").textContent = `${fmtFloat(res.prob_counterfeit_pct, 2)}%`;
    document.getElementById("cf-prob-auth-bar").style.width = `${res.prob_authentic_pct}%`;
    document.getElementById("cf-prob-fake-bar").style.width = `${res.prob_counterfeit_pct}%`;
    document.getElementById("cf-prob-auth-track").setAttribute("aria-valuenow", String(Math.round(res.prob_authentic_pct)));
    document.getElementById("cf-prob-fake-track").setAttribute("aria-valuenow", String(Math.round(res.prob_counterfeit_pct)));
  } catch (err) {
    showFeedback("cf-single-error", err.message, "error");
  } finally {
    btn.disabled = false;
    setGroupDisabled("[data-cf-preset]", false);
    btn.textContent = "Prediksi Keaslian Uang";
  }
}

function renderBatchClassificationResult(res) {
  state.lastBatchClassificationCsv = res.result_csv;
  document.getElementById("cf-batch-empty").hidden = true;
  document.getElementById("cf-batch-results").hidden = false;

  const shownNote = res.total_samples > res.rows.length
    ? ` (pratinjau ${res.rows.length} baris pertama; semua baris tersedia di berkas unduhan)`
    : "";
  document.getElementById("cf-batch-summary-text").textContent =
    `Berkas: ${res.filename} | Total baris valid: ${fmtInt(res.total_samples)} sampel${shownNote}`;
  document.getElementById("cf-batch-total").textContent = fmtInt(res.total_samples);
  document.getElementById("cf-batch-auth").textContent = `${fmtInt(res.authentic_count)} (${fmtFloat(res.authentic_pct, 1)}%)`;
  document.getElementById("cf-batch-fake").textContent = `${fmtInt(res.counterfeit_count)} (${fmtFloat(res.counterfeit_pct, 1)}%)`;

  document.getElementById("cf-batch-tbody").innerHTML = res.rows
    .map(
      (r) => `
      <tr>
        <td class="num">${r.index}</td>
        <td class="num">${r.variance.toFixed(4)}</td>
        <td class="num">${r.skewness.toFixed(4)}</td>
        <td class="num">${r.curtosis.toFixed(4)}</td>
        <td class="num">${r.entropy.toFixed(4)}</td>
        <td>
          <span class="badge-pill ${r.predicted_class === 0 ? "badge-auth" : "badge-fake"}">
            ${r.predicted_class === 0 ? "Asli (0)" : "Palsu (1)"}
          </span>
        </td>
        <td class="num">${r.prob_asli_pct.toFixed(2)}%</td>
        <td class="num">${r.prob_palsu_pct.toFixed(2)}%</td>
      </tr>
    `
    )
    .join("");
}

async function executeBatchClassification(useSample = false) {
  const btnRun = document.getElementById("btn-cf-batch-run");
  const btnSample = document.getElementById("btn-cf-batch-sample");
  btnRun.disabled = true;
  btnSample.disabled = true;
  showFeedback("cf-batch-feedback", "Menjalankan inferensi Gradient Boosting pada data batch...", "info");

  try {
    let options;
    if (useSample) {
      options = {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ use_sample: true }),
      };
    } else {
      const fileInput = document.getElementById("cf-batch-file");
      if (!fileInput.files || !fileInput.files.length) {
        throw new Error("Pilih berkas CSV terlebih dahulu, atau gunakan tombol sampel.");
      }
      const fd = new FormData();
      fd.append("file", fileInput.files[0]);
      options = { method: "POST", body: fd };
    }
    const res = await fetchJson("/api/classification/batch", options);
    showFeedback("cf-batch-feedback", "");
    renderBatchClassificationResult(res);
  } catch (err) {
    showFeedback("cf-batch-feedback", err.message, "error");
  } finally {
    btnRun.disabled = false;
    btnSample.disabled = false;
  }
}

/* Presets & Event Binding */
function bindPresets() {
  const clPresets = {
    vip: { recency: 5, frequency: 25, monetary: 15000 },
    active: { recency: 12, frequency: 5, monetary: 1600 },
    hibernating: { recency: 210, frequency: 1, monetary: 180 },
  };
  document.querySelectorAll("[data-cl-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = clPresets[btn.dataset.clPreset];
      if (!p) return;
      document.getElementById("cl-recency").value = p.recency;
      document.getElementById("cl-frequency").value = p.frequency;
      document.getElementById("cl-monetary").value = p.monetary;
      runSingleClusterAssign();
    });
  });

  const cfPresets = {
    authentic: { variance: 3.6216, skewness: 8.6661, curtosis: -2.8073, entropy: -0.4470 },
    counterfeit: { variance: -2.8500, skewness: -6.2000, curtosis: 5.4000, entropy: -1.1000 },
    boundary: { variance: 0.1500, skewness: 1.8000, curtosis: 0.9000, entropy: -0.5000 },
  };
  document.querySelectorAll("[data-cf-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = cfPresets[btn.dataset.cfPreset];
      if (!p) return;
      document.getElementById("cf-variance").value = p.variance;
      document.getElementById("cf-skewness").value = p.skewness;
      document.getElementById("cf-curtosis").value = p.curtosis;
      document.getElementById("cf-entropy").value = p.entropy;
      runSingleClassification();
    });
  });
}

function initEvents() {
  bindPresets();
  document.getElementById("form-cl-single").addEventListener("submit", runSingleClusterAssign);
  document.getElementById("form-cl-batch").addEventListener("submit", (e) => { e.preventDefault(); executeBatchClustering(false); });
  document.getElementById("btn-cl-batch-sample").addEventListener("click", () => executeBatchClustering(true));
  document.getElementById("btn-cl-batch-download").addEventListener("click", () =>
    downloadCsv("hasil_batch_clustering_rfm.csv", state.lastBatchClusterCsv)
  );

  document.getElementById("form-cf-single").addEventListener("submit", runSingleClassification);
  document.getElementById("form-cf-batch").addEventListener("submit", (e) => { e.preventDefault(); executeBatchClassification(false); });
  document.getElementById("btn-cf-batch-sample").addEventListener("click", () => executeBatchClassification(true));
  document.getElementById("btn-cf-batch-download").addEventListener("click", () =>
    downloadCsv("hasil_batch_classification_banknote.csv", state.lastBatchClassificationCsv)
  );

  document.getElementById("cl-filter-segment").addEventListener("change", loadCustomers);
  let searchTimer = null;
  document.getElementById("cl-filter-search").addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(loadCustomers, 220);
  });
}

async function bootstrap() {
  initTabs();
  initEvents();
  try {
    state.overview = await fetchJson("/api/overview");
    renderOverviewData(state.overview);
    setBanner("", "hidden");
    await loadCustomers();
  } catch (err) {
    setBanner(`Gagal terhubung ke layanan ML: ${err.message}`, "error");
  }
}

document.addEventListener("DOMContentLoaded", bootstrap);
