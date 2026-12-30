# Proyek UAS Machine Learning: Agglomerative Clustering & Gradient Boosting

Aplikasi web dan notebook pemodelan untuk Proyek Ujian Akhir Semester (UAS) mata kuliah Machine Learning:

1. **Clustering**: **Agglomerative Clustering** (`linkage='ward'`, `n_clusters=4`) untuk segmentasi pelanggan berbasis RFM pada dataset **Online Retail (UCI ID 352)**.
2. **Classification**: **Gradient Boosting Classifier** (`learning_rate=0.2`, `n_estimators=150`, `max_depth=3`) untuk deteksi keaslian uang kertas pada dataset **Banknote Authentication (UCI ID 267)**.

## Struktur Direktori

```text
.
├── 00_UAS_ML_Gabungan_Agglomerative_GradientBoosting.ipynb
├── 01_Clustering_Agglomerative_Online_Retail.ipynb
├── 02_Classification_GradientBoosting_Banknote.ipynb
├── app.py                             # Server web Tornado & REST API
├── ml_service.py                      # Layanan preprocessing, clustering, dan klasifikasi
├── web/                               # Antarmuka web responsif (HTML, CSS, JS)
├── artifacts/                         # Model terlatih (.joblib), metadata (.json), ringkasan (.csv)
├── tests/                             # Unit test & integration test API
├── Online Retail.xlsx                 # Dataset Clustering (UCI ID 352)
├── data_banknote_authentication.txt   # Dataset Classification (UCI ID 267)
├── render.yaml                        # Blueprint deploy Render.com
├── Dockerfile                         # Konfigurasi kontainer (Hugging Face Spaces / Docker)
└── requirements.txt
```

## Cara Instalasi & Menjalankan Secara Lokal

1. Buat dan aktifkan lingkungan virtual Python (`Python 3.10+`, disarankan `3.13`):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. Jalankan server aplikasi web:
   ```powershell
   python app.py
   ```

3. Buka browser dan akses:
   ```text
   http://127.0.0.1:8501
   ```

## Menjalankan Pengujian Otomatis

```powershell
python -m unittest discover -s tests -v
```

## Deploy Live ke Cloud (Gratis dari GitHub)

Karena aplikasi menggunakan backend Python (Tornado + scikit-learn), GitHub Pages tidak dapat menjalankan server Python. Repositori ini sudah dilengkapi konfigurasi siap pakai untuk hosting gratis:

### Opsi 1: Render.com (Blueprint / Web Service)
1. Buka [render.com](https://render.com) dan login dengan akun GitHub.
2. Pilih **New +** -> **Blueprint** (atau **Web Service**), lalu hubungkan repositori `ADMSSS/uas-ml-agglomerative-gradient-boosting`.
3. Render otomatis membaca `render.yaml` (Python 3.13.4, `pip install -r requirements-prod.txt`, `python app.py`, health check `/healthz`).

### Opsi 2: Hugging Face Spaces (Docker)
1. Buat Space baru di [huggingface.co/spaces](https://huggingface.co/spaces) dengan SDK **Docker** (tambahkan YAML header `sdk: docker` dan `app_port: 7860` pada `README.md` Space).
2. `Dockerfile` sudah menyiapkan port `7860`, binding `0.0.0.0`, dan header iframe otomatis saat `SPACE_ID` aktif. *(Catatan: Hugging Face Spaces membatasi berkas non-LFS maksimal 10 MB, sehingga berkas `Online Retail.xlsx` tidak perlu ikut di-push ke repo Space karena tidak dibaca saat runtime aplikasi.)*
