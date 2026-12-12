# 🎓 EduPredict — Prediksi Kelulusan Siswa (Streamlit)

Prototipe aplikasi web AI untuk memprediksi peluang kelulusan siswa dari kehadiran, nilai tugas, nilai UTS,
jam belajar, dan partisipasi kelas. Tugas Pertemuan 12 (Deployment, UI/UX Streamlit, Optimasi Performa).

> Dataset **sintetis** (dibangkitkan oleh `train_model.py`) — hanya untuk pembelajaran.

## Fitur
- Tabs: Beranda/Panduan, Prediksi & Simulasi, Prediksi Massal (CSV), Tentang Model
- Probabilitas, tingkat keyakinan, indikator `st.success/info/warning/error`, simulasi what-if
- Validasi input + error handling; riwayat sesi (`st.session_state`)
- `@st.cache_resource` (model) dan `@st.cache_data` (dataset) + `st.spinner` / `st.progress`

## Struktur
| File | Fungsi |
|---|---|
| `app.py` | Aplikasi Streamlit |
| `model_kelulusan.joblib` | Model Random Forest terlatih |
| `data_siswa.csv`, `metrik_model.json` | Dataset referensi & metrik |
| `train_model.py` | Membangkitkan data + melatih ulang model |
| `benchmark_cache.py` | Mengukur waktu respons dengan/tanpa cache |
| `requirements.txt` | Dependensi (versi dipatok) |

## Jalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```
Opsional: `python train_model.py` (latih ulang) dan `python benchmark_cache.py` (benchmark).

## Deploy ke Streamlit Community Cloud
1. Push folder ini ke repositori GitHub publik (`git init`, `git add .`, `git commit`, `git push`).
2. Buka https://share.streamlit.io → **New app** → pilih repositori, branch `main`, file `app.py`.
3. Klik **Deploy**, tunggu instalasi, lalu salin URL publik.

> Jika melatih ulang model dengan versi scikit-learn berbeda, samakan versi di `requirements.txt`.
