"""
app.py — EduPredict: Prototipe Prediksi Kelulusan Siswa berbasis Streamlit.

Tugas Pertemuan 12: Deployment, UI/UX Streamlit, serta Optimasi Performa.
Jalankan lokal:  streamlit run app.py
"""
import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Konfigurasi halaman (harus menjadi perintah Streamlit pertama)
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="EduPredict — Prediksi Kelulusan Siswa",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model_kelulusan.joblib"
DATA_PATH = BASE_DIR / "data_siswa.csv"
METRIK_PATH = BASE_DIR / "metrik_model.json"

FITUR_NUMERIK = ["kehadiran", "nilai_tugas", "nilai_uts", "jam_belajar"]
FITUR = FITUR_NUMERIK + ["partisipasi"]
LABEL_FITUR = {
    "kehadiran": "Kehadiran",
    "nilai_tugas": "Rata-rata nilai tugas",
    "nilai_uts": "Nilai UTS",
    "jam_belajar": "Jam belajar mandiri/minggu",
    "partisipasi": "Partisipasi kelas",
}
BATAS = {  # (min, max) tiap fitur numerik — dipakai untuk validasi input & CSV
    "kehadiran": (0.0, 100.0),
    "nilai_tugas": (0.0, 100.0),
    "nilai_uts": (0.0, 100.0),
    "jam_belajar": (0.0, 40.0),
}
PARTISIPASI = ["Rendah", "Sedang", "Tinggi"]
MAKS_BARIS_CSV = 5000


# ----------------------------------------------------------------------------
# OPTIMASI PERFORMA — caching
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model AI (hanya sekali)...")
def muat_model():
    """Model dimuat SEKALI per server dan dibagi ke semua sesi (resource global)."""
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def muat_dataset() -> pd.DataFrame:
    """Dataset referensi di-cache sebagai data (disalin per pemanggilan)."""
    return pd.read_csv(DATA_PATH)


@st.cache_data(show_spinner=False)
def muat_metrik() -> dict:
    return json.loads(METRIK_PATH.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def hitung_rata_siswa_lulus() -> dict:
    """Hasil transformasi data (agregasi) yang dipakai untuk saran perbaikan."""
    df = muat_dataset()
    lulus = df[df["lulus"] == 1]
    ref = {k: float(lulus[k].mean()) for k in FITUR_NUMERIK}
    ref["partisipasi"] = "Tinggi"
    return ref


# ----------------------------------------------------------------------------
# Fungsi bantu
# ----------------------------------------------------------------------------
def prediksi_satu(model, data: dict) -> float:
    """Mengembalikan probabilitas lulus (0-1) untuk satu siswa."""
    baris = pd.DataFrame([data])[FITUR]
    return float(model.predict_proba(baris)[0, 1])


def buat_saran(model, data: dict, p_awal: float) -> pd.DataFrame:
    """
    Penjelasan lokal sederhana (what-if): berapa poin peluang naik bila satu faktor
    dinaikkan ke rata-rata siswa yang lulus, dengan faktor lain tetap.
    """
    ref = hitung_rata_siswa_lulus()
    hasil = []
    for fitur in FITUR:
        skenario = dict(data)
        if fitur == "partisipasi":
            if data[fitur] == "Tinggi":
                continue
        elif data[fitur] >= ref[fitur]:
            continue
        skenario[fitur] = ref[fitur]
        selisih = (prediksi_satu(model, skenario) - p_awal) * 100
        hasil.append({"Faktor": LABEL_FITUR[fitur], "Potensi kenaikan peluang (poin %)": round(selisih, 1)})
    if not hasil:
        return pd.DataFrame()
    return (
        pd.DataFrame(hasil)
        .sort_values("Potensi kenaikan peluang (poin %)", ascending=False)
        .reset_index(drop=True)
    )


def tampilkan_interpretasi(p_lulus: float) -> None:
    """Indikator visual + penjelasan arti hasil bagi pengguna awam."""
    if p_lulus >= 0.75:
        st.success(
            "✅ **Peluang lulus TINGGI.** Profil belajar siswa ini mirip dengan siswa yang "
            "umumnya lulus. Pertahankan kehadiran dan kebiasaan belajarnya."
        )
    elif p_lulus >= 0.50:
        st.info(
            "ℹ️ **Peluang lulus CUKUP.** Siswa cenderung lulus, tetapi margin keamanannya "
            "tipis. Perhatikan faktor di tabel saran di bawah."
        )
    elif p_lulus >= 0.35:
        st.warning(
            "⚠️ **Peluang lulus RENDAH.** Siswa berisiko tidak lulus. Disarankan pendampingan "
            "atau remedial dini pada faktor yang paling berpengaruh."
        )
    else:
        st.error(
            "🚨 **Peluang lulus SANGAT RENDAH.** Diperlukan intervensi segera, misalnya "
            "bimbingan intensif dan pemantauan kehadiran."
        )


def validasi_csv(df: pd.DataFrame) -> list[str]:
    """Mengembalikan daftar pesan kesalahan (kosong jika file valid)."""
    galat = []
    if df.empty:
        return ["File CSV kosong (tidak ada baris data)."]
    if len(df) > MAKS_BARIS_CSV:
        galat.append(f"Jumlah baris ({len(df):,}) melebihi batas {MAKS_BARIS_CSV:,} baris.")
    hilang = [k for k in FITUR if k not in df.columns]
    if hilang:
        return galat + [f"Kolom wajib tidak ditemukan: {', '.join(hilang)}."]
    if df[FITUR].isnull().any().any():
        galat.append("Terdapat sel kosong pada kolom fitur. Lengkapi atau hapus baris tersebut.")
        return galat
    for k in FITUR_NUMERIK:
        angka = pd.to_numeric(df[k], errors="coerce")
        if angka.isnull().any():
            galat.append(f"Kolom '{k}' berisi nilai non-angka.")
            continue
        lo, hi = BATAS[k]
        if ((angka < lo) | (angka > hi)).any():
            galat.append(f"Kolom '{k}' harus berada pada rentang {lo:g}–{hi:g}.")
    tidak_valid = set(df["partisipasi"].astype(str)) - set(PARTISIPASI)
    if tidak_valid:
        galat.append(f"Kolom 'partisipasi' hanya boleh {PARTISIPASI}; ditemukan: {sorted(tidak_valid)}.")
    return galat


# ----------------------------------------------------------------------------
# Muat aset (dengan penanganan error agar aplikasi tidak crash)
# ----------------------------------------------------------------------------
try:
    model = muat_model()
    data_ref = muat_dataset()
    info_model = muat_metrik()
except FileNotFoundError as e:
    st.error(f"❌ File model/dataset tidak ditemukan: `{e.filename}`. Pastikan file ada di repositori.")
    st.stop()
except Exception as e:  # noqa: BLE001 — tampilkan pesan ramah, bukan traceback
    st.error("❌ Model gagal dimuat. Kemungkinan versi scikit-learn berbeda dengan saat pelatihan.")
    st.caption(f"Detail teknis: {type(e).__name__}: {e}")
    st.stop()

# State sesi
st.session_state.setdefault("riwayat", [])
st.session_state.setdefault("hasil_terakhir", None)

# ----------------------------------------------------------------------------
# SIDEBAR — panel input parameter
# ----------------------------------------------------------------------------
with st.sidebar:
    st.title("🎓 EduPredict")
    st.caption("Prediksi peluang kelulusan siswa berdasarkan profil belajarnya.")
    st.divider()
    st.subheader("📝 Input Data Siswa")

    nama = st.text_input("Nama siswa", placeholder="mis. Budi Santoso", max_chars=50)
    kehadiran = st.slider("Kehadiran (%)", 0, 100, 85, help="Persentase kehadiran tatap muka.")
    nilai_tugas = st.number_input("Rata-rata nilai tugas", 0.0, 100.0, 75.0, step=1.0)
    nilai_uts = st.number_input("Nilai UTS", 0.0, 100.0, 70.0, step=1.0)
    jam_belajar = st.slider("Jam belajar mandiri / minggu", 0.0, 40.0, 8.0, step=0.5)
    partisipasi = st.selectbox("Partisipasi di kelas", PARTISIPASI, index=1,
                               help="Keaktifan bertanya, berdiskusi, dan presentasi.")

    tombol = st.button("🔍 Prediksi Sekarang", type="primary", width="stretch")

    st.divider()
    if st.button("🗑️ Hapus riwayat sesi", width="stretch"):
        st.session_state["riwayat"] = []
        st.session_state["hasil_terakhir"] = None
        st.toast("Riwayat dihapus.")

# ----------------------------------------------------------------------------
# PROSES PREDIKSI (dipicu tombol sidebar)
# ----------------------------------------------------------------------------
if tombol:
    if not nama.strip():
        st.sidebar.warning("⚠️ Nama siswa wajib diisi sebelum prediksi.")
    elif nilai_tugas == 0 and nilai_uts == 0 and kehadiran == 0 and jam_belajar == 0:
        st.sidebar.error("❌ Semua nilai bernilai 0. Periksa kembali input Anda.")
    else:
        data = {
            "kehadiran": float(kehadiran),
            "nilai_tugas": float(nilai_tugas),
            "nilai_uts": float(nilai_uts),
            "jam_belajar": float(jam_belajar),
            "partisipasi": partisipasi,
        }
        try:
            with st.spinner("Model sedang menghitung prediksi..."):
                t0 = time.perf_counter()
                p_lulus = prediksi_satu(model, data)
                saran = buat_saran(model, data, p_lulus)
                durasi_ms = (time.perf_counter() - t0) * 1000
            st.session_state["hasil_terakhir"] = {
                "nama": nama.strip(), "data": data, "p": p_lulus,
                "saran": saran, "ms": durasi_ms,
            }
            st.session_state["riwayat"].append(
                {
                    "Waktu": datetime.now().strftime("%H:%M:%S"),
                    "Nama": nama.strip(),
                    **{LABEL_FITUR[k]: v for k, v in data.items()},
                    "Peluang lulus (%)": round(p_lulus * 100, 1),
                    "Prediksi": "Lulus" if p_lulus >= 0.5 else "Berisiko",
                }
            )
        except Exception as e:  # noqa: BLE001
            st.sidebar.error(f"Terjadi kesalahan saat prediksi: {e}")

# ----------------------------------------------------------------------------
# HALAMAN UTAMA — tabs
# ----------------------------------------------------------------------------
st.title("🎓 EduPredict — Prediksi Kelulusan Siswa")
tab_beranda, tab_prediksi, tab_batch, tab_model = st.tabs(
    ["🏠 Beranda & Panduan", "🔮 Prediksi & Simulasi", "📂 Prediksi Massal (CSV)", "📊 Tentang Model"]
)

# ---- Tab 1: Beranda -----------------------------------------------------------
with tab_beranda:
    st.markdown(
        "Aplikasi ini membantu **guru dan calon pendidik** mengenali siswa yang berisiko "
        "tidak lulus *sejak dini*, sehingga pendampingan dapat diberikan tepat waktu."
    )
    k1, k2, k3 = st.columns(3)
    k1.metric("Data latih", f"{info_model['metrik']['n_train']:,} siswa")
    k2.metric("Akurasi uji", f"{info_model['metrik']['akurasi']*100:.1f}%")
    k3.metric("ROC-AUC", f"{info_model['metrik']['roc_auc']:.3f}")

    st.subheader("Cara menggunakan")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**1️⃣ Isi data**\n\nMasukkan nama dan profil belajar siswa pada panel kiri (sidebar).")
    c2.markdown("**2️⃣ Klik Prediksi**\n\nTekan *Prediksi Sekarang*, lalu buka tab **Prediksi & Simulasi**.")
    c3.markdown("**3️⃣ Baca hasilnya**\n\nLihat peluang lulus, arti hasilnya, dan faktor yang paling perlu diperbaiki.")
    st.info(
        "💡 Untuk banyak siswa sekaligus, gunakan tab **Prediksi Massal (CSV)**. "
        "Anda dapat mengunduh templat CSV di sana."
    )
    st.warning(
        "⚠️ **Disclaimer:** Model dilatih dengan data **sintetis** untuk keperluan pembelajaran. "
        "Hasil prediksi adalah alat bantu, bukan keputusan akhir."
    )

# ---- Tab 2: Prediksi ----------------------------------------------------------
with tab_prediksi:
    hasil = st.session_state["hasil_terakhir"]
    if hasil is None:
        st.info("Isi data siswa di sidebar lalu klik **Prediksi Sekarang**.")
    else:
        p = hasil["p"]
        kelas = "LULUS" if p >= 0.5 else "BERISIKO TIDAK LULUS"
        keyakinan = max(p, 1 - p)

        st.subheader(f"Hasil untuk: {hasil['nama']}")
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Prediksi", kelas)
        col_b.metric("Peluang lulus", f"{p*100:.1f}%")
        col_c.metric("Tingkat keyakinan model", f"{keyakinan*100:.1f}%",
                     help="Probabilitas kelas yang diprediksi. Makin dekat 50%, makin ragu model.")
        st.progress(p, text=f"Peluang lulus: {p*100:.1f}%")
        tampilkan_interpretasi(p)
        st.caption(f"⏱️ Waktu inferensi: {hasil['ms']:.1f} ms")

        kiri, kanan = st.columns(2)
        with kiri:
            st.markdown("#### 🔎 Faktor yang bisa ditingkatkan")
            if hasil["saran"].empty:
                st.success("Semua faktor sudah setara atau di atas rata-rata siswa yang lulus. 👏")
            else:
                st.caption("Simulasi: peluang lulus jika *satu* faktor dinaikkan ke rata-rata siswa lulus.")
                st.dataframe(hasil["saran"], hide_index=True, width="stretch")
                st.bar_chart(hasil["saran"].set_index("Faktor"), horizontal=True)
        with kanan:
            st.markdown("#### 📈 Profil siswa vs rata-rata siswa lulus")
            ref = hitung_rata_siswa_lulus()
            perbandingan = pd.DataFrame(
                {
                    "Siswa ini": [hasil["data"][k] for k in FITUR_NUMERIK],
                    "Rata-rata siswa lulus": [round(ref[k], 1) for k in FITUR_NUMERIK],
                },
                index=[LABEL_FITUR[k] for k in FITUR_NUMERIK],
            )
            st.bar_chart(perbandingan, stack=False)
            st.caption(f"Partisipasi kelas: **{hasil['data']['partisipasi']}**")

    st.divider()
    st.markdown("#### 🕘 Riwayat prediksi sesi ini")
    if st.session_state["riwayat"]:
        riwayat_df = pd.DataFrame(st.session_state["riwayat"])
        st.dataframe(riwayat_df.iloc[::-1], hide_index=True, width="stretch")
        st.download_button("⬇️ Unduh riwayat (CSV)", riwayat_df.to_csv(index=False).encode("utf-8"),
                           file_name="riwayat_prediksi.csv", mime="text/csv")
    else:
        st.caption("Belum ada riwayat. Riwayat disimpan di `st.session_state` selama sesi berlangsung.")

# ---- Tab 3: Batch CSV ---------------------------------------------------------
with tab_batch:
    st.markdown("Unggah file CSV berisi banyak siswa. Kolom wajib: "
                "`kehadiran, nilai_tugas, nilai_uts, jam_belajar, partisipasi`.")
    templat = data_ref[FITUR].head(5).to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Unduh templat CSV", templat, file_name="templat_siswa.csv", mime="text/csv")

    berkas = st.file_uploader("Unggah file CSV", type=["csv"], accept_multiple_files=False)
    if berkas is not None:
        try:
            if not berkas.name.lower().endswith(".csv"):
                raise ValueError("Format file harus .csv")
            df_up = pd.read_csv(berkas)
        except pd.errors.EmptyDataError:
            st.error("❌ File kosong atau tidak dapat dibaca sebagai CSV.")
            df_up = None
        except Exception as e:  # noqa: BLE001
            st.error(f"❌ Gagal membaca file: {e}")
            df_up = None

        if df_up is not None:
            galat = validasi_csv(df_up)
            if galat:
                for g in galat:
                    st.error(f"❌ {g}")
            else:
                st.success(f"File valid: {len(df_up):,} baris. Memproses...")
                bar = st.progress(0.0, text="Menghitung prediksi...")
                potongan, ukuran = [], 500
                t0 = time.perf_counter()
                for i in range(0, len(df_up), ukuran):
                    bagian = df_up.iloc[i:i + ukuran][FITUR]
                    potongan.append(model.predict_proba(bagian)[:, 1])
                    bar.progress(min((i + ukuran) / len(df_up), 1.0),
                                 text=f"Memproses {min(i + ukuran, len(df_up)):,}/{len(df_up):,} baris")
                bar.empty()
                p_all = pd.Series([x for arr in potongan for x in arr], index=df_up.index)
                keluaran = df_up.copy()
                keluaran["peluang_lulus_%"] = (p_all * 100).round(1)
                keluaran["prediksi"] = (p_all >= 0.5).map({True: "Lulus", False: "Berisiko"})
                durasi = time.perf_counter() - t0

                m1, m2, m3 = st.columns(3)
                m1.metric("Total siswa", f"{len(keluaran):,}")
                m2.metric("Diprediksi berisiko", f"{(keluaran['prediksi']=='Berisiko').sum():,}")
                m3.metric("Waktu proses", f"{durasi:.2f} detik")
                st.dataframe(keluaran, hide_index=True, width="stretch")
                st.download_button("⬇️ Unduh hasil (CSV)", keluaran.to_csv(index=False).encode("utf-8"),
                                   file_name="hasil_prediksi.csv", mime="text/csv")

# ---- Tab 4: Tentang model -----------------------------------------------------
with tab_model:
    st.markdown(
        "**Algoritma:** Random Forest Classifier (300 pohon) dalam `Pipeline` scikit-learn "
        "(One-Hot Encoding untuk partisipasi). **Target:** lulus (1) / tidak lulus (0)."
    )
    m = info_model["metrik"]
    a, b, c, d = st.columns(4)
    a.metric("Akurasi", f"{m['akurasi']*100:.1f}%")
    b.metric("F1-score", f"{m['f1']:.3f}")
    c.metric("ROC-AUC", f"{m['roc_auc']:.3f}")
    d.metric("Data uji", f"{m['n_test']:,}")

    kiri, kanan = st.columns(2)
    with kiri:
        st.markdown("#### Kepentingan fitur (feature importance)")
        imp = pd.Series(info_model["importance"])
        imp.index = [i.replace("kat__partisipasi_", "partisipasi: ").replace("remainder__", "") for i in imp.index]
        st.bar_chart(imp.sort_values(), horizontal=True)
    with kanan:
        st.markdown("#### Sebaran data latih")
        pilih = st.selectbox("Pilih fitur", FITUR_NUMERIK, format_func=lambda k: LABEL_FITUR[k])
        hist = pd.cut(data_ref[pilih], bins=10).value_counts().sort_index()
        hist.index = [f"{iv.left:.0f}–{iv.right:.0f}" for iv in hist.index]
        st.bar_chart(hist)

    with st.expander("Lihat contoh dataset referensi"):
        st.dataframe(data_ref.head(50), hide_index=True, width="stretch")
    st.caption("Batasan: data sintetis; belum memperhitungkan faktor sosial-ekonomi atau kondisi individu.")
