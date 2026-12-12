"""Mengukur waktu respons per interaksi: TANPA vs DENGAN cache (AppTest, tanpa browser)."""
import re, statistics, tempfile, time, shutil
from pathlib import Path
from streamlit.testing.v1 import AppTest

SRC = Path(__file__).parent / "app.py"
N = 15

def ukur(path):
    at = AppTest.from_file(str(path), default_timeout=120)
    t = time.perf_counter(); at.run(); pertama = time.perf_counter() - t
    at.text_input[0].set_value("Uji")
    waktu = []
    for _ in range(N):
        t = time.perf_counter(); at.button[0].click().run(); waktu.append(time.perf_counter() - t)
    return pertama, statistics.mean(waktu), statistics.median(waktu)

# Salinan tanpa dekorator cache = kondisi "sebelum optimasi"
tmp = Path(tempfile.mkdtemp())
kode = SRC.read_text(encoding="utf-8")
kode = re.sub(r"^@st\.cache_(resource|data)\(.*\)\n", "", kode, flags=re.M)
for f in ["model_kelulusan.joblib", "data_siswa.csv", "metrik_model.json"]:
    shutil.copy(SRC.parent / f, tmp / f)
(tmp / "app.py").write_text(kode, encoding="utf-8")

print("decorator tersisa (tanpa cache):", kode.count("@st.cache"))
import streamlit as st
ukur(tmp / "app.py")            # pemanasan: impor library tidak ikut terukur
st.cache_resource.clear(); st.cache_data.clear()
sebelum = ukur(tmp / "app.py")
st.cache_resource.clear(); st.cache_data.clear()   # cache dingin = kunjungan pertama
sesudah = ukur(SRC)
print(f"TANPA cache : load awal {sebelum[0]*1000:.0f} ms | rata-rata interaksi {sebelum[1]*1000:.0f} ms | median {sebelum[2]*1000:.0f} ms")
print(f"DENGAN cache: load awal {sesudah[0]*1000:.0f} ms | rata-rata interaksi {sesudah[1]*1000:.0f} ms | median {sesudah[2]*1000:.0f} ms")
print(f"Percepatan interaksi: {sebelum[1]/sesudah[1]:.1f}x")
