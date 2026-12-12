"""
train_model.py
Melatih model klasifikasi kelulusan siswa dan menyimpannya ke model_kelulusan.joblib.

Dataset bersifat SINTETIS (dibangkitkan dengan seed tetap) untuk keperluan prototipe
pembelajaran. Jalankan:  python train_model.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).parent
RNG = np.random.default_rng(42)
N = 3000

FITUR_NUMERIK = ["kehadiran", "nilai_tugas", "nilai_uts", "jam_belajar"]
FITUR_KATEGORIK = ["partisipasi"]
TARGET = "lulus"


def buat_dataset(n: int = N) -> pd.DataFrame:
    kehadiran = np.clip(RNG.normal(82, 12, n), 30, 100)
    nilai_tugas = np.clip(RNG.normal(72, 14, n) + 0.1 * (kehadiran - 80), 0, 100)
    nilai_uts = np.clip(RNG.normal(65, 16, n) + 0.25 * (nilai_tugas - 70), 0, 100)
    jam_belajar = np.clip(RNG.gamma(4, 2.2, n), 0, 30)
    partisipasi = RNG.choice(["Rendah", "Sedang", "Tinggi"], n, p=[0.25, 0.45, 0.30])
    bonus = pd.Series(partisipasi).map({"Rendah": -0.8, "Sedang": 0.0, "Tinggi": 0.8}).to_numpy()

    skor = (
        0.06 * (kehadiran - 75)
        + 0.045 * (nilai_tugas - 70)
        + 0.06 * (nilai_uts - 65)
        + 0.10 * (jam_belajar - 9)
        + bonus
        + RNG.normal(0, 1.0, n)
    )
    lulus = (1 / (1 + np.exp(-skor)) > 0.5).astype(int)

    return pd.DataFrame(
        {
            "kehadiran": kehadiran.round(1),
            "nilai_tugas": nilai_tugas.round(1),
            "nilai_uts": nilai_uts.round(1),
            "jam_belajar": jam_belajar.round(1),
            "partisipasi": partisipasi,
            "lulus": lulus,
        }
    )


def main() -> None:
    df = buat_dataset()
    df.to_csv(BASE_DIR / "data_siswa.csv", index=False)

    X, y = df[FITUR_NUMERIK + FITUR_KATEGORIK], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    prep = ColumnTransformer(
        [("kat", OneHotEncoder(handle_unknown="ignore"), FITUR_KATEGORIK)],
        remainder="passthrough",
    )
    model = Pipeline(
        [
            ("prep", prep),
            ("clf", RandomForestClassifier(
                n_estimators=300, min_samples_leaf=3, random_state=42, n_jobs=-1)),
        ]
    )
    model.fit(X_tr, y_tr)

    pred = model.predict(X_te)
    proba = model.predict_proba(X_te)[:, 1]
    metrik = {
        "akurasi": round(float(accuracy_score(y_te, pred)), 4),
        "f1": round(float(f1_score(y_te, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, proba)), 4),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
    }

    # Simpan model + nama fitur agar app.py tidak perlu menebak urutan kolom
    nama_fitur = list(model.named_steps["prep"].get_feature_names_out())
    importance = dict(zip(nama_fitur, model.named_steps["clf"].feature_importances_.round(4).tolist()))
    joblib.dump(model, BASE_DIR / "model_kelulusan.joblib", compress=3)
    (BASE_DIR / "metrik_model.json").write_text(
        json.dumps({"metrik": metrik, "importance": importance}, indent=2), encoding="utf-8"
    )
    print("Metrik:", metrik)
    print("Ukuran model (MB):", round((BASE_DIR / "model_kelulusan.joblib").stat().st_size / 1e6, 2))


if __name__ == "__main__":
    main()
