"""
MATERNA-AI — Modul Explainable AI (XAI) Lokal Berbasis Exact Coalition Shapley.

Kelompok Studi A11.4507 — S1 Teknik Informatika, Fakultas Ilmu Komputer / Fakultas Teknologi Cerdas, UDINUS:
    - PIC Interpretabilitas Lokal SHAP, Kalibrasi Probabilitas, & Skor Indeks Risiko (0–100):
      Najwa Handaria Suparna (A11.2024.16039)

Menghitung kontribusi lokal eksak tiap fitur untuk 1 pasien di atas fungsi
prediksi probabilitas penuh (termasuk StandardScaler di dalam Pipeline)
secara seragam dan konsisten untuk seluruh keluarga algoritma (KNN, GNB,
Decision Tree, SVM, dan Multinomial Logistic Regression).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def compute_local_feature_contributions(
    pipeline: Any,
    x_instance_df: pd.DataFrame,
    X_background_df: pd.DataFrame,
    target_class: int = 2,
) -> dict[str, Any]:
    """
    Menghitung Exact Coalition Shapley Values pada ruang fitur asli (d <= 6).

    Karena jumlah fitur maksimal pada skenario MATERNA-AI adalah d = 6 (2^6 = 64 koalisi),
    evaluasi seluruh 2^d koalisi terhadap distribusi latar belakang X_train dapat
    diselesaikan secara vektorisasi dalam satu panggilan predict_proba tunggal tanpa
    aproksimasi Monte Carlo.
    """
    feature_names = list(X_background_df.columns)
    d = len(feature_names)
    if d == 0:
        raise ValueError("Daftar fitur latar belakang tidak boleh kosong.")
    if d > 10:
        raise ValueError(f"Exact Coalition Shapley mendukung d <= 10 fitur, diterima d={d}.")

    x_inst = x_instance_df[feature_names].iloc[0].to_numpy(dtype=float)
    bg_arr = X_background_df[feature_names].to_numpy(dtype=float)
    n_bg = bg_arr.shape[0]
    n_coalitions = 1 << d

    # Susun matriks koalisi berukuran (2^d, n_bg, d) -> diratakan menjadi (2^d * n_bg, d)
    coalition_blocks = np.empty((n_coalitions, n_bg, d), dtype=float)
    for mask in range(n_coalitions):
        block = bg_arr.copy()
        for j in range(d):
            if mask & (1 << j):
                block[:, j] = x_inst[j]
        coalition_blocks[mask] = block

    flat_df = pd.DataFrame(coalition_blocks.reshape(n_coalitions * n_bg, d), columns=feature_names)
    probs = pipeline.predict_proba(flat_df)[:, int(target_class)]
    v_coalitions = probs.reshape(n_coalitions, n_bg).mean(axis=1)

    base_value = float(v_coalitions[0])
    predicted_prob = float(v_coalitions[n_coalitions - 1])

    # Hitung nilai Shapley eksak untuk setiap fitur j
    factorials = [math.factorial(k) for k in range(d + 1)]
    denom = float(factorials[d])
    shap_values = np.zeros(d, dtype=float)

    for j in range(d):
        bit_j = 1 << j
        contrib = 0.0
        for mask in range(n_coalitions):
            if mask & bit_j:
                continue
            s_size = mask.bit_count()
            weight = (factorials[s_size] * factorials[d - s_size - 1]) / denom
            contrib += weight * (v_coalitions[mask | bit_j] - v_coalitions[mask])
        shap_values[j] = contrib

    additivity_error = abs((base_value + float(shap_values.sum())) - predicted_prob)

    return {
        "feature_names": feature_names,
        "feature_values": [float(val) for val in x_inst],
        "shap_values": [float(val) for val in shap_values],
        "base_value": base_value,
        "predicted_prob": predicted_prob,
        "target_class": int(target_class),
        "additivity_error": float(additivity_error),
        "n_background": int(n_bg),
        "method": "Exact Coalition Shapley (2^d Vectorized over Training Reference)",
    }
