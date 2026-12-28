"""
MATERNA-AI — Modul Prapemrosesan, Validasi Klinis (CBV), Rekayasa Hemodinamik,
Diagnostik Multikolinearitas (VIF), dan Seleksi Fitur ACRFS Bebas Data Leakage.

Kelompok Studi A11.4507 — S1 Teknik Informatika, Fakultas Ilmu Komputer / Fakultas Teknologi Cerdas, UDINUS:
    - PIC Modul Data, CBV, Hemodinamik, VIF & ACRFS:
      Nayyara Rauf Ghani Al Khayri (A11.2024.16055)
    - Kontributor Estimator Ordinal & Mitigasi Mid-Risk (P0):
      M. Jottie Ramadhan Putu Sigit (A11.2024.16048)
    - Kontributor Aturan Clinical Safety Net (PNPK POGI 2016):
      Najwa Handaria Suparna (A11.2024.16039)

Sumber Data Autentik:
    Marzia Ahmed & Mohammod Abul Kashem (2020).
    Maternal Health Risk Data Set. UCI Machine Learning Repository (ID 863).
    DOI: 10.24432/C5DP5D
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import chi2, mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from statsmodels.stats.outliers_influence import variance_inflation_factor

RAW_UCI_FEATURES: list[str] = [
    "Age",
    "SystolicBP",
    "DiastolicBP",
    "BS",
    "BodyTemp",
    "HeartRate",
]
ENGINEERED_FEATURES: list[str] = ["MAP", "PulsePressure"]
ALL_8_CANDIDATES: list[str] = RAW_UCI_FEATURES + ENGINEERED_FEATURES
PRUNED_S2_FEATURES: list[str] = [
    "Age",
    "BS",
    "BodyTemp",
    "HeartRate",
    "MAP",
    "PulsePressure",
]

LABEL_MAP: dict[str, int] = {
    "low risk": 0,
    "mid risk": 1,
    "high risk": 2,
}
INV_LABEL_MAP: dict[int, str] = {
    0: "Low Risk",
    1: "Mid Risk",
    2: "High Risk",
}

UCI_CITATION: str = (
    "Marzia Ahmed & Mohammod Abul Kashem (2020). Maternal Health Risk Data Set. "
    "UCI Machine Learning Repository (ID 863). DOI: 10.24432/C5DP5D"
)


class OOFThresholdClassifier(BaseEstimator, ClassifierMixin):
    """
    Pembungkus klasifier multikelas dengan ambang keputusan Out-of-Fold (OOF)
    yang dikalibrasi murni di himpunan latih.

    Menggunakan probabilitas terkalibrasi murni pada `predict_proba` (sehingga XAI
    Exact Coalition Shapley tetap memenuhi aksioma efisiensi), sedangkan `predict`
    menerapkan ambang klinis berjenjang untuk sensitivitas Mid Risk dan High Risk.
    """

    def __init__(
        self,
        estimator: Any,
        tau_high: float = 0.5,
        tau_mid: float = 0.5,
    ) -> None:
        self.estimator = estimator
        self.tau_high = tau_high
        self.tau_mid = tau_mid

    def fit(self, X: Any, y: Any) -> OOFThresholdClassifier:
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = np.asarray(self.estimator_.classes_)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.asarray(self.estimator_.predict_proba(X), dtype=float)

    def predict(self, X: Any) -> np.ndarray:
        proba = self.predict_proba(X)
        preds = np.argmax(proba, axis=1).copy()
        preds[proba[:, 1] >= float(self.tau_mid)] = 1
        preds[proba[:, 2] >= float(self.tau_high)] = 2
        return self.classes_[preds]


class FrankHallOrdinalClassifier(BaseEstimator, ClassifierMixin):
    """
    Dekomposisi klasifikasi ordinal kumulatif (Frank & Hall, 2001) untuk 3 strata
    berjenjang: Low (0) < Mid (1) < High (2).

    Melatih dua pengklasifikasi biner terkalibrasi:
    - M_ge1: Low (0) vs Mid+High (1) -> estimasi P(Y >= Mid)
    - M_ge2: Low+Mid (0) vs High (1) -> estimasi P(Y = High)
    Lalu menurunkan probabilitas 3 kelas monoton & ternormalisasi (sum = 1).
    """

    def __init__(
        self,
        base_estimator_ge1: Any = None,
        base_estimator_ge2: Any = None,
        calibration_method: str = "sigmoid",
        cv: int = 5,
        random_state: int = 42,
    ) -> None:
        self.base_estimator_ge1 = base_estimator_ge1
        self.base_estimator_ge2 = base_estimator_ge2
        self.calibration_method = calibration_method
        self.cv = cv
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> FrankHallOrdinalClassifier:
        y_arr = np.asarray(y, dtype=int)
        self.classes_ = np.array([0, 1, 2], dtype=int)

        if self.base_estimator_ge1 is None:
            est1 = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=self.random_state)
        else:
            est1 = clone(self.base_estimator_ge1)

        if self.base_estimator_ge2 is None:
            est2 = clone(est1)
        else:
            est2 = clone(self.base_estimator_ge2)

        y_ge1 = (y_arr >= 1).astype(int)
        y_ge2 = (y_arr >= 2).astype(int)

        self.clf_ge1_ = CalibratedClassifierCV(
            est1,
            method=self.calibration_method,
            cv=self.cv,
        ).fit(X, y_ge1)
        self.clf_ge2_ = CalibratedClassifierCV(
            est2,
            method=self.calibration_method,
            cv=self.cv,
        ).fit(X, y_ge2)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        p_ge1 = np.asarray(self.clf_ge1_.predict_proba(X), dtype=float)[:, 1]
        p_ge2 = np.asarray(self.clf_ge2_.predict_proba(X), dtype=float)[:, 1]

        p_low = np.clip(1.0 - p_ge1, 0.0, 1.0)
        p_high = np.clip(p_ge2, 0.0, 1.0)
        p_mid = np.clip(np.maximum(0.0, p_ge1 - p_ge2), 0.0, 1.0)

        probs = np.column_stack([p_low, p_mid, p_high])
        row_sums = np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
        return probs / row_sums

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class CostSensitiveBayesClassifier(BaseEstimator, ClassifierMixin):
    """
    Pembungkus keputusan Cost-Sensitive Bayes (Minimum Expected Clinical Loss).

    `predict_proba` dikembalikan murni tanpa modifikasi dari estimator terkalibrasi
    sehingga XAI Exact Coalition Shapley, Brier Score, ECE, dan skor risiko kontinu
    tetap eksak. `predict` memilih kelas dengan kerugian klinis ekspektasi terendah:
        y_hat = argmin_k sum_j C(k | j) * P(Y = j | x)
    """

    def __init__(
        self,
        estimator: Any,
        cost_matrix: Any = None,
    ) -> None:
        self.estimator = estimator
        self.cost_matrix = cost_matrix

    def fit(self, X: Any, y: Any) -> CostSensitiveBayesClassifier:
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = np.asarray(self.estimator_.classes_)
        if self.cost_matrix is None:
            self.cost_matrix_ = 1.0 - np.eye(3, dtype=float)
        else:
            cmat = np.asarray(self.cost_matrix, dtype=float)
            if cmat.shape != (3, 3):
                raise ValueError(f"cost_matrix harus berukuran (3, 3), diterima {cmat.shape}.")
            self.cost_matrix_ = cmat.copy()
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.asarray(self.estimator_.predict_proba(X), dtype=float)

    def predict(self, X: Any) -> np.ndarray:
        proba = self.predict_proba(X)
        expected_loss = proba @ self.cost_matrix_.T
        return self.classes_[np.argmin(expected_loss, axis=1)]


def deterministic_smote_resample(
    X: np.ndarray,
    y: np.ndarray,
    target_class: int = 1,
    sampling_ratio: float = 0.85,
    k_neighbors: int = 5,
    kind: str = "regular",
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Implementasi deterministik SMOTE / Borderline-SMOTE (k=5) berbasis NumPy dan
    scikit-learn NearestNeighbors untuk dijalankan secara ketat DI DALAM lipatan
    data latih (fold-scoped resampling, bebas data leakage).
    """
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    rng = np.random.default_rng(int(random_state))

    n_majority = int(np.sum(y_arr == 0))
    idx_c = np.where(y_arr == int(target_class))[0]
    n_cur = int(len(idx_c))
    n_target = int(round(float(sampling_ratio) * n_majority))

    if n_target <= n_cur or n_cur < 2:
        return X_arr.copy(), y_arr.copy()

    X_c = X_arr[idx_c]
    if kind == "borderline":
        k_all = min(int(k_neighbors) + 1, len(X_arr))
        nn_all = NearestNeighbors(n_neighbors=k_all).fit(X_arr)
        _, all_nb = nn_all.kneighbors(X_c)
        n_eff_all = max(k_all - 1, 1)
        diff_cnt = np.sum(y_arr[all_nb[:, 1:]] != int(target_class), axis=1)
        danger_mask = (diff_cnt >= (n_eff_all // 2)) & (diff_cnt < n_eff_all)
        seeds = X_c[danger_mask] if int(np.sum(danger_mask)) >= 2 else X_c
    elif kind == "regular":
        seeds = X_c
    else:
        raise ValueError(f"Mode SMOTE tidak dikenal: {kind!r}. Pilih 'regular' atau 'borderline'.")

    k_eff = min(int(k_neighbors), n_cur - 1)
    nn_c = NearestNeighbors(n_neighbors=k_eff + 1).fit(X_c)
    _, nb_c = nn_c.kneighbors(seeds)

    n_add = n_target - n_cur
    chosen = rng.integers(0, len(seeds), size=n_add)
    nb_pick = rng.integers(1, k_eff + 1, size=n_add)
    lam = rng.uniform(0.0, 1.0, size=(n_add, 1))

    synth = seeds[chosen] + lam * (X_c[nb_c[chosen, nb_pick]] - seeds[chosen])
    X_res = np.vstack([X_arr, synth])
    y_res = np.concatenate([y_arr, np.full(n_add, int(target_class), dtype=int)])
    return X_res, y_res


class FoldScopedSMOTEClassifier(BaseEstimator, ClassifierMixin):
    """
    Pembungkus resampling SMOTE / Borderline-SMOTE yang hanya dijalankan saat `fit(X, y)`
    di dalam masing-masing lipatan latih CV (Zero Data Leakage).
    """

    def __init__(
        self,
        estimator: Any,
        target_class: int = 1,
        sampling_ratio: float = 0.85,
        also_balance_high: float | None = None,
        k_neighbors: int = 5,
        kind: str = "regular",
        random_state: int = 42,
    ) -> None:
        self.estimator = estimator
        self.target_class = target_class
        self.sampling_ratio = sampling_ratio
        self.also_balance_high = also_balance_high
        self.k_neighbors = k_neighbors
        self.kind = kind
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> FoldScopedSMOTEClassifier:
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=int)
        self.n_original_samples_ = int(len(y_arr))

        X_res, y_res = deterministic_smote_resample(
            X_arr,
            y_arr,
            target_class=self.target_class,
            sampling_ratio=self.sampling_ratio,
            k_neighbors=self.k_neighbors,
            kind=self.kind,
            random_state=self.random_state,
        )
        if self.also_balance_high is not None:
            X_res, y_res = deterministic_smote_resample(
                X_res,
                y_res,
                target_class=2,
                sampling_ratio=float(self.also_balance_high),
                k_neighbors=self.k_neighbors,
                kind=self.kind,
                random_state=int(self.random_state) + 101,
            )

        self.n_resampled_samples_ = int(len(y_res))
        self.estimator_ = clone(self.estimator).fit(X_res, y_res)
        self.classes_ = np.asarray(self.estimator_.classes_)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.asarray(self.estimator_.predict_proba(np.asarray(X, dtype=float)), dtype=float)

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.estimator_.predict(np.asarray(X, dtype=float)))


def convert_glucose_mgdl_to_mmol(mg_dl: float) -> float:
    """Konversi glukosa darah sewaktu/puasa dari mg/dL (FKTP) ke mmol/L (standar UCI)."""
    value = float(mg_dl)
    if value <= 0.0:
        raise ValueError("Kadar glukosa darah (mg/dL) harus bernilai positif (> 0).")
    return value / 18.0


def convert_glucose_mmol_to_mgdl(mmol_l: float) -> float:
    """Konversi glukosa darah dari mmol/L (standar UCI) ke mg/dL (FKTP)."""
    value = float(mmol_l)
    if value <= 0.0:
        raise ValueError("Kadar glukosa darah (mmol/L) harus bernilai positif (> 0).")
    return value * 18.0


def convert_temp_c_to_f(celsius: float) -> float:
    """Konversi suhu tubuh dari derajat Celsius (°C) ke Fahrenheit (°F)."""
    return (float(celsius) * 9.0 / 5.0) + 32.0


def convert_temp_f_to_c(fahrenheit: float) -> float:
    """Konversi suhu tubuh dari derajat Fahrenheit (°F) ke Celsius (°C)."""
    return (float(fahrenheit) - 32.0) * 5.0 / 9.0


def validate_patient_cbv(
    systolic_bp: float,
    diastolic_bp: float,
    heart_rate: float,
    age: float | None = None,
    bs_mmol: float | None = None,
    body_temp_f: float | None = None,
) -> dict[str, Any]:
    """
    Clinical Boundary Validation (CBV) deterministik untuk tanda vital pasien FKTP.

    Memblokir nilai fisiologis mustahil (SystolicBP <= DiastolicBP atau HeartRate di luar 40-200 bpm),
    serta memberi peringatan perhatian klinis untuk usia reproduktif ekstrem (Age < 15 atau > 50).
    """
    errors: list[str] = []
    warnings_list: list[str] = []

    sbp = float(systolic_bp)
    dbp = float(diastolic_bp)
    hr = float(heart_rate)

    if sbp <= 0.0 or dbp <= 0.0:
        errors.append("Tekanan darah sistolik dan diastolik harus bernilai positif (> 0 mmHg).")
    if sbp <= dbp:
        errors.append(
            f"Pelanggaran batas fisiologis: SystolicBP ({sbp:.1f} mmHg) harus lebih tinggi "
            f"dari DiastolicBP ({dbp:.1f} mmHg)."
        )
    if hr < 40.0 or hr > 200.0:
        errors.append(
            f"Pelanggaran batas fisiologis: HeartRate ({hr:.1f} bpm) berada di luar rentang "
            "fisiologis aman (40–200 bpm)."
        )
    if bs_mmol is not None and float(bs_mmol) <= 0.0:
        errors.append("Kadar glukosa darah (BS) harus bernilai positif (> 0 mmol/L).")
    if body_temp_f is not None and (float(body_temp_f) < 86.0 or float(body_temp_f) > 113.0):
        errors.append(
            f"Suhu tubuh ({float(body_temp_f):.1f} °F / {convert_temp_f_to_c(float(body_temp_f)):.1f} °C) "
            "berada di luar rentang pengukuran klinis yang valid."
        )

    if age is not None:
        age_val = float(age)
        if age_val <= 0.0:
            errors.append("Usia ibu harus bernilai positif (> 0 tahun).")
        elif age_val < 15.0 or age_val > 50.0:
            warnings_list.append(
                f"Perhatian Usia Ekstrem ({age_val:.0f} tahun): berada di luar rentang reproduktif "
                "standar 15–50 tahun. Dataset UCI mencatat beberapa observasi usia ekstrem sebagai "
                "keterbatasan demografis; konfirmasi ulang identitas & usia biologis pasien."
            )

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings_list,
    }


def apply_clinical_safety_net(
    pred_class: int,
    proba: list[float] | np.ndarray,
    systolic_bp: float,
    diastolic_bp: float,
) -> dict[str, Any]:
    """
    Lapisan pengaman klinis deterministik (Clinical Safety Net) berbasis PNPK POGI (2016) / KMK RI No. 91/2017.

    Jika SystolicBP >= 140 mmHg atau DiastolicBP >= 90 mmHg, kewaspadaan triase
    otomatis dinaikkan ke High Risk (kelas 2) bila prediksi ML berada di bawah kelas 2.
    """
    sbp = float(systolic_bp)
    dbp = float(diastolic_bp)
    orig_class = int(pred_class)
    proba_arr = np.asarray(proba, dtype=float).tolist()

    hypertension_flag = (sbp >= 140.0) or (dbp >= 90.0)
    severe_htn_flag = (sbp >= 160.0) or (dbp >= 110.0)

    if hypertension_flag and orig_class < 2:
        final_class = 2
        safety_net_triggered = True
        severity_label = "hipertensi berat (>=160/110 mmHg)" if severe_htn_flag else "ambang hipertensi kehamilan (>=140/90 mmHg)"
        reason = (
            f"Clinical Safety Net aktif (PNPK POGI (2016) / KMK RI No. 91/2017): Tekanan darah pasien {sbp:.0f}/{dbp:.0f} mmHg "
            f"memenuhi kriteria {severity_label}. Status triase dinaikkan dari prediksi model ML "
            f"'{INV_LABEL_MAP[orig_class]}' menjadi 'High Risk' untuk mencegah keterlambatan skrining preeklamsia."
        )
    elif hypertension_flag and orig_class == 2:
        final_class = 2
        safety_net_triggered = False
        reason = (
            f"Konkordan dengan PNPK POGI (2016) / KMK RI No. 91/2017: Model ML memprediksi 'High Risk' dan tekanan darah "
            f"{sbp:.0f}/{dbp:.0f} mmHg melampaui ambang hipertensi (>=140/90 mmHg)."
        )
    else:
        final_class = orig_class
        safety_net_triggered = False
        reason = (
            f"Tidak ada eskalasi safety net: tekanan darah {sbp:.0f}/{dbp:.0f} mmHg (<140/90 mmHg); "
            f"status triase mengikuti prediksi model ML '{INV_LABEL_MAP[orig_class]}'."
        )

    return {
        "original_class": orig_class,
        "original_label": INV_LABEL_MAP[orig_class],
        "final_class": final_class,
        "final_label": INV_LABEL_MAP[final_class],
        "safety_net_triggered": safety_net_triggered,
        "hypertension_flag": hypertension_flag,
        "severe_hypertension_flag": severe_htn_flag,
        "probabilities": {
            "Low Risk": round(float(proba_arr[0]), 6),
            "Mid Risk": round(float(proba_arr[1]), 6),
            "High Risk": round(float(proba_arr[2]), 6),
        },
        "reason": reason,
    }


def load_and_audit_uci(
    csv_path: str | Path,
    drop_duplicates: bool = True,
    return_summary: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, Any]]:
    """
    Memuat dataset UCI asli dan menjalankan audit deterministik sebelum partisi train-test.
    Mencatat dimensi mentah, duplikat identik, pelanggaran CBV, dan temuan EDA usia ekstrem
    (Age < 15 dan Age > 50) tanpa memanipulasi distribusi secara diam-diam.
    """
    df_raw = pd.read_csv(csv_path)
    raw_rows, raw_cols = int(df_raw.shape[0]), int(df_raw.shape[1])
    missing_per_col = {col: int(val) for col, val in df_raw.isnull().sum().items()}
    raw_class_counts = {
        str(k): int(v) for k, v in df_raw["RiskLevel"].astype(str).str.strip().str.lower().value_counts().items()
    }

    n_dup = int(df_raw.duplicated().sum())
    df_work = df_raw.drop_duplicates().reset_index(drop=True) if drop_duplicates else df_raw.copy()
    post_dedup_rows = int(len(df_work))

    # Validasi Batas Fisiologis (Clinical Boundary Validation)
    invalid_bp = df_work["SystolicBP"] <= df_work["DiastolicBP"]
    invalid_hr = (df_work["HeartRate"] < 40) | (df_work["HeartRate"] > 200)
    n_invalid_bp = int(invalid_bp.sum())
    n_invalid_hr = int(invalid_hr.sum())
    removed_cbv_records = df_work.loc[invalid_bp | invalid_hr, list(df_work.columns)].to_dict(orient="records")

    df_clean = df_work.loc[~(invalid_bp | invalid_hr)].reset_index(drop=True)
    df_clean["RiskLevel"] = df_clean["RiskLevel"].astype(str).str.strip().str.lower()
    df_clean["RiskLevel_Encoded"] = df_clean["RiskLevel"].map(LABEL_MAP)

    # Catat temuan EDA usia ekstrem secara eksplisit tanpa menghapus baris
    age_lt_15_mask = df_clean["Age"] < 15
    age_gt_50_mask = df_clean["Age"] > 50
    age_standard_mask = (df_clean["Age"] >= 15) & (df_clean["Age"] <= 50)

    clean_class_counts = {
        str(k): int(v) for k, v in df_clean["RiskLevel"].value_counts().items()
    }

    summary: dict[str, Any] = {
        "dataset_citation": UCI_CITATION,
        "raw_rows": raw_rows,
        "raw_cols": raw_cols,
        "missing_values": missing_per_col,
        "raw_class_counts": raw_class_counts,
        "duplicate_rows_removed": n_dup,
        "post_dedup_rows": post_dedup_rows,
        "cbv_invalid_bp_count": n_invalid_bp,
        "cbv_invalid_hr_count": n_invalid_hr,
        "cbv_removed_records": removed_cbv_records,
        "clean_rows": int(len(df_clean)),
        "clean_class_counts": clean_class_counts,
        "eda_extreme_age_findings": {
            "age_lt_15_count": int(age_lt_15_mask.sum()),
            "age_lt_15_min": float(df_clean.loc[age_lt_15_mask, "Age"].min()) if age_lt_15_mask.any() else None,
            "age_lt_15_max": float(df_clean.loc[age_lt_15_mask, "Age"].max()) if age_lt_15_mask.any() else None,
            "age_lt_15_classes": {
                str(k): int(v) for k, v in df_clean.loc[age_lt_15_mask, "RiskLevel"].value_counts().items()
            },
            "age_gt_50_count": int(age_gt_50_mask.sum()),
            "age_gt_50_min": float(df_clean.loc[age_gt_50_mask, "Age"].min()) if age_gt_50_mask.any() else None,
            "age_gt_50_max": float(df_clean.loc[age_gt_50_mask, "Age"].max()) if age_gt_50_mask.any() else None,
            "age_gt_50_classes": {
                str(k): int(v) for k, v in df_clean.loc[age_gt_50_mask, "RiskLevel"].value_counts().items()
            },
            "age_15_to_50_count": int(age_standard_mask.sum()),
            "note": (
                "Observasi Age < 15 dan Age > 50 dipertahankan apa adanya setelah deduplikasi & CBV "
                "agar distribusi data autentik UCI tidak dimanipulasi diam-diam, dan dicatat sebagai "
                "temuan EDA untuk diskusi validasi domain klinis."
            ),
        },
    }

    if return_summary:
        return df_clean, summary
    return df_clean


def engineer_hemodynamic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Menurunkan fitur hemodinamik berbasis fisiologi obstetri: MAP dan PulsePressure."""
    df_out = df.copy()
    df_out["MAP"] = (df_out["SystolicBP"] + 2.0 * df_out["DiastolicBP"]) / 3.0
    df_out["PulsePressure"] = df_out["SystolicBP"] - df_out["DiastolicBP"]
    return df_out


def split_train_test_stratified(
    df_feat: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Partisi terstratifikasi 80:20 sebelum transformasi statistik apa pun (anti-data leakage)."""
    X = df_feat[ALL_8_CANDIDATES].copy()
    y = df_feat["RiskLevel_Encoded"].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test


def compute_vif_table(X_train_subset: pd.DataFrame) -> pd.DataFrame:
    """
    Menghitung Variance Inflation Factor (VIF) secara eksklusif pada himpunan data latih.
    StandardScaler di-fit hanya pada X_train_subset. Kolom yang mengalami kolinearitas
    linear sempurna (rank-deficient) dilaporkan sebagai np.inf.
    """
    scaler = StandardScaler()
    X_vals = scaler.fit_transform(X_train_subset)
    cols = list(X_train_subset.columns)

    vif_rows: list[dict[str, Any]] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for idx, col in enumerate(cols):
            try:
                vif_val = float(variance_inflation_factor(X_vals, idx))
            except Exception:
                vif_val = float("inf")
            if not np.isfinite(vif_val) or vif_val > 1e12:
                vif_val = float("inf")
            else:
                vif_val = round(vif_val, 4)
            vif_rows.append({"Fitur": col, "VIF": vif_val})

    df_vif = pd.DataFrame(vif_rows)
    df_vif["_sort_inf"] = np.isinf(df_vif["VIF"]).astype(int)
    df_vif = (
        df_vif.sort_values(by=["_sort_inf", "VIF"], ascending=[False, False])
        .drop(columns=["_sort_inf"])
        .reset_index(drop=True)
    )
    return df_vif


def compare_vif_scenarios(X_train_full: pd.DataFrame) -> pd.DataFrame:
    """Membandingkan profil VIF pada ruang fitur gabungan 8 fitur, S1 (6 asli), dan S2 (6 pruned)."""
    configs = [
        ("Full_8Fitur_Kolinear", ALL_8_CANDIDATES),
        ("S1_UCI_Asli_6Fitur", RAW_UCI_FEATURES),
        ("S2_Pruned_MAP_6Fitur", PRUNED_S2_FEATURES),
    ]
    tables: list[pd.DataFrame] = []
    for name, cols in configs:
        tbl = compute_vif_table(X_train_full[cols])
        tbl.insert(0, "Ruang_Fitur", name)
        tables.append(tbl)
    return pd.concat(tables, ignore_index=True)


def compute_acrfs_ranking(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Seleksi fitur multi-kriteria ACRFS (Aggregated Coefficient Ranking Feature Selection)
    secara eksklusif pada data latih: gabungan dense rank |r| Pearson, Mutual Information,
    dan Chi-Square pada skala [0, 1].
    """
    features = list(X_train.columns)
    pearson_abs = np.array([abs(np.corrcoef(X_train[col], y_train)[0, 1]) for col in features])
    mi_scores = mutual_info_classif(X_train, y_train, random_state=random_state)

    mm_scaler = MinMaxScaler()
    X_train_mm = mm_scaler.fit_transform(X_train)
    chi2_scores, _ = chi2(X_train_mm, y_train)

    rank_pearson = rankdata(-pearson_abs, method="dense")
    rank_mi = rankdata(-mi_scores, method="dense")
    rank_chi2 = rankdata(-chi2_scores, method="dense")
    r_final = (rank_pearson + rank_mi + rank_chi2) / 3.0

    result = (
        pd.DataFrame(
            {
                "Fitur": features,
                "|r| Pearson": np.round(pearson_abs, 4),
                "Rank_Pearson": rank_pearson.astype(int),
                "Mutual_Info": np.round(mi_scores, 4),
                "Rank_MI": rank_mi.astype(int),
                "Chi2_Score": np.round(chi2_scores, 4),
                "Rank_Chi2": rank_chi2.astype(int),
                "R_final": np.round(r_final, 4),
            }
        )
        .sort_values(by=["R_final", "|r| Pearson"], ascending=[True, False])
        .reset_index(drop=True)
    )
    result.insert(0, "ACRFS_Order", np.arange(1, len(result) + 1))
    return result


def build_feature_scenarios(acrfs_pruned_df: pd.DataFrame) -> dict[str, list[str]]:
    """Menurunkan 4 skenario studi ablasi S1-S4 bebas data leakage dari hasil ACRFS data latih."""
    ordered_features = acrfs_pruned_df["Fitur"].tolist()
    return {
        "S1_UCI_Asli_6Fitur": list(RAW_UCI_FEATURES),
        "S2_Pruned_MAP_6Fitur": list(PRUNED_S2_FEATURES),
        "S3_ACRFS_Top5": ordered_features[:5],
        "S4_ACRFS_Top4": ordered_features[:4],
    }


def run_preprocessing_and_acrfs(
    data_path: str | Path = Path("data/Maternal Health Risk Data Set.csv"),
    reports_dir: str | Path = Path("reports"),
    random_state: int = 42,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Menjalankan keseluruhan audit UCI, partisi 80:20, diagnostik VIF, dan ACRFS."""
    data_path = Path(data_path)
    reports_dir = Path(reports_dir)

    df_clean, audit_summary = load_and_audit_uci(data_path, drop_duplicates=True, return_summary=True)
    df_feat = engineer_hemodynamic_features(df_clean)
    X_train_full, X_test_full, y_train, y_test = split_train_test_stratified(
        df_feat, test_size=0.20, random_state=random_state
    )

    audit_summary["split_80_20"] = {
        "random_state": random_state,
        "train_rows": int(len(X_train_full)),
        "test_rows": int(len(X_test_full)),
        "train_class_counts": {INV_LABEL_MAP[int(k)]: int(v) for k, v in y_train.value_counts().sort_index().items()},
        "test_class_counts": {INV_LABEL_MAP[int(k)]: int(v) for k, v in y_test.value_counts().sort_index().items()},
    }

    vif_comparison_df = compare_vif_scenarios(X_train_full)
    acrfs_pruned_df = compute_acrfs_ranking(X_train_full[PRUNED_S2_FEATURES], y_train, random_state=random_state)
    acrfs_8feat_df = compute_acrfs_ranking(X_train_full[ALL_8_CANDIDATES], y_train, random_state=random_state)
    scenarios = build_feature_scenarios(acrfs_pruned_df)

    if save_outputs:
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "uci_audit_summary.json").write_text(
            json.dumps(audit_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        vif_comparison_df.to_csv(reports_dir / "vif_diagnostics.csv", index=False)
        acrfs_pruned_df.to_csv(reports_dir / "acrfs_ranking.csv", index=False)
        acrfs_8feat_df.to_csv(reports_dir / "acrfs_unpruned_8features.csv", index=False)

    return {
        "df_clean": df_clean,
        "df_feat": df_feat,
        "audit_summary": audit_summary,
        "X_train_full": X_train_full,
        "X_test_full": X_test_full,
        "y_train": y_train,
        "y_test": y_test,
        "vif_comparison_df": vif_comparison_df,
        "acrfs_pruned_df": acrfs_pruned_df,
        "acrfs_8feat_df": acrfs_8feat_df,
        "scenarios": scenarios,
    }


def _print_report(bundle: dict[str, Any]) -> None:
    s = bundle["audit_summary"]
    age_eda = s["eda_extreme_age_findings"]
    split_info = s["split_80_20"]

    print("=" * 78)
    print("MATERNA-AI — AUDIT DATASET UCI, DIAGNOSTIK VIF, & SELEKSI FITUR ACRFS")
    print("=" * 78)
    print(f"[SUMBER] {s['dataset_citation']}")
    print(f"[AUDIT] Dimensi mentah UCI             : {s['raw_rows']} baris x {s['raw_cols']} kolom")
    print(f"[AUDIT] Nilai kosong per kolom         : {s['missing_values']}")
    print(f"[AUDIT] Distribusi kelas mentah        : {s['raw_class_counts']}")
    print(f"[AUDIT] Baris duplikat penuh dihapus   : {s['duplicate_rows_removed']} baris")
    print(f"[AUDIT] Baris pasca-deduplikasi        : {s['post_dedup_rows']} baris")
    print(f"[CBV]   Anomali SystolicBP <= Diastolic: {s['cbv_invalid_bp_count']} baris")
    print(f"[CBV]   Anomali HeartRate (<40 / >200) : {s['cbv_invalid_hr_count']} baris -> {s['cbv_removed_records']}")
    print(f"[CBV]   Observasi bersih akhir         : {s['clean_rows']} baris -> {s['clean_class_counts']}")
    print(
        f"[EDA]   Usia ekstrem Age < 15          : {age_eda['age_lt_15_count']} baris "
        f"(rentang {age_eda['age_lt_15_min']:.0f}-{age_eda['age_lt_15_max']:.0f} thn, kelas: {age_eda['age_lt_15_classes']})"
    )
    print(
        f"[EDA]   Usia ekstrem Age > 50          : {age_eda['age_gt_50_count']} baris "
        f"(rentang {age_eda['age_gt_50_min']:.0f}-{age_eda['age_gt_50_max']:.0f} thn, kelas: {age_eda['age_gt_50_classes']})"
    )
    print(
        f"[SPLIT] Stratified 80:20 (seed={split_info['random_state']}) -> "
        f"Train={split_info['train_rows']} {split_info['train_class_counts']} | "
        f"Test={split_info['test_rows']} {split_info['test_class_counts']}"
    )

    print("\n=== PERBANDINGAN DIAGNOSTIK MULTIKOLINEARITAS VIF (FIT PADA X_TRAIN) ===")
    print(bundle["vif_comparison_df"].to_string(index=False))

    print("\n=== PERINGKAT SELEKSI FITUR ACRFS PASCA-PRUNING VIF (RUANG S2, X_TRAIN) ===")
    print(bundle["acrfs_pruned_df"].to_string(index=False))

    print("\n=== CATATAN KOMPARASI ACRFS 8 FITUR GABUNGAN (SEBELUM PRUNING VIF, X_TRAIN) ===")
    print(bundle["acrfs_8feat_df"].to_string(index=False))

    print("\n=== 4 SKENARIO RUANG FITUR STUDI ABLASI (S1-S4) ===")
    for k, cols in bundle["scenarios"].items():
        print(f"  - {k:<24}: {cols}")


if __name__ == "__main__":
    DATA_PATH = Path("data/Maternal Health Risk Data Set.csv")
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"File dataset autentik UCI tidak ditemukan di {DATA_PATH}. "
            "Pastikan file berada pada data/Maternal Health Risk Data Set.csv"
        )
    result_bundle = run_preprocessing_and_acrfs(data_path=DATA_PATH, reports_dir=Path("reports"), save_outputs=True)
    _print_report(result_bundle)
