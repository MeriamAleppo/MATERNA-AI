"""
MATERNA-AI — Pipeline Eksperimen P0, Mitigasi Mid-Risk Collapse (Strategi A–D),
Kalibrasi Probabilitas (Sigmoid vs Isotonic), Seleksi Model OOF-Only,
Audit Irreducible Feature Overlap, & Visualisasi Evaluasi 300 dpi.

Kelompok Studi A11.4507 — S1 Teknik Informatika, Fakultas Ilmu Komputer / Fakultas Teknologi Cerdas, UDINUS:
    - PIC Klasifikasi Ordinal Multiclass 5 Algoritma & Optimasi Mitigasi Mid-Risk (P0):
      M. Jottie Ramadhan Putu Sigit (A11.2024.16048)
    - PIC Studi Ablasi Ruang Fitur (S1–S4) & Evaluasi Komparatif (QWK, Binary Triage, Amelia dkk. 2025):
      Yola Enova Sabilla (A11.2024.16049)
    - PIC Kalibrasi Probabilitas (Brier Score / ECE) & Skor Indeks Risiko (0–100):
      Najwa Handaria Suparna (A11.2024.16039)

Sumber Data Autentik Tunggal:
    Marzia Ahmed & Mohammod Abul Kashem (2020).
    Maternal Health Risk Data Set. UCI Machine Learning Repository (ID 863).
    DOI: 10.24432/C5DP5D
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parent.parent if CURRENT_FILE.parent.name == "src" else CURRENT_FILE.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess_and_acrfs import (
    INV_LABEL_MAP,
    PRUNED_S2_FEATURES,
    UCI_CITATION,
    CostSensitiveBayesClassifier,
    FoldScopedSMOTEClassifier,
    FrankHallOrdinalClassifier,
    OOFThresholdClassifier,
    run_preprocessing_and_acrfs,
)


def get_model_configs(random_state: int = 42) -> list[dict[str, Any]]:
    """Mendefinisikan 1 baseline (Multinomial Logistic Regression) dan 4 model utama."""
    return [
        {
            "name": "Multinomial Logistic Regression (Baseline)",
            "short_name": "LogReg (Baseline)",
            "is_baseline": True,
            "estimator": LogisticRegression(max_iter=2000, solver="lbfgs", random_state=random_state),
            "param_grid": {
                "clf__C": [0.01, 0.1, 1.0, 10.0, 100.0],
                "clf__class_weight": [None, "balanced"],
            },
        },
        {
            "name": "KNN",
            "short_name": "KNN",
            "is_baseline": False,
            "estimator": KNeighborsClassifier(),
            "param_grid": {
                "clf__n_neighbors": [3, 5, 7, 9, 11, 15],
                "clf__weights": ["uniform", "distance"],
                "clf__metric": ["euclidean", "manhattan"],
            },
        },
        {
            "name": "Gaussian Naive Bayes",
            "short_name": "Gaussian NB",
            "is_baseline": False,
            "estimator": GaussianNB(),
            "param_grid": {
                "clf__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-2, 1e-1],
            },
        },
        {
            "name": "Decision Tree",
            "short_name": "Decision Tree",
            "is_baseline": False,
            "estimator": DecisionTreeClassifier(random_state=random_state),
            "param_grid": {
                "clf__criterion": ["gini", "entropy"],
                "clf__max_depth": [3, 5, 7, 10, None],
                "clf__min_samples_split": [2, 5, 10],
                "clf__min_samples_leaf": [1, 2, 4],
                "clf__class_weight": [None, "balanced"],
            },
        },
        {
            "name": "SVM",
            "short_name": "SVM",
            "is_baseline": False,
            "estimator": SVC(probability=True, random_state=random_state),
            "param_grid": {
                "clf__kernel": ["linear", "rbf"],
                "clf__C": [0.1, 1.0, 10.0, 50.0],
                "clf__gamma": ["scale", "auto"],
                "clf__class_weight": [None, "balanced"],
            },
        },
    ]


def compute_multiclass_brier_and_ece(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    high_risk_class: int = 2,
    n_bins: int = 5,
) -> tuple[float, float, float]:
    """Menghitung Multiclass Brier Score, Brier Score High Risk, dan ECE High Risk."""
    n_samples, n_classes = y_proba.shape
    y_onehot = np.eye(n_classes, dtype=float)[y_true]
    multiclass_brier = float(np.mean(np.sum((y_proba - y_onehot) ** 2, axis=1)))

    y_bin_high = (y_true == high_risk_class).astype(int)
    p_high = y_proba[:, high_risk_class]
    brier_high = float(brier_score_loss(y_bin_high, p_high))

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for idx in range(n_bins):
        low_b, high_b = bins[idx], bins[idx + 1]
        if idx == n_bins - 1:
            mask = (p_high >= low_b) & (p_high <= high_b)
        else:
            mask = (p_high >= low_b) & (p_high < high_b)
        if np.any(mask):
            acc_bin = float(np.mean(y_bin_high[mask]))
            conf_bin = float(np.mean(p_high[mask]))
            ece += (np.sum(mask) / float(n_samples)) * abs(acc_bin - conf_bin)

    return round(multiclass_brier, 4), round(brier_high, 4), round(float(ece), 4)


def compute_multiclass_top_label_ece(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 5,
) -> float:
    """Menghitung Multiclass Expected Calibration Error (top-label confidence vs akurasi)."""
    n_samples = len(y_true)
    confidences = np.max(y_proba, axis=1)
    predictions = np.argmax(y_proba, axis=1)
    accuracies = (predictions == y_true).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for idx in range(n_bins):
        low_b, high_b = bins[idx], bins[idx + 1]
        if idx == n_bins - 1:
            mask = (confidences >= low_b) & (confidences <= high_b)
        else:
            mask = (confidences >= low_b) & (confidences < high_b)
        if np.any(mask):
            acc_bin = float(np.mean(accuracies[mask]))
            conf_bin = float(np.mean(confidences[mask]))
            ece += (np.sum(mask) / float(n_samples)) * abs(acc_bin - conf_bin)
    return round(float(ece), 4)


def apply_hierarchical_thresholds(
    proba: np.ndarray,
    tau_high: float,
    tau_mid: float,
) -> np.ndarray:
    """Menerapkan ambang berjenjang (prioritas High Risk di atas Mid Risk)."""
    preds = np.argmax(proba, axis=1).copy()
    preds[proba[:, 1] >= float(tau_mid)] = 1
    preds[proba[:, 2] >= float(tau_high)] = 2
    return preds


def build_fktp_cost_matrix_grid() -> list[tuple[np.ndarray, dict[str, float]]]:
    """
    Menyusun grid matriks kerugian klinis asimetris FKTP (C[pred_k, true_j]):
    - Cost(Low | High)  in {5.0, 6.0}   (gagal rujuk kasus darurat)
    - Cost(Low | Mid)   in {2.0, 2.5, 3.0} (pasien Mid Risk lolos tanpa ANC ketat)
    - Cost(Mid | High)  in {2.5, 3.0}   (under-triage risiko tinggi ke sedang)
    - Cost(Mid | Low)   = 1.0           (alarm pemantauan ekstra di Puskesmas)
    - Cost(High | Low)  in {2.0, 2.5, 3.0}
    - Cost(High | Mid)  in {1.5, 2.0, 2.5}
    """
    grid: list[tuple[np.ndarray, dict[str, float]]] = []
    for c02 in [5.0, 6.0]:
        for c01 in [2.0, 2.5, 3.0]:
            for c12 in [2.5, 3.0]:
                c10 = 1.0
                for c20 in [2.0, 2.5, 3.0]:
                    for c21 in [1.5, 2.0, 2.5]:
                        cmat = np.array(
                            [
                                [0.0, c01, c02],
                                [c10, 0.0, c12],
                                [c20, c21, 0.0],
                            ],
                            dtype=float,
                        )
                        meta = {
                            "c_low_given_mid": c01,
                            "c_low_given_high": c02,
                            "c_mid_given_low": c10,
                            "c_mid_given_high": c12,
                            "c_high_given_low": c20,
                            "c_high_given_mid": c21,
                        }
                        grid.append((cmat, meta))
    return grid


def select_optimal_cost_matrix_oof(
    oof_proba: np.ndarray,
    y_train_np: np.ndarray,
    cost_grid: list[tuple[np.ndarray, dict[str, float]]] | None = None,
    min_recall_high: float = 0.80,
    target_recall_mid: float = 0.45,
    min_recall_low: float = 0.40,
) -> dict[str, Any]:
    """
    Memilih matriks biaya klinis FKTP optimal secara murni pada probabilitas Out-of-Fold
    (OOF) dari X_train (Zero Data Leakage — tidak pernah mengakses X_test).
    """
    grid = cost_grid if cost_grid is not None else build_fktp_cost_matrix_grid()
    best_t1: tuple[Any, ...] | None = None
    best_t2: tuple[Any, ...] | None = None
    best_t3: tuple[Any, ...] | None = None

    for cmat, meta in grid:
        exp_loss = oof_proba @ cmat.T
        yp = np.argmin(exp_loss, axis=1)
        rec = recall_score(y_train_np, yp, labels=[0, 1, 2], average=None, zero_division=0)
        if rec[2] < min_recall_high:
            continue
        f1m = float(f1_score(y_train_np, yp, average="macro", zero_division=0))
        qwk = float(cohen_kappa_score(y_train_np, yp, weights="quadratic"))

        if rec[1] >= target_recall_mid and rec[0] >= min_recall_low:
            score1 = (f1m, qwk, float(rec[1]), float(rec[2]))
            if best_t1 is None or score1 > best_t1[0]:
                best_t1 = (score1, cmat, meta, yp, f1m, qwk, rec)
        if rec[0] >= min_recall_low:
            score2 = (float(rec[1]), f1m, qwk)
            if best_t2 is None or score2 > best_t2[0]:
                best_t2 = (score2, cmat, meta, yp, f1m, qwk, rec)
        score3 = (float(rec[1]), f1m, qwk)
        if best_t3 is None or score3 > best_t3[0]:
            best_t3 = (score3, cmat, meta, yp, f1m, qwk, rec)

    chosen = best_t1 or best_t2 or best_t3
    if chosen is None:
        fallback_c = np.array([[0.0, 2.5, 6.0], [1.0, 0.0, 3.0], [2.5, 1.5, 0.0]], dtype=float)
        yp = np.argmin(oof_proba @ fallback_c.T, axis=1)
        rec = recall_score(y_train_np, yp, labels=[0, 1, 2], average=None, zero_division=0)
        f1m = float(f1_score(y_train_np, yp, average="macro", zero_division=0))
        qwk = float(cohen_kappa_score(y_train_np, yp, weights="quadratic"))
        return {
            "cost_matrix": fallback_c,
            "cost_meta": {
                "c_low_given_mid": 2.5,
                "c_low_given_high": 6.0,
                "c_mid_given_low": 1.0,
                "c_mid_given_high": 3.0,
                "c_high_given_low": 2.5,
                "c_high_given_mid": 1.5,
            },
            "oof_pred": yp,
            "oof_f1_macro": f1m,
            "oof_qwk": qwk,
            "oof_recall": rec,
            "selection_tier": "fallback_default",
        }

    tier = "level_a_all_constraints" if best_t1 is not None else ("level_b_high_and_low" if best_t2 is not None else "level_c_high_only")
    _, cmat, meta, yp, f1m, qwk, rec = chosen
    return {
        "cost_matrix": cmat,
        "cost_meta": meta,
        "oof_pred": yp,
        "oof_f1_macro": f1m,
        "oof_qwk": qwk,
        "oof_recall": rec,
        "selection_tier": tier,
    }


def compute_binary_triage_metrics_from_cm(cm: np.ndarray | list[list[int]]) -> dict[str, float]:
    """
    Menurunkan metrik Binary Class Triage langsung dari confusion matrix 3x3 [Low, Mid, High]
    tanpa melatih ulang model terpisah:
    - Binary_AtRisk: Low [0] vs Mid+High [1]
    - Binary_HighAlert: Low+Mid [0] vs High [1]
    """
    cm_arr = np.asarray(cm, dtype=float)
    if cm_arr.shape != (3, 3):
        raise ValueError(f"Confusion matrix harus berukuran 3x3, diterima {cm_arr.shape}.")

    total = float(cm_arr.sum())

    def _safe_div(num: float, den: float) -> float:
        return round(float(num / den), 4) if den > 0.0 else 0.0

    tn_ar = float(cm_arr[0, 0])
    fp_ar = float(cm_arr[0, 1] + cm_arr[0, 2])
    fn_ar = float(cm_arr[1, 0] + cm_arr[2, 0])
    tp_ar = float(cm_arr[1, 1] + cm_arr[1, 2] + cm_arr[2, 1] + cm_arr[2, 2])

    tp_hi = float(cm_arr[2, 2])
    fn_hi = float(cm_arr[2, 0] + cm_arr[2, 1])
    fp_hi = float(cm_arr[0, 2] + cm_arr[1, 2])
    tn_hi = float(cm_arr[0, 0] + cm_arr[0, 1] + cm_arr[1, 0] + cm_arr[1, 1])

    return {
        "Bin_AtRisk_Acc": _safe_div(tp_ar + tn_ar, total),
        "Bin_AtRisk_Recall": _safe_div(tp_ar, tp_ar + fn_ar),
        "Bin_AtRisk_Spec": _safe_div(tn_ar, tn_ar + fp_ar),
        "Bin_High_Acc": _safe_div(tp_hi + tn_hi, total),
        "Bin_High_Recall": _safe_div(tp_hi, tp_hi + fn_hi),
        "Bin_High_Spec": _safe_div(tn_hi, tn_hi + fp_hi),
    }


def compute_composite_risk_score(
    probs: list[float] | np.ndarray,
    systolic_bp: float | None = None,
    diastolic_bp: float | None = None,
) -> float | np.ndarray:
    """
    Menghitung skor risiko maternal kontinu (0.0 - 100.0) berbasis probabilitas 3 kelas:
    risk_score = 100.0 * (0.5 * probs[1] + 1.0 * probs[2]).

    Jika parameter tekanan darah diberikan dan memicu Clinical Safety Net PNPK POGI (2016) / KMK RI No. 91/2017
    (SBP >= 140 atau DBP >= 90 mmHg -> min 75.0; hipertensi berat >= 160/110 -> min 85.0),
    skor dinaikkan secara deterministik.
    """
    arr = np.asarray(probs, dtype=float)
    if arr.ndim == 1:
        if arr.shape[0] != 3:
            raise ValueError(f"Vektor probabilitas harus memiliki 3 elemen, diterima {arr.shape}.")
        raw_score = float(np.clip(100.0 * (0.5 * arr[1] + 1.0 * arr[2]), 0.0, 100.0))
        if systolic_bp is not None and diastolic_bp is not None:
            sbp = float(systolic_bp)
            dbp = float(diastolic_bp)
            if sbp >= 160.0 or dbp >= 110.0:
                return max(raw_score, 85.0)
            if sbp >= 140.0 or dbp >= 90.0:
                return max(raw_score, 75.0)
        return raw_score

    if arr.ndim == 2 and arr.shape[1] == 3:
        return np.clip(100.0 * (0.5 * arr[:, 1] + 1.0 * arr[:, 2]), 0.0, 100.0)
    raise ValueError(f"Dimensi probs tidak didukung: {arr.shape}.")


def compute_composite_risk_details(
    probs: list[float] | np.ndarray,
    systolic_bp: float | None = None,
    diastolic_bp: float | None = None,
) -> dict[str, Any]:
    """Menyusun skor risiko 0-100 mentah vs pasca-Safety Net beserta catatan alasan klinis."""
    raw_score = float(compute_composite_risk_score(probs))
    final_score = float(
        compute_composite_risk_score(probs, systolic_bp=systolic_bp, diastolic_bp=diastolic_bp)
    )
    adjusted = final_score > (raw_score + 1e-9)

    if systolic_bp is not None and diastolic_bp is not None:
        sbp = float(systolic_bp)
        dbp = float(diastolic_bp)
        if sbp >= 160.0 or dbp >= 110.0:
            if adjusted:
                note = (
                    f"Skor disesuaikan dari {raw_score:.1f} ke batas minimum keselamatan 85.0/100 "
                    f"karena TD {sbp:.0f}/{dbp:.0f} mmHg memenuhi hipertensi berat (>=160/110 mmHg, PNPK POGI (2016) / KMK RI No. 91/2017)."
                )
            else:
                note = (
                    f"Skor ML terkalibrasi ({raw_score:.1f}/100) sudah melampaui batas minimum 85.0/100 "
                    f"untuk hipertensi berat ({sbp:.0f}/{dbp:.0f} mmHg)."
                )
        elif sbp >= 140.0 or dbp >= 90.0:
            if adjusted:
                note = (
                    f"Skor disesuaikan dari {raw_score:.1f} ke batas minimum keselamatan 75.0/100 "
                    f"karena TD {sbp:.0f}/{dbp:.0f} mmHg memenuhi ambang hipertensi kehamilan (>=140/90 mmHg, PNPK POGI (2016) / KMK RI No. 91/2017)."
                )
            else:
                note = (
                    f"Skor ML terkalibrasi ({raw_score:.1f}/100) sudah melampaui batas minimum 75.0/100 "
                    f"untuk ambang hipertensi kehamilan ({sbp:.0f}/{dbp:.0f} mmHg)."
                )
        else:
            note = (
                "Skor murni dihitung dari probabilitas terkalibrasi model: "
                "100 * (0.5 * P[Mid] + 1.0 * P[High]); tidak ada penyesuaian Safety Net."
            )
    else:
        note = "Skor murni dihitung dari probabilitas terkalibrasi model: 100 * (0.5 * P[Mid] + 1.0 * P[High])."

    return {
        "raw_risk_score": round(raw_score, 2),
        "final_risk_score": round(final_score, 2),
        "score_adjusted_by_safety_net": adjusted,
        "score_adjustment_note": note,
    }


def _evaluate_predictions(
    y_true_np: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> dict[str, Any]:
    """Menghitung seluruh metrik klasifikasi 3-kelas, QWK, Binary Triage, dan kalibrasi."""
    test_acc = float(accuracy_score(y_true_np, y_pred))
    test_f1_macro = float(f1_score(y_true_np, y_pred, average="macro", zero_division=0))
    qwk = float(cohen_kappa_score(y_true_np, y_pred, weights="quadratic"))
    recall_per = recall_score(y_true_np, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    precision_per = precision_score(y_true_np, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    f1_per = f1_score(y_true_np, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    macro_roc_auc = float(roc_auc_score(y_true_np, y_proba, multi_class="ovr", average="macro"))
    mc_brier, high_brier, ece_high = compute_multiclass_brier_and_ece(
        y_true_np, y_proba, high_risk_class=2, n_bins=5
    )
    mc_ece = compute_multiclass_top_label_ece(y_true_np, y_proba, n_bins=5)
    cm = confusion_matrix(y_true_np, y_pred, labels=[0, 1, 2])
    bin_metrics = compute_binary_triage_metrics_from_cm(cm)
    return {
        "test_acc": round(test_acc, 4),
        "test_f1_macro": round(test_f1_macro, 4),
        "qwk": round(qwk, 4),
        "recall_low": round(float(recall_per[0]), 4),
        "recall_mid": round(float(recall_per[1]), 4),
        "precision_mid": round(float(precision_per[1]), 4),
        "f1_mid": round(float(f1_per[1]), 4),
        "recall_high": round(float(recall_per[2]), 4),
        "precision_high": round(float(precision_per[2]), 4),
        "f1_high": round(float(f1_per[2]), 4),
        "macro_roc_auc": round(macro_roc_auc, 4),
        "mc_brier": mc_brier,
        "mc_ece": mc_ece,
        "high_brier": high_brier,
        "ece_high": ece_high,
        "bin_atrisk_acc": bin_metrics["Bin_AtRisk_Acc"],
        "bin_atrisk_recall": bin_metrics["Bin_AtRisk_Recall"],
        "bin_atrisk_spec": bin_metrics["Bin_AtRisk_Spec"],
        "bin_high_acc": bin_metrics["Bin_High_Acc"],
        "bin_high_recall": bin_metrics["Bin_High_Recall"],
        "bin_high_spec": bin_metrics["Bin_High_Spec"],
        "cm": cm,
    }


def _summarize_oof(
    y_tr_np: np.ndarray,
    oof_proba: np.ndarray,
    oof_pred: np.ndarray,
    cv: StratifiedKFold,
    X_train_sc: pd.DataFrame,
) -> dict[str, Any]:
    oof_rec = recall_score(y_tr_np, oof_pred, labels=[0, 1, 2], average=None, zero_division=0)
    oof_f1 = float(f1_score(y_tr_np, oof_pred, average="macro", zero_division=0))
    oof_qwk = float(cohen_kappa_score(y_tr_np, oof_pred, weights="quadratic"))
    oof_mc_brier, _, oof_ece_high = compute_multiclass_brier_and_ece(
        y_tr_np, oof_proba, high_risk_class=2, n_bins=5
    )
    oof_mc_ece = compute_multiclass_top_label_ece(y_tr_np, oof_proba, n_bins=5)
    oof_cm = confusion_matrix(y_tr_np, oof_pred, labels=[0, 1, 2])
    oof_bin = compute_binary_triage_metrics_from_cm(oof_cm)
    fold_f1s = [
        float(f1_score(y_tr_np[val_idx], oof_pred[val_idx], average="macro", zero_division=0))
        for _, val_idx in cv.split(X_train_sc, y_tr_np)
    ]
    return {
        "oof_f1_macro": round(oof_f1, 4),
        "oof_f1_std": round(float(np.std(fold_f1s)), 4),
        "oof_qwk": round(oof_qwk, 4),
        "oof_recall_low": round(float(oof_rec[0]), 4),
        "oof_recall_mid": round(float(oof_rec[1]), 4),
        "oof_recall_high": round(float(oof_rec[2]), 4),
        "oof_mc_brier": oof_mc_brier,
        "oof_mc_ece": oof_mc_ece,
        "oof_ece_high": oof_ece_high,
        "oof_bin_atrisk_recall": oof_bin["Bin_AtRisk_Recall"],
        "oof_bin_high_recall": oof_bin["Bin_High_Recall"],
    }


def _make_calibrated_svm(
    C: float = 1.0,
    class_weight: dict[int, float] | None = None,
    method: str = "sigmoid",
    random_state: int = 42,
) -> CalibratedClassifierCV:
    return CalibratedClassifierCV(
        SVC(
            kernel="rbf",
            C=C,
            gamma="scale",
            class_weight=class_weight,
            random_state=random_state,
        ),
        method=method,
        cv=5,
        ensemble=True,
    )


def tune_mid_risk_oof(
    X_train_sc: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Mengeksekusi Strategi A, B, C, dan D mitigasi Mid-Risk Collapse serta kalibrasi
    Sigmoid vs Isotonic secara ketat di dalam Stratified 5-Fold CV pada X_train
    (Zero Data Leakage — tidak pernah menyentuh X_test).
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    y_tr_np = y_train.to_numpy(dtype=int)
    cost_grid = build_fktp_cost_matrix_grid()

    def _build_base_clf(variant_id: str) -> Any:
        if variant_id == "standard_default":
            return SVC(kernel="rbf", C=1.0, gamma="scale", class_weight=None, probability=True, random_state=random_state)
        if variant_id == "cal_sigmoid":
            return _make_calibrated_svm(C=1.0, class_weight=None, method="sigmoid", random_state=random_state)
        if variant_id == "cal_isotonic":
            return _make_calibrated_svm(C=1.0, class_weight=None, method="isotonic", random_state=random_state)
        if variant_id == "cal_c3_sigmoid":
            return _make_calibrated_svm(C=3.0, class_weight=None, method="sigmoid", random_state=random_state)
        if variant_id == "strat_a_ord_sigmoid":
            return FrankHallOrdinalClassifier(
                base_estimator_ge1=SVC(kernel="rbf", C=1.0, gamma="scale", random_state=random_state),
                base_estimator_ge2=SVC(kernel="rbf", C=1.0, gamma="scale", random_state=random_state),
                calibration_method="sigmoid",
                cv=5,
                random_state=random_state,
            )
        if variant_id == "strat_a_ord_isotonic":
            return FrankHallOrdinalClassifier(
                base_estimator_ge1=SVC(kernel="rbf", C=1.0, gamma="scale", random_state=random_state),
                base_estimator_ge2=SVC(kernel="rbf", C=1.0, gamma="scale", random_state=random_state),
                calibration_method="isotonic",
                cv=5,
                random_state=random_state,
            )
        if variant_id == "strat_c_smote_svm_sigmoid":
            return FoldScopedSMOTEClassifier(
                estimator=_make_calibrated_svm(C=1.0, class_weight=None, method="sigmoid", random_state=random_state),
                target_class=1,
                sampling_ratio=0.85,
                k_neighbors=5,
                kind="regular",
                random_state=random_state,
            )
        if variant_id == "strat_c_smote_svm_isotonic":
            return FoldScopedSMOTEClassifier(
                estimator=_make_calibrated_svm(C=1.0, class_weight=None, method="isotonic", random_state=random_state),
                target_class=1,
                sampling_ratio=0.85,
                k_neighbors=5,
                kind="regular",
                random_state=random_state,
            )
        if variant_id == "strat_c_bordersmote_svm_sigmoid":
            return FoldScopedSMOTEClassifier(
                estimator=_make_calibrated_svm(C=1.0, class_weight=None, method="sigmoid", random_state=random_state),
                target_class=1,
                sampling_ratio=0.85,
                k_neighbors=5,
                kind="borderline",
                random_state=random_state,
            )
        if variant_id == "strat_c_smote_dt_sigmoid":
            return FoldScopedSMOTEClassifier(
                estimator=CalibratedClassifierCV(
                    DecisionTreeClassifier(criterion="entropy", max_depth=5, min_samples_leaf=2, random_state=random_state),
                    method="sigmoid",
                    cv=5,
                    ensemble=True,
                ),
                target_class=1,
                sampling_ratio=0.85,
                k_neighbors=5,
                kind="regular",
                random_state=random_state,
            )
        if variant_id == "strat_d_cw20_18_sigmoid":
            return _make_calibrated_svm(C=1.0, class_weight={0: 1.0, 1: 2.0, 2: 1.8}, method="sigmoid", random_state=random_state)
        if variant_id == "strat_d_cw20_18_isotonic":
            return _make_calibrated_svm(C=1.0, class_weight={0: 1.0, 1: 2.0, 2: 1.8}, method="isotonic", random_state=random_state)
        if variant_id == "strat_d_cw25_20_sigmoid":
            return _make_calibrated_svm(C=1.0, class_weight={0: 1.0, 1: 2.5, 2: 2.0}, method="sigmoid", random_state=random_state)
        if variant_id == "strat_d_cw25_20_isotonic":
            return _make_calibrated_svm(C=1.0, class_weight={0: 1.0, 1: 2.5, 2: 2.0}, method="isotonic", random_state=random_state)
        if variant_id == "strat_d_cw30_22_sigmoid":
            return _make_calibrated_svm(C=1.0, class_weight={0: 1.0, 1: 3.0, 2: 2.2}, method="sigmoid", random_state=random_state)
        if variant_id == "strat_d_cw30_22_isotonic":
            return _make_calibrated_svm(C=1.0, class_weight={0: 1.0, 1: 3.0, 2: 2.2}, method="isotonic", random_state=random_state)
        if variant_id == "strat_d_cw20_18_c3_isotonic":
            return _make_calibrated_svm(C=3.0, class_weight={0: 1.0, 1: 2.0, 2: 1.8}, method="isotonic", random_state=random_state)
        if variant_id == "strat_d_cw25_20_c3_isotonic":
            return _make_calibrated_svm(C=3.0, class_weight={0: 1.0, 1: 2.5, 2: 2.0}, method="isotonic", random_state=random_state)
        raise ValueError(f"variant_id tidak dikenal: {variant_id}")

    base_specs: list[dict[str, Any]] = [
        {
            "variant_id": "standard_default",
            "strategy_group": "Baseline",
            "algorithm": "SVM (RBF Standard Default)",
            "params": {"clf__kernel": "rbf", "clf__C": 1.0, "clf__gamma": "scale", "clf__class_weight": None},
        },
        {
            "variant_id": "cal_sigmoid",
            "strategy_group": "Calibration",
            "algorithm": "SVM + CalibratedClassifierCV (Sigmoid)",
            "params": {"clf__kernel": "rbf", "clf__C": 1.0, "calibration_method": "sigmoid", "cv": 5},
        },
        {
            "variant_id": "cal_isotonic",
            "strategy_group": "Calibration",
            "algorithm": "SVM + CalibratedClassifierCV (Isotonic)",
            "params": {"clf__kernel": "rbf", "clf__C": 1.0, "calibration_method": "isotonic", "cv": 5},
        },
        {
            "variant_id": "cal_c3_sigmoid",
            "strategy_group": "Calibration",
            "algorithm": "SVM (C=3.0) + CalibratedClassifierCV (Sigmoid)",
            "params": {"clf__kernel": "rbf", "clf__C": 3.0, "calibration_method": "sigmoid", "cv": 5},
        },
        {
            "variant_id": "strat_a_ord_sigmoid",
            "strategy_group": "Strategy_A_Ordinal",
            "algorithm": "Ordinal SVM Frank-Hall + Sigmoid",
            "params": {"ordinal": "Frank-Hall", "clf__C": 1.0, "calibration_method": "sigmoid", "cv": 5},
        },
        {
            "variant_id": "strat_a_ord_isotonic",
            "strategy_group": "Strategy_A_Ordinal",
            "algorithm": "Ordinal SVM Frank-Hall + Isotonic",
            "params": {"ordinal": "Frank-Hall", "clf__C": 1.0, "calibration_method": "isotonic", "cv": 5},
        },
        {
            "variant_id": "strat_c_smote_svm_sigmoid",
            "strategy_group": "Strategy_C_SMOTE",
            "algorithm": "Fold-SMOTE (k=5, r=0.85) + SVM Sigmoid",
            "params": {"smote_kind": "regular", "sampling_ratio": 0.85, "k_neighbors": 5, "clf__C": 1.0, "calibration_method": "sigmoid"},
        },
        {
            "variant_id": "strat_c_smote_svm_isotonic",
            "strategy_group": "Strategy_C_SMOTE",
            "algorithm": "Fold-SMOTE (k=5, r=0.85) + SVM Isotonic",
            "params": {"smote_kind": "regular", "sampling_ratio": 0.85, "k_neighbors": 5, "clf__C": 1.0, "calibration_method": "isotonic"},
        },
        {
            "variant_id": "strat_c_bordersmote_svm_sigmoid",
            "strategy_group": "Strategy_C_SMOTE",
            "algorithm": "Fold-BorderlineSMOTE (k=5, r=0.85) + SVM Sigmoid",
            "params": {"smote_kind": "borderline", "sampling_ratio": 0.85, "k_neighbors": 5, "clf__C": 1.0, "calibration_method": "sigmoid"},
        },
        {
            "variant_id": "strat_c_smote_dt_sigmoid",
            "strategy_group": "Strategy_C_SMOTE",
            "algorithm": "Fold-SMOTE (k=5, r=0.85) + DecisionTree Sigmoid",
            "params": {"smote_kind": "regular", "sampling_ratio": 0.85, "k_neighbors": 5, "max_depth": 5, "criterion": "entropy", "calibration_method": "sigmoid"},
        },
        {
            "variant_id": "strat_d_cw20_18_sigmoid",
            "strategy_group": "Strategy_D_ClassWeight",
            "algorithm": "SVM (CW 1:2.0:1.8) + Sigmoid",
            "params": {"clf__C": 1.0, "clf__class_weight": {"0": 1.0, "1": 2.0, "2": 1.8}, "calibration_method": "sigmoid"},
        },
        {
            "variant_id": "strat_d_cw20_18_isotonic",
            "strategy_group": "Strategy_D_ClassWeight",
            "algorithm": "SVM (CW 1:2.0:1.8) + Isotonic",
            "params": {"clf__C": 1.0, "clf__class_weight": {"0": 1.0, "1": 2.0, "2": 1.8}, "calibration_method": "isotonic"},
        },
        {
            "variant_id": "strat_d_cw25_20_sigmoid",
            "strategy_group": "Strategy_D_ClassWeight",
            "algorithm": "SVM (CW 1:2.5:2.0) + Sigmoid",
            "params": {"clf__C": 1.0, "clf__class_weight": {"0": 1.0, "1": 2.5, "2": 2.0}, "calibration_method": "sigmoid"},
        },
        {
            "variant_id": "strat_d_cw25_20_isotonic",
            "strategy_group": "Strategy_D_ClassWeight",
            "algorithm": "SVM (CW 1:2.5:2.0) + Isotonic",
            "params": {"clf__C": 1.0, "clf__class_weight": {"0": 1.0, "1": 2.5, "2": 2.0}, "calibration_method": "isotonic"},
        },
        {
            "variant_id": "strat_d_cw30_22_sigmoid",
            "strategy_group": "Strategy_D_ClassWeight",
            "algorithm": "SVM (CW 1:3.0:2.2) + Sigmoid",
            "params": {"clf__C": 1.0, "clf__class_weight": {"0": 1.0, "1": 3.0, "2": 2.2}, "calibration_method": "sigmoid"},
        },
        {
            "variant_id": "strat_d_cw30_22_isotonic",
            "strategy_group": "Strategy_D_ClassWeight",
            "algorithm": "SVM (CW 1:3.0:2.2) + Isotonic",
            "params": {"clf__C": 1.0, "clf__class_weight": {"0": 1.0, "1": 3.0, "2": 2.2}, "calibration_method": "isotonic"},
        },
        {
            "variant_id": "strat_d_cw20_18_c3_isotonic",
            "strategy_group": "Strategy_D_ClassWeight",
            "algorithm": "SVM (CW 1:2.0:1.8, C=3.0) + Isotonic",
            "params": {"clf__C": 3.0, "clf__class_weight": {"0": 1.0, "1": 2.0, "2": 1.8}, "calibration_method": "isotonic"},
        },
        {
            "variant_id": "strat_d_cw25_20_c3_isotonic",
            "strategy_group": "Strategy_D_ClassWeight",
            "algorithm": "SVM (CW 1:2.5:2.0, C=3.0) + Isotonic",
            "params": {"clf__C": 3.0, "clf__class_weight": {"0": 1.0, "1": 2.5, "2": 2.0}, "calibration_method": "isotonic"},
        },
    ]

    evaluated_variants: list[dict[str, Any]] = []
    oof_cache: dict[str, np.ndarray] = {}
    params_cache: dict[str, dict[str, Any]] = {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # 1. Fit & OOF seluruh model dasar (Baseline, Calibration, Strategi A, C, D)
        for spec in base_specs:
            vid = spec["variant_id"]
            t0 = time.perf_counter()
            pipe = Pipeline([("scaler", StandardScaler()), ("clf", _build_base_clf(vid))])
            oof_proba = cross_val_predict(pipe, X_train_sc, y_tr_np, cv=cv, method="predict_proba")
            oof_pred = np.argmax(oof_proba, axis=1)
            oof_sum = _summarize_oof(y_tr_np, oof_proba, oof_pred, cv, X_train_sc)
            pipe.fit(X_train_sc, y_tr_np)
            elapsed = time.perf_counter() - t0

            oof_cache[vid] = oof_proba.copy()
            params_cache[vid] = dict(spec["params"])

            evaluated_variants.append(
                {
                    "variant_id": vid,
                    "strategy_group": spec["strategy_group"],
                    "algorithm": spec["algorithm"],
                    "decision_rule": "argmax",
                    "pipeline": pipe,
                    **oof_sum,
                    "params": dict(spec["params"]),
                    "elapsed_sec": round(elapsed, 4),
                }
            )

        # 2. Referensi v3.1: OOF Threshold Tuning pada SVM + Isotonic
        oof_iso = oof_cache["cal_isotonic"]
        tau_high_grid = np.linspace(0.24, 0.34, 11)
        tau_mid_grid = np.linspace(0.18, 0.40, 23)
        threshold_specs = [
            {
                "variant_id": "oof_balanced",
                "algorithm": "SVM + Isotonic + OOF Threshold (Balanced) [v3.1]",
                "min_low": 0.82,
                "min_high": 0.80,
                "w_f1": 1.0,
                "w_mid": 0.25,
            },
            {
                "variant_id": "oof_midsens",
                "algorithm": "SVM + Isotonic + OOF Threshold (Mid-Sensitivity) [v3.1]",
                "min_low": 0.60,
                "min_high": 0.80,
                "w_f1": 0.60,
                "w_mid": 0.40,
            },
        ]
        for tspec in threshold_specs:
            t0 = time.perf_counter()
            best_obj = -1.0
            best_tau_h, best_tau_m = 0.30, 0.27
            best_oof_pred = np.argmax(oof_iso, axis=1)
            for tau_h in tau_high_grid:
                for tau_m in tau_mid_grid:
                    oof_p = apply_hierarchical_thresholds(oof_iso, float(tau_h), float(tau_m))
                    rec = recall_score(y_tr_np, oof_p, labels=[0, 1, 2], average=None, zero_division=0)
                    f1m = float(f1_score(y_tr_np, oof_p, average="macro", zero_division=0))
                    if rec[2] >= tspec["min_high"] and rec[0] >= tspec["min_low"]:
                        obj = tspec["w_f1"] * f1m + tspec["w_mid"] * float(rec[1])
                        if obj > best_obj:
                            best_obj = obj
                            best_tau_h = round(float(tau_h), 4)
                            best_tau_m = round(float(tau_m), 4)
                            best_oof_pred = oof_p

            oof_sum = _summarize_oof(y_tr_np, oof_iso, best_oof_pred, cv, X_train_sc)
            pipe_th = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        OOFThresholdClassifier(
                            estimator=_build_base_clf("cal_isotonic"),
                            tau_high=best_tau_h,
                            tau_mid=best_tau_m,
                        ),
                    ),
                ]
            )
            pipe_th.fit(X_train_sc, y_tr_np)
            elapsed = time.perf_counter() - t0

            evaluated_variants.append(
                {
                    "variant_id": tspec["variant_id"],
                    "strategy_group": "Baseline_v31_OOF_Threshold",
                    "algorithm": tspec["algorithm"],
                    "decision_rule": f"oof_threshold(tau_high={best_tau_h:.2f}, tau_mid={best_tau_m:.2f})",
                    "pipeline": pipe_th,
                    **oof_sum,
                    "tau_high": best_tau_h,
                    "tau_mid": best_tau_m,
                    "params": {
                        "clf__kernel": "rbf",
                        "clf__C": 1.0,
                        "clf__class_weight": None,
                        "calibration_method": "isotonic",
                        "cv": 5,
                        "tau_high": best_tau_h,
                        "tau_mid": best_tau_m,
                    },
                    "elapsed_sec": round(elapsed, 4),
                }
            )

        # 3. Strategi B & Hibrida (A+B, C+B, D+B): Cost-Sensitive Bayes Decision Rule (OOF-Only)
        cost_specs = [
            {
                "variant_id": "strat_ab_ord_sigmoid_cost",
                "base_id": "strat_a_ord_sigmoid",
                "strategy_group": "Strategy_AB_Ordinal_CostBayes",
                "algorithm": "Ordinal SVM Frank-Hall + Sigmoid + Cost-Bayes OOF",
            },
            {
                "variant_id": "strat_ab_ord_isotonic_cost",
                "base_id": "strat_a_ord_isotonic",
                "strategy_group": "Strategy_AB_Ordinal_CostBayes",
                "algorithm": "Ordinal SVM Frank-Hall + Isotonic + Cost-Bayes OOF",
            },
            {
                "variant_id": "strat_b_svm_c1_sigmoid_cost",
                "base_id": "cal_sigmoid",
                "strategy_group": "Strategy_B_CostBayes",
                "algorithm": "SVM (C=1.0) + Sigmoid + Cost-Bayes OOF",
            },
            {
                "variant_id": "strat_b_svm_c3_sigmoid_cost",
                "base_id": "cal_c3_sigmoid",
                "strategy_group": "Strategy_B_CostBayes",
                "algorithm": "SVM (C=3.0) + Sigmoid + Cost-Bayes OOF",
            },
            {
                "variant_id": "strat_b_svm_c1_isotonic_cost",
                "base_id": "cal_isotonic",
                "strategy_group": "Strategy_B_CostBayes",
                "algorithm": "SVM (C=1.0) + Isotonic + Cost-Bayes OOF",
            },
            {
                "variant_id": "strat_cb_smote_svm_sigmoid_cost",
                "base_id": "strat_c_smote_svm_sigmoid",
                "strategy_group": "Strategy_CB_SMOTE_CostBayes",
                "algorithm": "Fold-SMOTE (k=5, r=0.85) + SVM Sigmoid + Cost-Bayes OOF",
            },
            {
                "variant_id": "strat_db_cw20_18_sigmoid_cost",
                "base_id": "strat_d_cw20_18_sigmoid",
                "strategy_group": "Strategy_DB_CW_CostBayes",
                "algorithm": "SVM (CW 1:2.0:1.8) + Sigmoid + Cost-Bayes OOF",
            },
            {
                "variant_id": "strat_db_cw25_20_sigmoid_cost",
                "base_id": "strat_d_cw25_20_sigmoid",
                "strategy_group": "Strategy_DB_CW_CostBayes",
                "algorithm": "SVM (CW 1:2.5:2.0) + Sigmoid + Cost-Bayes OOF",
            },
            {
                "variant_id": "strat_db_cw20_18_c3_isotonic_cost",
                "base_id": "strat_d_cw20_18_c3_isotonic",
                "strategy_group": "Strategy_DB_CW_CostBayes",
                "algorithm": "SVM (CW 1:2.0:1.8, C=3.0) + Isotonic + Cost-Bayes OOF",
            },
            {
                "variant_id": "strat_db_cw25_20_c3_isotonic_cost",
                "base_id": "strat_d_cw25_20_c3_isotonic",
                "strategy_group": "Strategy_DB_CW_CostBayes",
                "algorithm": "SVM (CW 1:2.5:2.0, C=3.0) + Isotonic + Cost-Bayes OOF",
            },
        ]

        for cspec in cost_specs:
            t0 = time.perf_counter()
            base_id = cspec["base_id"]
            oof_src = oof_cache[base_id]
            sel = select_optimal_cost_matrix_oof(
                oof_src,
                y_tr_np,
                cost_grid=cost_grid,
                min_recall_high=0.80,
                target_recall_mid=0.45,
                min_recall_low=0.40,
            )
            cmat = sel["cost_matrix"]
            cmeta = sel["cost_meta"]
            oof_sum = _summarize_oof(y_tr_np, oof_src, sel["oof_pred"], cv, X_train_sc)

            pipe_cb = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        CostSensitiveBayesClassifier(
                            estimator=_build_base_clf(base_id),
                            cost_matrix=cmat,
                        ),
                    ),
                ]
            )
            pipe_cb.fit(X_train_sc, y_tr_np)
            elapsed = time.perf_counter() - t0

            rule_str = (
                f"cost_bayes(L|M={cmeta['c_low_given_mid']:.1f}, L|H={cmeta['c_low_given_high']:.1f}, "
                f"M|H={cmeta['c_mid_given_high']:.1f}, H|L={cmeta['c_high_given_low']:.1f}, "
                f"H|M={cmeta['c_high_given_mid']:.1f})"
            )
            params_full = {
                **params_cache[base_id],
                "cost_matrix": cmat.tolist(),
                "cost_meta": cmeta,
                "oof_selection_tier": sel["selection_tier"],
            }
            evaluated_variants.append(
                {
                    "variant_id": cspec["variant_id"],
                    "strategy_group": cspec["strategy_group"],
                    "algorithm": cspec["algorithm"],
                    "decision_rule": rule_str,
                    "pipeline": pipe_cb,
                    **oof_sum,
                    "cost_matrix": cmat.tolist(),
                    "oof_selection_tier": sel["selection_tier"],
                    "params": params_full,
                    "elapsed_sec": round(elapsed, 4),
                }
            )

    return {"variants": evaluated_variants}


def compute_knn_label_disagreement(
    X_ref: np.ndarray,
    y_ref: np.ndarray,
    X_query: np.ndarray,
    y_query: np.ndarray,
    k: int = 5,
    exclude_self: bool = False,
) -> list[dict[str, Any]]:
    """
    Mengukur tingkat ketidaksepakatan label k-Nearest Neighbor (k=5) pada ruang fitur
    terstandarisasi untuk mengkuantifikasi irreducible feature overlap kelas Mid Risk.
    """
    scaler = StandardScaler().fit(X_ref)
    X_ref_s = scaler.transform(X_ref)
    X_qry_s = scaler.transform(X_query)
    n_fetch = k + 1 if exclude_self else k
    nn = NearestNeighbors(n_neighbors=n_fetch).fit(X_ref_s)
    _, idxs = nn.kneighbors(X_qry_s)
    nb_idxs = idxs[:, 1:] if exclude_self else idxs
    nb_labels = y_ref[nb_idxs]

    summary: list[dict[str, Any]] = []
    for cls_idx in [0, 1, 2]:
        mask = y_query == cls_idx
        nl = nb_labels[mask]
        n_cls = int(np.sum(mask))
        mean_disagree = float(np.mean(np.mean(nl != cls_idx, axis=1))) * 100.0
        maj_not_self = float(np.mean([int(np.bincount(row, minlength=3).argmax()) != cls_idx for row in nl])) * 100.0
        maj_low = float(np.mean(np.sum(nl == 0, axis=1) >= ((k // 2) + 1))) * 100.0
        maj_low_cnt = int(np.sum(np.sum(nl == 0, axis=1) >= ((k // 2) + 1)))
        maj_high = float(np.mean(np.sum(nl == 2, axis=1) >= ((k // 2) + 1))) * 100.0
        summary.append(
            {
                "class_name": INV_LABEL_MAP[cls_idx],
                "n": n_cls,
                "mean_disagree_pct": round(mean_disagree, 1),
                "maj_other_pct": round(maj_not_self, 1),
                "maj_low_pct": round(maj_low, 1),
                "maj_low_count": maj_low_cnt,
                "maj_high_pct": round(maj_high, 1),
            }
        )
    return summary


def generate_mid_risk_error_analysis_report(
    X_train_full: pd.DataFrame,
    X_test_full: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    tuning_df: pd.DataFrame,
    row_baseline: dict[str, Any],
    row_v31: dict[str, Any],
    row_p0: dict[str, Any],
    output_path: Path,
) -> dict[str, Any]:
    """Menyusun laporan ilmiah reports/mid_risk_error_analysis.md dengan bukti empiris."""
    y_tr_np = y_train.to_numpy(dtype=int)
    y_te_np = y_test.to_numpy(dtype=int)
    X_tr_s2 = X_train_full[PRUNED_S2_FEATURES].copy()
    X_te_s2 = X_test_full[PRUNED_S2_FEATURES].copy()

    # 1. Statistik deskriptif & persentase Mid Risk dalam IQR Low Risk
    desc_rows: list[str] = []
    for col in PRUNED_S2_FEATURES:
        vals_str: list[str] = []
        low_q25, low_q75 = X_tr_s2.loc[y_tr_np == 0, col].quantile([0.25, 0.75])
        mid_series = X_tr_s2.loc[y_tr_np == 1, col]
        overlap_pct = float(np.mean((mid_series >= low_q25) & (mid_series <= low_q75))) * 100.0
        for cls_idx in [0, 1, 2]:
            s = X_tr_s2.loc[y_tr_np == cls_idx, col]
            q25, med, q75 = s.quantile([0.25, 0.50, 0.75])
            vals_str.append(f"`{med:.2f}` (`{q25:.2f}–{q75:.2f}`)")
        desc_rows.append(
            f"| `{col}` | {vals_str[0]} | {vals_str[1]} | {vals_str[2]} | **{overlap_pct:.1f}%** |"
        )

    # 2. k=5 NN Label Disagreement (Train & Test terhadap referensi Train)
    nn_train = compute_knn_label_disagreement(
        X_tr_s2.to_numpy(dtype=float), y_tr_np,
        X_tr_s2.to_numpy(dtype=float), y_tr_np,
        k=5, exclude_self=True,
    )
    nn_test = compute_knn_label_disagreement(
        X_tr_s2.to_numpy(dtype=float), y_tr_np,
        X_te_s2.to_numpy(dtype=float), y_te_np,
        k=5, exclude_self=False,
    )

    nn_train_rows = [
        f"| **{r['class_name']}** | `{r['n']}` | `{r['mean_disagree_pct']:.1f}%` | **{r['maj_other_pct']:.1f}%** | `{r['maj_low_pct']:.1f}%` (`{r['maj_low_count']}/{r['n']}`) | `{r['maj_high_pct']:.1f}%` |"
        for r in nn_train
    ]
    nn_test_rows = [
        f"| **{r['class_name']}** | `{r['n']}` | `{r['mean_disagree_pct']:.1f}%` | **{r['maj_other_pct']:.1f}%** | `{r['maj_low_pct']:.1f}%` (`{r['maj_low_count']}/{r['n']}`) | `{r['maj_high_pct']:.1f}%` |"
        for r in nn_test
    ]

    # 3. Ringkasan Strategi A–D pada S2_Pruned_MAP_6Fitur
    s2_df = tuning_df[tuning_df["Scenario"] == "S2_Pruned_MAP_6Fitur"].copy()
    strat_rows: list[str] = []
    for _, r in s2_df.iterrows():
        strat_rows.append(
            f"| `{r['Strategy_Group']}` | {r['Algorithm']} | `{r['CV_F1_Macro']:.4f}` | `{r['CV_Recall_Mid_Risk']*100:.1f}%` | "
            f"`{r['CV_Recall_High_Risk']*100:.1f}%` | `{r['CV_QWK']:.4f}` | `{r['CV_Multiclass_ECE']:.4f}` | "
            f"`{r['Test_F1_Macro']:.4f}` | `{r['Recall_Mid_Risk']*100:.1f}%` | `{r['Recall_High_Risk']*100:.1f}%` | `{r['Test_QWK']:.4f}` |"
        )

    mid_tr = nn_train[1]
    mid_te = nn_test[1]

    md_lines = [
        "# Audit Kuantitatif *Irreducible Feature Overlap* & *Error Analysis* Kelas *Mid Risk* (Bab IV)",
        "",
        "**Proyek:** MATERNA-AI (Kelompok Studi A11.4507 — Fakultas Ilmu Komputer / Fakultas Teknologi Cerdas, Universitas Dian Nuswantoro)  ",
        "**Tim Peneliti:** 1. M. Jottie Ramadhan Putu Sigit (`A11.2024.16048`) · 2. Nayyara Rauf Ghani Al Khayri (`A11.2024.16055`) · 3. Yola Enova Sabilla (`A11.2024.16049`) · 4. Najwa Handaria Suparna (`A11.2024.16039`)  ",
        f"**Dataset Tunggal Autentik:** {UCI_CITATION} (`451` unik bersih: `Train = 360`, `Test = 91`)  ",
        "**Ruang Fitur Utama:** `S2_Pruned_MAP_6Fitur` (`Age`, `BS`, `BodyTemp`, `HeartRate`, `MAP`, `PulsePressure`; `VIF <= 1.3048`)  ",
        "**Protokol Anti-Kebocoran:** Kapoor & Narayanan (2023), *Patterns*, DOI: `10.1016/j.patter.2023.100804`",
        "",
        "---",
        "",
        "## 1. Perbandingan Distribusi Fitur `Low Risk` vs `Mid Risk` vs `High Risk` (`X_train`, n = 360)",
        "",
        "Tabel berikut memperlihatkan tumpang-tindih fisiologis (*feature overlap*) antar-strata risiko maternal pada 6 fitur hemodinamik dan tanda vital dasar UCI:",
        "",
        "| Fitur (`S2`) | `Low Risk` (n=186) Median (`IQR`) | `Mid Risk` (n=85) Median (`IQR`) | `High Risk` (n=89) Median (`IQR`) | `% Mid Risk` di dalam `IQR Low Risk` |",
        "| :--- | :---: | :---: | :---: | :---: |",
        *desc_rows,
        "",
        "> **Temuan Kunci:** Median `MAP` pada `Low Risk` (`90.00 mmHg`) **identik** dengan `Mid Risk` (`90.00 mmHg`), dan median `BS` pada `Mid Risk` (`7.00 mmol/L`) bahkan sedikit di bawah `Low Risk` (`7.20 mmol/L`). Tanpa variabel riwayat klinis dan laboratorium maternal, pemisahan tegas `Low Risk` vs `Mid Risk` secara linier maupun batas tajam menghadapi batas *irreducible overlap*.",
        "",
        "---",
        "",
        "## 2. Analisis *k-Nearest Neighbor Label Disagreement* (`k = 5`, Ruang Fitur Terstandarisasi)",
        "",
        "Pengukuran ketidaksepakatan label (*Label Disagreement*) pada `k = 5` tetangga terdekat (ruang `StandardScaler` di-*fit* murni pada `X_train`) membuktikan seberapa besar tumpang-tindih lokal kelas *Mid Risk*:",
        "",
        "### 2.1. Data Latih (`X_train`, n = 360, *Leave-One-Out*)",
        "",
        "| Kelas Aktual | n | Rata-rata Tetangga Beda Label | Mayoritas Tetangga Bukan Kelasnya | Dikelilingi Mayoritas `Low Risk` (>=3/5) | Dikelilingi Mayoritas `High Risk` (>=3/5) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        *nn_train_rows,
        "",
        "### 2.2. Data Uji Independen (`X_test`, n = 91 terhadap Referensi `X_train`)",
        "",
        "| Kelas Aktual | n | Rata-rata Tetangga Beda Label | Mayoritas Tetangga Bukan Kelasnya | Dikelilingi Mayoritas `Low Risk` (>=3/5) | Dikelilingi Mayoritas `High Risk` (>=3/5) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        *nn_test_rows,
        "",
        f"Secara kuantitatif, pada **`X_train`**, **`{mid_tr['maj_other_pct']:.1f}%`** pasien *Mid Risk* **tidak memiliki mayoritas tetangga *Mid Risk***, dan **`{mid_tr['maj_low_pct']:.1f}%` (`{mid_tr['maj_low_count']}/{mid_tr['n']}`)** secara fisiologis dikelilingi mayoritas pasien *Low Risk* (rata-rata *disagreement* `{mid_tr['mean_disagree_pct']:.1f}%`). Pola serupa terkonfirmasi pada **`X_test`** (`{mid_te['maj_other_pct']:.1f}%` mayoritas bukan *Mid Risk*; `{mid_te['maj_low_pct']:.1f}%` / `{mid_te['maj_low_count']}/{mid_te['n']}` mayoritas *Low Risk*).",
        "",
        "### Keterkaitan dengan Keterbatasan Dataset UCI & Studi Doktoral FKM UI",
        "1. **Variabel Klinis yang Tidak Tersedia di UCI:** Dataset publik UCI hanya memuat 6 tanda vital dasar (`Age`, `SystolicBP`, `DiastolicBP`, `BS`, `BodyTemp`, `HeartRate`) dan **tidak memiliki** proteinuria urin (*dipstick*), usia kehamilan (trimester/minggu), paritas/primigravida, indeks massa tubuh (IMT) pra-hamil, riwayat hipertensi/DM sebelumnya, maupun riwayat keluarga.",
        "2. **Benchmark Studi Layanan Primer Indonesia (FKM UI):** Studi doktoral **Dwirani Amelia, Asri Adisasmita, Kemal N. Siregar, & Detty Siti Nurdiati (2025)** (*Kesmas: Jurnal Kesehatan Masyarakat Nasional*, Vol. 20 No. 2, pp. 147–156, DOI: `10.7454/kesmas.v20i2.2243`) menegaskan bahwa bahkan pada data rekam medis primer Indonesia dengan IMT pra-hamil, primigravida, riwayat hipertensi/DM, dan kebiasaan merokok (`n = 638` bersih dari `2.250` kehamilan), pemisahan risiko preeklamsia masih menuntut penyesuaian ambang keputusan (`threshold = 0.43`, Sensitivitas `67,50%`, Spesifisitas `57,23%`, AUC `0,67–0,68`). Hal ini selaras dengan hasil **MATERNA-AI** bahwa penyesuaian aturan keputusan berbasis risiko klinis (*Cost-Sensitive Bayes* / *OOF Threshold*) sangat esensial untuk mencegah *Mid-Risk Collapse*.",
        "3. **Kepatuhan PNPK POGI (2016) / KMK RI No. 91/2017:** Karena batas tumpang-tindih fisiologis tinggi, sistem tetap menyematkan *Clinical Safety Net* deterministik (`TD >= 140/90 mmHg` &rarr; eskalasi wajib `High Risk`) agar keselamatan rujukan preeklamsia tidak pernah bergantung semata pada probabilitas model ML.",
        "",
        "---",
        "",
        "## 3. Perbandingan Komprehensif Strategi A–D & Kalibrasi *Sigmoid* vs *Isotonic* (`S2_Pruned_MAP_6Fitur`)",
        "",
        "Mengikuti **Van Calster et al. (2019)** (*BMC Medicine*, 17:230), **Platt/Sigmoid Scaling (`method='sigmoid'`)** diuji berdampingan melawan **Isotonic Regression (`method='isotonic'`)** pada seluruh keluarga model untuk menilai stabilitas kalibrasi probabilitas pada sampel latih berukuran sedang ($n = 360$).",
        "",
        "| Kelompok Strategi | Model & Metode | OOF F1-Macro | OOF Rec Mid | OOF Rec High | OOF QWK | OOF MC-ECE | Test F1-Macro | Test Rec Mid | Test Rec High | Test QWK |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *strat_rows,
        "",
        "---",
        "",
        "## 4. Ringkasan *Before vs After* (Baseline vs v3.1 vs Model Juara P0 Terbaru)",
        "",
        "| Metrik Evaluasi | Baseline (`S2` SVM Standar) | Referensi `v3.1` (`Isotonic + OOF Balanced`) | **Model Juara P0 Terbaru (Seleksi OOF-Only)** |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Algoritma & Aturan** | `{row_baseline['Algorithm']}` (`argmax`) | `{row_v31['Algorithm']}` (`{row_v31['Decision_Rule']}`) | **`{row_p0['Algorithm']}`** (`{row_p0['Decision_Rule']}`) |",
        f"| **OOF Recall Mid Risk** | `{row_baseline['CV_Recall_Mid_Risk']*100:.2f}%` | `{row_v31['CV_Recall_Mid_Risk']*100:.2f}%` | **`{row_p0['CV_Recall_Mid_Risk']*100:.2f}%`** |",
        f"| **OOF Recall High Risk** | `{row_baseline['CV_Recall_High_Risk']*100:.2f}%` | `{row_v31['CV_Recall_High_Risk']*100:.2f}%` | **`{row_p0['CV_Recall_High_Risk']*100:.2f}%`** |",
        f"| **OOF Macro F1 / QWK** | `{row_baseline['CV_F1_Macro']:.4f}` / `{row_baseline['CV_QWK']:.4f}` | `{row_v31['CV_F1_Macro']:.4f}` / `{row_v31['CV_QWK']:.4f}` | **`{row_p0['CV_F1_Macro']:.4f}` / `{row_p0['CV_QWK']:.4f}`** |",
        f"| **OOF Multiclass ECE** | `{row_baseline['CV_Multiclass_ECE']:.4f}` | `{row_v31['CV_Multiclass_ECE']:.4f}` | **`{row_p0['CV_Multiclass_ECE']:.4f}`** |",
        f"| **Test Accuracy (`n=91`)** | `{row_baseline['Test_Accuracy']*100:.2f}%` | `{row_v31['Test_Accuracy']*100:.2f}%` | **`{row_p0['Test_Accuracy']*100:.2f}%`** |",
        f"| **Test Macro F1 / QWK** | `{row_baseline['Test_F1_Macro']:.4f}` / `{row_baseline['Test_QWK']:.4f}` | `{row_v31['Test_F1_Macro']:.4f}` / `{row_v31['Test_QWK']:.4f}` | **`{row_p0['Test_F1_Macro']:.4f}` / `{row_p0['Test_QWK']:.4f}`** |",
        f"| **Test Recall Low Risk** | `{row_baseline['Recall_Low_Risk']*100:.2f}%` | `{row_v31['Recall_Low_Risk']*100:.2f}%` | **`{row_p0['Recall_Low_Risk']*100:.2f}%`** |",
        f"| **Test Recall Mid Risk** | `{row_baseline['Recall_Mid_Risk']*100:.2f}%` | `{row_v31['Recall_Mid_Risk']*100:.2f}%` | **`{row_p0['Recall_Mid_Risk']*100:.2f}%`** |",
        f"| **Test Recall High Risk** | `{row_baseline['Recall_High_Risk']*100:.2f}%` | `{row_v31['Recall_High_Risk']*100:.2f}%` | **`{row_p0['Recall_High_Risk']*100:.2f}%`** |",
        f"| **Binary_AtRisk Recall / Spec** | `{row_baseline['Bin_AtRisk_Recall']*100:.2f}%` / `{row_baseline['Bin_AtRisk_Spec']*100:.2f}%` | `{row_v31['Bin_AtRisk_Recall']*100:.2f}%` / `{row_v31['Bin_AtRisk_Spec']*100:.2f}%` | **`{row_p0['Bin_AtRisk_Recall']*100:.2f}%` / `{row_p0['Bin_AtRisk_Spec']*100:.2f}%`** |",
        f"| **Binary_HighAlert Recall / Spec** | `{row_baseline['Bin_High_Recall']*100:.2f}%` / `{row_baseline['Bin_High_Spec']*100:.2f}%` | `{row_v31['Bin_High_Recall']*100:.2f}%` / `{row_v31['Bin_High_Spec']*100:.2f}%` | **`{row_p0['Bin_High_Recall']*100:.2f}%` / `{row_p0['Bin_High_Spec']*100:.2f}%`** |",
        f"| **Test MC-Brier / MC-ECE / ECE-High** | `{row_baseline['Multiclass_Brier_Score']:.4f}` / `{row_baseline['Multiclass_ECE']:.4f}` / `{row_baseline['ECE_High_Risk']:.4f}` | `{row_v31['Multiclass_Brier_Score']:.4f}` / `{row_v31['Multiclass_ECE']:.4f}` / `{row_v31['ECE_High_Risk']:.4f}` | **`{row_p0['Multiclass_Brier_Score']:.4f}` / `{row_p0['Multiclass_ECE']:.4f}` / `{row_p0['ECE_High_Risk']:.4f}`** |",
        f"| **Confusion Matrix 3x3 `[Low, Mid, High]`** | `{row_baseline['Confusion_Matrix']}` | `{row_v31['Confusion_Matrix']}` | **`{row_p0['Confusion_Matrix']}`** |",
        "",
        "### Catatan Metodologis",
        "- Penurunan `Test Accuracy` dan `Recall Low Risk` saat menaikkan `Recall Mid Risk` merupakan konsekuensi alami dari *trade-off* triase klinis asimetris (*cost-sensitive*): pada FKTP, alarm pemantauan ANC ekstra 1–2 minggu untuk pasien *Low Risk* memiliki biaya klinis jauh lebih rendah dibanding membiarkan pasien *Mid Risk* lolos tanpa pengawasan hingga jatuh ke preeklamsia berat.",
        "- Seluruh seleksi model juara P0 dan optimasi matriks biaya dilakukan **100% pada prediksi Out-of-Fold (`X_train`, n=360)**, sementara `X_test` (`n=91`) hanya dievaluasi **satu kali** setelah model terkunci.",
        "",
    ]

    output_path.write_text("\n".join(md_lines), encoding="utf-8")
    return {"nn_train": nn_train, "nn_test": nn_test}


def _draw_cm_panel(ax: Any, cm: np.ndarray, title: str, cmap: str = "YlGnBu") -> None:
    labels = [INV_LABEL_MAP[0], INV_LABEL_MAP[1], INV_LABEL_MAP[2]]
    row_sums = cm.sum(axis=1, keepdims=True)
    row_pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100.0
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({row_pct[i, j]:.1f}%)"

    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap=cmap,
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        linewidths=1.0,
        linecolor="#E2E8F0",
        annot_kws={"size": 10.5, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Prediksi Model", fontsize=10, fontweight="bold")
    ax.set_ylabel("Label Aktual (UCI)", fontsize=10, fontweight="bold")
    ax.set_title(title, fontsize=10.0, fontweight="bold", pad=10)


def _plot_confusion_matrix_comparison(
    cm_before: np.ndarray,
    row_before: dict[str, Any],
    cm_v31: np.ndarray,
    row_v31: dict[str, Any],
    cm_p0: np.ndarray,
    row_p0: dict[str, Any],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.5), sharey=True)

    _draw_cm_panel(
        axes[0],
        cm_before,
        f"1. Baseline (S2 SVM Standar)\n"
        f"Acc={row_before['Test_Accuracy']:.4f} | F1={row_before['Test_F1_Macro']:.4f} | QWK={row_before['Test_QWK']:.4f}\n"
        f"Rec Mid={row_before['Recall_Mid_Risk']*100:.1f}% | Rec High={row_before['Recall_High_Risk']*100:.1f}%",
        cmap="Blues",
    )
    _draw_cm_panel(
        axes[1],
        cm_v31,
        f"2. Referensi v3.1 (Isotonic + OOF Balanced)\n"
        f"Acc={row_v31['Test_Accuracy']:.4f} | F1={row_v31['Test_F1_Macro']:.4f} | QWK={row_v31['Test_QWK']:.4f}\n"
        f"Rec Mid={row_v31['Recall_Mid_Risk']*100:.1f}% | Rec High={row_v31['Recall_High_Risk']*100:.1f}%",
        cmap="GnBu",
    )
    _draw_cm_panel(
        axes[2],
        cm_p0,
        f"3. Model Juara P0 ({row_p0['Scenario']})\n"
        f"Acc={row_p0['Test_Accuracy']:.4f} | F1={row_p0['Test_F1_Macro']:.4f} | QWK={row_p0['Test_QWK']:.4f}\n"
        f"Rec Mid={row_p0['Recall_Mid_Risk']*100:.1f}% | Rec High={row_p0['Recall_High_Risk']*100:.1f}%",
        cmap="YlGnBu",
    )
    axes[1].set_ylabel("")
    axes[2].set_ylabel("")

    fig.suptitle(
        "Perbandingan Confusion Matrix 3x3: Baseline vs v3.1 vs Model Juara P0 Terbaru (Test n=91)",
        fontsize=12.4,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_acrfs_and_vif(
    acrfs_df: pd.DataFrame,
    vif_df: pd.DataFrame,
    output_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))

    df_a = acrfs_df.sort_values(by="ACRFS_Order", ascending=False).reset_index(drop=True)
    colors_a = ["#0D9488" if int(r) <= 4 else ("#38BDF8" if int(r) == 5 else "#94A3B8") for r in df_a["ACRFS_Order"]]
    bars = ax1.barh(df_a["Fitur"], df_a["R_final"], color=colors_a, edgecolor="#1E293B", linewidth=0.7)
    ax1.set_xlabel("Skor Agregat Dense Rank ACRFS (R_final — Lebih Rendah Lebih Baik)", fontsize=10, fontweight="bold")
    ax1.set_title("Peringkat Seleksi Fitur ACRFS (Ruang S2 Pruned, X_train)", fontsize=11, fontweight="bold")
    ax1.set_xlim(0, max(df_a["R_final"]) + 1.8)
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, (_, row) in zip(bars, df_a.iterrows()):
        ax1.text(
            bar.get_width() + 0.1,
            bar.get_y() + bar.get_height() / 2.0,
            f"#{int(row['ACRFS_Order'])} | R={row['R_final']:.2f} (|r|={row['|r| Pearson']:.3f}, MI={row['Mutual_Info']:.3f})",
            va="center",
            fontsize=8.5,
            color="#0F172A",
        )

    vif_s1 = vif_df[vif_df["Ruang_Fitur"] == "S1_UCI_Asli_6Fitur"].copy()
    vif_s2 = vif_df[vif_df["Ruang_Fitur"] == "S2_Pruned_MAP_6Fitur"].copy()
    vif_s1["Label"] = "S1: " + vif_s1["Fitur"]
    vif_s2["Label"] = "S2: " + vif_s2["Fitur"]
    vif_plot = pd.concat([vif_s2.sort_values("VIF"), vif_s1.sort_values("VIF")], ignore_index=True)
    colors_v = ["#0EA5E9" if lbl.startswith("S2:") else "#F59E0B" for lbl in vif_plot["Label"]]

    bars_v = ax2.barh(vif_plot["Label"], vif_plot["VIF"], color=colors_v, edgecolor="#1E293B", linewidth=0.7)
    ax2.axvline(5.0, color="#EF4444", linestyle="--", linewidth=1.2, label="Batas Toleransi VIF = 5.0")
    ax2.set_xlabel("Variance Inflation Factor (VIF pada X_train)", fontsize=10, fontweight="bold")
    ax2.set_title(
        "Diagnostik VIF: S1 Asli vs S2 Pruned (MAP + PulsePressure)\n"
        "[Catatan: Gabungan 8 Fitur menghasilkan VIF = inf pada SBP/DBP/MAP/PP]",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.set_xlim(0, 5.6)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=8.5)
    for bar, val in zip(bars_v, vif_plot["VIF"]):
        ax2.text(
            bar.get_width() + 0.06,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.4f}",
            va="center",
            fontsize=8.5,
            color="#0F172A",
        )

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_model_comparison(
    base_results_df: pd.DataFrame,
    s2_tuning_df: pd.DataFrame,
    best_p0_row: dict[str, Any],
    output_path: Path,
) -> None:
    scenario_order = [
        "S1_UCI_Asli_6Fitur",
        "S2_Pruned_MAP_6Fitur",
        "S3_ACRFS_Top5",
        "S4_ACRFS_Top4",
    ]
    algo_order = [
        "Multinomial Logistic Regression (Baseline)",
        "KNN",
        "Gaussian Naive Bayes",
        "Decision Tree",
        "SVM",
    ]
    short_labels = {
        "Multinomial Logistic Regression (Baseline)": "LogReg (Baseline)",
        "KNN": "KNN",
        "Gaussian Naive Bayes": "Gaussian NB",
        "Decision Tree": "Decision Tree",
        "SVM": "SVM",
    }
    palette = {
        "Multinomial Logistic Regression (Baseline)": "#64748B",
        "KNN": "#0284C7",
        "Gaussian Naive Bayes": "#F59E0B",
        "Decision Tree": "#10B981",
        "SVM": "#0D9488",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.1))
    x = np.arange(len(scenario_order))
    width = 0.15

    for idx, algo in enumerate(algo_order):
        sub = base_results_df[base_results_df["Algorithm"] == algo].set_index("Scenario").loc[scenario_order]
        offset = (idx - 2) * width
        b1 = ax1.bar(
            x + offset,
            sub["Test_F1_Macro"],
            width=width,
            label=short_labels[algo],
            color=palette[algo],
            edgecolor="#1E293B",
            linewidth=0.6,
        )
        for bar in b1:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2, rotation=90)

    ax1.axhline(
        best_p0_row["Test_F1_Macro"],
        color="#DC2626",
        linestyle="--",
        linewidth=1.4,
        label=f"Juara P0 ({best_p0_row['Test_F1_Macro']:.4f})",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(["S1 (6 Asli)", "S2 (6 Pruned)", "S3 (Top-5)", "S4 (Top-4)"], fontsize=9.5, fontweight="bold")
    ax1.set_ylim(0.0, 0.90)
    ax1.set_ylabel("Test F1-Macro", fontsize=10, fontweight="bold")
    ax1.set_title("Ablasi Dasar S1–S4 × 5 Algoritma (Test F1-Macro)", fontsize=11.0, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

    # Panel 2: Recall Mid vs Recall High pada Strategi A–D (S2_Pruned_MAP_6Fitur)
    pick_algos = [
        ("SVM (RBF Standard Default)", "Baseline"),
        ("SVM + Isotonic + OOF Threshold (Balanced) [v3.1]", "v3.1 OOF"),
        ("Ordinal SVM Frank-Hall + Sigmoid", "A: Ord-Sig"),
        ("Ordinal SVM Frank-Hall + Sigmoid + Cost-Bayes OOF", "A+B: Ord-Cost"),
        ("SVM (C=1.0) + Sigmoid + Cost-Bayes OOF", "B: Cost-Sig"),
        ("Fold-SMOTE (k=5, r=0.85) + SVM Sigmoid", "C: SMOTE"),
        ("SVM (CW 1:2.0:1.8) + Sigmoid", "D: CW-Sig"),
        ("SVM (CW 1:2.0:1.8) + Sigmoid + Cost-Bayes OOF", "D+B: CW2-Cost"),
        ("SVM (CW 1:2.5:2.0, C=3.0) + Isotonic + Cost-Bayes OOF", "D+B: CW25-Iso"),
    ]
    labels_p2, rec_m_vals, rec_h_vals = [], [], []
    for full_name, short_n in pick_algos:
        hit = s2_tuning_df[s2_tuning_df["Algorithm"] == full_name]
        if not hit.empty:
            labels_p2.append(short_n)
            rec_m_vals.append(float(hit.iloc[0]["Recall_Mid_Risk"]))
            rec_h_vals.append(float(hit.iloc[0]["Recall_High_Risk"]))

    xp = np.arange(len(labels_p2))
    wp = 0.36
    bm = ax2.bar(xp - wp / 2.0, rec_m_vals, width=wp, color="#F59E0B", edgecolor="#1E293B", linewidth=0.6, label="Test Recall Mid Risk")
    bh = ax2.bar(xp + wp / 2.0, rec_h_vals, width=wp, color="#0D9488", edgecolor="#1E293B", linewidth=0.6, label="Test Recall High Risk")
    ax2.axhline(0.80, color="#DC2626", linestyle="--", linewidth=1.2, label="Batas Wajib POGI (High >= 80%)")
    ax2.axhline(0.45, color="#D97706", linestyle=":", linewidth=1.2, label="Target Mid Risk (>= 45%)")
    for bar in list(bm) + list(bh):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 0.015, f"{h*100:.0f}%", ha="center", va="bottom", fontsize=7.0, rotation=90)

    ax2.set_xticks(xp)
    ax2.set_xticklabels(labels_p2, fontsize=8.0, fontweight="bold", rotation=28, ha="right")
    ax2.set_ylim(0.0, 1.15)
    ax2.set_ylabel("Recall (Sensitivitas per Kelas)", fontsize=10, fontweight="bold")
    ax2.set_title("Mitigasi Mid-Risk Collapse: Strategi A–D (S2, Test n=91)", fontsize=11.0, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", fontsize=7.8, framealpha=0.92)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_calibration_reliability(
    y_test: np.ndarray,
    cal_probas: dict[str, np.ndarray],
    cal_results_df: pd.DataFrame,
    scenario_label: str,
    output_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 6.0))

    y_bin_high = (y_test == 2).astype(int)
    ax1.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Kalibrasi Ideal (y = x)")

    colors = {
        "SVM (Raw Platt)": "#64748B",
        "SVM + Sigmoid": "#0284C7",
        "SVM + Isotonic": "#0D9488",
        "Ordinal SVM + Sigmoid": "#8B5CF6",
        "Ordinal SVM + Isotonic": "#A855F7",
        "SVM (CW 1:2.0:1.8) + Sigmoid": "#F59E0B",
        "SVM (CW 1:2.0:1.8) + Isotonic": "#D97706",
        "SVM (CW 1:2.5:2.0, C=3.0) + Isotonic": "#DC2626",
    }

    for label_name, y_proba in cal_probas.items():
        prob_true, prob_pred = calibration_curve(y_bin_high, y_proba[:, 2], n_bins=5, strategy="quantile")
        ls = "-" if "Sigmoid" in label_name else ("-." if "Isotonic" in label_name else ":")
        lw = 2.4 if ("Ordinal" in label_name or "CW 1:2.5" in label_name) else 1.8
        ax1.plot(
            prob_pred,
            prob_true,
            marker="o",
            linestyle=ls,
            linewidth=lw,
            color=colors.get(label_name, "#0F172A"),
            label=label_name,
        )

    ax1.set_xlabel("Rata-rata Probabilitas Prediksi (High Risk)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Fraksi Positif Aktual (High Risk)", fontsize=10, fontweight="bold")
    ax1.set_title(f"Reliability Diagram: Sigmoid vs Isotonic ({scenario_label})", fontsize=11, fontweight="bold")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=7.8)

    df_b = cal_results_df.sort_values(by="Multiclass_ECE", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_b))
    h = 0.27
    b1 = ax2.barh(y_pos - h, df_b["Multiclass_Brier_Score"], height=h, color="#0284C7", label="Multiclass Brier")
    b2 = ax2.barh(y_pos, df_b["Multiclass_ECE"], height=h, color="#F59E0B", label="Multiclass ECE")
    b3 = ax2.barh(y_pos + h, df_b["ECE_High_Risk"], height=h, color="#DC2626", label="ECE High Risk")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(df_b["Label"], fontsize=8.4, fontweight="bold")
    ax2.set_xlabel("Skor Kalibrasi (Lebih Rendah Lebih Terkalibrasi)", fontsize=10, fontweight="bold")
    ax2.set_title(f"Komparasi Brier & ECE: Sigmoid vs Isotonic ({scenario_label})", fontsize=11, fontweight="bold")
    ax2.set_xlim(0, max(df_b["Multiclass_Brier_Score"]) + 0.14)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=8.2)
    for bar in list(b1) + list(b2) + list(b3):
        w = bar.get_width()
        ax2.text(w + 0.005, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", fontsize=7.0)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_experiments_and_export(
    data_path: str | Path = Path("data/Maternal Health Risk Data Set.csv"),
    reports_dir: str | Path = Path("reports"),
    models_dir: str | Path = Path("models"),
    random_state: int = 42,
) -> dict[str, Any]:
    """Menjalankan ablasi S1-S4, Strategi A-D bebas leakage, seleksi OOF-only, error analysis, & grafik 300 dpi."""
    reports_dir = Path(reports_dir)
    models_dir = Path(models_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    prep = run_preprocessing_and_acrfs(
        data_path=data_path,
        reports_dir=reports_dir,
        random_state=random_state,
        save_outputs=True,
    )
    X_train_full = prep["X_train_full"]
    X_test_full = prep["X_test_full"]
    y_train = prep["y_train"]
    y_test = prep["y_test"]
    scenarios = prep["scenarios"]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    model_configs = get_model_configs(random_state=random_state)

    rows: list[dict[str, Any]] = []
    fitted_base: dict[tuple[str, str], dict[str, Any]] = {}
    y_test_np = y_test.to_numpy(dtype=int)
    y_train_np = y_train.to_numpy(dtype=int)

    # 1. Studi Ablasi Dasar: S1-S4 x 5 Algoritma
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for scenario_name, feat_cols in scenarios.items():
            X_tr = X_train_full[feat_cols]
            X_te = X_test_full[feat_cols]

            for cfg in model_configs:
                algo_name = cfg["name"]
                pipe = Pipeline([("scaler", StandardScaler()), ("clf", cfg["estimator"])])
                grid = GridSearchCV(
                    estimator=pipe,
                    param_grid=cfg["param_grid"],
                    scoring="f1_macro",
                    cv=cv,
                    n_jobs=1,
                    refit=True,
                )

                t0 = time.perf_counter()
                grid.fit(X_tr, y_train_np)
                elapsed = time.perf_counter() - t0

                best_pipe = grid.best_estimator_
                oof_proba = cross_val_predict(best_pipe, X_tr, y_train_np, cv=cv, method="predict_proba")
                oof_pred = np.argmax(oof_proba, axis=1)
                oof_sum = _summarize_oof(y_train_np, oof_proba, oof_pred, cv, X_tr)

                y_pred = best_pipe.predict(X_te)
                y_proba = best_pipe.predict_proba(X_te)
                ev = _evaluate_predictions(y_test_np, y_pred, y_proba)

                row = {
                    "Experiment_Track": "Base_Ablation_S1_S4",
                    "Strategy_Group": "Base_Ablation",
                    "Scenario": scenario_name,
                    "Num_Features": len(feat_cols),
                    "Features_Used": ", ".join(feat_cols),
                    "Algorithm": algo_name,
                    "Decision_Rule": "argmax",
                    "Is_Baseline": bool(cfg["is_baseline"]),
                    "CV_F1_Macro": oof_sum["oof_f1_macro"],
                    "CV_F1_Macro_Std": oof_sum["oof_f1_std"],
                    "CV_QWK": oof_sum["oof_qwk"],
                    "CV_Recall_Mid_Risk": oof_sum["oof_recall_mid"],
                    "CV_Recall_High_Risk": oof_sum["oof_recall_high"],
                    "CV_Multiclass_Brier": oof_sum["oof_mc_brier"],
                    "CV_Multiclass_ECE": oof_sum["oof_mc_ece"],
                    "CV_Bin_AtRisk_Recall": oof_sum["oof_bin_atrisk_recall"],
                    "CV_Bin_High_Recall": oof_sum["oof_bin_high_recall"],
                    "Test_Accuracy": ev["test_acc"],
                    "Test_F1_Macro": ev["test_f1_macro"],
                    "Test_QWK": ev["qwk"],
                    "Recall_Low_Risk": ev["recall_low"],
                    "Recall_Mid_Risk": ev["recall_mid"],
                    "Precision_Mid_Risk": ev["precision_mid"],
                    "F1_Mid_Risk": ev["f1_mid"],
                    "Recall_High_Risk": ev["recall_high"],
                    "Precision_High_Risk": ev["precision_high"],
                    "F1_High_Risk": ev["f1_high"],
                    "Macro_ROC_AUC": ev["macro_roc_auc"],
                    "Multiclass_Brier_Score": ev["mc_brier"],
                    "Multiclass_ECE": ev["mc_ece"],
                    "Brier_High_Risk": ev["high_brier"],
                    "ECE_High_Risk": ev["ece_high"],
                    "Bin_AtRisk_Acc": ev["bin_atrisk_acc"],
                    "Bin_AtRisk_Recall": ev["bin_atrisk_recall"],
                    "Bin_AtRisk_Spec": ev["bin_atrisk_spec"],
                    "Bin_High_Acc": ev["bin_high_acc"],
                    "Bin_High_Recall": ev["bin_high_recall"],
                    "Bin_High_Spec": ev["bin_high_spec"],
                    "Compute_Time_Sec": round(elapsed, 4),
                    "Best_Params": json.dumps(grid.best_params_, sort_keys=True),
                    "Confusion_Matrix": json.dumps(ev["cm"].tolist()),
                }
                rows.append(row)
                fitted_base[(scenario_name, algo_name)] = {
                    "pipeline": best_pipe,
                    "row": row,
                    "cm": ev["cm"],
                    "y_proba": y_proba,
                    "feat_cols": feat_cols,
                }

    # 2. Strategi A–D Mitigasi Mid-Risk & Kalibrasi (S2 Utama + Replikasi Ablasi S1 & S3)
    tuning_rows_internal: list[dict[str, Any]] = []
    oof_candidates_map: dict[tuple[str, str], dict[str, Any]] = {}

    for scenario_name in ["S2_Pruned_MAP_6Fitur", "S1_UCI_Asli_6Fitur", "S3_ACRFS_Top5"]:
        feat_cols = scenarios[scenario_name]
        X_tr = X_train_full[feat_cols]
        oof_res = tune_mid_risk_oof(X_tr, y_train, random_state=random_state)
        for var in oof_res["variants"]:
            oof_candidates_map[(scenario_name, var["variant_id"])] = {
                "variant": var,
                "feat_cols": feat_cols,
            }

    # 3. SELEKSI MODEL JUARA P0 100% MURNI DARI OOF X_TRAIN (SEBELUM MENYENTUH X_TEST)
    vif_clean_pool = [
        (k, v)
        for k, v in oof_candidates_map.items()
        if k[0] in {"S2_Pruned_MAP_6Fitur", "S3_ACRFS_Top5"}
        and v["variant"]["oof_recall_high"] >= 0.80
        and v["variant"]["oof_mc_ece"] <= 0.12
    ]
    strict_mid_pool = [kv for kv in vif_clean_pool if kv[1]["variant"]["oof_recall_mid"] >= 0.45]
    selection_pool = strict_mid_pool if strict_mid_pool else vif_clean_pool
    selection_pool.sort(
        key=lambda kv: (
            kv[1]["variant"]["oof_f1_macro"],
            kv[1]["variant"]["oof_qwk"],
            kv[1]["variant"]["oof_recall_mid"],
            -kv[1]["variant"]["oof_mc_ece"],
        ),
        reverse=True,
    )
    (best_scenario, best_variant_id), best_sel = selection_pool[0]

    # 4. Evaluasi SEKALI SAJA pada X_test (n = 91) setelah model juara terkunci
    fitted_tuning: dict[tuple[str, str], dict[str, Any]] = {}
    for (scenario_name, vid), item in oof_candidates_map.items():
        var = item["variant"]
        feat_cols = item["feat_cols"]
        X_te = X_test_full[feat_cols]
        pipe = var["pipeline"]
        y_pred = pipe.predict(X_te)
        y_proba = pipe.predict_proba(X_te)
        ev = _evaluate_predictions(y_test_np, y_pred, y_proba)

        row = {
            "Experiment_Track": "Mid_Risk_Tuning_Calibration",
            "Strategy_Group": var["strategy_group"],
            "Scenario": scenario_name,
            "Num_Features": len(feat_cols),
            "Features_Used": ", ".join(feat_cols),
            "Algorithm": var["algorithm"],
            "Decision_Rule": var["decision_rule"],
            "Is_Baseline": False,
            "CV_F1_Macro": var["oof_f1_macro"],
            "CV_F1_Macro_Std": var["oof_f1_std"],
            "CV_QWK": var["oof_qwk"],
            "CV_Recall_Mid_Risk": var["oof_recall_mid"],
            "CV_Recall_High_Risk": var["oof_recall_high"],
            "CV_Multiclass_Brier": var["oof_mc_brier"],
            "CV_Multiclass_ECE": var["oof_mc_ece"],
            "CV_Bin_AtRisk_Recall": var["oof_bin_atrisk_recall"],
            "CV_Bin_High_Recall": var["oof_bin_high_recall"],
            "Test_Accuracy": ev["test_acc"],
            "Test_F1_Macro": ev["test_f1_macro"],
            "Test_QWK": ev["qwk"],
            "Recall_Low_Risk": ev["recall_low"],
            "Recall_Mid_Risk": ev["recall_mid"],
            "Precision_Mid_Risk": ev["precision_mid"],
            "F1_Mid_Risk": ev["f1_mid"],
            "Recall_High_Risk": ev["recall_high"],
            "Precision_High_Risk": ev["precision_high"],
            "F1_High_Risk": ev["f1_high"],
            "Macro_ROC_AUC": ev["macro_roc_auc"],
            "Multiclass_Brier_Score": ev["mc_brier"],
            "Multiclass_ECE": ev["mc_ece"],
            "Brier_High_Risk": ev["high_brier"],
            "ECE_High_Risk": ev["ece_high"],
            "Bin_AtRisk_Acc": ev["bin_atrisk_acc"],
            "Bin_AtRisk_Recall": ev["bin_atrisk_recall"],
            "Bin_AtRisk_Spec": ev["bin_atrisk_spec"],
            "Bin_High_Acc": ev["bin_high_acc"],
            "Bin_High_Recall": ev["bin_high_recall"],
            "Bin_High_Spec": ev["bin_high_spec"],
            "Compute_Time_Sec": var["elapsed_sec"],
            "Best_Params": json.dumps(var["params"], sort_keys=True),
            "Confusion_Matrix": json.dumps(ev["cm"].tolist()),
        }
        tuning_rows_internal.append(row)
        rows.append(row)
        fitted_tuning[(scenario_name, vid)] = {
            "pipeline": pipe,
            "row": row,
            "cm": ev["cm"],
            "y_proba": y_proba,
            "feat_cols": feat_cols,
            "strategy_group": var["strategy_group"],
        }

    results_df = pd.DataFrame(rows)
    results_df.to_csv(reports_dir / "benchmark_uci_results.csv", index=False)

    tuning_export_df = pd.DataFrame(tuning_rows_internal)
    tuning_export_df.to_csv(reports_dir / "mid_risk_tuning_results.csv", index=False)

    best_art = fitted_tuning[(best_scenario, best_variant_id)]
    best_row = best_art["row"]
    best_algo = str(best_row["Algorithm"])
    best_feats = best_art["feat_cols"]

    prob_true_best, prob_pred_best = calibration_curve(
        (y_test_np == 2).astype(int),
        best_art["y_proba"][:, 2],
        n_bins=5,
        strategy="quantile",
    )

    train_feature_stats = {
        col: {
            "mean": round(float(X_train_full[col].mean()), 4),
            "median": round(float(X_train_full[col].median()), 4),
            "std": round(float(X_train_full[col].std()), 4),
            "min": round(float(X_train_full[col].min()), 4),
            "max": round(float(X_train_full[col].max()), 4),
        }
        for col in X_train_full.columns
    }

    s2_before = fitted_tuning[("S2_Pruned_MAP_6Fitur", "standard_default")]
    s2_v31 = fitted_tuning[("S2_Pruned_MAP_6Fitur", "oof_balanced")]

    mid_risk_comparison = {
        "before_s2_standard": s2_before["row"],
        "v31_s2_balanced_oof": s2_v31["row"],
        "after_p0_champion": best_row,
        "after_s2_balanced_oof": s2_v31["row"],
        "after_s2_midsens_oof": fitted_tuning[("S2_Pruned_MAP_6Fitur", "oof_midsens")]["row"],
    }

    model_bundle = {
        "pipeline": best_art["pipeline"],
        "model_name": best_algo,
        "strategy_group": best_art["strategy_group"],
        "scenario_name": best_scenario,
        "variant_id": best_variant_id,
        "decision_rule": best_row["Decision_Rule"],
        "feature_names": best_feats,
        "best_params": json.loads(best_row["Best_Params"]),
        "metrics": best_row,
        "confusion_matrix": best_art["cm"].tolist(),
        "mid_risk_tuning_comparison": mid_risk_comparison,
        "calibration_curve_high_risk": {
            "prob_true": prob_true_best.tolist(),
            "prob_pred": prob_pred_best.tolist(),
        },
        "X_train_background": X_train_full[best_feats].copy(),
        "train_feature_stats": train_feature_stats,
        "audit_summary": prep["audit_summary"],
        "vif_diagnostics": prep["vif_comparison_df"].to_dict(orient="records"),
        "acrfs_ranking": prep["acrfs_pruned_df"].to_dict(orient="records"),
        "scenarios": scenarios,
        "dataset_citation": UCI_CITATION,
        "training_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    model_path = models_dir / "materna_uci_model.joblib"
    joblib.dump(model_bundle, model_path)

    best_metadata = {
        "best_model_name": best_algo,
        "strategy_group": best_art["strategy_group"],
        "best_scenario": best_scenario,
        "best_variant_id": best_variant_id,
        "decision_rule": best_row["Decision_Rule"],
        "feature_names": best_feats,
        "oof_selection_constraint_met": {
            "oof_recall_high_ge_080": bool(best_row["CV_Recall_High_Risk"] >= 0.80),
            "oof_recall_mid_ge_045": bool(best_row["CV_Recall_Mid_Risk"] >= 0.45),
            "oof_mc_ece_le_012": bool(best_row["CV_Multiclass_ECE"] <= 0.12),
            "strict_mid_pool_size": int(len(strict_mid_pool)),
        },
        "metrics": best_row,
        "mid_risk_tuning_comparison": mid_risk_comparison,
        "dataset_citation": UCI_CITATION,
        "training_timestamp_utc": model_bundle["training_timestamp_utc"],
    }
    (reports_dir / "best_model_metadata.json").write_text(
        json.dumps(best_metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 5. Buat laporan ilmiah Audit Irreducible Feature Overlap (reports/mid_risk_error_analysis.md)
    error_analysis_summary = generate_mid_risk_error_analysis_report(
        X_train_full=X_train_full,
        X_test_full=X_test_full,
        y_train=y_train,
        y_test=y_test,
        tuning_df=tuning_export_df,
        row_baseline=s2_before["row"],
        row_v31=s2_v31["row"],
        row_p0=best_row,
        output_path=reports_dir / "mid_risk_error_analysis.md",
    )

    # 6. Hasilkan 4 visualisasi resolusi tinggi (300 dpi)
    _plot_confusion_matrix_comparison(
        s2_before["cm"],
        s2_before["row"],
        s2_v31["cm"],
        s2_v31["row"],
        best_art["cm"],
        best_row,
        reports_dir / "confusion_matrix.png",
    )
    _plot_acrfs_and_vif(prep["acrfs_pruned_df"], prep["vif_comparison_df"], reports_dir / "acrfs_ranking.png")

    base_df = results_df[results_df["Experiment_Track"] == "Base_Ablation_S1_S4"].copy()
    s2_tuning_df = tuning_export_df[tuning_export_df["Scenario"] == "S2_Pruned_MAP_6Fitur"].copy()
    _plot_model_comparison(base_df, s2_tuning_df, best_row, reports_dir / "model_comparison.png")

    s2_cal_probas = {
        "SVM (Raw Platt)": fitted_tuning[("S2_Pruned_MAP_6Fitur", "standard_default")]["y_proba"],
        "SVM + Sigmoid": fitted_tuning[("S2_Pruned_MAP_6Fitur", "cal_sigmoid")]["y_proba"],
        "SVM + Isotonic": fitted_tuning[("S2_Pruned_MAP_6Fitur", "cal_isotonic")]["y_proba"],
        "Ordinal SVM + Sigmoid": fitted_tuning[("S2_Pruned_MAP_6Fitur", "strat_a_ord_sigmoid")]["y_proba"],
        "Ordinal SVM + Isotonic": fitted_tuning[("S2_Pruned_MAP_6Fitur", "strat_a_ord_isotonic")]["y_proba"],
        "SVM (CW 1:2.0:1.8) + Sigmoid": fitted_tuning[("S2_Pruned_MAP_6Fitur", "strat_d_cw20_18_sigmoid")]["y_proba"],
        "SVM (CW 1:2.0:1.8) + Isotonic": fitted_tuning[("S2_Pruned_MAP_6Fitur", "strat_d_cw20_18_isotonic")]["y_proba"],
        "SVM (CW 1:2.5:2.0, C=3.0) + Isotonic": fitted_tuning[("S2_Pruned_MAP_6Fitur", "strat_d_cw25_20_c3_isotonic")]["y_proba"],
    }
    cal_rows = []
    for label_name, vid in [
        ("SVM (Raw Platt)", "standard_default"),
        ("SVM + Sigmoid", "cal_sigmoid"),
        ("SVM + Isotonic", "cal_isotonic"),
        ("Ordinal SVM + Sigmoid", "strat_a_ord_sigmoid"),
        ("Ordinal SVM + Isotonic", "strat_a_ord_isotonic"),
        ("SVM (CW 1:2.0:1.8) + Sigmoid", "strat_d_cw20_18_sigmoid"),
        ("SVM (CW 1:2.0:1.8) + Isotonic", "strat_d_cw20_18_isotonic"),
        ("SVM (CW 1:2.5:2.0, C=3.0) + Isotonic", "strat_d_cw25_20_c3_isotonic"),
    ]:
        src_row = fitted_tuning[("S2_Pruned_MAP_6Fitur", vid)]["row"]
        cal_rows.append(
            {
                "Label": label_name,
                "Multiclass_Brier_Score": src_row["Multiclass_Brier_Score"],
                "Multiclass_ECE": src_row["Multiclass_ECE"],
                "ECE_High_Risk": src_row["ECE_High_Risk"],
            }
        )
    _plot_calibration_reliability(
        y_test_np,
        s2_cal_probas,
        pd.DataFrame(cal_rows),
        "S2_Pruned_MAP_6Fitur",
        reports_dir / "calibration_reliability.png",
    )

    return {
        "results_df": results_df,
        "tuning_df": tuning_export_df,
        "best_row": best_row,
        "best_cm": best_art["cm"],
        "mid_risk_comparison": mid_risk_comparison,
        "error_analysis_summary": error_analysis_summary,
        "model_path": model_path,
        "prep": prep,
    }


def _print_benchmark_summary(out: dict[str, Any]) -> None:
    tuning_df = out["tuning_df"]
    best = out["best_row"]
    cm = out["best_cm"]

    s2_t = tuning_df[tuning_df["Scenario"] == "S2_Pruned_MAP_6Fitur"]
    cols = [
        "Strategy_Group",
        "Algorithm",
        "CV_F1_Macro",
        "CV_QWK",
        "CV_Recall_Mid_Risk",
        "CV_Recall_High_Risk",
        "CV_Multiclass_ECE",
        "Test_Accuracy",
        "Test_F1_Macro",
        "Test_QWK",
        "Recall_Low_Risk",
        "Recall_Mid_Risk",
        "Recall_High_Risk",
        "Bin_AtRisk_Recall",
        "Multiclass_Brier_Score",
        "Multiclass_ECE",
        "ECE_High_Risk",
    ]
    print("\n" + "=" * 120)
    print("MATERNA-AI P0 — KOMPARASI STRATEGI A–D MITIGASI MID-RISK (S2_Pruned_MAP_6Fitur, OOF & TEST N=91)")
    print("=" * 120)
    print(s2_t[cols].to_string(index=False))

    print("\n=== MODEL JUARA P0 TERPILIH (SELEKSI OOF-ONLY BEBAS DATA LEAKAGE) ===")
    print(f"Skenario         : {best['Scenario']} -> {best['Features_Used']}")
    print(f"Strategi         : {best['Strategy_Group']}")
    print(f"Algoritma        : {best['Algorithm']}")
    print(f"Aturan Keputusan : {best['Decision_Rule']}")
    print(f"OOF F1 / QWK     : {best['CV_F1_Macro']:.4f} (+/- {best['CV_F1_Macro_Std']:.4f}) | QWK={best['CV_QWK']:.4f}")
    print(f"OOF Recall M/H   : Mid={best['CV_Recall_Mid_Risk']:.4f} | High={best['CV_Recall_High_Risk']:.4f} | MC-ECE={best['CV_Multiclass_ECE']:.4f}")
    print(f"Test Acc/F1/QWK  : Acc={best['Test_Accuracy']:.4f} | F1={best['Test_F1_Macro']:.4f} | QWK={best['Test_QWK']:.4f}")
    print(f"Test Rec L/M/H   : Low={best['Recall_Low_Risk']:.4f} | Mid={best['Recall_Mid_Risk']:.4f} | High={best['Recall_High_Risk']:.4f}")
    print(f"Binary AtRisk    : Acc={best['Bin_AtRisk_Acc']:.4f} | Recall={best['Bin_AtRisk_Recall']:.4f} | Spec={best['Bin_AtRisk_Spec']:.4f}")
    print(f"Binary HighAlert : Acc={best['Bin_High_Acc']:.4f} | Recall={best['Bin_High_Recall']:.4f} | Spec={best['Bin_High_Spec']:.4f}")
    print(f"Kalibrasi Test   : MC-Brier={best['Multiclass_Brier_Score']:.4f} | Brier-H={best['Brier_High_Risk']:.4f} | MC-ECE={best['Multiclass_ECE']:.4f} | ECE-H={best['ECE_High_Risk']:.4f}")
    print("Confusion Matrix 3x3 [Low, Mid, High]:")
    print(cm)
    print(f"Bundel model disimpan ke: {out['model_path']}")


if __name__ == "__main__":
    DATA_PATH = Path("data/Maternal Health Risk Data Set.csv")
    output = run_experiments_and_export(
        data_path=DATA_PATH,
        reports_dir=Path("reports"),
        models_dir=Path("models"),
        random_state=42,
    )
    _print_benchmark_summary(output)
