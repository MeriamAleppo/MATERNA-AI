"""
MATERNA-AI — Pipeline Eksperimen, Tuning Bobot & Ambang Mid Risk Bebas Leakage,
Kalibrasi Probabilitas, & Visualisasi Evaluasi Pada Dataset Autentik UCI.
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
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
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
    UCI_CITATION,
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

    # Binary_AtRisk: Low [0] vs Mid+High [1]
    tn_ar = float(cm_arr[0, 0])
    fp_ar = float(cm_arr[0, 1] + cm_arr[0, 2])
    fn_ar = float(cm_arr[1, 0] + cm_arr[2, 0])
    tp_ar = float(cm_arr[1, 1] + cm_arr[1, 2] + cm_arr[2, 1] + cm_arr[2, 2])

    # Binary_HighAlert: Low+Mid [0] vs High [1]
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

    Jika parameter tekanan darah diberikan dan memicu Clinical Safety Net PNPK POGI 2021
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
                    f"karena TD {sbp:.0f}/{dbp:.0f} mmHg memenuhi hipertensi berat (>=160/110 mmHg, PNPK POGI 2021)."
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
                    f"karena TD {sbp:.0f}/{dbp:.0f} mmHg memenuhi ambang hipertensi kehamilan (>=140/90 mmHg, PNPK POGI 2021)."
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
    """Menghitung seluruh metrik klasifikasi per kelas dan kalibrasi secara konsisten."""
    test_acc = float(accuracy_score(y_true_np, y_pred))
    test_f1_macro = float(f1_score(y_true_np, y_pred, average="macro", zero_division=0))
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


def tune_mid_risk_oof(
    X_train_sc: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Melakukan eksperimen mitigasi False Negative Mid Risk dan kalibrasi probabilitas
    secara murni di dalam Stratified 5-Fold Cross-Validation pada himpunan latih X_train
    (Zero Data Leakage — tidak menyentuh X_test sama sekali).
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    y_tr_np = y_train.to_numpy(dtype=int)

    base_variants = [
        {
            "variant_id": "standard_default",
            "algorithm": "SVM (RBF Standard Default)",
            "decision_rule": "argmax",
            "clf": SVC(kernel="rbf", C=1.0, gamma="scale", class_weight=None, probability=True, random_state=random_state),
            "params": {"clf__kernel": "rbf", "clf__C": 1.0, "clf__gamma": "scale", "clf__class_weight": None},
        },
        {
            "variant_id": "cw_1_1.5_1.5",
            "algorithm": "SVM (Cost-Matrix CW 1:1.5:1.5)",
            "decision_rule": "argmax",
            "clf": SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight={0: 1.0, 1: 1.5, 2: 1.5},
                probability=True,
                random_state=random_state,
            ),
            "params": {"clf__kernel": "rbf", "clf__C": 1.0, "clf__gamma": "scale", "clf__class_weight": {0: 1.0, 1: 1.5, 2: 1.5}},
        },
        {
            "variant_id": "cw_1_2.0_1.5",
            "algorithm": "SVM (Cost-Matrix CW 1:2.0:1.5)",
            "decision_rule": "argmax",
            "clf": SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight={0: 1.0, 1: 2.0, 2: 1.5},
                probability=True,
                random_state=random_state,
            ),
            "params": {"clf__kernel": "rbf", "clf__C": 1.0, "clf__gamma": "scale", "clf__class_weight": {0: 1.0, 1: 2.0, 2: 1.5}},
        },
        {
            "variant_id": "cw_1_2.0_2.0",
            "algorithm": "SVM (Cost-Matrix CW 1:2.0:2.0)",
            "decision_rule": "argmax",
            "clf": SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight={0: 1.0, 1: 2.0, 2: 2.0},
                probability=True,
                random_state=random_state,
            ),
            "params": {"clf__kernel": "rbf", "clf__C": 1.0, "clf__gamma": "scale", "clf__class_weight": {0: 1.0, 1: 2.0, 2: 2.0}},
        },
        {
            "variant_id": "cal_sigmoid",
            "algorithm": "SVM + CalibratedClassifierCV (Sigmoid)",
            "decision_rule": "argmax",
            "clf": CalibratedClassifierCV(
                SVC(kernel="rbf", C=1.0, gamma="scale", random_state=random_state),
                method="sigmoid",
                cv=5,
                ensemble=True,
            ),
            "params": {"clf__kernel": "rbf", "clf__C": 1.0, "calibration_method": "sigmoid", "cv": 5},
        },
        {
            "variant_id": "cal_isotonic",
            "algorithm": "SVM + CalibratedClassifierCV (Isotonic)",
            "decision_rule": "argmax",
            "clf": CalibratedClassifierCV(
                SVC(kernel="rbf", C=1.0, gamma="scale", random_state=random_state),
                method="isotonic",
                cv=5,
                ensemble=True,
            ),
            "params": {"clf__kernel": "rbf", "clf__C": 1.0, "calibration_method": "isotonic", "cv": 5},
        },
        {
            "variant_id": "cw15_cal_isotonic",
            "algorithm": "SVM (CW 1:1.5:1.5) + CalibratedClassifierCV (Isotonic)",
            "decision_rule": "argmax",
            "clf": CalibratedClassifierCV(
                SVC(
                    kernel="rbf",
                    C=1.0,
                    gamma="scale",
                    class_weight={0: 1.0, 1: 1.5, 2: 1.5},
                    random_state=random_state,
                ),
                method="isotonic",
                cv=5,
                ensemble=True,
            ),
            "params": {
                "clf__kernel": "rbf",
                "clf__C": 1.0,
                "clf__class_weight": {0: 1.0, 1: 1.5, 2: 1.5},
                "calibration_method": "isotonic",
                "cv": 5,
            },
        },
    ]

    evaluated_variants: list[dict[str, Any]] = []
    oof_proba_isotonic: np.ndarray | None = None
    oof_proba_cw15_isotonic: np.ndarray | None = None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for var in base_variants:
            t0 = time.perf_counter()
            pipe = Pipeline([("scaler", StandardScaler()), ("clf", var["clf"])])
            oof_proba = cross_val_predict(pipe, X_train_sc, y_tr_np, cv=cv, method="predict_proba")
            oof_pred = np.argmax(oof_proba, axis=1)
            oof_rec = recall_score(y_tr_np, oof_pred, labels=[0, 1, 2], average=None, zero_division=0)
            oof_f1 = float(f1_score(y_tr_np, oof_pred, average="macro", zero_division=0))
            oof_mc_brier, _, oof_ece_high = compute_multiclass_brier_and_ece(
                y_tr_np, oof_proba, high_risk_class=2, n_bins=5
            )

            fold_f1s = [
                float(f1_score(y_tr_np[val_idx], oof_pred[val_idx], average="macro", zero_division=0))
                for _, val_idx in cv.split(X_train_sc, y_tr_np)
            ]
            pipe.fit(X_train_sc, y_tr_np)
            elapsed = time.perf_counter() - t0

            if var["variant_id"] == "cal_isotonic":
                oof_proba_isotonic = oof_proba.copy()
            elif var["variant_id"] == "cw15_cal_isotonic":
                oof_proba_cw15_isotonic = oof_proba.copy()

            evaluated_variants.append(
                {
                    "variant_id": var["variant_id"],
                    "algorithm": var["algorithm"],
                    "decision_rule": var["decision_rule"],
                    "pipeline": pipe,
                    "oof_f1_macro": round(oof_f1, 4),
                    "oof_f1_std": round(float(np.std(fold_f1s)), 4),
                    "oof_recall_low": round(float(oof_rec[0]), 4),
                    "oof_recall_mid": round(float(oof_rec[1]), 4),
                    "oof_recall_high": round(float(oof_rec[2]), 4),
                    "oof_mc_brier": oof_mc_brier,
                    "oof_ece_high": oof_ece_high,
                    "params": var["params"],
                    "elapsed_sec": round(elapsed, 4),
                }
            )

        assert oof_proba_isotonic is not None
        assert oof_proba_cw15_isotonic is not None

        # Pencarian grid ambang OOF murni pada probabilitas cross_val_predict X_train
        tau_high_grid = np.linspace(0.24, 0.34, 11)
        tau_mid_grid = np.linspace(0.18, 0.40, 23)

        threshold_specs = [
            {
                "variant_id": "oof_balanced",
                "algorithm": "SVM + Isotonic + OOF Threshold (Balanced)",
                "oof_source": oof_proba_isotonic,
                "class_weight": None,
                "min_low": 0.82,
                "min_high": 0.80,
                "w_f1": 1.0,
                "w_mid": 0.25,
            },
            {
                "variant_id": "oof_midsens",
                "algorithm": "SVM + Isotonic + OOF Threshold (Mid-Sensitivity)",
                "oof_source": oof_proba_isotonic,
                "class_weight": None,
                "min_low": 0.60,
                "min_high": 0.80,
                "w_f1": 0.60,
                "w_mid": 0.40,
            },
            {
                "variant_id": "cw15_oof_balanced",
                "algorithm": "SVM (CW 1:1.5:1.5) + Isotonic + OOF Threshold (Balanced)",
                "oof_source": oof_proba_cw15_isotonic,
                "class_weight": {0: 1.0, 1: 1.5, 2: 1.5},
                "min_low": 0.82,
                "min_high": 0.80,
                "w_f1": 1.0,
                "w_mid": 0.30,
            },
        ]

        for spec in threshold_specs:
            t0 = time.perf_counter()
            oof_proba_src = spec["oof_source"]
            oof_src_mc_brier, _, oof_src_ece_high = compute_multiclass_brier_and_ece(
                y_tr_np, oof_proba_src, high_risk_class=2, n_bins=5
            )
            best_obj = -1.0
            best_tau_h = 0.30
            best_tau_m = 0.27
            best_oof_pred = np.argmax(oof_proba_src, axis=1)

            for tau_h in tau_high_grid:
                for tau_m in tau_mid_grid:
                    oof_p = apply_hierarchical_thresholds(oof_proba_src, float(tau_h), float(tau_m))
                    rec = recall_score(y_tr_np, oof_p, labels=[0, 1, 2], average=None, zero_division=0)
                    f1m = float(f1_score(y_tr_np, oof_p, average="macro", zero_division=0))
                    if rec[2] >= spec["min_high"] and rec[0] >= spec["min_low"]:
                        obj = spec["w_f1"] * f1m + spec["w_mid"] * float(rec[1])
                        if obj > best_obj:
                            best_obj = obj
                            best_tau_h = round(float(tau_h), 4)
                            best_tau_m = round(float(tau_m), 4)
                            best_oof_pred = oof_p

            oof_rec = recall_score(y_tr_np, best_oof_pred, labels=[0, 1, 2], average=None, zero_division=0)
            oof_f1 = float(f1_score(y_tr_np, best_oof_pred, average="macro", zero_division=0))
            fold_f1s = [
                float(f1_score(y_tr_np[val_idx], best_oof_pred[val_idx], average="macro", zero_division=0))
                for _, val_idx in cv.split(X_train_sc, y_tr_np)
            ]

            base_iso = CalibratedClassifierCV(
                SVC(
                    kernel="rbf",
                    C=1.0,
                    gamma="scale",
                    class_weight=spec["class_weight"],
                    random_state=random_state,
                ),
                method="isotonic",
                cv=5,
                ensemble=True,
            )
            oof_clf = OOFThresholdClassifier(
                estimator=base_iso,
                tau_high=best_tau_h,
                tau_mid=best_tau_m,
            )
            pipe_tuned = Pipeline([("scaler", StandardScaler()), ("clf", oof_clf)])
            pipe_tuned.fit(X_train_sc, y_tr_np)
            elapsed = time.perf_counter() - t0

            evaluated_variants.append(
                {
                    "variant_id": spec["variant_id"],
                    "algorithm": spec["algorithm"],
                    "decision_rule": f"oof_threshold(tau_high={best_tau_h:.2f}, tau_mid={best_tau_m:.2f})",
                    "pipeline": pipe_tuned,
                    "oof_f1_macro": round(oof_f1, 4),
                    "oof_f1_std": round(float(np.std(fold_f1s)), 4),
                    "oof_recall_low": round(float(oof_rec[0]), 4),
                    "oof_recall_mid": round(float(oof_rec[1]), 4),
                    "oof_recall_high": round(float(oof_rec[2]), 4),
                    "oof_mc_brier": oof_src_mc_brier,
                    "oof_ece_high": oof_src_ece_high,
                    "tau_high": best_tau_h,
                    "tau_mid": best_tau_m,
                    "params": {
                        "clf__kernel": "rbf",
                        "clf__C": 1.0,
                        "clf__class_weight": spec["class_weight"],
                        "calibration_method": "isotonic",
                        "cv": 5,
                        "tau_high": best_tau_h,
                        "tau_mid": best_tau_m,
                    },
                    "elapsed_sec": round(elapsed, 4),
                }
            )

    return {"variants": evaluated_variants}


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
    ax.set_title(title, fontsize=10.2, fontweight="bold", pad=10)


def _plot_confusion_matrix_comparison(
    cm_before: np.ndarray,
    row_before: dict[str, Any],
    cm_balanced: np.ndarray,
    row_balanced: dict[str, Any],
    cm_midsens: np.ndarray,
    row_midsens: dict[str, Any],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), sharey=True)

    _draw_cm_panel(
        axes[0],
        cm_before,
        f"1. Sebelum Tuning (S2 SVM Standar)\n"
        f"Acc={row_before['Test_Accuracy']:.4f} | F1={row_before['Test_F1_Macro']:.4f}\n"
        f"Rec Mid={row_before['Recall_Mid_Risk']*100:.1f}% | Rec High={row_before['Recall_High_Risk']*100:.1f}%",
        cmap="Blues",
    )
    _draw_cm_panel(
        axes[1],
        cm_balanced,
        f"2. Sesudah Tuning OOF Seimbang (Aktif)\n"
        f"Acc={row_balanced['Test_Accuracy']:.4f} | F1={row_balanced['Test_F1_Macro']:.4f}\n"
        f"Rec Mid={row_balanced['Recall_Mid_Risk']*100:.1f}% | Rec High={row_balanced['Recall_High_Risk']*100:.1f}%",
        cmap="YlGnBu",
    )
    _draw_cm_panel(
        axes[2],
        cm_midsens,
        f"3. Sesudah Tuning OOF Sensitivitas Mid-Risk\n"
        f"Acc={row_midsens['Test_Accuracy']:.4f} | F1={row_midsens['Test_F1_Macro']:.4f}\n"
        f"Rec Mid={row_midsens['Recall_Mid_Risk']*100:.1f}% | Rec High={row_midsens['Recall_High_Risk']*100:.1f}%",
        cmap="GnBu",
    )
    axes[1].set_ylabel("")
    axes[2].set_ylabel("")

    fig.suptitle(
        "Perbandingan Confusion Matrix Sebelum vs Sesudah Mitigasi Mid Risk (S2_Pruned_MAP_6Fitur, Test n=91)",
        fontsize=12.5,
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
    best_tuned_row: dict[str, Any],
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.8), sharey=False)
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
        b2 = ax2.bar(
            x + offset,
            sub["Recall_High_Risk"],
            width=width,
            label=short_labels[algo],
            color=palette[algo],
            edgecolor="#1E293B",
            linewidth=0.6,
        )
        for bar in b1:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2, rotation=90)
        for bar in b2:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2, rotation=90)

    ax1.axhline(
        best_tuned_row["Test_F1_Macro"],
        color="#DC2626",
        linestyle="--",
        linewidth=1.4,
        label=f"S2 SVM + Isotonic + OOF ({best_tuned_row['Test_F1_Macro']:.4f})",
    )
    ax2.axhline(
        best_tuned_row["Recall_High_Risk"],
        color="#DC2626",
        linestyle="--",
        linewidth=1.4,
        label=f"S2 SVM + Isotonic + OOF ({best_tuned_row['Recall_High_Risk']:.4f})",
    )

    for ax, title, ylabel in [
        (ax1, "Komparasi Test F1-Macro (Ablasi S1–S4 + OOF Tuned)", "Test F1-Macro"),
        (ax2, "Komparasi Recall Kelas High Risk (Keselamatan Klinis)", "Recall Kelas High Risk"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels(["S1 (6 Asli)", "S2 (6 Pruned)", "S3 (Top-5)", "S4 (Top-4)"], fontsize=9.5, fontweight="bold")
        ax.set_ylim(0.0, 1.15)
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11.2, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.8))

    y_bin_high = (y_test == 2).astype(int)
    ax1.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Kalibrasi Ideal (y = x)")

    colors = {
        "Multinomial Logistic Regression (Baseline)": "#64748B",
        "KNN": "#0284C7",
        "Gaussian Naive Bayes": "#F59E0B",
        "Decision Tree": "#10B981",
        "SVM (Raw Platt)": "#0D9488",
        "SVM + Calibrated Sigmoid": "#8B5CF6",
        "SVM + Calibrated Isotonic": "#DC2626",
        "SVM (CW 1:1.5:1.5) + Isotonic": "#B91C1C",
    }

    for label_name, y_proba in cal_probas.items():
        prob_true, prob_pred = calibration_curve(y_bin_high, y_proba[:, 2], n_bins=5, strategy="quantile")
        lw = 2.6 if "Isotonic" in label_name else 1.8
        ax1.plot(
            prob_pred,
            prob_true,
            marker="o",
            linewidth=lw,
            color=colors.get(label_name, "#0F172A"),
            label=label_name.replace("Multinomial Logistic Regression (Baseline)", "LogReg (Baseline)"),
        )

    ax1.set_xlabel("Rata-rata Probabilitas Prediksi (High Risk)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Fraksi Positif Aktual (High Risk)", fontsize=10, fontweight="bold")
    ax1.set_title(f"Reliability Diagram High Risk ({scenario_label})", fontsize=11, fontweight="bold")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=8.0)

    df_b = cal_results_df.sort_values(by="ECE_High_Risk", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_b))
    h = 0.27
    short_algos = [a.replace("Multinomial Logistic Regression (Baseline)", "LogReg (Baseline)") for a in df_b["Label"]]
    b1 = ax2.barh(y_pos - h, df_b["Multiclass_Brier_Score"], height=h, color="#0284C7", label="Multiclass Brier")
    b2 = ax2.barh(y_pos, df_b["Brier_High_Risk"], height=h, color="#0D9488", label="Brier High Risk")
    b3 = ax2.barh(y_pos + h, df_b["ECE_High_Risk"], height=h, color="#DC2626", label="ECE High Risk")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(short_algos, fontsize=8.7, fontweight="bold")
    ax2.set_xlabel("Skor Kalibrasi (Lebih Rendah Lebih Terkalibrasi)", fontsize=10, fontweight="bold")
    ax2.set_title(f"Evaluasi Brier Score & ECE ({scenario_label})", fontsize=11, fontweight="bold")
    ax2.set_xlim(0, max(df_b["Multiclass_Brier_Score"]) + 0.14)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=8.3)
    for bar in list(b1) + list(b2) + list(b3):
        w = bar.get_width()
        ax2.text(w + 0.005, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", fontsize=7.2)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_experiments_and_export(
    data_path: str | Path = Path("data/Maternal Health Risk Data Set.csv"),
    reports_dir: str | Path = Path("reports"),
    models_dir: str | Path = Path("models"),
    random_state: int = 42,
) -> dict[str, Any]:
    """Menjalankan studi ablasi S1-S4, tuning Mid Risk bebas leakage, kalibrasi, visualisasi 300 dpi, & ekspor model."""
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
                best_idx = int(grid.best_index_)
                cv_f1_mean = float(grid.cv_results_["mean_test_score"][best_idx])
                cv_f1_std = float(grid.cv_results_["std_test_score"][best_idx])

                oof_pred = cross_val_predict(best_pipe, X_tr, y_train_np, cv=cv, method="predict")
                oof_rec = recall_score(y_train_np, oof_pred, labels=[0, 1, 2], average=None, zero_division=0)

                y_pred = best_pipe.predict(X_te)
                y_proba = best_pipe.predict_proba(X_te)
                ev = _evaluate_predictions(y_test_np, y_pred, y_proba)

                row = {
                    "Experiment_Track": "Base_Ablation_S1_S4",
                    "Scenario": scenario_name,
                    "Num_Features": len(feat_cols),
                    "Features_Used": ", ".join(feat_cols),
                    "Algorithm": algo_name,
                    "Decision_Rule": "argmax",
                    "Is_Baseline": bool(cfg["is_baseline"]),
                    "CV_F1_Macro": round(cv_f1_mean, 4),
                    "CV_F1_Macro_Std": round(cv_f1_std, 4),
                    "CV_Recall_Mid_Risk": round(float(oof_rec[1]), 4),
                    "CV_Recall_High_Risk": round(float(oof_rec[2]), 4),
                    "Test_Accuracy": ev["test_acc"],
                    "Test_F1_Macro": ev["test_f1_macro"],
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

    # 2. Tuning Bobot Kelas Mid Risk, CalibratedClassifierCV, & Ambang OOF (S2 & S3)
    tuning_rows: list[dict[str, Any]] = []
    fitted_tuning: dict[tuple[str, str], dict[str, Any]] = {}

    for scenario_name in ["S2_Pruned_MAP_6Fitur", "S3_ACRFS_Top5"]:
        feat_cols = scenarios[scenario_name]
        X_tr = X_train_full[feat_cols]
        X_te = X_test_full[feat_cols]
        oof_res = tune_mid_risk_oof(X_tr, y_train, random_state=random_state)

        for var in oof_res["variants"]:
            pipe = var["pipeline"]
            y_pred = pipe.predict(X_te)
            y_proba = pipe.predict_proba(X_te)
            ev = _evaluate_predictions(y_test_np, y_pred, y_proba)

            row = {
                "Experiment_Track": "Mid_Risk_Tuning_Calibration",
                "Scenario": scenario_name,
                "Num_Features": len(feat_cols),
                "Features_Used": ", ".join(feat_cols),
                "Algorithm": var["algorithm"],
                "Decision_Rule": var["decision_rule"],
                "Is_Baseline": False,
                "CV_F1_Macro": var["oof_f1_macro"],
                "CV_F1_Macro_Std": var["oof_f1_std"],
                "CV_Recall_Mid_Risk": var["oof_recall_mid"],
                "CV_Recall_High_Risk": var["oof_recall_high"],
                "Test_Accuracy": ev["test_acc"],
                "Test_F1_Macro": ev["test_f1_macro"],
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
                "_variant_id": var["variant_id"],
                "_oof_recall_low": var["oof_recall_low"],
                "_oof_ece_high": var["oof_ece_high"],
            }
            tuning_rows.append(row)
            rows.append({k: v for k, v in row.items() if not k.startswith("_")})
            fitted_tuning[(scenario_name, var["variant_id"])] = {
                "pipeline": pipe,
                "row": {k: v for k, v in row.items() if not k.startswith("_")},
                "cm": ev["cm"],
                "y_proba": y_proba,
                "feat_cols": feat_cols,
                "oof_recall_low": var["oof_recall_low"],
                "oof_ece_high": var["oof_ece_high"],
            }

    results_df = pd.DataFrame(rows)
    results_df.to_csv(reports_dir / "benchmark_uci_results.csv", index=False)

    tuning_export_df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in tuning_rows])
    tuning_export_df.to_csv(reports_dir / "mid_risk_tuning_results.csv", index=False)

    # 3. Seleksi Model Produksi Bebas Data Leakage (berdasar OOF CV pada X_train)
    # Kandidat wajib terkalibrasi OOF, Recall_High_Risk OOF >= 0.80, dan Recall_Low OOF >= 0.82
    oof_candidates = [
        (k, v)
        for k, v in fitted_tuning.items()
        if "oof_" in k[1] and v["row"]["CV_Recall_High_Risk"] >= 0.80 and v["oof_recall_low"] >= 0.82
    ]
    oof_candidates.sort(
        key=lambda kv: (
            kv[1]["row"]["CV_Recall_Mid_Risk"],
            kv[1]["row"]["CV_F1_Macro"],
            -kv[1]["oof_ece_high"],
        ),
        reverse=True,
    )
    (best_scenario, best_variant_id), best_art = oof_candidates[0]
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
    s2_balanced = (
        best_art
        if (best_scenario == "S2_Pruned_MAP_6Fitur" and "balanced" in best_variant_id)
        else fitted_tuning[("S2_Pruned_MAP_6Fitur", "oof_balanced")]
    )
    s2_midsens = fitted_tuning[("S2_Pruned_MAP_6Fitur", "oof_midsens")]

    mid_risk_comparison = {
        "before_s2_standard": s2_before["row"],
        "after_s2_balanced_oof": s2_balanced["row"],
        "after_s2_cw15_oof": fitted_tuning[("S2_Pruned_MAP_6Fitur", "cw15_oof_balanced")]["row"],
        "after_s2_midsens_oof": s2_midsens["row"],
    }

    model_bundle = {
        "pipeline": best_art["pipeline"],
        "model_name": best_algo,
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
        "best_scenario": best_scenario,
        "decision_rule": best_row["Decision_Rule"],
        "feature_names": best_feats,
        "metrics": best_row,
        "mid_risk_tuning_comparison": mid_risk_comparison,
        "dataset_citation": UCI_CITATION,
        "training_timestamp_utc": model_bundle["training_timestamp_utc"],
    }
    (reports_dir / "best_model_metadata.json").write_text(
        json.dumps(best_metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 4. Hasilkan 4 visualisasi resolusi tinggi (300 dpi)
    _plot_confusion_matrix_comparison(
        s2_before["cm"],
        s2_before["row"],
        s2_balanced["cm"],
        s2_balanced["row"],
        s2_midsens["cm"],
        s2_midsens["row"],
        reports_dir / "confusion_matrix.png",
    )
    _plot_acrfs_and_vif(prep["acrfs_pruned_df"], prep["vif_comparison_df"], reports_dir / "acrfs_ranking.png")

    base_df = results_df[results_df["Experiment_Track"] == "Base_Ablation_S1_S4"].copy()
    _plot_model_comparison(base_df, best_row, reports_dir / "model_comparison.png")

    s2_cal_probas = {
        "Multinomial Logistic Regression (Baseline)": fitted_base[("S2_Pruned_MAP_6Fitur", "Multinomial Logistic Regression (Baseline)")]["y_proba"],
        "KNN": fitted_base[("S2_Pruned_MAP_6Fitur", "KNN")]["y_proba"],
        "Gaussian Naive Bayes": fitted_base[("S2_Pruned_MAP_6Fitur", "Gaussian Naive Bayes")]["y_proba"],
        "Decision Tree": fitted_base[("S2_Pruned_MAP_6Fitur", "Decision Tree")]["y_proba"],
        "SVM (Raw Platt)": s2_before["y_proba"],
        "SVM + Calibrated Sigmoid": fitted_tuning[("S2_Pruned_MAP_6Fitur", "cal_sigmoid")]["y_proba"],
        "SVM + Calibrated Isotonic": fitted_tuning[("S2_Pruned_MAP_6Fitur", "cal_isotonic")]["y_proba"],
        "SVM (CW 1:1.5:1.5) + Isotonic": fitted_tuning[("S2_Pruned_MAP_6Fitur", "cw15_cal_isotonic")]["y_proba"],
    }
    cal_rows = []
    for label_name, base_key, tune_key in [
        ("Multinomial Logistic Regression (Baseline)", ("S2_Pruned_MAP_6Fitur", "Multinomial Logistic Regression (Baseline)"), None),
        ("KNN", ("S2_Pruned_MAP_6Fitur", "KNN"), None),
        ("Gaussian Naive Bayes", ("S2_Pruned_MAP_6Fitur", "Gaussian Naive Bayes"), None),
        ("Decision Tree", ("S2_Pruned_MAP_6Fitur", "Decision Tree"), None),
        ("SVM (Raw Platt)", None, ("S2_Pruned_MAP_6Fitur", "standard_default")),
        ("SVM + Calibrated Sigmoid", None, ("S2_Pruned_MAP_6Fitur", "cal_sigmoid")),
        ("SVM + Calibrated Isotonic", None, ("S2_Pruned_MAP_6Fitur", "cal_isotonic")),
        ("SVM (CW 1:1.5:1.5) + Isotonic", None, ("S2_Pruned_MAP_6Fitur", "cw15_cal_isotonic")),
    ]:
        src_row = fitted_base[base_key]["row"] if base_key else fitted_tuning[tune_key]["row"]
        cal_rows.append(
            {
                "Label": label_name,
                "Multiclass_Brier_Score": src_row["Multiclass_Brier_Score"],
                "Brier_High_Risk": src_row["Brier_High_Risk"],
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
        "model_path": model_path,
        "prep": prep,
    }


def _print_benchmark_summary(out: dict[str, Any]) -> None:
    df = out["results_df"]
    tuning_df = out["tuning_df"]
    best = out["best_row"]
    cm = out["best_cm"]

    base_df = df[df["Experiment_Track"] == "Base_Ablation_S1_S4"]
    display_cols = [
        "Scenario",
        "Algorithm",
        "CV_F1_Macro",
        "Test_Accuracy",
        "Test_F1_Macro",
        "Recall_Mid_Risk",
        "Recall_High_Risk",
        "Bin_AtRisk_Acc",
        "Bin_AtRisk_Recall",
        "Bin_AtRisk_Spec",
        "Bin_High_Acc",
        "Bin_High_Recall",
        "Bin_High_Spec",
        "Multiclass_Brier_Score",
        "Multiclass_ECE",
        "ECE_High_Risk",
    ]
    print("\n" + "=" * 108)
    print("MATERNA-AI — RINGKASAN ABLASI DASAR S1–S4 (TEST N = 91, 5-FOLD STRATIFIED CV)")
    print("=" * 108)
    print(base_df[display_cols].to_string(index=False))

    print("\n" + "=" * 108)
    print("MATERNA-AI — EKSPERIMEN TUNING MID RISK, COST MATRIX, KALIBRASI, & AMBANG OOF (S2 & S3)")
    print("=" * 108)
    print(tuning_df[display_cols + ["Decision_Rule"]].to_string(index=False))

    print("\n=== MODEL PRODUKSI TERPILIH (SELEKSI OOF BEBAS DATA LEAKAGE) ===")
    print(f"Skenario         : {best['Scenario']} -> {best['Features_Used']}")
    print(f"Algoritma        : {best['Algorithm']}")
    print(f"Aturan Keputusan : {best['Decision_Rule']}")
    print(f"Hyperparameter   : {best['Best_Params']}")
    print(f"CV F1-Macro OOF  : {best['CV_F1_Macro']:.4f} (+/- {best['CV_F1_Macro_Std']:.4f})")
    print(f"Test Accuracy    : {best['Test_Accuracy']:.4f}")
    print(f"Test F1-Macro    : {best['Test_F1_Macro']:.4f}")
    print(f"Recall Mid Risk  : {best['Recall_Mid_Risk']:.4f} (Precision={best['Precision_Mid_Risk']:.4f}, F1={best['F1_Mid_Risk']:.4f})")
    print(f"Recall High Risk : {best['Recall_High_Risk']:.4f} (Precision={best['Precision_High_Risk']:.4f}, F1={best['F1_High_Risk']:.4f})")
    print(f"Macro ROC-AUC    : {best['Macro_ROC_AUC']:.4f}")
    print(f"Brier (MC/High)  : {best['Multiclass_Brier_Score']:.4f} / {best['Brier_High_Risk']:.4f} (MC-ECE={best['Multiclass_ECE']:.4f}, ECE-High={best['ECE_High_Risk']:.4f})")
    print(
        f"Binary AtRisk    : Acc={best['Bin_AtRisk_Acc']:.4f} | Recall={best['Bin_AtRisk_Recall']:.4f} | Spec={best['Bin_AtRisk_Spec']:.4f}"
    )
    print(
        f"Binary HighAlert : Acc={best['Bin_High_Acc']:.4f} | Recall={best['Bin_High_Recall']:.4f} | Spec={best['Bin_High_Spec']:.4f}"
    )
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
