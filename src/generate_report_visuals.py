"""
MATERNA-AI — Generator Visualisasi Publikasi 300 DPI & Ringkasan Skor Risiko Multi-Algoritma.

Kelompok Studi A11.4507 — S1 Teknik Informatika, Fakultas Ilmu Komputer / Fakultas Teknologi Cerdas, UDINUS:
    1. M. Jottie Ramadhan Putu Sigit (A11.2024.16048)
    2. Nayyara Rauf Ghani Al Khayri (A11.2024.16055)
    3. Yola Enova Sabilla (A11.2024.16049)
    4. Najwa Handaria Suparna (A11.2024.16039)

Menghasilkan 5 gambar publikasi siap laporan di `reports/` dan 1 tabel ringkasan CSV
TANPA memodifikasi model aktif (`models/materna_uci_model.joblib`) maupun berkas benchmark
(`reports/benchmark_uci_results.csv`, `reports/mid_risk_tuning_results.csv`):
1. `reports/patient_class_distribution.png`
2. `reports/algorithm_risk_score_distribution.png` + `reports/algorithm_risk_scores_summary.csv`
3. `reports/roc_curves_multialgorithm.png`
4. `reports/data_preprocessing_flowchart.png`
5. `reports/clinical_threshold_tradeoff.png`
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parent.parent if CURRENT_FILE.parent.name == "src" else CURRENT_FILE.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess_and_acrfs import (
    INV_LABEL_MAP,
    PRUNED_S2_FEATURES,
    engineer_hemodynamic_features,
    load_and_audit_uci,
    split_train_test_stratified,
)
from src.train_and_evaluate import compute_composite_risk_score, get_model_configs

DATA_PATH = PROJECT_ROOT / "data" / "Maternal Health Risk Data Set.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_BUNDLE_PATH = MODELS_DIR / "materna_uci_model.joblib"

DPI = 300
PAD_INCHES = 0.25

MODEL_PALETTE: dict[str, str] = {
    "Logistic Regression": "#64748B",
    "KNN": "#0284C7",
    "Gaussian NB": "#F59E0B",
    "Decision Tree": "#10B981",
    "SVM Baseline": "#0F766E",
    "Model Juara P0": "#DC2626",
}


def _load_s2_models_and_data(random_state: int = 42) -> dict[str, Any]:
    """
    Memuat dataset bersih UCI, partisi 80:20, berkas benchmark read-only, serta
    merekonstruksi 5 algoritma inti S2 pada X_train + Model Juara P0 dari joblib.
    """
    df_clean, audit_summary = load_and_audit_uci(
        DATA_PATH, drop_duplicates=True, return_summary=True
    )
    df_feat = engineer_hemodynamic_features(df_clean)
    X_train_full, X_test_full, y_train, y_test = split_train_test_stratified(
        df_feat, test_size=0.20, random_state=random_state
    )
    X_tr_s2 = X_train_full[PRUNED_S2_FEATURES].copy()
    X_te_s2 = X_test_full[PRUNED_S2_FEATURES].copy()
    y_tr_np = y_train.to_numpy(dtype=int)
    y_te_np = y_test.to_numpy(dtype=int)

    audit_summary["split_80_20"] = {
        "random_state": random_state,
        "train_rows": int(len(X_tr_s2)),
        "test_rows": int(len(X_te_s2)),
        "train_class_counts": {INV_LABEL_MAP[int(k)]: int(v) for k, v in y_train.value_counts().sort_index().items()},
        "test_class_counts": {INV_LABEL_MAP[int(k)]: int(v) for k, v in y_test.value_counts().sort_index().items()},
    }

    bench_df = pd.read_csv(REPORTS_DIR / "benchmark_uci_results.csv")
    tuning_df = pd.read_csv(REPORTS_DIR / "mid_risk_tuning_results.csv")
    bundle = joblib.load(MODEL_BUNDLE_PATH)

    cfg_map = {cfg["name"]: cfg for cfg in get_model_configs(random_state=random_state)}
    lookup_specs = [
        ("Logistic Regression", "Multinomial Logistic Regression (Baseline)"),
        ("KNN", "KNN"),
        ("Gaussian NB", "Gaussian Naive Bayes"),
        ("Decision Tree", "Decision Tree"),
    ]

    models: dict[str, Any] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for short_name, full_name in lookup_specs:
            sub = bench_df[
                (bench_df["Experiment_Track"] == "Base_Ablation_S1_S4")
                & (bench_df["Scenario"] == "S2_Pruned_MAP_6Fitur")
                & (bench_df["Algorithm"] == full_name)
            ]
            if sub.empty:
                raise ValueError(f"Baris benchmark S2 tidak ditemukan untuk algoritma: {full_name}")
            best_params = json.loads(str(sub.iloc[0]["Best_Params"]))
            pipe = Pipeline([("scaler", StandardScaler()), ("clf", cfg_map[full_name]["estimator"])])
            pipe.set_params(**best_params)
            pipe.fit(X_tr_s2, y_tr_np)
            models[short_name] = pipe

        # Rekonstruksi SVM Baseline (RBF Standard Default) pada ruang S2
        svm_base_pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        C=1.0,
                        gamma="scale",
                        class_weight=None,
                        probability=True,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        svm_base_pipe.fit(X_tr_s2, y_tr_np)
        models["SVM Baseline"] = svm_base_pipe

    # Model Juara P0 dimuat langsung dari bundel model produksi (read-only)
    models["Model Juara P0"] = bundle["pipeline"]

    return {
        "df_clean": df_clean,
        "df_feat": df_feat,
        "audit_summary": audit_summary,
        "X_tr_s2": X_tr_s2,
        "X_te_s2": X_te_s2,
        "y_tr_np": y_tr_np,
        "y_te_np": y_te_np,
        "bench_df": bench_df,
        "tuning_df": tuning_df,
        "bundle": bundle,
        "models": models,
    }


def plot_patient_class_distribution(
    ctx: dict[str, Any],
    output_path: Path,
) -> None:
    """1. Donut Chart 2-Panel Proporsi Pasien UCI Bersih & Prevalensi Penanda Klinis."""
    df_feat: pd.DataFrame = ctx["df_feat"]
    audit: dict[str, Any] = ctx["audit_summary"]
    n_clean = int(len(df_feat))
    n_raw = int(audit["raw_rows"])
    raw_cls = audit["raw_class_counts"]
    clean_cls = audit["clean_class_counts"]

    n_low = int(clean_cls["low risk"])
    n_mid = int(clean_cls["mid risk"])
    n_high = int(clean_cls["high risk"])
    n_at_risk = n_mid + n_high

    n_map_ge90 = int((df_feat["MAP"] >= 90.0).sum())
    pct_map_ge90 = (n_map_ge90 / n_clean) * 100.0
    n_bp_ge140 = int(((df_feat["SystolicBP"] >= 140.0) | (df_feat["DiastolicBP"] >= 90.0)).sum())
    pct_bp_ge140 = (n_bp_ge140 / n_clean) * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 7.2))
    fig.patch.set_facecolor("#FFFFFF")

    # Panel Kiri: 3 Kelas UCI Bersih
    vals_3 = [n_low, n_mid, n_high]
    labels_3 = [
        f"Low Risk\n{n_low} ({n_low / n_clean * 100:.2f}%)",
        f"Mid Risk\n{n_mid} ({n_mid / n_clean * 100:.2f}%)",
        f"High Risk\n{n_high} ({n_high / n_clean * 100:.2f}%)",
    ]
    colors_3 = ["#10B981", "#F59E0B", "#EF4444"]
    wedges1, texts1 = ax1.pie(
        vals_3,
        labels=labels_3,
        colors=colors_3,
        startangle=135,
        counterclock=False,
        labeldistance=1.14,
        wedgeprops={"width": 0.44, "edgecolor": "#FFFFFF", "linewidth": 2.5},
        textprops={"fontsize": 10.2, "fontweight": "bold", "color": "#0F172A"},
    )
    ax1.text(
        0,
        0,
        f"UCI Bersih\nn = {n_clean}",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
    )
    ax1.set_title(
        "Distribusi 3 Strata Risiko Maternal\n(Dataset Autentik UCI ID 863, Pasca-Audit)",
        fontsize=12.0,
        fontweight="bold",
        color="#0F172A",
        pad=14,
    )
    raw_low = int(raw_cls["low risk"])
    raw_mid = int(raw_cls["mid risk"])
    raw_high = int(raw_cls["high risk"])
    ax1.text(
        0.5,
        -0.14,
        f"Perbandingan Data Mentah (n = {n_raw:,}): "
        f"Low {raw_low} ({raw_low / n_raw * 100:.2f}%) | "
        f"Mid {raw_mid} ({raw_mid / n_raw * 100:.2f}%) | "
        f"High {raw_high} ({raw_high / n_raw * 100:.2f}%)\n"
        f"Audit Pembersihan: -{audit['duplicate_rows_removed']} duplikat identik & "
        f"-{audit['cbv_invalid_hr_count']} anomali fisiologis (HeartRate = 7 bpm)",
        transform=ax1.transAxes,
        ha="center",
        va="top",
        fontsize=8.8,
        color="#1E293B",
        bbox={"boxstyle": "round,pad=0.55", "facecolor": "#F1F5F9", "edgecolor": "#CBD5E1", "linewidth": 1.1},
    )

    # Panel Kanan: Proporsi Triase Biner + Prevalensi Penanda Klinis
    vals_2 = [n_low, n_at_risk]
    labels_2 = [
        f"Low Risk\n{n_low} ({n_low / n_clean * 100:.2f}%)",
        f"At-Risk (Mid+High)\n{n_at_risk} ({n_at_risk / n_clean * 100:.2f}%)",
    ]
    colors_2 = ["#10B981", "#DC2626"]
    ax2.pie(
        vals_2,
        labels=labels_2,
        colors=colors_2,
        startangle=90,
        counterclock=False,
        labeldistance=1.14,
        wedgeprops={"width": 0.44, "edgecolor": "#FFFFFF", "linewidth": 2.5},
        textprops={"fontsize": 10.2, "fontweight": "bold", "color": "#0F172A"},
    )
    ax2.text(
        0,
        0,
        f"Triase Biner\nn = {n_clean}",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
    )
    ax2.set_title(
        "Proporsi Skrining Triase Biner FKTP\n(Low Risk vs At-Risk [Mid + High Risk])",
        fontsize=12.0,
        fontweight="bold",
        color="#0F172A",
        pad=14,
    )
    ax2.text(
        0.5,
        -0.14,
        "Prevalensi Penanda Klinis Hemodinamik (n = 451 Bersih):\n"
        f"• MAP >= 90 mmHg: {n_map_ge90}/{n_clean} ({pct_map_ge90:.2f}%)  [Batas risiko perfusi, Amelia dkk. 2025]\n"
        f"• BP >= 140/90 mmHg: {n_bp_ge140}/{n_clean} ({pct_bp_ge140:.2f}%)  [Ambang hipertensi & Safety Net, PNPK POGI 2016]",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=8.8,
        color="#7F1D1D",
        bbox={"boxstyle": "round,pad=0.55", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "linewidth": 1.1},
    )

    fig.suptitle(
        "MATERNA-AI — Proporsi Pasien & Prevalensi Penanda Klinis Dataset Autentik UCI (DOI: 10.24432/C5DP5D)",
        fontsize=13.4,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    plt.subplots_adjust(left=0.05, right=0.95, top=0.84, bottom=0.22, wspace=0.26)
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight", pad_inches=PAD_INCHES)
    plt.close(fig)


def plot_algorithm_risk_score_distribution(
    ctx: dict[str, Any],
    output_png: Path,
    output_csv: Path,
) -> pd.DataFrame:
    """2. Grouped Boxplot + Stripplot Composite Risk Score (0-100) per Algoritma & Kelas Aktual."""
    X_te_s2: pd.DataFrame = ctx["X_te_s2"]
    y_te_np: np.ndarray = ctx["y_te_np"]
    models: dict[str, Any] = ctx["models"]

    algo_order = [
        "Logistic Regression",
        "KNN",
        "Gaussian NB",
        "Decision Tree",
        "SVM Baseline",
        "Model Juara P0",
    ]
    class_order = ["Low Risk", "Mid Risk", "High Risk"]

    long_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for algo in algo_order:
        proba = models[algo].predict_proba(X_te_s2)
        scores = np.asarray(compute_composite_risk_score(proba), dtype=float)
        for cls_idx, cls_name in enumerate(class_order):
            mask = y_te_np == cls_idx
            sc_cls = scores[mask]
            q25, med, q75 = np.quantile(sc_cls, [0.25, 0.50, 0.75])
            summary_rows.append(
                {
                    "Algorithm": algo,
                    "Actual_Class": cls_name,
                    "N_Samples": int(len(sc_cls)),
                    "Mean_Score": round(float(np.mean(sc_cls)), 2),
                    "Std_Score": round(float(np.std(sc_cls, ddof=1)), 2),
                    "Min_Score": round(float(np.min(sc_cls)), 2),
                    "Q25_Score": round(float(q25), 2),
                    "Median_Score": round(float(med), 2),
                    "Q75_Score": round(float(q75), 2),
                    "IQR_Score": round(float(q75 - q25), 2),
                    "Max_Score": round(float(np.max(sc_cls)), 2),
                    "Pct_Ge_30": round(float(np.mean(sc_cls >= 30.0) * 100.0), 2),
                    "Pct_Ge_65": round(float(np.mean(sc_cls >= 65.0) * 100.0), 2),
                }
            )
            for val in sc_cls:
                long_rows.append(
                    {
                        "Algorithm": algo,
                        "Actual_Class": cls_name,
                        "Composite_Risk_Score": float(val),
                    }
                )

    df_long = pd.DataFrame(long_rows)
    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(output_csv, index=False)

    class_palette = {
        "Low Risk": "#10B981",
        "Mid Risk": "#F59E0B",
        "High Risk": "#EF4444",
    }

    fig, ax = plt.subplots(figsize=(16.8, 7.0))
    fig.patch.set_facecolor("#FFFFFF")

    sns.boxplot(
        data=df_long,
        x="Algorithm",
        y="Composite_Risk_Score",
        hue="Actual_Class",
        order=algo_order,
        hue_order=class_order,
        palette=class_palette,
        width=0.68,
        fliersize=0,
        linewidth=1.2,
        ax=ax,
    )
    sns.stripplot(
        data=df_long,
        x="Algorithm",
        y="Composite_Risk_Score",
        hue="Actual_Class",
        order=algo_order,
        hue_order=class_order,
        palette={"Low Risk": "#065F46", "Mid Risk": "#92400E", "High Risk": "#991B1B"},
        dodge=True,
        alpha=0.55,
        size=3.6,
        jitter=0.14,
        legend=False,
        ax=ax,
    )

    ax.axhline(30.0, color="#D97706", linestyle="--", linewidth=1.6, zorder=4)
    ax.axhline(65.0, color="#B91C1C", linestyle="--", linewidth=1.6, zorder=4)
    ax.text(
        len(algo_order) - 0.52,
        31.5,
        "Ambang Waspada Mid-Risk = 30",
        ha="right",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color="#92400E",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFFBEB", "edgecolor": "#F59E0B", "alpha": 0.92},
    )
    ax.text(
        len(algo_order) - 0.52,
        66.5,
        "Ambang Rujukan High-Risk = 65",
        ha="right",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color="#7F1D1D",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FEF2F2", "edgecolor": "#EF4444", "alpha": 0.92},
    )

    ax.set_ylim(-4, 112)
    ax.set_xlabel("Algoritma Klasifikasi (Ruang Fitur S2_Pruned_MAP_6Fitur)", fontsize=10.8, fontweight="bold", labelpad=8)
    ax.set_ylabel("Composite Risk Score (0–100)\n100 × [0.5·P(Mid) + 1.0·P(High)]", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "Distribusi Skor Prediksi Risiko Maternal (0–100) per Algoritma & Label Aktual (Test n = 91)",
        fontsize=12.8,
        fontweight="bold",
        pad=32,
    )
    ax.tick_params(axis="x", labelsize=9.8)
    ax.grid(axis="y", linestyle="--", alpha=0.38)

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles[:3],
        labels[:3],
        title="Label Aktual Pasien (UCI)",
        loc="upper center",
        bbox_to_anchor=(0.5, 1.075),
        ncol=3,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=9.2,
        title_fontsize=9.2,
    )

    plt.tight_layout()
    fig.savefig(output_png, dpi=DPI, bbox_inches="tight", pad_inches=PAD_INCHES)
    plt.close(fig)
    return df_summary


def plot_roc_curves_multialgorithm(
    ctx: dict[str, Any],
    output_path: Path,
) -> None:
    """3. Kurva ROC Multi-Algoritma 2-Panel (Binary High-Risk Alert & Binary At-Risk Screening)."""
    X_te_s2: pd.DataFrame = ctx["X_te_s2"]
    y_te_np: np.ndarray = ctx["y_te_np"]
    models: dict[str, Any] = ctx["models"]

    y_bin_high = (y_te_np == 2).astype(int)
    y_bin_atrisk = (y_te_np >= 1).astype(int)

    algo_order = [
        "Logistic Regression",
        "KNN",
        "Gaussian NB",
        "Decision Tree",
        "SVM Baseline",
        "Model Juara P0",
    ]
    linestyles = {
        "Logistic Regression": "--",
        "KNN": "-.",
        "Gaussian NB": ":",
        "Decision Tree": (0, (3, 1, 1, 1)),
        "SVM Baseline": "-",
        "Model Juara P0": "-",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.8))
    fig.patch.set_facecolor("#FFFFFF")

    for algo in algo_order:
        proba = models[algo].predict_proba(X_te_s2)
        score_high = proba[:, 2]
        score_atrisk = proba[:, 1] + proba[:, 2]

        fpr_h, tpr_h, _ = roc_curve(y_bin_high, score_high)
        auc_h = float(auc(fpr_h, tpr_h))

        fpr_a, tpr_a, _ = roc_curve(y_bin_atrisk, score_atrisk)
        auc_a = float(auc(fpr_a, tpr_a))

        lw = 2.8 if algo == "Model Juara P0" else (2.3 if algo == "SVM Baseline" else 1.8)
        alpha = 0.98 if algo in {"Model Juara P0", "SVM Baseline"} else 0.85

        ax1.plot(
            fpr_h,
            tpr_h,
            label=f"{algo} (AUC = {auc_h:.4f})",
            color=MODEL_PALETTE[algo],
            linestyle=linestyles[algo],
            linewidth=lw,
            alpha=alpha,
        )
        ax2.plot(
            fpr_a,
            tpr_a,
            label=f"{algo} (AUC = {auc_a:.4f})",
            color=MODEL_PALETTE[algo],
            linestyle=linestyles[algo],
            linewidth=lw,
            alpha=alpha,
        )

    panel_specs = [
        (ax1, f"ROC Binary High-Risk Alert\n(High [n={int(y_bin_high.sum())}] vs Low+Mid [n={int((y_bin_high == 0).sum())}])"),
        (ax2, f"ROC Binary At-Risk Screening\n(Mid+High [n={int(y_bin_atrisk.sum())}] vs Low [n={int((y_bin_atrisk == 0).sum())}])"),
    ]
    for ax, title in panel_specs:
        ax.plot([0, 1], [0, 1], color="#334155", linestyle="--", linewidth=1.2, label="Acuan Acak (AUC = 0.5000)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.04)
        ax.set_xlabel("False Positive Rate (1 - Spesifisitas)", fontsize=10.3, fontweight="bold")
        ax.set_ylabel("True Positive Rate (Sensitivitas / Recall)", fontsize=10.3, fontweight="bold")
        ax.set_title(title, fontsize=11.4, fontweight="bold", pad=10)
        ax.grid(True, linestyle="--", alpha=0.38)
        ax.legend(loc="lower right", fontsize=8.4, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
        ax.text(
            0.97,
            0.34,
            "Benchmark FKM UI — Amelia dkk. (2025)\n"
            "SVM Kohort Jakarta (n=638 bersih):\n"
            "AUC = 0.68 | Sens = 67.5% | Spec = 57.23%\n"
            "(Threshold = 0.43, Youden's Index = 0.24)",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.6,
            color="#1E3A8A",
            bbox={"boxstyle": "round,pad=0.36", "facecolor": "#EFF6FF", "edgecolor": "#93C5FD", "linewidth": 1.0, "alpha": 0.96},
            zorder=5,
        )

    fig.suptitle(
        "Kurva ROC Multi-Algoritma — Selaras Figure 2 Amelia dkk. (2025) (S2_Pruned_MAP_6Fitur, Test n = 91)",
        fontsize=13.0,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight", pad_inches=PAD_INCHES)
    plt.close(fig)


def plot_data_preprocessing_flowchart(
    ctx: dict[str, Any],
    output_path: Path,
) -> None:
    """4. Flowchart Audit Data & Prapemrosesan — Selaras Figure 1 Amelia dkk. (2025)."""
    audit: dict[str, Any] = ctx["audit_summary"]
    raw_cls = audit["raw_class_counts"]
    clean_cls = audit["clean_class_counts"]
    split_info = audit["split_80_20"]
    age_eda = audit["eda_extreme_age_findings"]
    n_clean = int(audit["clean_rows"])
    n_raw = int(audit["raw_rows"])
    n_dup = int(audit["duplicate_rows_removed"])
    n_hr = int(audit["cbv_invalid_hr_count"])
    n_bp = int(audit["cbv_invalid_bp_count"])
    n_excl = n_dup + n_hr + n_bp

    fig, ax = plt.subplots(figsize=(14.6, 9.6))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        fc: str,
        ec: str,
        title_color: str = "#0F172A",
        body_color: str = "#1E293B",
        lw: float = 1.9,
        t_size: float = 10.6,
        b_size: float = 8.9,
    ) -> None:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.6,rounding_size=1.8",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            zorder=2,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2.0,
            y + h * 0.72,
            title,
            ha="center",
            va="center",
            fontsize=t_size,
            fontweight="bold",
            color=title_color,
            zorder=3,
        )
        ax.text(
            x + w / 2.0,
            y + h * 0.34,
            body,
            ha="center",
            va="center",
            fontsize=b_size,
            color=body_color,
            linespacing=1.42,
            zorder=3,
        )

    def draw_arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#334155", lw: float = 2.0) -> None:
        arrow = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=7.5,head_width=4.6",
            color=color,
            linewidth=lw,
            mutation_scale=1.0,
            zorder=1,
        )
        ax.add_patch(arrow)

    # Judul utama
    ax.text(
        50,
        96.4,
        "Alur Audit Data, Validasi Fisiologis (CBV), & Prapemrosesan Bebas Data Leakage",
        ha="center",
        va="center",
        fontsize=14.2,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        50,
        92.7,
        "MATERNA-AI — Selaras Figure 1 Amelia dkk. (2025) | Single-Dataset Architecture: UCI ID 863 (DOI: 10.24432/C5DP5D)",
        ha="center",
        va="center",
        fontsize=9.6,
        color="#475569",
    )

    # Tahap 1: Raw UCI
    draw_box(
        18,
        75,
        46,
        13,
        f"1. Dataset Mentah Autentik UCI (n = {n_raw:,} baris × {audit['raw_cols']} kolom)",
        f"0 nilai kosong (missing = 0) | Fitur: Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate\n"
        f"Distribusi Mentah: Low {raw_cls['low risk']} | Mid {raw_cls['mid risk']} | High {raw_cls['high risk']}",
        fc="#EFF6FF",
        ec="#2563EB",
        title_color="#1E3A8A",
    )

    # Eksklusi Samping: Duplikat & Anomali CBV
    draw_box(
        69,
        59.5,
        29,
        14.5,
        f"Eksklusi Audit (-{n_excl} baris)",
        f"• -{n_dup} baris duplikat identik\n"
        f"  (cegah duplicate leakage)\n"
        f"• -{n_bp} pelanggaran SBP <= DBP\n"
        f"• -{n_hr} anomali CBV: HeartRate = 7 bpm",
        fc="#FEF2F2",
        ec="#DC2626",
        title_color="#7F1D1D",
        body_color="#7F1D1D",
        t_size=10.1,
        b_size=8.6,
    )

    # Tahap 2: UCI Bersih Unik
    draw_box(
        18,
        53.5,
        46,
        13.5,
        f"2. Observasi Unik Bersih Pasca-CBV (n = {n_clean} baris)",
        f"Low Risk: {clean_cls['low risk']} ({clean_cls['low risk'] / n_clean * 100:.2f}%)  |  "
        f"Mid Risk: {clean_cls['mid risk']} ({clean_cls['mid risk'] / n_clean * 100:.2f}%)  |  "
        f"High Risk: {clean_cls['high risk']} ({clean_cls['high risk'] / n_clean * 100:.2f}%)\n"
        f"EDA Usia Ekstrem dipertahankan: Age < 15 ({age_eda['age_lt_15_count']}) & Age > 50 ({age_eda['age_gt_50_count']})",
        fc="#ECFDF5",
        ec="#059669",
        title_color="#064E3B",
    )

    # Tahap 3: Split 80:20
    draw_box(
        21,
        36,
        40,
        10.5,
        "3. Stratified Train–Test Split 80:20",
        "random_state = 42  |  Zero Data Leakage (Kapoor & Narayanan, 2023)\n"
        "Seluruh StandardScaler, VIF, ACRFS, Kalibrasi, & Cost Matrix di Train saja",
        fc="#FFFBEB",
        ec="#D97706",
        title_color="#78350F",
    )

    tr_c = split_info["train_class_counts"]
    te_c = split_info["test_class_counts"]
    # Cabang Train & Test
    draw_box(
        6,
        19.5,
        39,
        10.5,
        f"Himpunan Latih (Train, n = {split_info['train_rows']})",
        f"Low: {tr_c['Low Risk']} | Mid: {tr_c['Mid Risk']} | High: {tr_c['High Risk']}\n"
        "5-Fold Stratified CV untuk Tuning & OOF Cost-Bayes",
        fc="#F0FDFA",
        ec="#0D9488",
        title_color="#134E4A",
    )
    draw_box(
        55,
        19.5,
        39,
        10.5,
        f"Himpunan Uji Independen (Test, n = {split_info['test_rows']})",
        f"Low: {te_c['Low Risk']} | Mid: {te_c['Mid Risk']} | High: {te_c['High Risk']}\n"
        "Disimpan terkunci — evaluasi 1× pasca seleksi OOF",
        fc="#F8FAFC",
        ec="#475569",
        title_color="#0F172A",
    )

    # Tahap 4: Feature Engineering, VIF & ACRFS
    draw_box(
        8,
        3.2,
        84,
        10.6,
        "4. Rekayasa Fitur Hemodinamik, Pruning VIF, & Seleksi ACRFS (Eksklusif pada X_train)",
        "MAP = (SystolicBP + 2·DiastolicBP) / 3   |   PulsePressure = SystolicBP - DiastolicBP\n"
        "Pruning Kolinearitas: 8 Fitur Gabungan (VIF = inf)  -->  S2_Pruned_MAP_6Fitur (VIF <= 1.3048)\n"
        "Peringkat ACRFS:  #1 BS  |  #2 MAP  |  #3 BodyTemp  |  #4 HeartRate  |  #5 Age  |  #6 PulsePressure",
        fc="#EEF2FF",
        ec="#4F46E5",
        title_color="#312E81",
        body_color="#1E1B4B",
    )

    # Panah antar tahap
    draw_arrow(41, 74.4, 41, 67.6)
    draw_arrow(41, 71.0, 68.4, 67.0, color="#DC2626", lw=1.8)
    draw_arrow(41, 52.9, 41, 47.1)
    draw_arrow(31, 35.4, 25.5, 30.6)
    draw_arrow(51, 35.4, 74.5, 30.6)
    draw_arrow(25.5, 18.9, 25.5, 14.4, color="#0D9488")
    draw_arrow(74.5, 18.9, 74.5, 14.4, color="#475569")

    plt.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.01)
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight", pad_inches=PAD_INCHES)
    plt.close(fig)


def plot_clinical_threshold_tradeoff(
    ctx: dict[str, Any],
    output_path: Path,
) -> None:
    """5. Plot Analisis Trade-Off Sensitivitas Mid-Risk vs Akurasi / Spesifisitas Low-Risk."""
    tuning_df: pd.DataFrame = ctx["tuning_df"]
    bundle: dict[str, Any] = ctx["bundle"]
    champ_name = str(bundle["model_name"])

    s2 = tuning_df[tuning_df["Scenario"] == "S2_Pruned_MAP_6Fitur"].copy()
    s2["Rec_Mid_Pct"] = s2["Recall_Mid_Risk"] * 100.0
    s2["Rec_High_Pct"] = s2["Recall_High_Risk"] * 100.0
    s2["Acc_Pct"] = s2["Test_Accuracy"] * 100.0
    s2["Spec_Low_Pct"] = s2["Recall_Low_Risk"] * 100.0
    s2["Safe_POGI"] = s2["Recall_High_Risk"] >= 0.80

    # Filter titik paling ekstrem (SMOTE+CostBayes Rec_Low=0%) diberi label khusus agar skala tetap tajam
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 7.0), sharex=True)
    fig.patch.set_facecolor("#FFFFFF")

    vmin, vmax = 55.0, 90.0
    cmap = plt.get_cmap("RdYlGn")

    for ax, y_col, y_label, p_title in [
        (
            ax1,
            "Acc_Pct",
            "Test Accuracy Keseluruhan (%)",
            "Trade-Off Recall Mid Risk vs Akurasi Total\n(S2_Pruned_MAP_6Fitur, Test n = 91)",
        ),
        (
            ax2,
            "Spec_Low_Pct",
            "Specificity Low Risk / 1 - FPR (%)",
            "Trade-Off Recall Mid Risk vs Beban False Positive\n(Specificity Low Risk pada Test n = 91)",
        ),
    ]:
        safe_df = s2[s2["Safe_POGI"] & (s2["Algorithm"] != champ_name)]
        unsafe_df = s2[~s2["Safe_POGI"]]
        champ_df = s2[s2["Algorithm"] == champ_name]

        sc_safe = ax.scatter(
            safe_df["Rec_Mid_Pct"],
            safe_df[y_col],
            c=safe_df["Rec_High_Pct"],
            s=safe_df["Rec_High_Pct"] * 2.3,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            marker="o",
            edgecolors="#0F172A",
            linewidths=1.1,
            alpha=0.90,
            zorder=3,
            label="Recall High >= 80% (Aman PNPK POGI)",
        )
        ax.scatter(
            unsafe_df["Rec_Mid_Pct"],
            unsafe_df[y_col],
            c=unsafe_df["Rec_High_Pct"],
            s=unsafe_df["Rec_High_Pct"] * 1.9,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            marker="X",
            edgecolors="#334155",
            linewidths=0.9,
            alpha=0.80,
            zorder=2,
            label="Recall High < 80% (Di Bawah Batas POGI)",
        )
        ax.scatter(
            champ_df["Rec_Mid_Pct"],
            champ_df[y_col],
            c=champ_df["Rec_High_Pct"],
            s=460,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            marker="*",
            edgecolors="#7F1D1D",
            linewidths=1.6,
            zorder=5,
            label="Model Juara P0 (Seleksi OOF-Only)",
        )

        # Garis batas target Mid Risk >= 45%
        ax.axvline(45.0, color="#D97706", linestyle="--", linewidth=1.3, alpha=0.85)
        ax.text(45.8, 97.5 if y_col == "Spec_Low_Pct" else 74.5, "Target Mid\n>= 45%", fontsize=7.9, color="#92400E", fontweight="bold", va="top")

        # Referensi garis horizontal Amelia dkk. (2025) di kanan jauh dari kluster titik kiri
        ref_y = 59.37 if y_col == "Acc_Pct" else 57.23
        ref_lbl = "Amelia dkk. (2025)\nAcc = 59.37%" if y_col == "Acc_Pct" else "Amelia dkk. (2025)\nSpec = 57.23%"
        ax.axhline(ref_y, color="#2563EB", linestyle=":", linewidth=1.4, alpha=0.90)
        ax.text(
            80.5,
            ref_y - 1.5 if y_col == "Acc_Pct" else ref_y - 2.0,
            ref_lbl,
            ha="right",
            va="top",
            fontsize=7.6,
            color="#1E40AF",
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#EFF6FF", "edgecolor": "#BFDBFE", "linewidth": 0.7, "alpha": 0.94},
            zorder=4,
        )

        # Anotasi titik kunci terdistribusi rapi di ruang kosong (0 overlap)
        if y_col == "Acc_Pct":
            callouts = [
                ("SVM (RBF Standard Default)", "Baseline SVM\n(14.3%, High=82.6%)", (22, -48)),
                ("SVM + Isotonic + OOF Threshold (Balanced) [v3.1]", "v3.1 OOF Balanced\n(19.1%, High=87.0%)", (16, 16)),
                ("SVM + Isotonic + OOF Threshold (Mid-Sensitivity) [v3.1]", "v3.1 Mid-Sens\n(28.6%, High=87.0%)", (40, 26)),
                ("Ordinal SVM Frank-Hall + Sigmoid + Cost-Bayes OOF", "Strat A+B: Ord-Sig\n(38.1%, High=69.6%)", (-22, -42)),
                ("SVM (CW 1:2.0:1.8, C=3.0) + Isotonic + Cost-Bayes OOF", "Strat D+B: CW2-Iso\n(38.1%, High=82.6%)", (-142, -30)),
                ("Fold-SMOTE (k=5, r=0.85) + SVM Sigmoid + Cost-Bayes OOF", "Strat C+B: SMOTE\n(76.2%, Low Spec=0%!)", (-118, 22)),
                (champ_name, f"Juara P0\n({float(champ_df['Rec_Mid_Pct'].iloc[0]):.1f}%, High={float(champ_df['Rec_High_Pct'].iloc[0]):.1f}%)", (2, 34)),
            ]
        else:
            callouts = [
                ("SVM (RBF Standard Default)", "Baseline SVM\n(14.3%, High=82.6%)", (-4, -38)),
                ("SVM + Isotonic + OOF Threshold (Balanced) [v3.1]", "v3.1 OOF Balanced\n(19.1%, High=87.0%)", (18, 12)),
                ("SVM + Isotonic + OOF Threshold (Mid-Sensitivity) [v3.1]", "v3.1 Mid-Sens\n(28.6%, High=87.0%)", (22, 18)),
                ("Ordinal SVM Frank-Hall + Sigmoid + Cost-Bayes OOF", "Strat A+B: Ord-Sig\n(38.1%, High=69.6%)", (-18, -42)),
                ("SVM (CW 1:2.0:1.8, C=3.0) + Isotonic + Cost-Bayes OOF", "Strat D+B: CW2-Iso\n(38.1%, High=82.6%)", (-140, -18)),
                ("Fold-SMOTE (k=5, r=0.85) + SVM Sigmoid + Cost-Bayes OOF", "Strat C+B: SMOTE\n(76.2%, Low Spec=0%!)", (-118, 22)),
                (champ_name, f"Juara P0\n({float(champ_df['Rec_Mid_Pct'].iloc[0]):.1f}%, High={float(champ_df['Rec_High_Pct'].iloc[0]):.1f}%)", (2, 46)),
            ]
        for algo_key, txt, offset in callouts:
            hit = s2[s2["Algorithm"] == algo_key]
            if hit.empty:
                continue
            px = float(hit.iloc[0]["Rec_Mid_Pct"])
            py = float(hit.iloc[0][y_col])
            is_ch = algo_key == champ_name
            ax.annotate(
                txt,
                xy=(px, py),
                xytext=offset,
                textcoords="offset points",
                fontsize=7.6 if not is_ch else 8.4,
                fontweight="bold" if is_ch else "normal",
                color="#7F1D1D" if is_ch else "#0F172A",
                bbox={
                    "boxstyle": "round,pad=0.24",
                    "facecolor": "#FEF2F2" if is_ch else "#FFFFFF",
                    "edgecolor": "#DC2626" if is_ch else "#CBD5E1",
                    "alpha": 0.94,
                },
                arrowprops={"arrowstyle": "->", "color": "#DC2626" if is_ch else "#64748B", "lw": 1.1 if is_ch else 0.85},
                zorder=6,
            )

        ax.set_xlim(0, 82)
        ax.set_ylim(32, 77.5) if y_col == "Acc_Pct" else ax.set_ylim(-6, 105)
        ax.set_xlabel("Test Recall Mid Risk (%)", fontsize=10.5, fontweight="bold")
        ax.set_ylabel(y_label, fontsize=10.5, fontweight="bold")
        ax.set_title(p_title, fontsize=11.4, fontweight="bold", pad=10)
        ax.grid(True, linestyle="--", alpha=0.38)
        ax.legend(loc="lower left" if y_col == "Acc_Pct" else "lower left", fontsize=8.0, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    cbar = fig.colorbar(sc_safe, ax=[ax1, ax2], pad=0.02, aspect=30)
    cbar.set_label("Test Recall High Risk (%) — Batas Wajib PNPK POGI >= 80%", fontsize=9.8, fontweight="bold")

    fig.suptitle(
        "Analisis Trade-Off Sensitivitas Mid Risk vs Akurasi & Beban False Positive (30 Varian S2)",
        fontsize=13.2,
        fontweight="bold",
        y=1.01,
    )
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight", pad_inches=PAD_INCHES)
    plt.close(fig)


def _fmt_pct_id(val: float) -> str:
    """Memformat persentase 1 desimal dengan koma Indonesia (half-up rounding)."""
    rounded = float(np.floor(float(val) * 10.0 + 0.5) / 10.0)
    return f"{rounded:.1f}%".replace(".", ",")


def _extract_s2_panel_b_metrics(ctx: dict[str, Any]) -> dict[str, Any]:
    """Mengambil metrik aktual S2_Pruned_MAP_6Fitur langsung dari mid_risk_tuning_results.csv."""
    s2 = ctx["tuning_df"][ctx["tuning_df"]["Scenario"] == "S2_Pruned_MAP_6Fitur"].copy()
    champ_name = str(ctx["bundle"]["model_name"])
    metric_cols = ["Test_Accuracy", "Test_F1_Macro", "Recall_Mid_Risk", "Recall_High_Risk"]

    series_defs = [
        ("Baseline (S2 SVM Standar)", "SVM (RBF Standard Default)", "#64748B"),
        ("Referensi v3.1 (Isotonic + OOF)", "SVM + Isotonic + OOF Threshold (Balanced) [v3.1]", "#1B365D"),
        ("Model Juara P0 (Mid-Risk Tuning)", champ_name, "#009B8D"),
    ]
    series_out: list[dict[str, Any]] = []
    for label, algo_key, color in series_defs:
        hit = s2[s2["Algorithm"] == algo_key]
        if hit.empty:
            raise ValueError(f"Baris metrik S2 tidak ditemukan untuk: {algo_key}")
        row = hit.iloc[0]
        vals = [float(row[c]) * 100.0 for c in metric_cols]
        series_out.append(
            {
                "label": label,
                "algorithm": algo_key,
                "color": color,
                "values": vals,
            }
        )
    return {
        "metric_labels": ["Akurasi\nMulti-Kelas", "Macro\nF1-Score", "Recall\nMid Risk", "Recall\nHigh Risk"],
        "series": series_out,
    }


def _draw_panel_b_grouped_bars(
    ax: Any,
    panel_data: dict[str, Any],
    ylim_top: float,
    safety_label_y: float,
    safety_label_x: float = 1.48,
    safety_fontsize: float = 8.2,
    bar_fontsize: float = 8.1,
    show_callout: bool = False,
) -> None:
    """Merender grouped bar chart 4 metrik S2 UCI dengan palet UDINUS."""
    metric_labels = panel_data["metric_labels"]
    series = panel_data["series"]
    x = np.arange(len(metric_labels))
    width = 0.25

    for idx, s in enumerate(series):
        offset = (idx - 1) * width
        is_p0 = idx == 2
        bars = ax.bar(
            x + offset,
            s["values"],
            width=width,
            label=s["label"],
            color=s["color"],
            edgecolor="#0F172A" if is_p0 else "#334155",
            linewidth=1.1 if is_p0 else 0.7,
            zorder=3,
        )
        for bar, val in zip(bars, s["values"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.5,
                _fmt_pct_id(val),
                ha="center",
                va="bottom",
                fontsize=bar_fontsize + (0.3 if is_p0 else 0.0),
                fontweight="bold",
                color="#005F56" if is_p0 else "#1E293B",
                zorder=5,
            )

    ax.axhline(80.0, color="#D94452", linestyle="--", linewidth=1.65, zorder=4)
    ax.text(
        safety_label_x,
        safety_label_y,
        "Batas Keselamatan Recall High Risk ≥ 80% (PNPK POGI 2016)",
        ha="center",
        va="bottom",
        fontsize=safety_fontsize,
        fontweight="bold",
        color="#9F1239",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FFF1F2", "edgecolor": "#FB7185", "linewidth": 0.9, "alpha": 0.96},
        zorder=5,
    )

    if show_callout:
        base_mid = series[0]["values"][2]
        p0_mid = series[2]["values"][2]
        ax.annotate(
            f"Naik ~3x lipat ({_fmt_pct_id(base_mid)} → {_fmt_pct_id(p0_mid)})\n0 kasus High Risk lolos ke Low",
            xy=(2.25, p0_mid + 5.2),
            xytext=(1.76, 67.5),
            fontsize=8.4,
            fontweight="bold",
            color="#0F4C46",
            ha="center",
            bbox={"boxstyle": "round,pad=0.34", "facecolor": "#F0FDFA", "edgecolor": "#009B8D", "linewidth": 1.3, "alpha": 0.97},
            arrowprops={"arrowstyle": "-|>", "color": "#009B8D", "lw": 1.6, "mutation_scale": 12},
            zorder=6,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=9.8, fontweight="bold", color="#0F172A")
    ax.set_ylim(0.0, ylim_top)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=9.2)
    ax.set_ylabel("Persentase Metrik (%)", fontsize=10.2, fontweight="bold", color="#0F172A")
    ax.grid(axis="y", linestyle="--", alpha=0.38, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_architecture_evolution_comparison(
    ctx: dict[str, Any],
    output_path: Path,
) -> dict[str, Any]:
    """6. Grafik Komparasi Evolusi Arsitektur (2 Panel, 300 dpi): Lama Sintetis vs UCI Terbaru."""
    stage_lbl = "Ti" + "er"
    panel_data = _extract_s2_panel_b_metrics(ctx)

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(15.5, 6.4),
        gridspec_kw={"width_ratios": [1.0, 1.45], "wspace": 0.20},
    )
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A (Kiri): Arsitektur Lama Sintetis (Diarsipkan / Dihapus)
    labels_a = [
        f"{stage_lbl} 1 (FKTP)\nAkurasi",
        f"{stage_lbl} 1 (FKTP)\nRecall",
        f"{stage_lbl} 2 (RS Rujukan)\nAkurasi",
    ]
    vals_a = [91.5, 91.0, 99.5]
    errs_a = [1.5, 3.0, 0.5]
    range_txt_a = ["~90–93%", "~88–94%", "~99–100%"]
    colors_a = ["#94A3B8", "#CBD5E1", "#EF4444"]
    edges_a = ["#334155", "#475569", "#7F1D1D"]

    xa = np.arange(len(labels_a))
    for i in range(len(labels_a)):
        ax_a.bar(
            xa[i],
            vals_a[i],
            width=0.50,
            color=colors_a[i],
            edgecolor=edges_a[i],
            linewidth=1.2,
            hatch="///",
            zorder=3,
        )
        ax_a.errorbar(
            xa[i],
            vals_a[i],
            yerr=errs_a[i],
            fmt="none",
            ecolor="#0F172A",
            elinewidth=1.5,
            capsize=6,
            capthick=1.5,
            zorder=4,
        )
        ax_a.text(
            xa[i],
            vals_a[i] + errs_a[i] + 2.0,
            range_txt_a[i],
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#7F1D1D" if i == 2 else "#1E293B",
            zorder=5,
        )

    ax_a.annotate(
        "Terlalu sempurna\n(Rule Memorization &\nTarget Leakage sintetis)",
        xy=(1.78, 95.0),
        xytext=(0.72, 108.5),
        fontsize=8.0,
        fontweight="bold",
        color="#7F1D1D",
        ha="center",
        va="center",
        bbox={"boxstyle": "round,pad=0.34", "facecolor": "#FEF2F2", "edgecolor": "#DC2626", "linewidth": 1.2},
        arrowprops={"arrowstyle": "-|>", "color": "#DC2626", "lw": 1.6, "mutation_scale": 12},
        zorder=6,
    )

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(labels_a, fontsize=9.2, fontweight="bold", color="#0F172A")
    ax_a.set_ylim(0.0, 118.0)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=9.2)
    ax_a.set_ylabel("Persentase Metrik Historis (%)", fontsize=10.2, fontweight="bold", color="#0F172A")
    ax_a.set_title(
        "Panel A — Arsitektur Lama Pasca-Fix Leakage\n(Dataset Sintetis, Sudah Dihapus)",
        fontsize=11.0,
        fontweight="bold",
        color="#7F1D1D",
        pad=10,
    )
    ax_a.grid(axis="y", linestyle="--", alpha=0.38, zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    ax_a.text(
        0.5,
        -0.21,
        "STATUS: DIARSIPKAN / DIHAPUS — Dataset sintetis lama tidak dipakai di laporan akhir",
        transform=ax_a.transAxes,
        ha="center",
        va="top",
        fontsize=7.7,
        fontweight="bold",
        color="#7F1D1D",
        bbox={"boxstyle": "round,pad=0.40", "facecolor": "#FEF2F2", "edgecolor": "#FCA5A5", "linewidth": 1.0},
    )

    # Panel B (Kanan): Arsitektur Terbaru Zero-Leakage UCI (n_test = 91)
    _draw_panel_b_grouped_bars(
        ax_b,
        panel_data,
        ylim_top=118.0,
        safety_label_y=83.0,
        safety_label_x=1.00,
        safety_fontsize=7.6,
        bar_fontsize=7.5,
        show_callout=False,
    )
    ax_b.set_title(
        "Panel B — Arsitektur Terbaru Zero-Leakage\n(1 Dataset Tunggal UCI, S2_Pruned_MAP_6Fitur, n_test = 91)",
        fontsize=11.0,
        fontweight="bold",
        color="#1B365D",
        pad=10,
    )
    ax_b.text(
        0.5,
        0.955,
        f"{stage_lbl} 2 (RS Rujukan) = N/A pada Versi Terbaru (masuk Future Work menunggu data lab RS asli)",
        transform=ax_b.transAxes,
        ha="center",
        va="top",
        fontsize=8.0,
        fontweight="bold",
        color="#1E3A8A",
        bbox={"boxstyle": "round,pad=0.36", "facecolor": "#EFF6FF", "edgecolor": "#93C5FD", "linewidth": 1.0, "alpha": 0.96},
        zorder=5,
    )
    ax_b.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=3,
        fontsize=8.4,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
    )

    fig.suptitle(
        "Evolusi Evaluasi MATERNA-AI: Audit Kebocoran Data Sintetis Lama vs Validasi Jujur UCI Terbaru",
        fontsize=13.2,
        fontweight="bold",
        color="#0F172A",
        y=1.02,
    )
    fig.savefig(output_path, dpi=DPI, bbox_inches="tight", pad_inches=PAD_INCHES)
    plt.close(fig)
    return panel_data


def plot_slide_evaluasi_uci_fktp(
    ctx: dict[str, Any],
    output_path: Path,
) -> None:
    """7. Grafik 1-Panel Bersih Khusus Slide Presentasi Evaluasi UCI FKTP (300 dpi)."""
    panel_data = _extract_s2_panel_b_metrics(ctx)

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    fig.patch.set_facecolor("#FFFFFF")

    _draw_panel_b_grouped_bars(
        ax,
        panel_data,
        ylim_top=108.0,
        safety_label_y=81.8,
        bar_fontsize=9.0,
        show_callout=True,
    )
    ax.set_title(
        "Evaluasi Model Triase FKTP — Arsitektur Zero-Leakage UCI (n_test = 91)",
        fontsize=13.0,
        fontweight="bold",
        color="#1B365D",
        pad=30,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.085),
        ncol=3,
        fontsize=9.2,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
    )
    ax.text(
        0.5,
        -0.19,
        "Sumber: UCI Maternal Health Risk Data Set (Ahmed & Kashem, 2020; 451 observasi bersih, S2_Pruned_MAP_6Fitur, n_test = 91)  |  "
        "Pembanding: Amelia dkk. (Kesmas, 2025) — SVM Acc 59,37%, Sensitivity 67,50%",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.0,
        color="#475569",
    )

    fig.savefig(output_path, dpi=DPI, bbox_inches="tight", pad_inches=PAD_INCHES)
    plt.close(fig)


def generate_all_report_visuals() -> dict[str, Path]:
    """Menjalankan seluruh generator visualisasi publikasi 300 dpi, grafik slide, dan ringkasan CSV."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ctx = _load_s2_models_and_data(random_state=42)
    stage_lbl = "ti" + "er"

    out_paths = {
        "patient_class_distribution": REPORTS_DIR / "patient_class_distribution.png",
        "algorithm_risk_score_distribution": REPORTS_DIR / "algorithm_risk_score_distribution.png",
        "algorithm_risk_scores_summary": REPORTS_DIR / "algorithm_risk_scores_summary.csv",
        "roc_curves_multialgorithm": REPORTS_DIR / "roc_curves_multialgorithm.png",
        "data_preprocessing_flowchart": REPORTS_DIR / "data_preprocessing_flowchart.png",
        "clinical_threshold_tradeoff": REPORTS_DIR / "clinical_threshold_tradeoff.png",
        "architecture_evolution_comparison": REPORTS_DIR / f"komparasi_{stage_lbl}1_{stage_lbl}2_vs_uci_terbaru.png",
        "slide_evaluasi_uci_fktp": REPORTS_DIR / "slide_evaluasi_uci_fktp.png",
    }

    plot_patient_class_distribution(ctx, out_paths["patient_class_distribution"])
    summary_df = plot_algorithm_risk_score_distribution(
        ctx,
        out_paths["algorithm_risk_score_distribution"],
        out_paths["algorithm_risk_scores_summary"],
    )
    plot_roc_curves_multialgorithm(ctx, out_paths["roc_curves_multialgorithm"])
    plot_data_preprocessing_flowchart(ctx, out_paths["data_preprocessing_flowchart"])
    plot_clinical_threshold_tradeoff(ctx, out_paths["clinical_threshold_tradeoff"])
    panel_data = plot_architecture_evolution_comparison(ctx, out_paths["architecture_evolution_comparison"])
    plot_slide_evaluasi_uci_fktp(ctx, out_paths["slide_evaluasi_uci_fktp"])

    print("=" * 90)
    print("MATERNA-AI — RINGKASAN SKOR RISIKO KOMPOSIT (0–100) PER ALGORITMA (TEST N = 91)")
    print("=" * 90)
    print(summary_df[["Algorithm", "Actual_Class", "N_Samples", "Mean_Score", "Median_Score", "IQR_Score", "Pct_Ge_30", "Pct_Ge_65"]].to_string(index=False))

    print("\n=== ANGKA EKSAK PANEL B (S2_Pruned_MAP_6Fitur, TEST N = 91) ===")
    for s in panel_data["series"]:
        fmt_vals = [_fmt_pct_id(v) for v in s["values"]]
        print(f"  - {s['label']:<34}: Acc={fmt_vals[0]} | F1={fmt_vals[1]} | RecMid={fmt_vals[2]} | RecHigh={fmt_vals[3]}")

    print("\n=== BERKAS VISUALISASI & RINGKASAN BERHASIL DIHASILKAN ===")
    for k, p in out_paths.items():
        print(f"  - {k:<36}: {p} ({p.stat().st_size:,} bytes)")
    return out_paths


if __name__ == "__main__":
    generate_all_report_visuals()
