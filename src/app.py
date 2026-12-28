"""
MATERNA-AI — Aplikasi Clinical Decision Support System (CDSS) Layanan Primer (FKTP).

Kelompok Studi A11.4507 — S1 Teknik Informatika, Fakultas Ilmu Komputer / Fakultas Teknologi Cerdas, UDINUS:
    - PIC Antarmuka Klinis Streamlit, Kalibrasi, Skor Risiko (0–100), SHAP, & Clinical Safety Net:
      Najwa Handaria Suparna (A11.2024.16039)
    - PIC Mode Skrining Kolektif Batch CSV Poli KIA & Evaluasi Komparatif Literatur:
      Yola Enova Sabilla (A11.2024.16049)
    - Tim Peneliti:
      1. M. Jottie Ramadhan Putu Sigit (A11.2024.16048)
      2. Nayyara Rauf Ghani Al Khayri (A11.2024.16055)
      3. Yola Enova Sabilla (A11.2024.16049)
      4. Najwa Handaria Suparna (A11.2024.16039)

Target Pengguna:
    Bidan & Dokter Umum di Fasilitas Kesehatan Tingkat Pertama (Puskesmas & Klinik Pratama)
    sebagai alat bantu triase skrining ANC awal, bukan pengganti diagnosis klinis Sp.OG.

Cara Menjalankan:
    streamlit run src/app.py
"""

from __future__ import annotations

import io
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parent.parent if CURRENT_FILE.parent.name == "src" else CURRENT_FILE.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess_and_acrfs import (
    INV_LABEL_MAP,
    UCI_CITATION,
    apply_clinical_safety_net,
    convert_glucose_mgdl_to_mmol,
    convert_glucose_mmol_to_mgdl,
    convert_temp_c_to_f,
    convert_temp_f_to_c,
    validate_patient_cbv,
)
from src.train_and_evaluate import compute_composite_risk_details
from src.xai_local import compute_local_feature_contributions

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_BUNDLE_PATH = MODELS_DIR / "materna_uci_model.joblib"
BENCHMARK_CSV_PATH = REPORTS_DIR / "benchmark_uci_results.csv"
MID_RISK_CSV_PATH = REPORTS_DIR / "mid_risk_tuning_results.csv"
VIF_CSV_PATH = REPORTS_DIR / "vif_diagnostics.csv"
ACRFS_CSV_PATH = REPORTS_DIR / "acrfs_ranking.csv"
AUDIT_JSON_PATH = REPORTS_DIR / "uci_audit_summary.json"
CLINICAL_PROTOCOL_PATH = REPORTS_DIR / "clinical_validation_protocol_fk_bidan.md"
FKM_UI_BENCHMARK_PATH = REPORTS_DIR / "fkm_ui_literature_benchmark.md"
MID_RISK_ERROR_ANALYSIS_PATH = REPORTS_DIR / "mid_risk_error_analysis.md"

STATIC_CSS = """
<style>
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
    }
    .fktp-header {
        background: linear-gradient(135deg, #0F172A 0%, #0F766E 100%);
        color: #FFFFFF;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        border-left: 6px solid #2DD4BF;
        margin-bottom: 1.1rem;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.16);
    }
    .fktp-header h1 {
        color: #FFFFFF;
        margin: 0 0 0.35rem 0;
        font-size: 1.65rem;
        font-weight: 800;
    }
    .fktp-header p {
        color: #E2E8F0;
        margin: 0;
        font-size: 0.96rem;
        line-height: 1.5;
    }
    .clinical-disclaimer {
        background-color: #FFFBEB;
        border: 1px solid #F59E0B;
        border-left: 6px solid #D97706;
        border-radius: 10px;
        padding: 0.9rem 1.2rem;
        color: #78350F;
        margin-bottom: 1rem;
        font-size: 0.92rem;
    }
    .hemo-card {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-top: 4px solid #0D9488;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
    }
    .risk-low {
        background-color: #ECFDF5;
        border: 1px solid #10B981;
        border-left: 6px solid #059669;
        color: #064E3B;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    .risk-mid {
        background-color: #FFFBEB;
        border: 1px solid #F59E0B;
        border-left: 6px solid #D97706;
        color: #78350F;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    .risk-high {
        background-color: #FEF2F2;
        border: 1px solid #EF4444;
        border-left: 6px solid #DC2626;
        color: #7F1D1D;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    .safety-net-alert {
        background-color: #FEF2F2;
        border: 2px solid #DC2626;
        border-radius: 10px;
        padding: 0.95rem 1.15rem;
        color: #7F1D1D;
        margin-bottom: 0.85rem;
        font-weight: 600;
    }
</style>
"""

FKTP_RECOMMENDATIONS: dict[int, dict[str, Any]] = {
    0: {
        "title": "Risiko Rendah (Low Risk) — Pemantauan ANC Rutin FKTP",
        "css_class": "risk-low",
        "actions": [
            "Lanjutkan pemeriksaan Antenatal Care (ANC) terpadu rutin sesuai jadwal minimal 6 kali di Puskesmas/Klinik Pratama.",
            "Dokumentasikan tekanan darah, MAP, dan kadar glukosa di Buku KIA.",
            "Berikan edukasi tanda bahaya kehamilan (nyeri kepala hebat, pandangan kabur, nyeri epigastrium, bengkak mendadak).",
        ],
    },
    1: {
        "title": "Risiko Sedang (Mid Risk) — Kewaspadaan Dini & Evaluasi Dokter Umum FKTP",
        "css_class": "risk-mid",
        "actions": [
            "Jadwalkan evaluasi ulang tekanan darah dan MAP lebih rapat (tiap 1–2 minggu) bersama Bidan & Dokter Umum Puskesmas.",
            "Lakukan pemeriksaan proteinuria urin carik celup (dipstick) serta verifikasi kadar gula darah puasa/sewaktu (skrining DM gestasional).",
            "Evaluasi faktor risiko preeklamsia sesuai PNPK POGI (2016) / KMK RI No. 91/2017 (jika usia gestasi <16 minggu dan terdapat faktor risiko majemuk, konsultasikan indikasi profilaksis aspirin dosis rendah & suplementasi kalsium dengan dokter).",
        ],
    },
    2: {
        "title": "Risiko Tinggi (High Risk) — Triage Prioritas & Rujukan Terencana ke Sp.OG / RS PONEK",
        "css_class": "risk-high",
        "actions": [
            "Segera lakukan konfirmasi ulang tekanan darah (ulang setelah istirahat 15 menit pada posisi tenang) dan pemeriksaan proteinuria dipstick di FKTP.",
            "Konsultasikan segera dengan Dokter Umum Puskesmas untuk penyiapan rujukan vertikal terencana/segera ke Dokter Sp.OG atau RS Rujukan PONEK.",
            "Bila ditemukan hipertensi berat (>=160/110 mmHg) atau tanda bahaya eklamsia, jalankan protokol stabilisasi awal FKTP (akses IV, pemantauan ketat, koordinasi rujukan gawat darurat obstetri) sesuai PNPK POGI (2016) / KMK RI No. 91/2017.",
        ],
    },
}

FEATURE_LABELS_ID: dict[str, str] = {
    "Age": "Usia Ibu (tahun)",
    "SystolicBP": "Tekanan Darah Sistolik (mmHg)",
    "DiastolicBP": "Tekanan Darah Diastolik (mmHg)",
    "BS": "Glukosa Darah (mmol/L)",
    "BodyTemp": "Suhu Tubuh (°F)",
    "HeartRate": "Denyut Nadi / Jantung (bpm)",
    "MAP": "Mean Arterial Pressure / MAP (mmHg)",
    "PulsePressure": "Pulse Pressure / PP (mmHg)",
}


def load_model_and_reports() -> dict[str, Any]:
    """Memuat bundel model terbaik serta seluruh tabel laporan eksperimen UCI."""
    if not MODEL_BUNDLE_PATH.exists():
        raise FileNotFoundError(
            f"Bundel model tidak ditemukan di {MODEL_BUNDLE_PATH}. "
            "Jalankan `python src/train_and_evaluate.py` terlebih dahulu."
        )
    bundle = joblib.load(MODEL_BUNDLE_PATH)
    benchmark_df = pd.read_csv(BENCHMARK_CSV_PATH) if BENCHMARK_CSV_PATH.exists() else pd.DataFrame()
    mid_risk_df = pd.read_csv(MID_RISK_CSV_PATH) if MID_RISK_CSV_PATH.exists() else pd.DataFrame()
    vif_df = pd.read_csv(VIF_CSV_PATH) if VIF_CSV_PATH.exists() else pd.DataFrame(bundle.get("vif_diagnostics", []))
    acrfs_df = pd.read_csv(ACRFS_CSV_PATH) if ACRFS_CSV_PATH.exists() else pd.DataFrame(bundle.get("acrfs_ranking", []))
    audit_summary = (
        json.loads(AUDIT_JSON_PATH.read_text(encoding="utf-8"))
        if AUDIT_JSON_PATH.exists()
        else bundle.get("audit_summary", {})
    )
    return {
        "bundle": bundle,
        "benchmark_df": benchmark_df,
        "mid_risk_df": mid_risk_df,
        "vif_df": vif_df,
        "acrfs_df": acrfs_df,
        "audit_summary": audit_summary,
    }


def build_feature_row(
    age: float,
    systolic_bp: float,
    diastolic_bp: float,
    bs_mmol: float,
    body_temp_f: float,
    heart_rate: float,
    feature_names: list[str],
) -> tuple[pd.DataFrame, float, float]:
    """Menyusun baris fitur masukan sesuai daftar fitur model aktif termasuk MAP & PulsePressure."""
    map_val = (float(systolic_bp) + 2.0 * float(diastolic_bp)) / 3.0
    pp_val = float(systolic_bp) - float(diastolic_bp)
    full_record = {
        "Age": float(age),
        "SystolicBP": float(systolic_bp),
        "DiastolicBP": float(diastolic_bp),
        "BS": float(bs_mmol),
        "BodyTemp": float(body_temp_f),
        "HeartRate": float(heart_rate),
        "MAP": map_val,
        "PulsePressure": pp_val,
    }
    x_df = pd.DataFrame([{col: full_record[col] for col in feature_names}])
    return x_df, map_val, pp_val


def run_fktp_triage_inference(
    bundle: dict[str, Any],
    age: float,
    systolic_bp: float,
    diastolic_bp: float,
    bs_mmol: float,
    body_temp_f: float,
    heart_rate: float,
) -> dict[str, Any]:
    """
    Menjalankan alur inferensi FKTP lengkap:
    1. Clinical Boundary Validation (CBV)
    2. Rekayasa fitur hemodinamik (MAP & PulsePressure)
    3. Prediksi probabilitas & kelas dengan ambang OOF terkalibrasi
    4. Clinical Safety Net deterministik (PNPK POGI (2016) / KMK RI No. 91/2017)
    5. Penjelasan kontribusi fitur lokal Exact Coalition Shapley
    """
    cbv = validate_patient_cbv(
        systolic_bp=systolic_bp,
        diastolic_bp=diastolic_bp,
        heart_rate=heart_rate,
        age=age,
        bs_mmol=bs_mmol,
        body_temp_f=body_temp_f,
    )
    if not cbv["is_valid"]:
        return {"cbv": cbv, "status": "blocked"}

    feature_names = list(bundle["feature_names"])
    x_df, map_val, pp_val = build_feature_row(
        age=age,
        systolic_bp=systolic_bp,
        diastolic_bp=diastolic_bp,
        bs_mmol=bs_mmol,
        body_temp_f=body_temp_f,
        heart_rate=heart_rate,
        feature_names=feature_names,
    )

    pipeline = bundle["pipeline"]
    proba = pipeline.predict_proba(x_df)[0]
    pred_class = int(pipeline.predict(x_df)[0])

    safety_res = apply_clinical_safety_net(
        pred_class=pred_class,
        proba=proba,
        systolic_bp=systolic_bp,
        diastolic_bp=diastolic_bp,
    )
    risk_score_info = compute_composite_risk_details(
        probs=proba,
        systolic_bp=systolic_bp,
        diastolic_bp=diastolic_bp,
    )

    xai_res = compute_local_feature_contributions(
        pipeline=pipeline,
        x_instance_df=x_df,
        X_background_df=bundle["X_train_background"],
        target_class=2,
    )

    return {
        "status": "ok",
        "cbv": cbv,
        "x_df": x_df,
        "map_val": map_val,
        "pulse_pressure": pp_val,
        "safety": safety_res,
        "risk_score": risk_score_info,
        "xai": xai_res,
    }


def generate_fktp_referral_summary_txt(
    triage: dict[str, Any],
    bundle: dict[str, Any],
    age: float,
    systolic_bp: float,
    diastolic_bp: float,
    bs_mgdl: float,
    bs_mmol: float,
    temp_c: float,
    temp_f: float,
    heart_rate: float,
    patient_id: str = "ANC-FKTP-001",
    timestamp_str: str | None = None,
) -> str:
    """Menyusun teks Surat Rujukan Ringkas / Ringkasan Triase FKTP siap tempel ke rekam medis."""
    if triage.get("status") != "ok":
        raise ValueError("Ringkasan rujukan hanya dapat dibuat untuk masukan pasien yang lolos CBV.")

    ts = timestamp_str or datetime.now().strftime("%Y-%m-%d %H:%M:%S WIB")
    safety = triage["safety"]
    rs = triage["risk_score"]
    xai = triage["xai"]
    final_cls = int(safety["final_class"])
    rec = FKTP_RECOMMENDATIONS[final_cls]
    map_val = float(triage["map_val"])
    pp_val = float(triage["pulse_pressure"])
    map_note = "Waspada Perfusi (MAP >= 90 mmHg)" if map_val >= 90.0 else "Normotensif (MAP < 90 mmHg)"
    sn_status = "AKTIF — ESKALASI KE HIGH RISK" if safety["safety_net_triggered"] else "TIDAK AKTIF (Konkordan / Normotensif)"

    xai_pairs = sorted(
        zip(xai["feature_names"], xai["feature_values"], xai["shap_values"]),
        key=lambda item: abs(item[2]),
        reverse=True,
    )

    lines = [
        "========================================================================",
        "RINGKASAN TRIASE & SURAT RUJUKAN RINGKAS SKRINING MATERNAL FKTP",
        "Sistem Pendukung Keputusan Klinis: MATERNA-AI (Puskesmas / Klinik Pratama)",
        "========================================================================",
        f"Tanggal/Waktu Skrining : {ts}",
        f"ID Pasien / Reg. KIA   : {patient_id}",
        f"Model Aktif            : {bundle['model_name']} ({bundle['scenario_name']})",
        f"Aturan Keputusan       : {bundle.get('decision_rule', 'oof_threshold')}",
        "",
        "[1] DATA TANDA VITAL & PARAMETER KLINIS PASIEN",
        f"- Usia Ibu               : {float(age):.0f} tahun",
        f"- Tekanan Darah (TD)     : {float(systolic_bp):.0f}/{float(diastolic_bp):.0f} mmHg",
        f"- Mean Arterial Pressure : {map_val:.2f} mmHg [{map_note}]",
        f"- Pulse Pressure (PP)    : {pp_val:.1f} mmHg",
        f"- Glukosa Darah (BS)     : {float(bs_mgdl):.1f} mg/dL ({float(bs_mmol):.2f} mmol/L)",
        f"- Suhu Tubuh             : {float(temp_c):.1f} °C ({float(temp_f):.2f} °F)",
        f"- Denyut Nadi / Jantung  : {float(heart_rate):.0f} bpm",
        "",
        "[2] HASIL TRIASE & KALIBRASI PROBABILITAS",
        f"- Strata Risiko Akhir    : {safety['final_label']} — {rec['title']}",
        f"- Prediksi Awal Model ML : {safety['original_label']}",
        f"- Skor Indeks Risiko     : {rs['final_risk_score']:.1f} / 100 (Skor ML Murni: {rs['raw_risk_score']:.1f} / 100)",
        (
            f"- Rincian Probabilitas   : Low Risk = {safety['probabilities']['Low Risk']*100:.1f}% | "
            f"Mid Risk = {safety['probabilities']['Mid Risk']*100:.1f}% | "
            f"High Risk = {safety['probabilities']['High Risk']*100:.1f}%"
        ),
        f"- Clinical Safety Net    : {sn_status}",
        f"- Alasan Keputusan       : {safety['reason']}",
        f"- Catatan Skor Risiko    : {rs['score_adjustment_note']}",
    ]

    if triage["cbv"]["warnings"]:
        lines.append("- Peringatan Klinis CBV  : " + " | ".join(triage["cbv"]["warnings"]))

    lines.extend(
        [
            "",
            "[3] KONTRIBUSI FAKTOR LOKAL (EXACT COALITION SHAPLEY — P[HIGH RISK])",
        ]
    )
    for fname, fval, sval in xai_pairs:
        label_id = FEATURE_LABELS_ID.get(fname, fname)
        lines.append(f"- {label_id:<38}: nilai={fval:.2f} | kontribusi={sval:+.4f}")

    lines.extend(
        [
            "",
            "[4] REKOMENDASI TINDAK LANJUT PRAKTIK FKTP (BUKU KIA & PNPK POGI (2016) / KMK RI No. 91/2017)",
        ]
    )
    for idx, act in enumerate(rec["actions"], start=1):
        lines.append(f"{idx}. {act}")

    lines.extend(
        [
            "",
            "CATATAN KLINIS: Dokumen ini merupakan alat bantu triase skrining awal ANC di FKTP",
            "dan BUKAN pengganti diagnosis definitif dokter Sp.OG. Konfirmasi proteinuria dipstick",
            "dan evaluasi klinis lanjutan wajib dilakukan sesuai kewenangan tenaga kesehatan.",
            "========================================================================",
        ]
    )
    return "\n".join(lines)


def generate_fktp_referral_summary_csv(
    triage: dict[str, Any],
    bundle: dict[str, Any],
    age: float,
    systolic_bp: float,
    diastolic_bp: float,
    bs_mgdl: float,
    bs_mmol: float,
    temp_c: float,
    temp_f: float,
    heart_rate: float,
    patient_id: str = "ANC-FKTP-001",
    timestamp_str: str | None = None,
) -> str:
    """Menghasilkan ringkasan triase & rujukan FKTP dalam format CSV terstruktur (1 baris)."""
    if triage.get("status") != "ok":
        raise ValueError("Ringkasan CSV hanya dapat dibuat untuk masukan pasien yang lolos CBV.")

    ts = timestamp_str or datetime.now().strftime("%Y-%m-%d %H:%M:%S WIB")
    safety = triage["safety"]
    rs = triage["risk_score"]
    rec = FKTP_RECOMMENDATIONS[int(safety["final_class"])]

    row_df = pd.DataFrame(
        [
            {
                "Screening_Timestamp": ts,
                "PatientID": patient_id,
                "Model_Name": bundle["model_name"],
                "Scenario_Name": bundle["scenario_name"],
                "Age": round(float(age), 1),
                "SystolicBP_mmHg": round(float(systolic_bp), 1),
                "DiastolicBP_mmHg": round(float(diastolic_bp), 1),
                "MAP_mmHg": round(float(triage["map_val"]), 2),
                "PulsePressure_mmHg": round(float(triage["pulse_pressure"]), 1),
                "BS_mgdl": round(float(bs_mgdl), 2),
                "BS_mmol": round(float(bs_mmol), 4),
                "BodyTemp_C": round(float(temp_c), 2),
                "BodyTemp_F": round(float(temp_f), 2),
                "HeartRate_bpm": round(float(heart_rate), 1),
                "ML_Predicted_Label": safety["original_label"],
                "Final_Triage_Label": safety["final_label"],
                "Raw_Composite_Risk_Score": rs["raw_risk_score"],
                "Composite_Risk_Score": rs["final_risk_score"],
                "Score_Adjustment_Note": rs["score_adjustment_note"],
                "Prob_Low_Risk": round(float(safety["probabilities"]["Low Risk"]), 4),
                "Prob_Mid_Risk": round(float(safety["probabilities"]["Mid Risk"]), 4),
                "Prob_High_Risk": round(float(safety["probabilities"]["High Risk"]), 4),
                "Safety_Net_Triggered": bool(safety["safety_net_triggered"]),
                "Safety_Net_Reason": safety["reason"],
                "CBV_Warnings": " | ".join(triage["cbv"]["warnings"]),
                "FKTP_Recommendations": " | ".join(rec["actions"]),
            }
        ]
    )
    return row_df.to_csv(index=False)


def get_anc_batch_template_df() -> pd.DataFrame:
    """Menyediakan template contoh 5 pasien Poli KIA FKTP untuk mode skrining kolektif (Batch CSV)."""
    return pd.DataFrame(
        [
            {
                "PatientID": "KIA-001",
                "Age": 25,
                "SystolicBP": 110,
                "DiastolicBP": 70,
                "BS_mgdl": 108.0,
                "BodyTemp_C": 36.7,
                "HeartRate": 76,
            },
            {
                "PatientID": "KIA-002",
                "Age": 24,
                "SystolicBP": 120,
                "DiastolicBP": 80,
                "BS_mgdl": 126.0,
                "BodyTemp_C": 37.8,
                "HeartRate": 80,
            },
            {
                "PatientID": "KIA-003",
                "Age": 33,
                "SystolicBP": 130,
                "DiastolicBP": 85,
                "BS_mgdl": 216.0,
                "BodyTemp_C": 37.1,
                "HeartRate": 86,
            },
            {
                "PatientID": "KIA-004",
                "Age": 22,
                "SystolicBP": 142,
                "DiastolicBP": 82,
                "BS_mgdl": 108.0,
                "BodyTemp_C": 36.6,
                "HeartRate": 74,
            },
            {
                "PatientID": "KIA-005",
                "Age": 14,
                "SystolicBP": 115,
                "DiastolicBP": 75,
                "BS_mgdl": 105.0,
                "BodyTemp_C": 36.7,
                "HeartRate": 80,
            },
        ]
    )


def get_anc_batch_template_csv() -> str:
    """Mengembalikan string CSV template 5 pasien Poli KIA FKTP."""
    return get_anc_batch_template_df().to_csv(index=False)


def _extract_numeric_field(row: pd.Series, col_name: str) -> float | None:
    if col_name not in row.index:
        return None
    val = pd.to_numeric(row[col_name], errors="coerce")
    if pd.isna(val) or not np.isfinite(float(val)):
        return None
    return float(val)


def process_batch_anc_dataframe(
    df_input: pd.DataFrame,
    bundle: dict[str, Any],
) -> pd.DataFrame:
    """
    Memproses unggahan kolektif Poli KIA (Batch CSV) secara tangguh:
    - Mendukung otomatis kolom FKTP (`BS_mgdl`, `BodyTemp_C`) maupun UCI (`BS`, `BodyTemp`).
    - Menjalankan validasi CBV per baris dan menandai anomali tanpa menghentikan seluruh batch.
    - Menghitung MAP & PulsePressure, inferensi model, serta Clinical Safety Net PNPK POGI (2016) / KMK RI No. 91/2017.
    """
    if df_input.empty:
        raise ValueError("Berkas CSV Poli KIA kosong; tidak ada baris pasien untuk diproses.")

    feature_names = list(bundle["feature_names"])
    pipeline = bundle["pipeline"]
    out_rows: list[dict[str, Any]] = []

    for idx, (_, row) in enumerate(df_input.iterrows(), start=1):
        pid_raw = row["PatientID"] if "PatientID" in df_input.columns and pd.notna(row["PatientID"]) else f"ANC-{idx:03d}"
        patient_id = str(pid_raw).strip() or f"ANC-{idx:03d}"

        age_val = _extract_numeric_field(row, "Age")
        sbp_val = _extract_numeric_field(row, "SystolicBP")
        dbp_val = _extract_numeric_field(row, "DiastolicBP")
        hr_val = _extract_numeric_field(row, "HeartRate")

        bs_mgdl = _extract_numeric_field(row, "BS_mgdl")
        bs_mmol = _extract_numeric_field(row, "BS")
        if bs_mmol is None and bs_mgdl is not None:
            bs_mmol = convert_glucose_mgdl_to_mmol(bs_mgdl) if bs_mgdl > 0.0 else bs_mgdl
        elif bs_mgdl is None and bs_mmol is not None:
            bs_mgdl = convert_glucose_mmol_to_mgdl(bs_mmol) if bs_mmol > 0.0 else bs_mmol

        temp_c = _extract_numeric_field(row, "BodyTemp_C")
        temp_f = _extract_numeric_field(row, "BodyTemp")
        if temp_f is None and temp_c is not None:
            temp_f = convert_temp_c_to_f(temp_c)
        elif temp_c is None and temp_f is not None:
            temp_c = convert_temp_f_to_c(temp_f)

        missing_fields = [
            name
            for name, val in [
                ("Age", age_val),
                ("SystolicBP", sbp_val),
                ("DiastolicBP", dbp_val),
                ("BS/BS_mgdl", bs_mmol),
                ("BodyTemp/BodyTemp_C", temp_f),
                ("HeartRate", hr_val),
            ]
            if val is None
        ]

        map_val = (
            round((sbp_val + 2.0 * dbp_val) / 3.0, 2)
            if (sbp_val is not None and dbp_val is not None)
            else np.nan
        )
        pp_val = (
            round(sbp_val - dbp_val, 1)
            if (sbp_val is not None and dbp_val is not None)
            else np.nan
        )

        if missing_fields:
            out_rows.append(
                {
                    "PatientID": patient_id,
                    "Age": age_val,
                    "SystolicBP": sbp_val,
                    "DiastolicBP": dbp_val,
                    "MAP_mmHg": map_val,
                    "PulsePressure_mmHg": pp_val,
                    "BS_mgdl": round(bs_mgdl, 1) if bs_mgdl is not None else np.nan,
                    "BS": round(bs_mmol, 3) if bs_mmol is not None else np.nan,
                    "BodyTemp_C": round(temp_c, 2) if temp_c is not None else np.nan,
                    "BodyTemp": round(temp_f, 2) if temp_f is not None else np.nan,
                    "HeartRate": hr_val,
                    "Is_Valid": False,
                    "Validation_Status": "ANOMALI INPUT / DATA KOSONG",
                    "Validation_Notes": f"Kolom kosong atau non-numerik: {', '.join(missing_fields)}",
                    "ML_Predicted_Label": "TIDAK DIPROSES",
                    "Final_Triage_Label": "ANOMALI INPUT",
                    "Raw_Risk_Score_0_100": np.nan,
                    "Risk_Score_0_100": np.nan,
                    "Risk_Score_Note": "-",
                    "Prob_Low_Risk": np.nan,
                    "Prob_Mid_Risk": np.nan,
                    "Prob_High_Risk": np.nan,
                    "Safety_Net_Triggered": False,
                    "Safety_Net_Reason": "-",
                    "Recommended_Action": "Lengkapi dan verifikasi ulang pengukuran tanda vital pasien.",
                }
            )
            continue

        cbv = validate_patient_cbv(
            systolic_bp=sbp_val,
            diastolic_bp=dbp_val,
            heart_rate=hr_val,
            age=age_val,
            bs_mmol=bs_mmol,
            body_temp_f=temp_f,
        )

        if not cbv["is_valid"]:
            out_rows.append(
                {
                    "PatientID": patient_id,
                    "Age": age_val,
                    "SystolicBP": sbp_val,
                    "DiastolicBP": dbp_val,
                    "MAP_mmHg": map_val,
                    "PulsePressure_mmHg": pp_val,
                    "BS_mgdl": round(bs_mgdl, 1),
                    "BS": round(bs_mmol, 3),
                    "BodyTemp_C": round(temp_c, 2),
                    "BodyTemp": round(temp_f, 2),
                    "HeartRate": hr_val,
                    "Is_Valid": False,
                    "Validation_Status": "ANOMALI FISIOLOGIS (CBV)",
                    "Validation_Notes": " | ".join(cbv["errors"]),
                    "ML_Predicted_Label": "DIBLOKIR CBV",
                    "Final_Triage_Label": "ANOMALI INPUT",
                    "Raw_Risk_Score_0_100": np.nan,
                    "Risk_Score_0_100": np.nan,
                    "Risk_Score_Note": "-",
                    "Prob_Low_Risk": np.nan,
                    "Prob_Mid_Risk": np.nan,
                    "Prob_High_Risk": np.nan,
                    "Safety_Net_Triggered": False,
                    "Safety_Net_Reason": "-",
                    "Recommended_Action": "Ukur ulang tanda vital pasien sesuai batas fisiologis klinis.",
                }
            )
            continue

        x_df, _, _ = build_feature_row(
            age=age_val,
            systolic_bp=sbp_val,
            diastolic_bp=dbp_val,
            bs_mmol=bs_mmol,
            body_temp_f=temp_f,
            heart_rate=hr_val,
            feature_names=feature_names,
        )
        proba = pipeline.predict_proba(x_df)[0]
        pred_cls = int(pipeline.predict(x_df)[0])
        safety = apply_clinical_safety_net(
            pred_class=pred_cls,
            proba=proba,
            systolic_bp=sbp_val,
            diastolic_bp=dbp_val,
        )
        rs_batch = compute_composite_risk_details(
            probs=proba,
            systolic_bp=sbp_val,
            diastolic_bp=dbp_val,
        )
        rec_first = FKTP_RECOMMENDATIONS[int(safety["final_class"])]["actions"][0]
        val_status = "VALID (PERHATIAN USIA EKSTREM)" if cbv["warnings"] else "VALID"
        val_notes = " | ".join(cbv["warnings"]) if cbv["warnings"] else "Lolos CBV"

        out_rows.append(
            {
                "PatientID": patient_id,
                "Age": age_val,
                "SystolicBP": sbp_val,
                "DiastolicBP": dbp_val,
                "MAP_mmHg": map_val,
                "PulsePressure_mmHg": pp_val,
                "BS_mgdl": round(bs_mgdl, 1),
                "BS": round(bs_mmol, 3),
                "BodyTemp_C": round(temp_c, 2),
                "BodyTemp": round(temp_f, 2),
                "HeartRate": hr_val,
                "Is_Valid": True,
                "Validation_Status": val_status,
                "Validation_Notes": val_notes,
                "ML_Predicted_Label": safety["original_label"],
                "Final_Triage_Label": safety["final_label"],
                "Raw_Risk_Score_0_100": rs_batch["raw_risk_score"],
                "Risk_Score_0_100": rs_batch["final_risk_score"],
                "Risk_Score_Note": rs_batch["score_adjustment_note"],
                "Prob_Low_Risk": round(float(safety["probabilities"]["Low Risk"]), 4),
                "Prob_Mid_Risk": round(float(safety["probabilities"]["Mid Risk"]), 4),
                "Prob_High_Risk": round(float(safety["probabilities"]["High Risk"]), 4),
                "Safety_Net_Triggered": bool(safety["safety_net_triggered"]),
                "Safety_Net_Reason": safety["reason"],
                "Recommended_Action": rec_first,
            }
        )

    return pd.DataFrame(out_rows)


def _render_xai_bar_chart(xai_res: dict[str, Any]) -> plt.Figure:
    names = [FEATURE_LABELS_ID.get(f, f) for f in xai_res["feature_names"]]
    vals = np.array(xai_res["shap_values"], dtype=float)
    raw_feats = xai_res["feature_values"]

    order = np.argsort(np.abs(vals))
    names_ord = [names[i] for i in order]
    vals_ord = vals[order]
    raw_ord = [raw_feats[i] for i in order]

    colors = ["#DC2626" if v > 0 else "#0D9488" for v in vals_ord]
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    bars = ax.barh(names_ord, vals_ord, color=colors, edgecolor="#1E293B", linewidth=0.6)
    ax.axvline(0.0, color="#334155", linewidth=1.1)

    max_abs = max(float(np.max(np.abs(vals_ord))), 0.05)
    ax.set_xlim(-max_abs * 1.38, max_abs * 1.38)
    ax.set_xlabel("Kontribusi Shapley Lokal terhadap Probabilitas High Risk", fontsize=9.5, fontweight="bold")
    ax.set_title(
        f"Penjelasan Lokal Pasien | Base={xai_res['base_value']:.3f} -> "
        f"P(High Risk)={xai_res['predicted_prob']:.3f}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    for bar, v, raw_v in zip(bars, vals_ord, raw_ord):
        ha = "left" if v >= 0 else "right"
        offset = max_abs * 0.03 if v >= 0 else -max_abs * 0.03
        ax.text(
            v + offset,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:+.4f} (nilai={raw_v:.2f})",
            va="center",
            ha=ha,
            fontsize=8.3,
            color="#0F172A",
        )

    plt.tight_layout()
    return fig


def _init_session_defaults() -> None:
    defaults = {
        "inp_patient_id": "ANC-FKTP-001",
        "inp_age": 26,
        "inp_sbp": 115,
        "inp_dbp": 75,
        "inp_hr": 78,
        "bs_unit": "mg/dL (Standar FKTP Indonesia)",
        "inp_bs_mgdl": 108.0,
        "inp_bs_mmol": 6.0,
        "temp_unit": "°C (Termometer Klinis Indonesia)",
        "inp_temp_c": 36.7,
        "inp_temp_f": 98.06,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _apply_preset(patient_id: str, age: int, sbp: int, dbp: int, bs_mgdl: float, temp_c: float, hr: int) -> None:
    st.session_state["inp_patient_id"] = patient_id
    st.session_state["inp_age"] = age
    st.session_state["inp_sbp"] = sbp
    st.session_state["inp_dbp"] = dbp
    st.session_state["inp_hr"] = hr
    st.session_state["bs_unit"] = "mg/dL (Standar FKTP Indonesia)"
    st.session_state["inp_bs_mgdl"] = bs_mgdl
    st.session_state["inp_bs_mmol"] = round(convert_glucose_mgdl_to_mmol(bs_mgdl), 2)
    st.session_state["temp_unit"] = "°C (Termometer Klinis Indonesia)"
    st.session_state["inp_temp_c"] = temp_c
    st.session_state["inp_temp_f"] = round(convert_temp_c_to_f(temp_c), 2)


def main() -> None:
    st.set_page_config(
        page_title="MATERNA-AI FKTP — Skrining Awal Risiko Maternal",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(STATIC_CSS, unsafe_allow_html=True)
    _init_session_defaults()

    artifacts = load_model_and_reports()
    bundle = artifacts["bundle"]
    benchmark_df = artifacts["benchmark_df"]
    mid_risk_df = artifacts["mid_risk_df"]
    vif_df = artifacts["vif_df"]
    acrfs_df = artifacts["acrfs_df"]
    audit_summary = artifacts["audit_summary"]
    best_metrics = bundle["metrics"]

    # Sidebar Ringkasan Model & Audit
    st.sidebar.title("MATERNA-AI (FKTP CDSS)")
    st.sidebar.caption("Triase Skrining ANC Awal — Bidan & Dokter Umum Puskesmas / Klinik Pratama")
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Model Aktif Terkalibrasi**")
    st.sidebar.info(
        f"Algoritma: **{bundle['model_name']}**\n\n"
        f"Skenario: **{bundle['scenario_name']}**\n\n"
        f"Fitur ({len(bundle['feature_names'])}): `{', '.join(bundle['feature_names'])}`\n\n"
        f"- Test Accuracy: **{best_metrics['Test_Accuracy']*100:.2f}%**\n"
        f"- Test F1-Macro: **{best_metrics['Test_F1_Macro']:.4f}**\n"
        f"- Test QWK: **{best_metrics.get('Test_QWK', 0.0):.4f}**\n"
        f"- Recall Mid Risk: **{best_metrics.get('Recall_Mid_Risk', 0.0)*100:.2f}%**\n"
        f"- Recall High Risk: **{best_metrics['Recall_High_Risk']*100:.2f}%**\n"
        f"- Multiclass Brier: **{best_metrics.get('Multiclass_Brier_Score', 0.0):.4f}**\n"
        f"- Multiclass ECE: **{best_metrics.get('Multiclass_ECE', 0.0):.4f}**\n"
        f"- ECE High Risk: **{best_metrics['ECE_High_Risk']:.4f}**"
    )
    st.sidebar.markdown("**Integritas Data UCI**")
    st.sidebar.write(
        f"- Mentah: `{audit_summary.get('raw_rows', 1014)}` baris\n"
        f"- Duplikat dihapus: `{audit_summary.get('duplicate_rows_removed', 562)}` baris\n"
        f"- Anomali CBV dihapus: `{audit_summary.get('cbv_invalid_hr_count', 1)}` baris\n"
        f"- Bersih akhir: `{audit_summary.get('clean_rows', 451)}` baris (Train 360 / Test 91)"
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Tim Peneliti (A11.4507 — UDINUS)**")
    st.sidebar.caption(
        "1. M. Jottie Ramadhan Putu Sigit (`A11.2024.16048`)\n"
        "2. Nayyara Rauf Ghani Al Khayri (`A11.2024.16055`)\n"
        "3. Yola Enova Sabilla (`A11.2024.16049`)\n"
        "4. Najwa Handaria Suparna (`A11.2024.16039`)\n\n"
        "Dosen Pengampu: Abu Salam, M.Kom"
    )

    # Header Utama
    st.markdown(
        f"""
        <div class="fktp-header">
            <h1>MATERNA-AI: Sistem Bantu Triase Skrining Dini Risiko Maternal di FKTP</h1>
            <p>
                Dikembangkan khusus untuk <b>Bidan dan Dokter Umum di Puskesmas &amp; Klinik Pratama (FKTP)</b>
                menggunakan dataset autentik <i>UCI Maternal Health Risk</i> (zero data leakage),
                rekayasa hemodinamik <b>MAP &amp; Pulse Pressure</b>, model aktif <b>{bundle['model_name']}</b>
                (<code>{bundle.get('decision_rule', 'cost_bayes')}</code>),
                dan <i>Clinical Safety Net</i> PNPK POGI (2016) / KMK RI No. 91/2017.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="clinical-disclaimer">
            <b>Peringatan &amp; Etika Klinis (CDSS Scope):</b> Sistem ini dirancang semata-mata sebagai alat bantu <b>triase skrining awal ANC di FKTP</b>,
            <b>BUKAN alat diagnosis medis definitif maupun pengganti keputusan klinis bidan atau dokter (Sp.OG)</b>.
            Dataset publik UCI telah teranonimkan tanpa memuat data pribadi pasien serta tidak mencakup proteinuria urin maupun biomarker organ target;
            setiap kasus terindikasi hipertensi atau tanda bahaya wajib dikonfirmasi klinis dan dirujuk sesuai PNPK POGI (2016) / KMK RI No. 91/2017.
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2 = st.tabs(
        [
            "1. Skrining Pasien Tunggal & Surat Rujukan FKTP",
            "2. Mode Skrining Kolektif Poli KIA (Batch CSV)",
        ]
    )

    # =========================================================================
    # TAB 1: SKRINING PASIEN TUNGGAL & EKSPOR SURAT RUJUKAN FKTP
    # =========================================================================
    with tab1:
        st.subheader("Vignet Kasus Simulasi ANC (Praktik FKTP & Uji Validasi Klinis)")
        p_col1, p_col2, p_col3 = st.columns(3)
        if p_col1.button("Kasus A: Kehamilan Normal (Low Risk)", width="stretch"):
            _apply_preset("ANC-VIG-A", age=25, sbp=110, dbp=70, bs_mgdl=108.0, temp_c=36.7, hr=76)
        if p_col2.button("Kasus B: TD Ambang + Hiperglikemia Ringan (Mid Risk)", width="stretch"):
            _apply_preset("ANC-VIG-B", age=24, sbp=120, dbp=80, bs_mgdl=126.0, temp_c=37.8, hr=80)
        if p_col3.button("Kasus C: Hipertensi >=140/90 & MAP >=105 (High Risk)", width="stretch"):
            _apply_preset("ANC-VIG-C", age=34, sbp=145, dbp=92, bs_mgdl=126.0, temp_c=36.8, hr=84)

        col_in, col_out = st.columns([1.05, 1.35], gap="large")

        with col_in:
            st.markdown("#### Input Tanda Vital & Laboratorium Sederhana FKTP")
            patient_id = st.text_input("ID Pasien / No. Register KIA", key="inp_patient_id")
            age = st.number_input("Usia Ibu (Tahun)", min_value=1, max_value=90, key="inp_age", step=1)

            bp_c1, bp_c2 = st.columns(2)
            sbp = bp_c1.number_input("Tekanan Sistolik (mmHg)", min_value=40, max_value=260, key="inp_sbp", step=1)
            dbp = bp_c2.number_input("Tekanan Diastolik (mmHg)", min_value=20, max_value=180, key="inp_dbp", step=1)

            hr = st.number_input("Denyut Nadi / Jantung Ibu (bpm)", min_value=1, max_value=250, key="inp_hr", step=1)

            bs_unit = st.radio(
                "Satuan Pengukuran Glukosa Darah (BS)",
                options=["mg/dL (Standar FKTP Indonesia)", "mmol/L (Standar Dataset UCI)"],
                key="bs_unit",
                horizontal=True,
            )
            if bs_unit.startswith("mg/dL"):
                bs_mgdl = st.number_input(
                    "Kadar Glukosa Darah (mg/dL)",
                    min_value=20.0,
                    max_value=600.0,
                    key="inp_bs_mgdl",
                    step=1.0,
                )
                bs_mmol = convert_glucose_mgdl_to_mmol(bs_mgdl)
            else:
                bs_mmol = st.number_input(
                    "Kadar Glukosa Darah (mmol/L)",
                    min_value=1.0,
                    max_value=35.0,
                    key="inp_bs_mmol",
                    step=0.1,
                )
                bs_mgdl = convert_glucose_mmol_to_mgdl(bs_mmol)

            temp_unit = st.radio(
                "Satuan Pengukuran Suhu Tubuh",
                options=["°C (Termometer Klinis Indonesia)", "°F (Standar Dataset UCI)"],
                key="temp_unit",
                horizontal=True,
            )
            if temp_unit.startswith("°C"):
                temp_c = st.number_input(
                    "Suhu Tubuh (°C)",
                    min_value=30.0,
                    max_value=43.0,
                    key="inp_temp_c",
                    step=0.1,
                )
                temp_f = convert_temp_c_to_f(temp_c)
            else:
                temp_f = st.number_input(
                    "Suhu Tubuh (°F)",
                    min_value=86.0,
                    max_value=110.0,
                    key="inp_temp_f",
                    step=0.1,
                )
                temp_c = convert_temp_f_to_c(temp_f)

            map_preview = (float(sbp) + 2.0 * float(dbp)) / 3.0
            pp_preview = float(sbp) - float(dbp)
            map_status = "Waspada Perfusi (MAP >= 90 mmHg)" if map_preview >= 90.0 else "Normotensif (MAP < 90 mmHg)"

            st.markdown(
                f"""
                <div class="hemo-card">
                    <b>Kalkulator Hemodinamik &amp; Konversi Satuan UCI Otomatis</b><br/>
                    &bull; <b>MAP:</b> {map_preview:.2f} mmHg ({map_status})<br/>
                    &bull; <b>Pulse Pressure:</b> {pp_preview:.1f} mmHg<br/>
                    &bull; <b>Glukosa Terkonversi:</b> {bs_mgdl:.1f} mg/dL &rarr; <b>{bs_mmol:.2f} mmol/L</b> (÷ 18.0)<br/>
                    &bull; <b>Suhu Terkonversi:</b> {temp_c:.1f} °C &rarr; <b>{temp_f:.2f} °F</b>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_out:
            st.markdown("#### Hasil Evaluasi Triase & Penjelasan Kontribusi Fitur Lokal")
            triage = run_fktp_triage_inference(
                bundle=bundle,
                age=age,
                systolic_bp=sbp,
                diastolic_bp=dbp,
                bs_mmol=bs_mmol,
                body_temp_f=temp_f,
                heart_rate=hr,
            )

            for warn_msg in triage["cbv"]["warnings"]:
                st.warning(warn_msg)

            if triage["status"] == "blocked":
                for err_msg in triage["cbv"]["errors"]:
                    st.error(err_msg)
                st.info("Perbaiki nilai masukan di sebelah kiri agar sesuai batas fisiologis klinis (CBV).")
            else:
                safety = triage["safety"]
                rs = triage["risk_score"]
                final_cls = safety["final_class"]
                rec = FKTP_RECOMMENDATIONS[final_cls]

                if safety["safety_net_triggered"]:
                    st.markdown(
                        f"""
                        <div class="safety-net-alert">
                            ⚠️ CLINICAL SAFETY NET AKTIF (PNPK POGI 2016):<br/>
                            {safety['reason']}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.markdown(
                    f"""
                    <div class="{rec['css_class']}">
                        <h4 style="margin:0 0 0.4rem 0;">Status Triase Akhir: {rec['title']}</h4>
                        <p style="margin:0;">
                            <b>Skor Indeks Risiko Maternal: {rs['final_risk_score']:.1f} / 100</b> |
                            Prediksi Model ML ({bundle['model_name']}): <b>{safety['original_label']}</b><br/>
                            Alasan Keputusan: {safety['reason']}<br/>
                            Catatan Skor: {rs['score_adjustment_note']}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                m0, m1, m2, m3 = st.columns(4)
                m0.metric("Skor Indeks Risiko (0–100)", f"{rs['final_risk_score']:.1f} / 100")
                m1.metric("Prob. Low Risk", f"{safety['probabilities']['Low Risk']*100:.1f}%")
                m2.metric("Prob. Mid Risk", f"{safety['probabilities']['Mid Risk']*100:.1f}%")
                m3.metric("Prob. High Risk", f"{safety['probabilities']['High Risk']*100:.1f}%")

                st.markdown("**Rekomendasi Tindak Lanjut Praktik FKTP (Bidan / Dokter Umum):**")
                for act in rec["actions"]:
                    st.markdown(f"- {act}")

                clean_pid = str(patient_id).strip() or "ANC-FKTP-001"
                referral_txt = generate_fktp_referral_summary_txt(
                    triage=triage,
                    bundle=bundle,
                    age=age,
                    systolic_bp=sbp,
                    diastolic_bp=dbp,
                    bs_mgdl=bs_mgdl,
                    bs_mmol=bs_mmol,
                    temp_c=temp_c,
                    temp_f=temp_f,
                    heart_rate=hr,
                    patient_id=clean_pid,
                )
                referral_csv = generate_fktp_referral_summary_csv(
                    triage=triage,
                    bundle=bundle,
                    age=age,
                    systolic_bp=sbp,
                    diastolic_bp=dbp,
                    bs_mgdl=bs_mgdl,
                    bs_mmol=bs_mmol,
                    temp_c=temp_c,
                    temp_f=temp_f,
                    heart_rate=hr,
                    patient_id=clean_pid,
                )

                dl_c1, dl_c2 = st.columns(2)
                dl_c1.download_button(
                    label="Unduh Surat Rujukan Ringkas FKTP (.txt)",
                    data=referral_txt,
                    file_name=f"rujukan_fktp_{clean_pid}.txt",
                    mime="text/plain",
                    width="stretch",
                )
                dl_c2.download_button(
                    label="Unduh Ringkasan Triase Pasien (.csv)",
                    data=referral_csv,
                    file_name=f"ringkasan_triase_{clean_pid}.csv",
                    mime="text/csv",
                    width="stretch",
                )

                st.markdown("**Penjelasan Kontribusi Fitur Lokal (Exact Coalition Shapley):**")
                xai_res = triage["xai"]
                fig_xai = _render_xai_bar_chart(xai_res)
                st.pyplot(fig_xai, clear_figure=True)
                plt.close(fig_xai)

                stats = bundle.get("train_feature_stats", {})
                xai_table = pd.DataFrame(
                    {
                        "Fitur": [FEATURE_LABELS_ID.get(f, f) for f in xai_res["feature_names"]],
                        "Nilai Pasien": [round(v, 3) for v in xai_res["feature_values"]],
                        "Median Data Latih": [stats.get(f, {}).get("median", None) for f in xai_res["feature_names"]],
                        "Kontribusi Shapley (P[High Risk])": [round(v, 4) for v in xai_res["shap_values"]],
                    }
                )
                st.dataframe(xai_table, width="stretch", hide_index=True)

    # =========================================================================
    # TAB 2: MODE SKRINING KOLEKTIF POLI KIA (BATCH CSV)
    # =========================================================================
    with tab2:
        st.subheader("Mode Skrining Kolektif Poli KIA (Batch CSV Puskesmas / Klinik Pratama)")
        st.markdown(
            "Unggah daftar pasien ANC harian Poli KIA dalam format CSV (mendukung kolom standar FKTP "
            "`PatientID, Age, SystolicBP, DiastolicBP, BS_mgdl, BodyTemp_C, HeartRate` maupun kolom standar UCI "
            "`BS` & `BodyTemp`). Baris anomali fisiologis ditandai otomatis tanpa menghentikan pemrosesan baris lainnya."
        )

        tpl_col1, tpl_col2 = st.columns([1.0, 1.5])
        with tpl_col1:
            st.download_button(
                label="Unduh Template CSV Pasien ANC (5 Contoh)",
                data=get_anc_batch_template_csv(),
                file_name="template_batch_poli_kia_anc.csv",
                mime="text/csv",
                width="stretch",
            )
            use_sample_batch = st.checkbox(
                "Simulasikan langsung menggunakan 5 data contoh Template Poli KIA",
                value=True,
                key="chk_use_sample_batch",
            )
        with tpl_col2:
            uploaded_batch = st.file_uploader(
                "Unggah File CSV Pasien Poli KIA (.csv)",
                type=["csv"],
                key="uploader_batch_csv",
            )

        batch_input_df: pd.DataFrame | None = None
        if uploaded_batch is not None:
            raw_bytes = uploaded_batch.getvalue()
            batch_input_df = pd.read_csv(io.BytesIO(raw_bytes))
        elif use_sample_batch:
            batch_input_df = get_anc_batch_template_df()

        if batch_input_df is not None:
            try:
                batch_out_df = process_batch_anc_dataframe(batch_input_df, bundle)
                n_total = len(batch_out_df)
                n_low = int((batch_out_df["Final_Triage_Label"] == "Low Risk").sum())
                n_mid = int((batch_out_df["Final_Triage_Label"] == "Mid Risk").sum())
                n_high = int((batch_out_df["Final_Triage_Label"] == "High Risk").sum())
                n_anom = int((~batch_out_df["Is_Valid"]).sum())
                n_sn = int(batch_out_df["Safety_Net_Triggered"].sum())

                b1, b2, b3, b4, b5, b6 = st.columns(6)
                b1.metric("Total Pasien", f"{n_total}")
                b2.metric("Low Risk", f"{n_low}")
                b3.metric("Mid Risk", f"{n_mid}")
                b4.metric("High Risk", f"{n_high}")
                b5.metric("Safety Net Aktif", f"{n_sn}")
                b6.metric("Anomali CBV", f"{n_anom}")

                st.dataframe(batch_out_df, width="stretch", hide_index=True)

                st.download_button(
                    label="Unduh Hasil Triase Kolektif Poli KIA (.csv)",
                    data=batch_out_df.to_csv(index=False),
                    file_name="hasil_triase_kolektif_poli_kia.csv",
                    mime="text/csv",
                    width="stretch",
                )
            except Exception as exc:
                st.error(f"Gagal memproses berkas CSV kolektif: {exc}")

    # =========================================================================
    # PANEL DOKUMENTASI RISET, DIAGNOSTIK MODEL, & INSTRUMEN VALIDASI
    # =========================================================================
    st.markdown("---")
    with st.expander(
        "Dokumentasi Riset, Diagnostik Model (VIF, ACRFS, Kalibrasi Mid Risk), & Instrumen Validasi (FKM UI / FK-Bidan)",
        expanded=False,
    ):
        st.subheader("A. Diagnostik Multikolinearitas (VIF) & Seleksi Fitur ACRFS pada Data Latih (n=360)")
        c_vif, c_acrfs = st.columns(2)
        with c_vif:
            st.markdown("**Perbandingan VIF: 8 Fitur Gabungan vs S1 Asli vs S2 Pruned**")
            st.dataframe(vif_df, width="stretch", hide_index=True)
        with c_acrfs:
            st.markdown("**Peringkat ACRFS Pasca-Pruning VIF (Ruang S2, X_train)**")
            st.dataframe(acrfs_df, width="stretch", hide_index=True)

        acrfs_img = REPORTS_DIR / "acrfs_ranking.png"
        if acrfs_img.exists():
            st.image(str(acrfs_img), caption="Peringkat ACRFS dan Pengurangan VIF (S1 vs S2)", width="stretch")

        st.markdown("---")
        st.subheader("B. Benchmark Studi Ablasi S1–S4 × 5 Algoritma (Test n=91)")
        if not benchmark_df.empty:
            base_show = benchmark_df[benchmark_df["Experiment_Track"] == "Base_Ablation_S1_S4"] if "Experiment_Track" in benchmark_df.columns else benchmark_df
            show_cols = [
                "Scenario",
                "Algorithm",
                "Num_Features",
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
                "Macro_ROC_AUC",
                "Multiclass_Brier_Score",
                "Multiclass_ECE",
                "ECE_High_Risk",
            ]
            valid_cols = [c for c in show_cols if c in base_show.columns]
            st.dataframe(base_show[valid_cols], width="stretch", hide_index=True)

        comp_img = REPORTS_DIR / "model_comparison.png"
        if comp_img.exists():
            st.image(str(comp_img), caption="Perbandingan Test F1-Macro dan Recall Kelas High Risk (S1–S4)", width="stretch")

        st.markdown("---")
        st.subheader("C. Mitigasi Mid-Risk Collapse (Strategi A–D), QWK, & Kalibrasi Sigmoid vs Isotonic (Test n=91)")
        k1, k2, k3, k4, k5, k6, k7, k8 = st.columns(8)
        k1.metric("Model Aktif", f"{bundle['scenario_name']}")
        k2.metric("Test Accuracy", f"{best_metrics['Test_Accuracy']*100:.2f}%")
        k3.metric("Test F1-Macro", f"{best_metrics['Test_F1_Macro']:.4f}")
        k4.metric("Test QWK", f"{best_metrics.get('Test_QWK', 0.0):.4f}")
        k5.metric("Recall Mid Risk", f"{best_metrics.get('Recall_Mid_Risk', 0.0)*100:.2f}%")
        k6.metric("Recall High Risk", f"{best_metrics['Recall_High_Risk']*100:.2f}%")
        k7.metric("Multiclass ECE", f"{best_metrics.get('Multiclass_ECE', 0.0):.4f}")
        k8.metric("ECE High Risk", f"{best_metrics['ECE_High_Risk']:.4f}")

        if not mid_risk_df.empty:
            st.markdown("**Eksperimen Strategi A (Ordinal Frank-Hall), B (Cost-Bayes OOF), C (Fold-SMOTE k=5), & D (Asymmetric CW + Sigmoid vs Isotonic):**")
            show_mr_cols = [
                "Strategy_Group",
                "Scenario",
                "Algorithm",
                "Decision_Rule",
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
                "Bin_High_Recall",
                "Multiclass_Brier_Score",
                "Multiclass_ECE",
                "Brier_High_Risk",
                "ECE_High_Risk",
            ]
            st.dataframe(mid_risk_df[[c for c in show_mr_cols if c in mid_risk_df.columns]], width="stretch", hide_index=True)

        cm_img = REPORTS_DIR / "confusion_matrix.png"
        if cm_img.exists():
            st.image(str(cm_img), caption="Perbandingan Confusion Matrix 3x3: Baseline vs v3.1 vs Model Juara P0 Terbaru (Test n=91)", width="stretch")

        cal_img = REPORTS_DIR / "calibration_reliability.png"
        if cal_img.exists():
            st.image(str(cal_img), caption="Reliability Diagram Sigmoid vs Isotonic, Multiclass Brier & ECE (S2)", width="stretch")

        st.markdown("**Konfigurasi Optimal Terpilih (Bebas Data Leakage via OOF Stratified 5-Fold):**")
        st.json(bundle.get("best_params", {}))

        st.markdown("---")
        st.subheader("D. Integritas Dataset Autentik UCI, Keterbatasan Klinis, & Penyelarasan Literatur (FKM UI / PNPK POGI (2016) / KMK RI No. 91/2017)")
        st.markdown(f"**Sitasi Sumber Data:** {UCI_CITATION}")
        age_eda = audit_summary.get("eda_extreme_age_findings", {})
        st.markdown(
            f"""
            - **Dimensi Mentah:** `{audit_summary.get('raw_rows', 1014)}` baris × `{audit_summary.get('raw_cols', 7)}` kolom (`0` nilai kosong).
            - **Deduplikasi Penuh:** `{audit_summary.get('duplicate_rows_removed', 562)}` baris duplikat identik dihapus untuk mencegah *duplicate leakage* &rarr; tersisa `{audit_summary.get('post_dedup_rows', 452)}` baris unik.
            - **Clinical Boundary Validation (CBV):** `{audit_summary.get('cbv_invalid_bp_count', 0)}` pelanggaran `SystolicBP <= DiastolicBP` dan `{audit_summary.get('cbv_invalid_hr_count', 1)}` anomali ekstrem (`HeartRate = 7` bpm) dikeluarkan &rarr; **`{audit_summary.get('clean_rows', 451)}` baris bersih** (`Train = 360`, `Test = 91`).
            - **Temuan EDA Usia Ekstrem (Dipertahankan Tanpa Manipulasi Diam-Diam):**
              - `Age < 15`: **`{age_eda.get('age_lt_15_count', 30)}` observasi** (rentang `10–14` tahun).
              - `Age > 50`: **`{age_eda.get('age_gt_50_count', 45)}` observasi** (rentang `51–70` tahun).
              - Temuan ini didokumentasikan secara transparan sebagai bahan diskusi validasi domain klinis bersama mahasiswa Kedokteran (FK) & bidan.
            """
        )

        st.info(
            "Dataset Maternal Health Risk UCI hanya merekam 6 parameter klinis dasar (Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate) "
            "dan TIDAK memuat hasil pemeriksaan proteinuria urin, usia kehamilan, paritas, trombosit, kreatinin, atau USG Doppler. "
            "Oleh karena itu, prediksi kelas risiko merepresentasikan skrining risiko kesehatan maternal umum berbasis hipertensi/MAP "
            "dan hiperglikemia sebagai indikator dini komplikasi preeklamsia serta diabetes gestasional di tingkat FKTP."
        )

        st.markdown(
            """
            | Rujukan Akademik / Klinis | Fokus Kajian | Keterkaitan & Adaptasi pada MATERNA-AI (FKTP) |
            | :--- | :--- | :--- |
            | **Dwirani Amelia, Asri Adisasmita, Kemal N. Siregar, & Detty Siti Nurdiati (2025)** — *Kesmas: National Public Health Journal*, 20(2): 147–156, DOI: `10.7454/kesmas.v20i2.2243` | Pemanfaatan *machine learning* (SVM *threshold* `0.43`, Sensitivitas `67,5%`, Spesifisitas `57,23%`, AUC `0,67–0,68`, n=`638` bersih) untuk skrining preeklamsia di layanan primer Indonesia. | Mendukung fokus MATERNA-AI pada triase dini FKTP tanpa biomarker RS rujukan dan perlunya penyesuaian keputusan asimetris (*Cost-Bayes OOF*) serta evaluasi *Multiclass + Binary Triage*. |
            | **PNPK POGI (2016) / KMK RI No. 91/2017** — *Diagnosis dan Tata Laksana Preeklampsia* | Ambang hipertensi kehamilan (`>= 140/90` mmHg), hipertensi berat (`>= 160/110` mmHg), dan protokol rujukan berjenjang FKTP &rarr; Sp.OG. | Menjadi landasan aturan deterministik **Clinical Safety Net** pada lapisan inferensi untuk mengeskalasi pasien hipertensi ke status Risiko Tinggi secara transparan. |
            """
        )

        doc_c1, doc_c2, doc_c3 = st.columns(3)
        with doc_c1:
            if CLINICAL_PROTOCOL_PATH.exists():
                st.download_button(
                    label="Unduh Protokol Validasi FK / Bidan (.md)",
                    data=CLINICAL_PROTOCOL_PATH.read_text(encoding="utf-8"),
                    file_name="clinical_validation_protocol_fk_bidan.md",
                    mime="text/markdown",
                    width="stretch",
                )
        with doc_c2:
            if FKM_UI_BENCHMARK_PATH.exists():
                st.download_button(
                    label="Unduh Benchmark Literatur FKM UI (.md)",
                    data=FKM_UI_BENCHMARK_PATH.read_text(encoding="utf-8"),
                    file_name="fkm_ui_literature_benchmark.md",
                    mime="text/markdown",
                    width="stretch",
                )
        with doc_c3:
            if MID_RISK_ERROR_ANALYSIS_PATH.exists():
                st.download_button(
                    label="Unduh Audit Overlap Mid Risk (.md)",
                    data=MID_RISK_ERROR_ANALYSIS_PATH.read_text(encoding="utf-8"),
                    file_name="mid_risk_error_analysis.md",
                    mime="text/markdown",
                    width="stretch",
                )


if __name__ == "__main__":
    main()
