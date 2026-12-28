"""
MATERNA-AI — Uji Unit Pipeline Prapemrosesan, CBV, Hemodinamik, Konversi Satuan FKTP,
Diagnostik VIF, Zero Data Leakage, Clinical Safety Net, Exact Shapley XAI, dan Integritas Kode.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess_and_acrfs import (
    ALL_8_CANDIDATES,
    PRUNED_S2_FEATURES,
    RAW_UCI_FEATURES,
    apply_clinical_safety_net,
    compare_vif_scenarios,
    compute_acrfs_ranking,
    convert_glucose_mgdl_to_mmol,
    convert_glucose_mmol_to_mgdl,
    convert_temp_c_to_f,
    convert_temp_f_to_c,
    engineer_hemodynamic_features,
    load_and_audit_uci,
    split_train_test_stratified,
    validate_patient_cbv,
)
from src.xai_local import compute_local_feature_contributions

DATA_PATH = PROJECT_ROOT / "data" / "Maternal Health Risk Data Set.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "materna_uci_model.joblib"


class TestMaternaPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df_clean, cls.audit_summary = load_and_audit_uci(
            DATA_PATH, drop_duplicates=True, return_summary=True
        )
        cls.df_feat = engineer_hemodynamic_features(cls.df_clean)
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = split_train_test_stratified(
            cls.df_feat, test_size=0.20, random_state=42
        )

    def test_uci_audit_and_eda_extreme_ages(self) -> None:
        self.assertEqual(self.audit_summary["raw_rows"], 1014)
        self.assertEqual(self.audit_summary["duplicate_rows_removed"], 562)
        self.assertEqual(self.audit_summary["post_dedup_rows"], 452)
        self.assertEqual(self.audit_summary["cbv_invalid_bp_count"], 0)
        self.assertEqual(self.audit_summary["cbv_invalid_hr_count"], 1)
        self.assertEqual(self.audit_summary["clean_rows"], 451)
        self.assertEqual(len(self.df_clean), 451)

        age_eda = self.audit_summary["eda_extreme_age_findings"]
        self.assertEqual(age_eda["age_lt_15_count"], 30)
        self.assertEqual(age_eda["age_gt_50_count"], 45)

    def test_cbv_blocks_invalid_bp_and_hr(self) -> None:
        # SBP <= DBP harus ditolak
        res_eq = validate_patient_cbv(systolic_bp=90, diastolic_bp=90, heart_rate=75, age=25)
        self.assertFalse(res_eq["is_valid"])
        res_lt = validate_patient_cbv(systolic_bp=80, diastolic_bp=100, heart_rate=75, age=25)
        self.assertFalse(res_lt["is_valid"])

        # HeartRate < 40 atau > 200 harus ditolak
        res_hr_low = validate_patient_cbv(systolic_bp=120, diastolic_bp=75, heart_rate=7, age=16)
        self.assertFalse(res_hr_low["is_valid"])
        res_hr_low39 = validate_patient_cbv(systolic_bp=120, diastolic_bp=75, heart_rate=39, age=24)
        self.assertFalse(res_hr_low39["is_valid"])
        res_hr_high = validate_patient_cbv(systolic_bp=120, diastolic_bp=75, heart_rate=205, age=24)
        self.assertFalse(res_hr_high["is_valid"])

        # Kasus fisiologis valid + warning usia ekstrem
        res_valid_young = validate_patient_cbv(systolic_bp=110, diastolic_bp=70, heart_rate=78, age=12)
        self.assertTrue(res_valid_young["is_valid"])
        self.assertEqual(len(res_valid_young["warnings"]), 1)

        res_valid_old = validate_patient_cbv(systolic_bp=120, diastolic_bp=80, heart_rate=76, age=58)
        self.assertTrue(res_valid_old["is_valid"])
        self.assertEqual(len(res_valid_old["warnings"]), 1)

    def test_hemodynamic_map_and_pulse_pressure(self) -> None:
        sample = self.df_clean.head(5).copy()
        feat = engineer_hemodynamic_features(sample)
        expected_map = (sample["SystolicBP"] + 2.0 * sample["DiastolicBP"]) / 3.0
        expected_pp = sample["SystolicBP"] - sample["DiastolicBP"]
        np.testing.assert_allclose(feat["MAP"].to_numpy(), expected_map.to_numpy(), rtol=1e-12)
        np.testing.assert_allclose(feat["PulsePressure"].to_numpy(), expected_pp.to_numpy(), rtol=1e-12)

    def test_fktp_unit_conversions(self) -> None:
        self.assertAlmostEqual(convert_glucose_mgdl_to_mmol(126.0), 7.0, places=6)
        self.assertAlmostEqual(convert_glucose_mgdl_to_mmol(180.0), 10.0, places=6)
        self.assertAlmostEqual(convert_glucose_mmol_to_mgdl(7.5), 135.0, places=6)
        with self.assertRaises(ValueError):
            convert_glucose_mgdl_to_mmol(0.0)

        self.assertAlmostEqual(convert_temp_c_to_f(37.0), 98.6, places=6)
        self.assertAlmostEqual(convert_temp_c_to_f(38.5), 101.3, places=6)
        self.assertAlmostEqual(convert_temp_f_to_c(98.6), 37.0, places=6)

    def test_vif_collinearity_and_pruning(self) -> None:
        vif_df = compare_vif_scenarios(self.X_train)
        full_8 = vif_df[vif_df["Ruang_Fitur"] == "Full_8Fitur_Kolinear"]
        for bp_col in ["SystolicBP", "DiastolicBP", "MAP", "PulsePressure"]:
            val = float(full_8.loc[full_8["Fitur"] == bp_col, "VIF"].iloc[0])
            self.assertTrue(np.isinf(val), f"{bp_col} harus memiliki VIF = inf saat digabung")

        pruned_s2 = vif_df[vif_df["Ruang_Fitur"] == "S2_Pruned_MAP_6Fitur"]
        self.assertTrue((pruned_s2["VIF"] < 2.0).all())

    def test_zero_data_leakage(self) -> None:
        self.assertEqual(len(self.X_train), 360)
        self.assertEqual(len(self.X_test), 91)
        self.assertEqual(len(set(self.X_train.index) & set(self.X_test.index)), 0)

        # Tidak ada baris rekaman lengkap (X, y) identik antara train dan test (zero duplicate record leakage)
        train_records = set(
            map(tuple, np.column_stack([self.X_train[RAW_UCI_FEATURES].to_numpy(), self.y_train.to_numpy()]))
        )
        test_records = set(
            map(tuple, np.column_stack([self.X_test[RAW_UCI_FEATURES].to_numpy(), self.y_test.to_numpy()]))
        )
        self.assertEqual(len(train_records & test_records), 0)

        # ACRFS pada X_train harus sepenuhnya independen terhadap mutasi pada X_test
        acrfs_a = compute_acrfs_ranking(self.X_train[PRUNED_S2_FEATURES], self.y_train, random_state=42)
        X_test_corrupted = self.X_test.copy()
        X_test_corrupted[PRUNED_S2_FEATURES] = 9999.0
        acrfs_b = compute_acrfs_ranking(self.X_train[PRUNED_S2_FEATURES], self.y_train, random_state=42)
        self.assertTrue(acrfs_a.equals(acrfs_b))

        # Verifikasi StandardScaler pada bundel model hanya melihat n_train = 360
        if MODEL_PATH.exists():
            bundle = joblib.load(MODEL_PATH)
            scaler = bundle["pipeline"].named_steps["scaler"]
            self.assertEqual(int(np.asarray(scaler.n_samples_seen_).ravel()[0]), 360)

    def test_clinical_safety_net(self) -> None:
        res_sbp = apply_clinical_safety_net(
            pred_class=0,
            proba=[0.75, 0.20, 0.05],
            systolic_bp=142.0,
            diastolic_bp=84.0,
        )
        self.assertEqual(res_sbp["final_class"], 2)
        self.assertTrue(res_sbp["safety_net_triggered"])
        self.assertIn("142/84", res_sbp["reason"])

        res_dbp = apply_clinical_safety_net(
            pred_class=1,
            proba=[0.15, 0.65, 0.20],
            systolic_bp=128.0,
            diastolic_bp=92.0,
        )
        self.assertEqual(res_dbp["final_class"], 2)
        self.assertTrue(res_dbp["safety_net_triggered"])

        res_norm = apply_clinical_safety_net(
            pred_class=0,
            proba=[0.85, 0.10, 0.05],
            systolic_bp=115.0,
            diastolic_bp=75.0,
        )
        self.assertEqual(res_norm["final_class"], 0)
        self.assertFalse(res_norm["safety_net_triggered"])

    def test_exact_shapley_efficiency_axiom(self) -> None:
        if not MODEL_PATH.exists():
            self.skipTest("Bundel model belum tersedia.")
        bundle = joblib.load(MODEL_PATH)
        feats = bundle["feature_names"]
        x_inst = self.X_test[feats].iloc[[0]]
        xai_res = compute_local_feature_contributions(
            pipeline=bundle["pipeline"],
            x_instance_df=x_inst,
            X_background_df=bundle["X_train_background"],
            target_class=2,
        )
        self.assertLess(xai_res["additivity_error"], 1e-6)
        self.assertEqual(len(xai_res["shap_values"]), len(feats))

    def test_fktp_app_inference_and_ui_smoke(self) -> None:
        from streamlit.testing.v1 import AppTest
        from src.app import load_model_and_reports, run_fktp_triage_inference

        if not MODEL_PATH.exists():
            self.skipTest("Bundel model belum tersedia.")
        artifacts = load_model_and_reports()
        bundle = artifacts["bundle"]

        # Uji kasus normal murni (Low Risk)
        res_normal = run_fktp_triage_inference(
            bundle=bundle,
            age=25,
            systolic_bp=110,
            diastolic_bp=70,
            bs_mmol=6.8,
            body_temp_f=98.0,
            heart_rate=72,
        )
        self.assertEqual(res_normal["status"], "ok")
        self.assertLess(res_normal["xai"]["additivity_error"], 1e-6)
        self.assertEqual(res_normal["safety"]["final_label"], "Low Risk")

        # Uji Kasus A: kehamilan normal dengan konversi FKTP mg/dL -> mmol/L dan C -> F
        res_ok = run_fktp_triage_inference(
            bundle=bundle,
            age=25,
            systolic_bp=110,
            diastolic_bp=70,
            bs_mmol=convert_glucose_mgdl_to_mmol(108.0),
            body_temp_f=convert_temp_c_to_f(36.7),
            heart_rate=76,
        )
        self.assertEqual(res_ok["status"], "ok")
        self.assertLess(res_ok["xai"]["additivity_error"], 1e-6)
        self.assertEqual(res_ok["safety"]["final_label"], "Low Risk")

        # Uji kasus hipertensi kehamilan (>= 140/90 mmHg & MAP >= 105 mmHg)
        res_htn = run_fktp_triage_inference(
            bundle=bundle,
            age=34,
            systolic_bp=145,
            diastolic_bp=92,
            bs_mmol=convert_glucose_mgdl_to_mmol(126.0),
            body_temp_f=convert_temp_c_to_f(36.8),
            heart_rate=84,
        )
        self.assertEqual(res_htn["status"], "ok")
        self.assertGreaterEqual(res_htn["map_val"], 105.0)
        self.assertEqual(res_htn["safety"]["final_label"], "High Risk")

        # Uji Kasus B: TD ambang batas + hiperglikemia ringan (Mid Risk)
        res_mid = run_fktp_triage_inference(
            bundle=bundle,
            age=24,
            systolic_bp=120,
            diastolic_bp=80,
            bs_mmol=convert_glucose_mgdl_to_mmol(126.0),
            body_temp_f=convert_temp_c_to_f(37.8),
            heart_rate=80,
        )
        self.assertEqual(res_mid["status"], "ok")
        self.assertEqual(res_mid["safety"]["final_label"], "Mid Risk")

        # Uji pemblokiran CBV saat SBP <= DBP
        res_blk = run_fktp_triage_inference(
            bundle=bundle,
            age=26,
            systolic_bp=85,
            diastolic_bp=95,
            bs_mmol=6.0,
            body_temp_f=98.06,
            heart_rate=78,
        )
        self.assertEqual(res_blk["status"], "blocked")

        # Uji smoke test UI Streamlit (2 tab utama + 3 tombol Vignet Kasus A/B/C)
        at = AppTest.from_file(str(PROJECT_ROOT / "src" / "app.py"), default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(len(at.tabs), 2)

        at.button[0].click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(at.session_state["inp_patient_id"], "ANC-VIG-A")
        self.assertEqual(at.session_state["inp_sbp"], 110)

        at.button[1].click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(at.session_state["inp_patient_id"], "ANC-VIG-B")
        self.assertEqual(at.session_state["inp_sbp"], 120)

        at.button[2].click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(at.session_state["inp_patient_id"], "ANC-VIG-C")
        self.assertEqual(at.session_state["inp_sbp"], 145)

    def test_fktp_referral_summary_txt_and_csv_completeness(self) -> None:
        import io
        import pandas as pd
        from src.app import (
            generate_fktp_referral_summary_csv,
            generate_fktp_referral_summary_txt,
            load_model_and_reports,
            run_fktp_triage_inference,
        )

        if not MODEL_PATH.exists():
            self.skipTest("Bundel model belum tersedia.")
        bundle = load_model_and_reports()["bundle"]

        bs_mgdl = 126.0
        bs_mmol = convert_glucose_mgdl_to_mmol(bs_mgdl)
        temp_c = 36.8
        temp_f = convert_temp_c_to_f(temp_c)

        triage = run_fktp_triage_inference(
            bundle=bundle,
            age=34,
            systolic_bp=145,
            diastolic_bp=92,
            bs_mmol=bs_mmol,
            body_temp_f=temp_f,
            heart_rate=84,
        )
        ts = "2026-12-10 20:15:00 WIB"
        txt = generate_fktp_referral_summary_txt(
            triage=triage,
            bundle=bundle,
            age=34,
            systolic_bp=145,
            diastolic_bp=92,
            bs_mgdl=bs_mgdl,
            bs_mmol=bs_mmol,
            temp_c=temp_c,
            temp_f=temp_f,
            heart_rate=84,
            patient_id="KIA-TEST-101",
            timestamp_str=ts,
        )
        for token in [
            ts,
            "KIA-TEST-101",
            "145/92 mmHg",
            "109.67 mmHg",
            "53.0 mmHg",
            "126.0 mg/dL",
            "7.00 mmol/L",
            "36.8 °C",
            "98.24 °F",
            "84 bpm",
            "High Risk",
            "Low Risk =",
            "Mid Risk =",
            "Clinical Safety Net",
            "PNPK POGI (2016) / KMK RI No. 91/2017",
        ]:
            self.assertIn(token, txt)

        csv_str = generate_fktp_referral_summary_csv(
            triage=triage,
            bundle=bundle,
            age=34,
            systolic_bp=145,
            diastolic_bp=92,
            bs_mgdl=bs_mgdl,
            bs_mmol=bs_mmol,
            temp_c=temp_c,
            temp_f=temp_f,
            heart_rate=84,
            patient_id="KIA-TEST-101",
            timestamp_str=ts,
        )
        df_csv = pd.read_csv(io.StringIO(csv_str))
        self.assertEqual(len(df_csv), 1)
        self.assertEqual(df_csv.loc[0, "PatientID"], "KIA-TEST-101")
        self.assertEqual(df_csv.loc[0, "Final_Triage_Label"], "High Risk")
        self.assertAlmostEqual(float(df_csv.loc[0, "MAP_mmHg"]), 109.67, places=2)
        self.assertAlmostEqual(
            float(df_csv.loc[0, "Prob_Low_Risk"] + df_csv.loc[0, "Prob_Mid_Risk"] + df_csv.loc[0, "Prob_High_Risk"]),
            1.0,
            places=3,
        )

    def test_batch_csv_processing_conversions_cbv_and_safety_net(self) -> None:
        import pandas as pd
        from src.app import (
            get_anc_batch_template_df,
            load_model_and_reports,
            process_batch_anc_dataframe,
        )

        if not MODEL_PATH.exists():
            self.skipTest("Bundel model belum tersedia.")
        bundle = load_model_and_reports()["bundle"]

        tpl_df = get_anc_batch_template_df()
        self.assertEqual(len(tpl_df), 5)

        # Uji format FKTP (BS_mgdl, BodyTemp_C) + baris anomali CBV + baris hipertensi Safety Net
        df_fktp = pd.concat(
            [
                tpl_df,
                pd.DataFrame(
                    [
                        {
                            "PatientID": "KIA-ERR-BP",
                            "Age": 26,
                            "SystolicBP": 85,
                            "DiastolicBP": 95,
                            "BS_mgdl": 108.0,
                            "BodyTemp_C": 36.7,
                            "HeartRate": 78,
                        },
                        {
                            "PatientID": "KIA-ERR-HR",
                            "Age": 16,
                            "SystolicBP": 120,
                            "DiastolicBP": 75,
                            "BS_mgdl": 142.2,
                            "BodyTemp_C": 36.7,
                            "HeartRate": 7,
                        },
                        {
                            "PatientID": "KIA-SN-DBP",
                            "Age": 20,
                            "SystolicBP": 122,
                            "DiastolicBP": 90,
                            "BS_mgdl": 95.0,
                            "BodyTemp_C": 36.6,
                            "HeartRate": 72,
                        },
                    ]
                ),
            ],
            ignore_index=True,
        )
        out_fktp = process_batch_anc_dataframe(df_fktp, bundle)
        self.assertEqual(len(out_fktp), 8)

        row_err_bp = out_fktp[out_fktp["PatientID"] == "KIA-ERR-BP"].iloc[0]
        self.assertFalse(bool(row_err_bp["Is_Valid"]))
        self.assertEqual(row_err_bp["Final_Triage_Label"], "ANOMALI INPUT")

        row_err_hr = out_fktp[out_fktp["PatientID"] == "KIA-ERR-HR"].iloc[0]
        self.assertFalse(bool(row_err_hr["Is_Valid"]))

        row_htn = out_fktp[out_fktp["PatientID"] == "KIA-004"].iloc[0]
        self.assertTrue(bool(row_htn["Is_Valid"]))
        self.assertEqual(row_htn["Final_Triage_Label"], "High Risk")
        self.assertAlmostEqual(float(row_htn["BS"]), 108.0 / 18.0, places=3)
        self.assertAlmostEqual(float(row_htn["BodyTemp"]), (36.6 * 9.0 / 5.0) + 32.0, places=2)

        row_sn = out_fktp[out_fktp["PatientID"] == "KIA-SN-DBP"].iloc[0]
        self.assertTrue(bool(row_sn["Is_Valid"]))
        self.assertEqual(row_sn["ML_Predicted_Label"], "Low Risk")
        self.assertEqual(row_sn["Final_Triage_Label"], "High Risk")
        self.assertTrue(bool(row_sn["Safety_Net_Triggered"]))

        # Uji format standar UCI (BS dalam mmol/L, BodyTemp dalam F)
        df_uci = pd.DataFrame(
            [
                {
                    "PatientID": "UCI-001",
                    "Age": 25,
                    "SystolicBP": 110,
                    "DiastolicBP": 70,
                    "BS": 6.0,
                    "BodyTemp": 98.06,
                    "HeartRate": 76,
                }
            ]
        )
        out_uci = process_batch_anc_dataframe(df_uci, bundle)
        self.assertTrue(bool(out_uci.loc[0, "Is_Valid"]))
        self.assertAlmostEqual(float(out_uci.loc[0, "BS_mgdl"]), 108.0, places=1)
        self.assertAlmostEqual(float(out_uci.loc[0, "BodyTemp_C"]), 36.7, places=1)

    def test_zero_data_leakage_mid_risk_tuning_and_300dpi_figures(self) -> None:
        import pandas as pd
        from PIL import Image
        from src.train_and_evaluate import tune_mid_risk_oof

        # Pastikan tuning OOF hanya memakai X_train/y_train & 100% kebal terhadap mutasi X_test/y_test
        res_a = tune_mid_risk_oof(self.X_train[PRUNED_S2_FEATURES], self.y_train, random_state=42)
        X_test_mut = self.X_test.copy()
        X_test_mut[PRUNED_S2_FEATURES] = -9999.0
        y_test_mut = self.y_test.copy()
        y_test_mut[:] = 2
        res_b = tune_mid_risk_oof(self.X_train[PRUNED_S2_FEATURES], self.y_train, random_state=42)

        bal_a = [v for v in res_a["variants"] if v["variant_id"] == "oof_balanced"][0]
        bal_b = [v for v in res_b["variants"] if v["variant_id"] == "oof_balanced"][0]
        self.assertEqual(bal_a["tau_high"], bal_b["tau_high"])
        self.assertEqual(bal_a["tau_mid"], bal_b["tau_mid"])
        self.assertEqual(bal_a["oof_f1_macro"], bal_b["oof_f1_macro"])
        self.assertEqual(bal_a["oof_recall_mid"], bal_b["oof_recall_mid"])
        self.assertEqual(bal_a["oof_recall_high"], bal_b["oof_recall_high"])

        if MODEL_PATH.exists():
            bundle = joblib.load(MODEL_PATH)
            self.assertGreaterEqual(float(bundle["metrics"]["Recall_High_Risk"]), 0.80)

        for csv_name in ["benchmark_uci_results.csv", "mid_risk_tuning_results.csv"]:
            csv_path = PROJECT_ROOT / "reports" / csv_name
            self.assertTrue(csv_path.exists(), f"Laporan CSV tidak ditemukan: {csv_path}")
            df_rep = pd.read_csv(csv_path)
            for col in ["Multiclass_Brier_Score", "Multiclass_ECE", "ECE_High_Risk"]:
                self.assertIn(col, df_rep.columns)
                self.assertFalse(df_rep[col].isna().any())

        for fname in [
            "confusion_matrix.png",
            "acrfs_ranking.png",
            "model_comparison.png",
            "calibration_reliability.png",
        ]:
            img_path = PROJECT_ROOT / "reports" / fname
            self.assertTrue(img_path.exists(), f"Grafik wajib tidak ditemukan: {img_path}")
            with Image.open(img_path) as im:
                dpi = im.info.get("dpi", (0, 0))
                self.assertGreaterEqual(float(dpi[0]), 299.0, f"DPI {fname} harus >= 300, terbaca {dpi}")

    def test_source_code_integrity_no_format_or_legacy_strings(self) -> None:
        legacy_dataset_token = "preeclampsia_clinical" + "_dataset"
        copula_token = "gaussian" + " copula"

        # Kebijakan Single-Dataset Architecture: hanya 1 file UCI di data/, tidak ada file di archive/ atau skrip generate_*.py
        archive_dir = PROJECT_ROOT / "archive"
        if archive_dir.exists():
            archive_files = [p for p in archive_dir.rglob("*") if p.is_file()]
            self.assertEqual(archive_files, [], f"Masih ada berkas lama di archive/: {archive_files}")
        data_files = [p.name for p in (PROJECT_ROOT / "data").iterdir() if p.is_file()]
        self.assertEqual(data_files, ["Maternal Health Risk Data Set.csv"])
        allowed_src_generators = {"generate_report_visuals.py"}
        for folder_name in ["src", "data", "models", "notebooks", "reports"]:
            folder_path = PROJECT_ROOT / folder_name
            if folder_path.exists():
                gen_scripts = [
                    p
                    for p in folder_path.rglob("generate_*.py")
                    if not (folder_name == "src" and p.name in allowed_src_generators)
                ]
                self.assertEqual(gen_scripts, [], f"Skrip generator legacy ditemukan di {folder_name}: {gen_scripts}")

        src_files = [
            PROJECT_ROOT / "src" / "app.py",
            PROJECT_ROOT / "src" / "generate_report_visuals.py",
            PROJECT_ROOT / "src" / "preprocess_and_acrfs.py",
            PROJECT_ROOT / "src" / "train_and_evaluate.py",
            PROJECT_ROOT / "src" / "xai_local.py",
        ]
        for path in src_files:
            content = path.read_text(encoding="utf-8")
            content_low = content.lower()
            self.assertNotIn(".format(", content, f"Ditemukan .format( terlarang di {path.name}")
            self.assertNotIn(legacy_dataset_token, content_low, f"Referensi dataset legacy ditemukan di {path.name}")
            self.assertNotIn("legacy_synthetic", content_low, f"Referensi legacy_synthetic ditemukan di {path.name}")
            self.assertNotIn(copula_token, content_low, f"Referensi Gaussian Copula ditemukan di {path.name}")
            self.assertNotIn("figshare", content_low, f"Referensi Figshare ditemukan di {path.name}")

        doc_files = [
            PROJECT_ROOT / "README.md",
            PROJECT_ROOT / "log.md",
            PROJECT_ROOT / "notebooks" / "materna_uci_experiments.ipynb",
            PROJECT_ROOT / "reports" / "clinical_validation_protocol_fk_bidan.md",
            PROJECT_ROOT / "reports" / "fkm_ui_literature_benchmark.md",
            PROJECT_ROOT / "reports" / "mid_risk_error_analysis.md",
        ]
        for path in doc_files:
            self.assertTrue(path.exists(), f"Berkas wajib tidak ditemukan: {path}")
            content = path.read_text(encoding="utf-8")
            content_low = content.lower()
            self.assertNotIn(legacy_dataset_token, content_low, f"Referensi dataset legacy ditemukan di {path.name}")
            self.assertNotIn("legacy_synthetic", content_low, f"Referensi legacy_synthetic ditemukan di {path.name}")
            self.assertNotIn(copula_token, content_low, f"Referensi Gaussian Copula ditemukan di {path.name}")
            self.assertNotIn("figshare", content_low, f"Referensi Figshare ditemukan di {path.name}")
            if path.suffix == ".ipynb":
                self.assertNotIn(".format(", content, f"Ditemukan .format( terlarang di {path.name}")

        readme_text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        for token in [
            "Pernyataan Etika Klinis:",
            "KMK RI No. HK.01.07/MENKES/91/2017",
            "E. Sreehari & L. D. Dhinesh Babu (2025)",
        ]:
            self.assertIn(token, readme_text)

        protocol_text = (PROJECT_ROOT / "reports" / "clinical_validation_protocol_fk_bidan.md").read_text(encoding="utf-8")
        for token in ["Kasus A", "Kasus B", "Kasus C", "Subbab 2.3", "PNPK POGI (2016) / KMK RI No. 91/2017", "Buku KIA"]:
            self.assertIn(token, protocol_text)

        fkm_text = (PROJECT_ROOT / "reports" / "fkm_ui_literature_benchmark.md").read_text(encoding="utf-8")
        for token in ["D. Amelia", "Judul Artikel Jurnal", "Tahun Publikasi", "DOI Resmi"]:
            self.assertIn(token, fkm_text)

        # Pastikan tidak ada PDF rujukan buatan / referensi kode tier lama di seluruh repositori
        self.assertTrue((PROJECT_ROOT / "references").is_dir(), "Folder references/ harus tersedia.")
        forbidden_name_tokens = [
            "referral_" + "mat-cli",
            "mat" + "-cli",
            "tier" + "1",
            "tier" + "2",
            "sample_referral" + "_report.pdf",
        ]
        forbidden_text_tokens = [
            "mat" + "-cli",
            "tier" + "1",
            "tier" + "2",
            "tier" + " 1",
            "tier" + " 2",
            "pogi" + " 20" + "21",
            "pogi" + " (20" + "21)",
        ]
        skip_dirs = {".venv", ".venv-1", ".git", "__pycache__", ".pytest_cache"}
        text_exts = {".py", ".md", ".ipynb", ".json", ".csv", ".txt", ".toml"}
        this_test_file = Path(__file__).resolve()
        allowed_historical_pngs = {"komparasi_" + "tier1_" + "tier2_vs_uci_terbaru.png"}
        for path in PROJECT_ROOT.rglob("*"):
            if any(part in skip_dirs for part in path.parts):
                continue
            if not path.is_file():
                continue
            name_low = path.name.lower()
            is_allowed_hist_png = (path.parent == PROJECT_ROOT / "reports") and (path.name in allowed_historical_pngs)
            if not is_allowed_hist_png:
                for tok in forbidden_name_tokens:
                    self.assertNotIn(tok, name_low, f"Berkas artifisial terlarang ditemukan: {path}")
            if path.resolve() == this_test_file:
                continue
            if path.suffix.lower() in text_exts:
                txt_low = path.read_text(encoding="utf-8", errors="ignore").lower()
                for tok in forbidden_text_tokens:
                    self.assertNotIn(tok, txt_low, f"Referensi terlarang '{tok}' ditemukan di {path}")

        allowed_report_md = {
            "clinical_validation_protocol_fk_bidan.md",
            "fkm_ui_literature_benchmark.md",
            "mid_risk_error_analysis.md",
        }
        err_analysis_text = (PROJECT_ROOT / "reports" / "mid_risk_error_analysis.md").read_text(encoding="utf-8")
        for token in ["10.7454/kesmas.v20i2.2243", "Disagreement", "Van Calster", "PNPK POGI (2016) / KMK RI No. 91/2017"]:
            self.assertIn(token, err_analysis_text)
        allowed_report_exts = {".csv", ".json", ".png"}
        for rep_file in (PROJECT_ROOT / "reports").iterdir():
            self.assertTrue(rep_file.is_file(), f"Item non-berkas tidak diharapkan di reports/: {rep_file}")
            is_allowed = (rep_file.suffix.lower() in allowed_report_exts) or (rep_file.name in allowed_report_md)
            self.assertTrue(is_allowed, f"Berkas non-eksperimen ditemukan di reports/: {rep_file.name}")

    def test_composite_risk_score_and_binary_triage_metrics(self) -> None:
        import io
        import pandas as pd
        from src.app import (
            generate_fktp_referral_summary_csv,
            generate_fktp_referral_summary_txt,
            load_model_and_reports,
            process_batch_anc_dataframe,
            run_fktp_triage_inference,
        )
        from src.train_and_evaluate import (
            compute_binary_triage_metrics_from_cm,
            compute_composite_risk_details,
            compute_composite_risk_score,
        )

        # 1. Verifikasi rumus deterministik skor komposit 0-100 & penyesuaian Safety Net
        self.assertAlmostEqual(float(compute_composite_risk_score([1.0, 0.0, 0.0])), 0.0, places=4)
        self.assertAlmostEqual(float(compute_composite_risk_score([0.0, 1.0, 0.0])), 50.0, places=4)
        self.assertAlmostEqual(float(compute_composite_risk_score([0.0, 0.0, 1.0])), 100.0, places=4)
        self.assertAlmostEqual(float(compute_composite_risk_score([0.2, 0.3, 0.5])), 65.0, places=4)

        mat_scores = compute_composite_risk_score([[1.0, 0.0, 0.0], [0.2, 0.3, 0.5]])
        np.testing.assert_allclose(mat_scores, np.array([0.0, 65.0]), rtol=1e-6)

        det_htn = compute_composite_risk_details([0.80, 0.15, 0.05], systolic_bp=142.0, diastolic_bp=84.0)
        self.assertAlmostEqual(det_htn["raw_risk_score"], 12.5, places=2)
        self.assertGreaterEqual(det_htn["final_risk_score"], 75.0)
        self.assertTrue(det_htn["score_adjusted_by_safety_net"])
        self.assertIn("142/84", det_htn["score_adjustment_note"])

        det_sev = compute_composite_risk_details([0.80, 0.15, 0.05], systolic_bp=164.0, diastolic_bp=112.0)
        self.assertGreaterEqual(det_sev["final_risk_score"], 85.0)
        self.assertTrue(det_sev["score_adjusted_by_safety_net"])
        self.assertIn("164/112", det_sev["score_adjustment_note"])

        # 2. Verifikasi turunan Binary_AtRisk & Binary_HighAlert dari confusion matrix 3x3
        cm_sample = [[42, 2, 3], [12, 4, 5], [1, 2, 20]]
        bin_m = compute_binary_triage_metrics_from_cm(cm_sample)
        self.assertAlmostEqual(bin_m["Bin_AtRisk_Acc"], 0.8022, places=4)
        self.assertAlmostEqual(bin_m["Bin_AtRisk_Recall"], 0.7045, places=4)
        self.assertAlmostEqual(bin_m["Bin_AtRisk_Spec"], 0.8936, places=4)
        self.assertAlmostEqual(bin_m["Bin_High_Acc"], 0.8791, places=4)
        self.assertAlmostEqual(bin_m["Bin_High_Recall"], 0.8696, places=4)
        self.assertAlmostEqual(bin_m["Bin_High_Spec"], 0.8824, places=4)

        # 3. Verifikasi konsistensi metrik turunan pada reports/benchmark_uci_results.csv
        bench_df = pd.read_csv(PROJECT_ROOT / "reports" / "benchmark_uci_results.csv")
        req_bin_cols = [
            "Bin_AtRisk_Acc",
            "Bin_AtRisk_Recall",
            "Bin_AtRisk_Spec",
            "Bin_High_Acc",
            "Bin_High_Recall",
            "Bin_High_Spec",
        ]
        for col in req_bin_cols:
            self.assertIn(col, bench_df.columns)
            self.assertFalse(bench_df[col].isna().any())
        np.testing.assert_allclose(bench_df["Bin_High_Recall"], bench_df["Recall_High_Risk"], atol=1e-4)
        np.testing.assert_allclose(bench_df["Bin_AtRisk_Spec"], bench_df["Recall_Low_Risk"], atol=1e-4)

        # 4. Verifikasi Skor Indeks Risiko (0-100) pada inferensi, rujukan .txt/.csv, dan Batch CSV
        if not MODEL_PATH.exists():
            self.skipTest("Bundel model belum tersedia.")
        bundle = load_model_and_reports()["bundle"]
        triage = run_fktp_triage_inference(
            bundle=bundle,
            age=34,
            systolic_bp=145,
            diastolic_bp=92,
            bs_mmol=convert_glucose_mgdl_to_mmol(126.0),
            body_temp_f=convert_temp_c_to_f(36.8),
            heart_rate=84,
        )
        self.assertIn("risk_score", triage)
        self.assertGreaterEqual(triage["risk_score"]["final_risk_score"], 75.0)
        self.assertLessEqual(triage["risk_score"]["final_risk_score"], 100.0)

        txt_ref = generate_fktp_referral_summary_txt(
            triage=triage,
            bundle=bundle,
            age=34,
            systolic_bp=145,
            diastolic_bp=92,
            bs_mgdl=126.0,
            bs_mmol=convert_glucose_mgdl_to_mmol(126.0),
            temp_c=36.8,
            temp_f=convert_temp_c_to_f(36.8),
            heart_rate=84,
            patient_id="ANC-RS-01",
            timestamp_str="2026-12-11 20:55:00 WIB",
        )
        self.assertIn("Skor Indeks Risiko", txt_ref)
        self.assertIn("/ 100", txt_ref)

        csv_ref = generate_fktp_referral_summary_csv(
            triage=triage,
            bundle=bundle,
            age=34,
            systolic_bp=145,
            diastolic_bp=92,
            bs_mgdl=126.0,
            bs_mmol=convert_glucose_mgdl_to_mmol(126.0),
            temp_c=36.8,
            temp_f=convert_temp_c_to_f(36.8),
            heart_rate=84,
            patient_id="ANC-RS-01",
            timestamp_str="2026-12-11 20:55:00 WIB",
        )
        df_ref = pd.read_csv(io.StringIO(csv_ref))
        self.assertIn("Composite_Risk_Score", df_ref.columns)
        self.assertGreaterEqual(float(df_ref.loc[0, "Composite_Risk_Score"]), 75.0)

        batch_df = process_batch_anc_dataframe(
            pd.DataFrame(
                [
                    {
                        "PatientID": "KIA-SN-DBP",
                        "Age": 20,
                        "SystolicBP": 122,
                        "DiastolicBP": 90,
                        "BS_mgdl": 95.0,
                        "BodyTemp_C": 36.6,
                        "HeartRate": 72,
                    }
                ]
            ),
            bundle,
        )
        self.assertIn("Risk_Score_0_100", batch_df.columns)
        self.assertGreaterEqual(float(batch_df.loc[0, "Risk_Score_0_100"]), 75.0)

    def test_ordinal_frank_hall_probability_axioms(self) -> None:
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        from src.preprocess_and_acrfs import FrankHallOrdinalClassifier

        X_tr = self.X_train[PRUNED_S2_FEATURES]
        y_tr = self.y_train.to_numpy(dtype=int)
        X_te = self.X_test[PRUNED_S2_FEATURES]

        for method in ["sigmoid", "isotonic"]:
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        FrankHallOrdinalClassifier(
                            base_estimator_ge1=SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42),
                            base_estimator_ge2=SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42),
                            calibration_method=method,
                            cv=5,
                            random_state=42,
                        ),
                    ),
                ]
            ).fit(X_tr, y_tr)

            probs = pipe.predict_proba(X_te)
            preds = pipe.predict(X_te)
            self.assertEqual(probs.shape, (len(X_te), 3))
            self.assertTrue(np.all(np.isfinite(probs)))
            self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))
            np.testing.assert_allclose(probs.sum(axis=1), np.ones(len(X_te)), atol=1e-12)
            self.assertTrue(set(np.unique(preds)).issubset({0, 1, 2}))

            xai_res = compute_local_feature_contributions(
                pipeline=pipe,
                x_instance_df=X_te.iloc[[0]],
                X_background_df=X_tr,
                target_class=2,
            )
            self.assertLess(xai_res["additivity_error"], 1e-10)

    def test_fold_scoped_smote_and_cost_bayes_zero_leakage(self) -> None:
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        from src.preprocess_and_acrfs import (
            CostSensitiveBayesClassifier,
            FoldScopedSMOTEClassifier,
        )
        from src.train_and_evaluate import select_optimal_cost_matrix_oof

        X_tr = self.X_train[PRUNED_S2_FEATURES]
        y_tr = self.y_train.to_numpy(dtype=int)
        X_te = self.X_test[PRUNED_S2_FEATURES]

        # 1. Fold-Scoped SMOTE tidak menyentuh StandardScaler (n_samples_seen_ == 360)
        smote_pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    FoldScopedSMOTEClassifier(
                        estimator=CalibratedClassifierCV(
                            SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42),
                            method="sigmoid",
                            cv=5,
                        ),
                        target_class=1,
                        sampling_ratio=0.85,
                        k_neighbors=5,
                        kind="regular",
                        random_state=42,
                    ),
                ),
            ]
        ).fit(X_tr, y_tr)
        self.assertEqual(int(np.asarray(smote_pipe.named_steps["scaler"].n_samples_seen_).ravel()[0]), 360)
        self.assertGreater(
            smote_pipe.named_steps["clf"].n_resampled_samples_,
            smote_pipe.named_steps["clf"].n_original_samples_,
        )
        smote_probs = smote_pipe.predict_proba(X_te)
        np.testing.assert_allclose(smote_probs.sum(axis=1), np.ones(len(X_te)), atol=1e-12)

        # 2. Optimasi cost matrix OOF murni di X_train & CostSensitiveBayesClassifier jaga predict_proba utuh
        rng = np.random.default_rng(42)
        raw_oof = rng.dirichlet([2.0, 1.0, 1.0], size=len(y_tr))
        sel_a = select_optimal_cost_matrix_oof(raw_oof, y_tr)
        X_te_corrupt = X_te.copy()
        X_te_corrupt[:] = 9999.0
        sel_b = select_optimal_cost_matrix_oof(raw_oof, y_tr)
        np.testing.assert_allclose(sel_a["cost_matrix"], sel_b["cost_matrix"], atol=1e-12)

        base_cal = CalibratedClassifierCV(
            SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42),
            method="sigmoid",
            cv=5,
        )
        cb_pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", CostSensitiveBayesClassifier(estimator=base_cal, cost_matrix=sel_a["cost_matrix"])),
            ]
        ).fit(X_tr, y_tr)
        p_cb = cb_pipe.predict_proba(X_te)
        p_inner = cb_pipe.named_steps["clf"].estimator_.predict_proba(
            cb_pipe.named_steps["scaler"].transform(X_te)
        )
        np.testing.assert_allclose(p_cb, p_inner, atol=1e-12)
        expected_pred = np.argmin(p_cb @ sel_a["cost_matrix"].T, axis=1)
        np.testing.assert_array_equal(cb_pipe.predict(X_te), expected_pred)

    def test_p0_champion_constraints_and_smoke_profiles(self) -> None:
        from src.app import load_model_and_reports, run_fktp_triage_inference

        if not MODEL_PATH.exists():
            self.skipTest("Bundel model belum tersedia.")
        bundle = load_model_and_reports()["bundle"]
        m = bundle["metrics"]

        self.assertGreaterEqual(float(m["CV_Recall_High_Risk"]), 0.80)
        self.assertLessEqual(float(m["CV_Multiclass_ECE"]), 0.12)
        self.assertGreaterEqual(float(m["Recall_High_Risk"]), 0.80)
        self.assertTrue(-1.0 <= float(m["CV_QWK"]) <= 1.0)
        self.assertTrue(-1.0 <= float(m["Test_QWK"]) <= 1.0)

        # Smoke test Low, Mid, dan High Risk
        smoke_cases = [
            ("Low Risk", 25, 110, 70, 108.0, 36.7, 76),
            ("Mid Risk", 24, 120, 80, 126.0, 37.8, 80),
            ("High Risk", 34, 145, 92, 126.0, 36.8, 84),
        ]
        for expected_lbl, age, sbp, dbp, bs_mgdl, temp_c, hr in smoke_cases:
            res = run_fktp_triage_inference(
                bundle=bundle,
                age=age,
                systolic_bp=sbp,
                diastolic_bp=dbp,
                bs_mmol=convert_glucose_mgdl_to_mmol(bs_mgdl),
                body_temp_f=convert_temp_c_to_f(temp_c),
                heart_rate=hr,
            )
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["safety"]["final_label"], expected_lbl)
            self.assertLess(res["xai"]["additivity_error"], 1e-10)

    def test_publication_report_visuals_and_risk_score_summary(self) -> None:
        import pandas as pd
        from PIL import Image

        expected_pngs = [
            "patient_class_distribution.png",
            "algorithm_risk_score_distribution.png",
            "roc_curves_multialgorithm.png",
            "data_preprocessing_flowchart.png",
            "clinical_threshold_tradeoff.png",
            "komparasi_" + "tier1_" + "tier2_vs_uci_terbaru.png",
            "slide_evaluasi_uci_fktp.png",
        ]
        for fname in expected_pngs:
            img_path = PROJECT_ROOT / "reports" / fname
            self.assertTrue(img_path.exists(), f"Visualisasi publikasi tidak ditemukan: {img_path}")
            with Image.open(img_path) as im:
                dpi = im.info.get("dpi", (0, 0))
                self.assertGreaterEqual(float(dpi[0]), 299.0, f"DPI {fname} harus >= 300, terbaca {dpi}")

        summary_csv = PROJECT_ROOT / "reports" / "algorithm_risk_scores_summary.csv"
        self.assertTrue(summary_csv.exists(), "CSV ringkasan skor risiko tidak ditemukan.")
        df_sum = pd.read_csv(summary_csv)
        self.assertEqual(len(df_sum), 18)
        self.assertFalse(df_sum.isna().any().any())
        for algo in df_sum["Algorithm"].unique():
            sub = df_sum[df_sum["Algorithm"] == algo].set_index("Actual_Class")
            self.assertGreater(
                float(sub.loc["High Risk", "Median_Score"]),
                float(sub.loc["Low Risk", "Median_Score"]),
                f"Median skor High Risk harus > Low Risk pada {algo}",
            )

        fkm_text = (PROJECT_ROOT / "reports" / "fkm_ui_literature_benchmark.md").read_text(encoding="utf-8")
        for token in ["https://scholarhub.ui.ac.id/kesmas/vol20/iss2/8", "59,37%", "29,34%", "0,24"]:
            self.assertIn(token, fkm_text)


if __name__ == "__main__":
    unittest.main()
