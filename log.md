# Catatan Riwayat Eksperimen & Revisi Metodologis — MATERNA-AI
**Peneliti:** Nayyara Rauf Ghani Al Khayri (`A11.2024.16055`)  
**Proyek:** Sistem Pendukung Keputusan Klinis (CDSS) Triase Skrining Dini Risiko Maternal di FKTP  

---

## Riwayat Iterasi Eksperimen

| Versi | Tanggal | Fokus Eksperimen & Sumber Data | Perubahan Metodologis Utama | Hasil Kunci Terverifikasi |
| :--- | :--- | :--- | :--- | :--- |
| **v3.1 (Aktif)** | 2026-12-11 | **Mitigasi *Mid Risk*, Kalibrasi Isotonik (`Multiclass_ECE`), & Antarmuka 2 Tab FKTP (`Batch CSV` + 3 Vignet)** | Penyetelan *cost-matrix* `class_weight`, `CalibratedClassifierCV` (Sigmoid vs Isotonic, termasuk varian `CW 1:1.5:1.5 + Isotonic`), & **OOF Threshold Tuning** (`OOFThresholdClassifier`) bebas *data leakage* pada `S2_Pruned_MAP_6Fitur` dan `S3_ACRFS_Top5`; pelacakan `Multiclass_Brier_Score`, `Multiclass_ECE`, & `ECE_High_Risk`; grafik evaluasi 300 dpi (3-panel *confusion matrix* sebelum vs sesudah tuning); antarmuka Streamlit 2 tab operasional utama (3 Vignet Kasus A/B/C, Surat Rujukan `.txt`/`.csv`, *Batch CSV* Poli KIA) + panel ekspander riset; protokol 4 pertanyaan FK/Bidan siap Subbab 2.3 & matriks FKM UI. | **Model Aktif (`S2_Pruned_MAP_6Fitur`, `SVM + Isotonic + OOF Balanced` [`tau_high=0.30, tau_mid=0.27`]):** `CV F1-Macro = 0.6229`, `Test Acc = 72.53%`, `Test F1-Macro = 0.6279`, `Recall Mid = 19.05%` (vs `14.29%`), `Recall High = 86.96%`, `MC Brier = 0.4128`, `MC ECE = 0.0540`, `ECE High = 0.0273` (-42,2% vs `0.0472`). (**Mode *Mid-Sensitivity* [`tau_high=0.30, tau_mid=0.23`]:** `Recall Mid = 28.57%`, `Recall High = 86.96%`). |
| **v3.0** | 2026-12-10 | **Refaktorisasi Dataset Autentik UCI (ID 863) — Zero Data Leakage** | Migrasi penuh ke data autentik **UCI Maternal Health Risk** (`1.014` &rarr; `452` unik &rarr; `451` bersih pasca-CBV); dokumentasi EDA `75` usia ekstrem; split 80:20 (`Train=360, Test=91`); VIF & ACRFS di `X_train`; XAI *Exact Coalition Shapley*; *Clinical Safety Net* PNPK POGI 2021. | Model dasar terbaik (`S1 SVM RBF`): `Test Acc = 70.33%`, `Test F1-Macro = 0.6267`, `Recall High = 78.26%`, `ECE = 0.0814`. |

---

## Ringkasan Audit & Verifikasi Single-Dataset Architecture v3.1 (2026-12-11)

1. **Kebijakan Single-Dataset Architecture:** Seluruh pemodelan, evaluasi, dan aplikasi FKTP beroperasi 100% di atas **1 dataset publik tunggal** (`data/Maternal Health Risk Data Set.csv`, UCI ID 863, DOI: `10.24432/C5DP5D`), tanpa dataset sekunder maupun data bangkitan sintetis.
2. **Integritas Data UCI (`reports/uci_audit_summary.json`):** `1.014` baris mentah (`0` missing) &rarr; `452` pasca-deduplikasi &rarr; `451` pasca-CBV (`Train=360`, `Test=91`).
3. **Perbandingan Tuning *Mid Risk* & Kalibrasi (`reports/mid_risk_tuning_results.csv`):** Kalibrasi isotonik + OOF threshold pada `S2_Pruned_MAP_6Fitur` meningkatkan `Test F1-Macro` (`0.6059` &rarr; `0.6279`), `Test Accuracy` (`71.43%` &rarr; `72.53%`), `Recall Mid Risk` (`14.29%` &rarr; `19.05%` [Balanced] / `28.57%` [Mid-Sensitivity]), `Recall High Risk` (`82.61%` &rarr; `86.96%`), sekaligus menurunkan `ECE High Risk` (`0.0472` &rarr; `0.0273`; `Multiclass ECE = 0.0540`; `Multiclass Brier = 0.4128`).
4. **Operasional FKTP & Uji Otomatis:** Ekspor Surat Rujukan Ringkas (`.txt`/`.csv`), pemrosesan *Batch CSV* Poli KIA, kompilasi `src/app.py`, dan seluruh 13 unit test `tests/test_pipeline.py` diverifikasi lulus 100%.
