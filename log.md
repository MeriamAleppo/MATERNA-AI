# Catatan Riwayat Eksperimen & Revisi Metodologis — MATERNA-AI
**Kelompok Studi:** `A11.4507` — Program Studi S1 Teknik Informatika, Fakultas Ilmu Komputer / Fakultas Teknologi Cerdas, Universitas Dian Nuswantoro (UDINUS)  
**Tim Peneliti:** 1. M. Jottie Ramadhan Putu Sigit (`A11.2024.16048`) · 2. Nayyara Rauf Ghani Al Khayri (`A11.2024.16055`) · 3. Yola Enova Sabilla (`A11.2024.16049`) · 4. Najwa Handaria Suparna (`A11.2024.16039`)  
**Mata Kuliah:** Penambangan Data (*Data Mining*) — Semester Ganjil 2026/2027 | **Dosen Pengampu:** Abu Salam, M.Kom | **Ketua Program Studi:** Dr. De Rosal Ignatius Moses S., M.Kom  
**Proyek:** Sistem Pendukung Keputusan Klinis (CDSS) Triase Skrining Dini Risiko Maternal di FKTP  

---

## Distribusi Modul & Tanggung Jawab Tim (Arsitektur Terbaru)

| Anggota Tim | NIM | Modul & Fokus Kontribusi (Pasca-Revisi UCI) |
| :--- | :--- | :--- |
| **Nayyara Rauf Ghani Al Khayri** | `A11.2024.16055` | Audit kualitas data deterministik (CBV), protokol *zero data leakage*, rekayasa hemodinamik (`MAP` & `PulsePressure`), diagnostik VIF, dan seleksi fitur ACRFS (`S2_Pruned_MAP_6Fitur`). |
| **M. Jottie Ramadhan Putu Sigit** | `A11.2024.16048` | Pemodelan klasifikasi *ordinal multiclass* 3 tingkat (`Low`, `Mid`, `High Risk`) pada 5 algoritma inti serta optimasi mitigasi *Mid-Risk Collapse* (Eksperimen P0). |
| **Yola Enova Sabilla** | `A11.2024.16049` | Studi ablasi 4 ruang fitur (`S1`–`S4`), evaluasi komparatif (*Ordinal QWK*, *Binary Triage*, & tolok ukur *Amelia dkk., Kesmas 2025*), serta alur skrining massal *Batch* CSV Poli KIA. |
| **Najwa Handaria Suparna** | `A11.2024.16039` | Kalibrasi probabilitas (*Brier Score*/ECE), Skor Indeks Risiko ($0\text{–}100$), interpretabilitas lokal SHAP, aturan *Clinical Safety Net* (PNPK POGI 2016), dan antarmuka klinis Streamlit (`src/app.py`). |

---

## Riwayat Iterasi Eksperimen

| Versi | Tanggal | Fokus Eksperimen & Sumber Data | Perubahan Metodologis Utama | Hasil Kunci Terverifikasi |
| :--- | :--- | :--- | :--- | :--- |
| **v3.2 — P0 (Aktif)** | 2026-12-19 | **Sprint Optimasi Kritis P0: Mitigasi *Mid-Risk Collapse* (Strategi A–D), *Sigmoid vs Isotonic*, QWK, & Audit *Irreducible Overlap*** | Implementasi 4 strategi bebas *data leakage* di dalam 5-Fold Stratified CV `X_train`: **(A)** Dekomposisi Ordinal Frank & Hall (`2001`), **(B)** *Cost-Sensitive Bayes Decision Rule* (grid biaya klinis FKTP asimetris), **(C)** *Fold-Scoped SMOTE / Borderline-SMOTE* (`k=5`), **(D)** `class_weight` asimetris + perbandingan `method='sigmoid'` vs `'isotonic'` (Van Calster et al., 2019); pelacakan `QWK` & `Binary Triage`; seleksi model juara **100% OOF-only** (`Rec High >= 0.80`, `Rec Mid >= 0.45`, `MC-ECE <= 0.12`); audit *k=5 NN Label Disagreement* (`reports/mid_risk_error_analysis.md`); sinkronisasi sitasi resmi **Amelia et al. (2025)** (*Kesmas* 20(2):147–156, DOI: `10.7454/kesmas.v20i2.2243`). | **Model Juara P0 (`S2_Pruned_MAP_6Fitur`, `SVM (CW 1:2.5:2.0, C=3.0) + Isotonic + Cost-Bayes OOF`):** OOF `F1 = 0.5645`, `QWK = 0.5925`, `Rec Mid = 50.59%`, `Rec High = 83.15%`, `MC-ECE = 0.0326`. **Test Independen (`n=91`):** **`Recall Mid = 52.38%` (`11/21`, +175% relatif vs v3.1!)**, **`Recall High = 82.61%` (`19/23`, `0` lolos ke Low!)**, `Binary_AtRisk Recall = 86.36%`, `Acc = 58.24%`, `F1-Macro = 0.5889`, `QWK = 0.6192`, `MC-Brier = 0.4097`, `MC-ECE = 0.0476`, `ECE High = 0.0443`. |
| **v3.1** | 2026-12-11 | **Mitigasi *Mid Risk*, Kalibrasi Isotonik (`Multiclass_ECE`), & Antarmuka 2 Tab FKTP (`Batch CSV` + 3 Vignet)** | Penyetelan *cost-matrix* `class_weight`, `CalibratedClassifierCV` (Sigmoid vs Isotonic, termasuk varian `CW 1:1.5:1.5 + Isotonic`), & **OOF Threshold Tuning** (`OOFThresholdClassifier`) bebas *data leakage* pada `S2_Pruned_MAP_6Fitur` dan `S3_ACRFS_Top5`; pelacakan `Multiclass_Brier_Score`, `Multiclass_ECE`, & `ECE_High_Risk`; grafik evaluasi 300 dpi (3-panel *confusion matrix* sebelum vs sesudah tuning); antarmuka Streamlit 2 tab operasional utama (3 Vignet Kasus A/B/C, Surat Rujukan `.txt`/`.csv`, *Batch CSV* Poli KIA) + panel ekspander riset; protokol 4 pertanyaan FK/Bidan siap Subbab 2.3 & matriks FKM UI. | `S2_Pruned_MAP_6Fitur`, `SVM + Isotonic + OOF Balanced` (`tau_high=0.30, tau_mid=0.27`): `CV F1-Macro = 0.6229`, `Test Acc = 72.53%`, `Test F1-Macro = 0.6279`, `Recall Mid = 19.05%` (`4/21`), `Recall High = 86.96%`, `MC Brier = 0.4128`, `MC ECE = 0.0540`, `ECE High = 0.0273`. |
| **v3.0** | 2026-12-10 | **Refaktorisasi Dataset Autentik UCI (ID 863) — Zero Data Leakage** | Migrasi penuh ke data autentik **UCI Maternal Health Risk** (`1.014` &rarr; `452` unik &rarr; `451` bersih pasca-CBV); dokumentasi EDA `75` usia ekstrem; split 80:20 (`Train=360, Test=91`); VIF & ACRFS di `X_train`; XAI *Exact Coalition Shapley*; *Clinical Safety Net* PNPK POGI (2016) / KMK RI No. 91/2017. | Model dasar terbaik (`S1 SVM RBF`): `Test Acc = 70.33%`, `Test F1-Macro = 0.6267`, `Recall High = 78.26%`, `ECE = 0.0814`. |

---

## Ringkasan Audit & Verifikasi Single-Dataset Architecture v3.1 (2026-12-11)

1. **Kebijakan Single-Dataset Architecture:** Seluruh pemodelan, evaluasi, dan aplikasi FKTP beroperasi 100% di atas **1 dataset publik tunggal** (`data/Maternal Health Risk Data Set.csv`, UCI ID 863, DOI: `10.24432/C5DP5D`), tanpa dataset sekunder maupun data bangkitan sintetis.
2. **Integritas Data UCI (`reports/uci_audit_summary.json`):** `1.014` baris mentah (`0` missing) &rarr; `452` pasca-deduplikasi &rarr; `451` pasca-CBV (`Train=360`, `Test=91`).
3. **Perbandingan Tuning *Mid Risk* & Kalibrasi (`reports/mid_risk_tuning_results.csv`):** Kalibrasi isotonik + OOF threshold pada `S2_Pruned_MAP_6Fitur` meningkatkan `Test F1-Macro` (`0.6059` &rarr; `0.6279`), `Test Accuracy` (`71.43%` &rarr; `72.53%`), `Recall Mid Risk` (`14.29%` &rarr; `19.05%` [Balanced] / `28.57%` [Mid-Sensitivity]), `Recall High Risk` (`82.61%` &rarr; `86.96%`), sekaligus menurunkan `ECE High Risk` (`0.0472` &rarr; `0.0273`; `Multiclass ECE = 0.0540`; `Multiclass Brier = 0.4128`).
4. **Operasional FKTP & Uji Otomatis:** Ekspor Surat Rujukan Ringkas (`.txt`/`.csv`), pemrosesan *Batch CSV* Poli KIA, kompilasi `src/app.py`, dan seluruh 13 unit test `tests/test_pipeline.py` diverifikasi lulus 100%.
