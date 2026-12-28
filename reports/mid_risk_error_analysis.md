# Audit Kuantitatif *Irreducible Feature Overlap* & *Error Analysis* Kelas *Mid Risk* (Bab IV)

**Proyek:** MATERNA-AI (Kelompok Studi A11.4507 — Fakultas Ilmu Komputer / Fakultas Teknologi Cerdas, Universitas Dian Nuswantoro)  
**Tim Peneliti:** 1. M. Jottie Ramadhan Putu Sigit (`A11.2024.16048`) · 2. Nayyara Rauf Ghani Al Khayri (`A11.2024.16055`) · 3. Yola Enova Sabilla (`A11.2024.16049`) · 4. Najwa Handaria Suparna (`A11.2024.16039`)  
**Dataset Tunggal Autentik:** Marzia Ahmed & Mohammod Abul Kashem (2020). Maternal Health Risk Data Set. UCI Machine Learning Repository (ID 863). DOI: 10.24432/C5DP5D (`451` unik bersih: `Train = 360`, `Test = 91`)  
**Ruang Fitur Utama:** `S2_Pruned_MAP_6Fitur` (`Age`, `BS`, `BodyTemp`, `HeartRate`, `MAP`, `PulsePressure`; `VIF <= 1.3048`)  
**Protokol Anti-Kebocoran:** Kapoor & Narayanan (2023), *Patterns*, DOI: `10.1016/j.patter.2023.100804`

---

## 1. Perbandingan Distribusi Fitur `Low Risk` vs `Mid Risk` vs `High Risk` (`X_train`, n = 360)

Tabel berikut memperlihatkan tumpang-tindih fisiologis (*feature overlap*) antar-strata risiko maternal pada 6 fitur hemodinamik dan tanda vital dasar UCI:

| Fitur (`S2`) | `Low Risk` (n=186) Median (`IQR`) | `Mid Risk` (n=85) Median (`IQR`) | `High Risk` (n=89) Median (`IQR`) | `% Mid Risk` di dalam `IQR Low Risk` |
| :--- | :---: | :---: | :---: | :---: |
| `Age` | `22.00` (`18.00–32.00`) | `28.00` (`19.00–32.00`) | `34.00` (`25.00–42.00`) | **58.8%** |
| `BS` | `7.20` (`6.90–7.57`) | `7.00` (`6.80–7.80`) | `11.00` (`7.50–15.00`) | **41.2%** |
| `BodyTemp` | `98.00` (`98.00–98.00`) | `98.00` (`98.00–100.00`) | `98.00` (`98.00–101.00`) | **69.4%** |
| `HeartRate` | `72.50` (`70.00–77.00`) | `76.00` (`70.00–78.00`) | `78.00` (`70.00–86.00`) | **55.3%** |
| `MAP` | `90.00` (`71.67–93.33`) | `90.00` (`76.67–93.33`) | `96.67` (`80.00–106.67`) | **60.0%** |
| `PulsePressure` | `30.00` (`27.00–40.00`) | `40.00` (`30.00–45.00`) | `40.00` (`30.00–45.00`) | **55.3%** |

> **Temuan Kunci:** Median `MAP` pada `Low Risk` (`90.00 mmHg`) **identik** dengan `Mid Risk` (`90.00 mmHg`), dan median `BS` pada `Mid Risk` (`7.00 mmol/L`) bahkan sedikit di bawah `Low Risk` (`7.20 mmol/L`). Tanpa variabel riwayat klinis dan laboratorium maternal, pemisahan tegas `Low Risk` vs `Mid Risk` secara linier maupun batas tajam menghadapi batas *irreducible overlap*.

---

## 2. Analisis *k-Nearest Neighbor Label Disagreement* (`k = 5`, Ruang Fitur Terstandarisasi)

Pengukuran ketidaksepakatan label (*Label Disagreement*) pada `k = 5` tetangga terdekat (ruang `StandardScaler` di-*fit* murni pada `X_train`) membuktikan seberapa besar tumpang-tindih lokal kelas *Mid Risk*:

### 2.1. Data Latih (`X_train`, n = 360, *Leave-One-Out*)

| Kelas Aktual | n | Rata-rata Tetangga Beda Label | Mayoritas Tetangga Bukan Kelasnya | Dikelilingi Mayoritas `Low Risk` (>=3/5) | Dikelilingi Mayoritas `High Risk` (>=3/5) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Low Risk** | `186` | `29.1%` | **9.1%** | `84.9%` (`158/186`) | `2.2%` |
| **Mid Risk** | `85` | `69.4%` | **81.2%** | `54.1%` (`46/85`) | `14.1%` |
| **High Risk** | `89` | `43.6%` | **39.3%** | `13.5%` (`12/89`) | `60.7%` |

### 2.2. Data Uji Independen (`X_test`, n = 91 terhadap Referensi `X_train`)

| Kelas Aktual | n | Rata-rata Tetangga Beda Label | Mayoritas Tetangga Bukan Kelasnya | Dikelilingi Mayoritas `Low Risk` (>=3/5) | Dikelilingi Mayoritas `High Risk` (>=3/5) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Low Risk** | `47` | `26.8%` | **8.5%** | `85.1%` (`40/47`) | `0.0%` |
| **Mid Risk** | `21` | `72.4%` | **85.7%** | `57.1%` (`12/21`) | `14.3%` |
| **High Risk** | `23` | `41.7%` | **34.8%** | `4.3%` (`1/23`) | `65.2%` |

Secara kuantitatif, pada **`X_train`**, **`81.2%`** pasien *Mid Risk* **tidak memiliki mayoritas tetangga *Mid Risk***, dan **`54.1%` (`46/85`)** secara fisiologis dikelilingi mayoritas pasien *Low Risk* (rata-rata *disagreement* `69.4%`). Pola serupa terkonfirmasi pada **`X_test`** (`85.7%` mayoritas bukan *Mid Risk*; `57.1%` / `12/21` mayoritas *Low Risk*).

### Keterkaitan dengan Keterbatasan Dataset UCI & Studi Doktoral FKM UI
1. **Variabel Klinis yang Tidak Tersedia di UCI:** Dataset publik UCI hanya memuat 6 tanda vital dasar (`Age`, `SystolicBP`, `DiastolicBP`, `BS`, `BodyTemp`, `HeartRate`) dan **tidak memiliki** proteinuria urin (*dipstick*), usia kehamilan (trimester/minggu), paritas/primigravida, indeks massa tubuh (IMT) pra-hamil, riwayat hipertensi/DM sebelumnya, maupun riwayat keluarga.
2. **Benchmark Studi Layanan Primer Indonesia (FKM UI):** Studi doktoral **Dwirani Amelia, Asri Adisasmita, Kemal N. Siregar, & Detty Siti Nurdiati (2025)** (*Kesmas: Jurnal Kesehatan Masyarakat Nasional*, Vol. 20 No. 2, pp. 147–156, DOI: `10.7454/kesmas.v20i2.2243`) menegaskan bahwa bahkan pada data rekam medis primer Indonesia dengan IMT pra-hamil, primigravida, riwayat hipertensi/DM, dan kebiasaan merokok (`n = 638` bersih dari `2.250` kehamilan), pemisahan risiko preeklamsia masih menuntut penyesuaian ambang keputusan (`threshold = 0.43`, Sensitivitas `67,50%`, Spesifisitas `57,23%`, AUC `0,67–0,68`). Hal ini selaras dengan hasil **MATERNA-AI** bahwa penyesuaian aturan keputusan berbasis risiko klinis (*Cost-Sensitive Bayes* / *OOF Threshold*) sangat esensial untuk mencegah *Mid-Risk Collapse*.
3. **Kepatuhan PNPK POGI (2016) / KMK RI No. 91/2017:** Karena batas tumpang-tindih fisiologis tinggi, sistem tetap menyematkan *Clinical Safety Net* deterministik (`TD >= 140/90 mmHg` &rarr; eskalasi wajib `High Risk`) agar keselamatan rujukan preeklamsia tidak pernah bergantung semata pada probabilitas model ML.

---

## 3. Perbandingan Komprehensif Strategi A–D & Kalibrasi *Sigmoid* vs *Isotonic* (`S2_Pruned_MAP_6Fitur`)

Mengikuti **Van Calster et al. (2019)** (*BMC Medicine*, 17:230), **Platt/Sigmoid Scaling (`method='sigmoid'`)** diuji berdampingan melawan **Isotonic Regression (`method='isotonic'`)** pada seluruh keluarga model untuk menilai stabilitas kalibrasi probabilitas pada sampel latih berukuran sedang ($n = 360$).

| Kelompok Strategi | Model & Metode | OOF F1-Macro | OOF Rec Mid | OOF Rec High | OOF QWK | OOF MC-ECE | Test F1-Macro | Test Rec Mid | Test Rec High | Test QWK |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline` | SVM (RBF Standard Default) | `0.6281` | `23.5%` | `76.4%` | `0.6792` | `0.0354` | `0.6059` | `14.3%` | `82.6%` | `0.7419` |
| `Calibration` | SVM + CalibratedClassifierCV (Sigmoid) | `0.5707` | `11.8%` | `76.4%` | `0.6461` | `0.0766` | `0.6096` | `14.3%` | `82.6%` | `0.7103` |
| `Calibration` | SVM + CalibratedClassifierCV (Isotonic) | `0.6016` | `18.8%` | `75.3%` | `0.6612` | `0.0206` | `0.6114` | `14.3%` | `87.0%` | `0.7146` |
| `Calibration` | SVM (C=3.0) + CalibratedClassifierCV (Sigmoid) | `0.5867` | `15.3%` | `75.3%` | `0.6579` | `0.0818` | `0.6075` | `14.3%` | `78.3%` | `0.7058` |
| `Strategy_A_Ordinal` | Ordinal SVM Frank-Hall + Sigmoid | `0.6603` | `36.5%` | `67.4%` | `0.7002` | `0.0410` | `0.5653` | `14.3%` | `65.2%` | `0.7411` |
| `Strategy_A_Ordinal` | Ordinal SVM Frank-Hall + Isotonic | `0.6503` | `31.8%` | `74.2%` | `0.7077` | `0.0578` | `0.5933` | `14.3%` | `78.3%` | `0.7644` |
| `Strategy_C_SMOTE` | Fold-SMOTE (k=5, r=0.85) + SVM Sigmoid | `0.6681` | `36.5%` | `71.9%` | `0.7109` | `0.0939` | `0.5900` | `19.1%` | `73.9%` | `0.7212` |
| `Strategy_C_SMOTE` | Fold-SMOTE (k=5, r=0.85) + SVM Isotonic | `0.6621` | `34.1%` | `74.2%` | `0.7071` | `0.0685` | `0.5839` | `14.3%` | `78.3%` | `0.7361` |
| `Strategy_C_SMOTE` | Fold-BorderlineSMOTE (k=5, r=0.85) + SVM Sigmoid | `0.6572` | `38.8%` | `69.7%` | `0.6953` | `0.0735` | `0.6070` | `19.1%` | `78.3%` | `0.7188` |
| `Strategy_C_SMOTE` | Fold-SMOTE (k=5, r=0.85) + DecisionTree Sigmoid | `0.5970` | `27.1%` | `52.8%` | `0.6133` | `0.1534` | `0.6293` | `28.6%` | `56.5%` | `0.6642` |
| `Strategy_D_ClassWeight` | SVM (CW 1:2.0:1.8) + Sigmoid | `0.6583` | `28.2%` | `79.8%` | `0.7043` | `0.0705` | `0.6114` | `14.3%` | `87.0%` | `0.7146` |
| `Strategy_D_ClassWeight` | SVM (CW 1:2.0:1.8) + Isotonic | `0.6511` | `28.2%` | `78.6%` | `0.6972` | `0.0222` | `0.5905` | `14.3%` | `82.6%` | `0.7063` |
| `Strategy_D_ClassWeight` | SVM (CW 1:2.5:2.0) + Sigmoid | `0.6124` | `17.6%` | `78.6%` | `0.6867` | `0.0711` | `0.6137` | `14.3%` | `87.0%` | `0.7539` |
| `Strategy_D_ClassWeight` | SVM (CW 1:2.5:2.0) + Isotonic | `0.6367` | `23.5%` | `80.9%` | `0.7056` | `0.0184` | `0.5941` | `14.3%` | `82.6%` | `0.7168` |
| `Strategy_D_ClassWeight` | SVM (CW 1:3.0:2.2) + Sigmoid | `0.5740` | `9.4%` | `83.2%` | `0.6778` | `0.0712` | `0.5533` | `4.8%` | `87.0%` | `0.6845` |
| `Strategy_D_ClassWeight` | SVM (CW 1:3.0:2.2) + Isotonic | `0.6377` | `24.7%` | `77.5%` | `0.6864` | `0.0336` | `0.6114` | `14.3%` | `87.0%` | `0.7146` |
| `Strategy_D_ClassWeight` | SVM (CW 1:2.0:1.8, C=3.0) + Isotonic | `0.6455` | `27.1%` | `77.5%` | `0.7086` | `0.0274` | `0.6289` | `19.1%` | `82.6%` | `0.7271` |
| `Strategy_D_ClassWeight` | SVM (CW 1:2.5:2.0, C=3.0) + Isotonic | `0.6185` | `21.2%` | `78.6%` | `0.7035` | `0.0326` | `0.6268` | `19.1%` | `82.6%` | `0.7083` |
| `Baseline_v31_OOF_Threshold` | SVM + Isotonic + OOF Threshold (Balanced) [v3.1] | `0.6229` | `25.9%` | `80.9%` | `0.6531` | `0.0206` | `0.6279` | `19.1%` | `87.0%` | `0.7333` |
| `Baseline_v31_OOF_Threshold` | SVM + Isotonic + OOF Threshold (Mid-Sensitivity) [v3.1] | `0.5797` | `34.1%` | `80.9%` | `0.6043` | `0.0206` | `0.6032` | `28.6%` | `87.0%` | `0.6706` |
| `Strategy_AB_Ordinal_CostBayes` | Ordinal SVM Frank-Hall + Sigmoid + Cost-Bayes OOF | `0.5716` | `47.1%` | `71.9%` | `0.6160` | `0.0410` | `0.5427` | `38.1%` | `69.6%` | `0.6431` |
| `Strategy_AB_Ordinal_CostBayes` | Ordinal SVM Frank-Hall + Isotonic + Cost-Bayes OOF | `0.5793` | `36.5%` | `77.5%` | `0.6285` | `0.0578` | `0.6131` | `28.6%` | `87.0%` | `0.7510` |
| `Strategy_B_CostBayes` | SVM (C=1.0) + Sigmoid + Cost-Bayes OOF | `0.5889` | `38.8%` | `80.9%` | `0.6093` | `0.0766` | `0.6003` | `14.3%` | `87.0%` | `0.6908` |
| `Strategy_B_CostBayes` | SVM (C=3.0) + Sigmoid + Cost-Bayes OOF | `0.5582` | `47.1%` | `80.9%` | `0.5736` | `0.0818` | `0.6034` | `19.1%` | `82.6%` | `0.6856` |
| `Strategy_B_CostBayes` | SVM (C=1.0) + Isotonic + Cost-Bayes OOF | `0.5539` | `36.5%` | `82.0%` | `0.5880` | `0.0206` | `0.5536` | `28.6%` | `87.0%` | `0.6301` |
| `Strategy_CB_SMOTE_CostBayes` | Fold-SMOTE (k=5, r=0.85) + SVM Sigmoid + Cost-Bayes OOF | `0.3900` | `84.7%` | `75.3%` | `0.4184` | `0.0939` | `0.3765` | `76.2%` | `78.3%` | `0.4375` |
| `Strategy_DB_CW_CostBayes` | SVM (CW 1:2.0:1.8) + Sigmoid + Cost-Bayes OOF | `0.5547` | `51.8%` | `80.9%` | `0.5887` | `0.0705` | `0.5982` | `19.1%` | `87.0%` | `0.6821` |
| `Strategy_DB_CW_CostBayes` | SVM (CW 1:2.5:2.0) + Sigmoid + Cost-Bayes OOF | `0.5741` | `41.2%` | `80.9%` | `0.6172` | `0.0711` | `0.5873` | `33.3%` | `87.0%` | `0.6233` |
| `Strategy_DB_CW_CostBayes` | SVM (CW 1:2.0:1.8, C=3.0) + Isotonic + Cost-Bayes OOF | `0.5627` | `47.1%` | `80.9%` | `0.5898` | `0.0274` | `0.5719` | `38.1%` | `82.6%` | `0.6308` |
| `Strategy_DB_CW_CostBayes` | SVM (CW 1:2.5:2.0, C=3.0) + Isotonic + Cost-Bayes OOF | `0.5645` | `50.6%` | `83.2%` | `0.5925` | `0.0326` | `0.5889` | `52.4%` | `82.6%` | `0.6192` |

---

## 4. Ringkasan *Before vs After* (Baseline vs v3.1 vs Model Juara P0 Terbaru)

| Metrik Evaluasi | Baseline (`S2` SVM Standar) | Referensi `v3.1` (`Isotonic + OOF Balanced`) | **Model Juara P0 Terbaru (Seleksi OOF-Only)** |
| :--- | :---: | :---: | :---: |
| **Algoritma & Aturan** | `SVM (RBF Standard Default)` (`argmax`) | `SVM + Isotonic + OOF Threshold (Balanced) [v3.1]` (`oof_threshold(tau_high=0.30, tau_mid=0.27)`) | **`SVM (CW 1:2.5:2.0, C=3.0) + Isotonic + Cost-Bayes OOF`** (`cost_bayes(L|M=3.0, L|H=6.0, M|H=3.0, H|L=2.5, H|M=2.0)`) |
| **OOF Recall Mid Risk** | `23.53%` | `25.88%` | **`50.59%`** |
| **OOF Recall High Risk** | `76.40%` | `80.90%` | **`83.15%`** |
| **OOF Macro F1 / QWK** | `0.6281` / `0.6792` | `0.6229` / `0.6531` | **`0.5645` / `0.5925`** |
| **OOF Multiclass ECE** | `0.0354` | `0.0206` | **`0.0326`** |
| **Test Accuracy (`n=91`)** | `71.43%` | `72.53%` | **`58.24%`** |
| **Test Macro F1 / QWK** | `0.6059` / `0.7419` | `0.6279` / `0.7333` | **`0.5889` / `0.6192`** |
| **Test Recall Low Risk** | `91.49%` | `89.36%` | **`48.94%`** |
| **Test Recall Mid Risk** | `14.29%` | `19.05%` | **`52.38%`** |
| **Test Recall High Risk** | `82.61%` | `86.96%` | **`82.61%`** |
| **Binary_AtRisk Recall / Spec** | `65.91%` / `91.49%` | `70.45%` / `89.36%` | **`86.36%` / `48.94%`** |
| **Binary_HighAlert Recall / Spec** | `82.61%` / `91.18%` | `86.96%` / `88.24%` | **`82.61%` / `89.71%`** |
| **Test MC-Brier / MC-ECE / ECE-High** | `0.4050` / `0.0569` / `0.0472` | `0.4128` / `0.0540` / `0.0273` | **`0.4097` / `0.0476` / `0.0443`** |
| **Confusion Matrix 3x3 `[Low, Mid, High]`** | `[[43, 3, 1], [13, 3, 5], [2, 2, 19]]` | `[[42, 2, 3], [12, 4, 5], [1, 2, 20]]` | **`[[23, 21, 3], [6, 11, 4], [0, 4, 19]]`** |

### Catatan Metodologis
- Penurunan `Test Accuracy` dan `Recall Low Risk` saat menaikkan `Recall Mid Risk` merupakan konsekuensi alami dari *trade-off* triase klinis asimetris (*cost-sensitive*): pada FKTP, alarm pemantauan ANC ekstra 1–2 minggu untuk pasien *Low Risk* memiliki biaya klinis jauh lebih rendah dibanding membiarkan pasien *Mid Risk* lolos tanpa pengawasan hingga jatuh ke preeklamsia berat.
- Seluruh seleksi model juara P0 dan optimasi matriks biaya dilakukan **100% pada prediksi Out-of-Fold (`X_train`, n=360)**, sementara `X_test` (`n=91`) hanya dievaluasi **satu kali** setelah model terkunci.
