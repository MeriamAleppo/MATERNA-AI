<div align="center">

# MATERNA-AI: Sistem Bantu Triase Skrining Dini Risiko Maternal Berbasis Dataset Autentik UCI untuk Layanan Primer (FKTP)

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.10-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XAI](https://img.shields.io/badge/XAI-Exact%20Coalition%20Shapley-0D9488?style=for-the-badge)](#45-explainable-ai-exact-coalition-shapley--clinical-safety-net-pnpk-pogi-2016--kmk-ri-no-912017)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.66-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Dataset](https://img.shields.io/badge/UCI%20ID%20863-451%20Unik%20Bersih-0A66C2?style=for-the-badge)](#5-audit-dataset-autentik-uci--temuan-eda)
[![Best Test F1-Macro](https://img.shields.io/badge/P0%20Recall%20Mid%20Risk-52.38%25%20(vs%2019.05%25)-2EA043?style=for-the-badge)](#6-benchmark-studi-ablasi-s1s4--mitigasi-mid-risk)

<p align="center">
  <b>Mata Kuliah:</b> Penambangan Data (<i>Data Mining</i>) — Semester Ganjil 2026/2027 &nbsp;|&nbsp;
  <b>Kelompok Studi:</b> A11.4507<br/>
  <b>Institusi:</b> Program Studi S1 Teknik Informatika — Fakultas Ilmu Komputer / Fakultas Teknologi Cerdas, Universitas Dian Nuswantoro (UDINUS), Semarang<br/>
  <b>Dosen Pengampu:</b> Abu Salam, M.Kom &nbsp;|&nbsp;
  <b>Ketua Program Studi:</b> Dr. De Rosal Ignatius Moses S., M.Kom
</p>

---

[Ringkasan & Ruang Lingkup FKTP](#1-ringkasan-eksekutif--ruang-lingkup-cdss-fktp) •
[Identitas & Tim Peneliti](#2-identitas-akademik--tim-peneliti) •
[Fitur Utama Sistem](#3-penjelasan-fitur-utama-sistem-materna-ai-versi-terbaru) •
[Metodologi Bebas Leakage](#4-arsitektur-klinis--metodologi-bebas-data-leakage) •
[Audit UCI & VIF/ACRFS](#5-audit-dataset-autentik-uci--temuan-eda) •
[Benchmark & Tuning Mid Risk](#6-benchmark-studi-ablasi-s1s4--mitigasi-mid-risk) •
[Operasional Streamlit](#7-fitur-operasional-cdss-fktp-srcapppy) •
[Struktur Repositori](#8-struktur-direktori-repositori) •
[Panduan Eksekusi](#9-panduan-instalasi--eksekusi-sistem) •
[Etika & Referensi](#10-etika-klinis--referensi-ilmiah)

</div>

---

## 1. Ringkasan Eksekutif & Ruang Lingkup CDSS FKTP

**MATERNA-AI (v3.2 — Sprint Optimasi P0)** adalah purwarupa *Clinical Decision Support System* (CDSS) untuk **triase skrining awal risiko maternal dan kewaspadaan preeklamsia di Fasilitas Kesehatan Tingkat Pertama (FKTP)**—khususnya bagi **Bidan dan Dokter Umum di Puskesmas, Pustu, dan Klinik Pratama**. Sesuai kebijakan tegas **Single-Dataset Architecture**, sistem ini dibangun **100% di atas 1 dataset publik tunggal yang terverifikasi secara ilmiah**, yaitu **UCI Maternal Health Risk Data Set** (*Marzia Ahmed & Mohammod Abul Kashem, 2020*, ID 863, DOI: `10.24432/C5DP5D`, `data/Maternal Health Risk Data Set.csv`, `451` observasi unik bersih), dengan tata kelola ketat *zero data leakage* (Kapoor & Narayanan, 2023).

> [!WARNING]
> **Batasan Penggunaan Klinis (CDSS Scope):**
> **MATERNA-AI** adalah alat bantu **triase skrining awal Antenatal Care (ANC) di FKTP**, **BUKAN pengganti diagnosis klinis dokter spesialis obstetri & ginekologi (Sp.OG)**. Dataset UCI hanya merekam 6 parameter klinis dasar (`Age`, `SystolicBP`, `DiastolicBP`, `BS`, `BodyTemp`, `HeartRate`) dan **tidak memuat** proteinuria urin, usia gestasi, paritas, trombosit, kreatinin, SGOT/SGPT, maupun USG *Doppler*. Setiap kasus hipertensi atau tanda bahaya wajib dikonfirmasi klinis dan dirujuk sesuai **PNPK POGI (2016) / KMK RI No. 91/2017**.

---

## 2. Identitas Akademik & Tim Peneliti

| Komponen Metadata | Keterangan Resmi |
| :--- | :--- |
| **Kelompok Studi** | `A11.4507` |
| **Tim Peneliti** | 1. **M. Jottie Ramadhan Putu Sigit** (`A11.2024.16048`)<br>2. **Nayyara Rauf Ghani Al Khayri** (`A11.2024.16055`)<br>3. **Yola Enova Sabilla** (`A11.2024.16049`)<br>4. **Najwa Handaria Suparna** (`A11.2024.16039`) |
| **Mata Kuliah** | Penambangan Data (*Data Mining*) — Semester Ganjil 2026/2027 |
| **Program Studi / Fakultas** | S1 Teknik Informatika — Fakultas Ilmu Komputer / Fakultas Teknologi Cerdas, Universitas Dian Nuswantoro (UDINUS) |
| **Dosen Pengampu** | Abu Salam, M.Kom |
| **Ketua Program Studi** | Dr. De Rosal Ignatius Moses S., M.Kom |

### Distribusi Modul & Tanggung Jawab Tim (Arsitektur Terbaru)

| Anggota Tim | NIM | Modul & Fokus Kontribusi (Pasca-Revisi UCI) |
| :--- | :--- | :--- |
| **Nayyara Rauf Ghani Al Khayri** | `A11.2024.16055` | Audit kualitas data deterministik (CBV), protokol *zero data leakage*, rekayasa hemodinamik (`MAP` & `PulsePressure`), diagnostik VIF, dan seleksi fitur ACRFS (`S2_Pruned_MAP_6Fitur`). |
| **M. Jottie Ramadhan Putu Sigit** | `A11.2024.16048` | Pemodelan klasifikasi *ordinal multiclass* 3 tingkat (`Low`, `Mid`, `High Risk`) pada 5 algoritma inti serta optimasi mitigasi *Mid-Risk Collapse* (Eksperimen P0). |
| **Yola Enova Sabilla** | `A11.2024.16049` | Studi ablasi 4 ruang fitur (`S1`–`S4`), evaluasi komparatif (*Ordinal QWK*, *Binary Triage*, & tolok ukur *Amelia dkk., Kesmas 2025*), serta alur skrining massal *Batch* CSV Poli KIA. |
| **Najwa Handaria Suparna** | `A11.2024.16039` | Kalibrasi probabilitas (*Brier Score*/ECE), Skor Indeks Risiko ($0\text{–}100$), interpretabilitas lokal SHAP, aturan *Clinical Safety Net* (PNPK POGI 2016), dan antarmuka klinis Streamlit (`src/app.py`). |

---

## 3. Penjelasan Fitur Utama Sistem MATERNA-AI (Versi Terbaru)

Seluruh fitur berikut berjalan pada **1 dataset publik autentik tunggal** (*UCI Maternal Health Risk Data Set*, Ahmed & Kashem 2020; **451 observasi bersih**, split terstratifikasi 80:20) dan difokuskan penuh untuk skrining dini di **FKTP (Layanan Primer: Puskesmas & Klinik Pratama)** tanpa ketergantungan biomarker laboratorium:

1. **Audit Data Deterministik & *Clinical Boundary Validation* (CBV):**
   Membersihkan 1.014 rekaman mentah secara otomatis dari 562 baris duplikat identik dan 1 anomali fisiologis (`HeartRate = 7` bpm) menjadi 451 pasien unik bersih, serta memvalidasi batas wajar input tanda vital secara *real-time* agar tidak terjadi kesalahan pencatatan (misalnya tekanan sistolik $\le$ diastolik).
2. **Rekayasa Indikator Hemodinamik (`MAP` & `PulsePressure`) + Seleksi ACRFS:**
   Mengonversi `SystolicBP` dan `DiastolicBP` yang kolinear menjadi *Mean Arterial Pressure* ($\text{MAP}$) dan *Pulse Pressure* pada ruang fitur **`S2_Pruned_MAP_6Fitur`** (`Age`, `BS`, `BodyTemp`, `HeartRate`, `MAP`, `PulsePressure`), menurunkan multikolinearitas ke $\text{VIF} \le 1{,}3048$, serta memeringkatkan kontribusi prediktor secara *leakage-free* di dalam `X_train` (peringkat teratas: `BS`, `MAP`, `BodyTemp`).
3. **Klasifikasi *Ordinal Multiclass* & Mitigasi *Mid-Risk Collapse* (Model Juara P0):**
   Membandingkan 5 algoritma (`Logistic Regression`, `KNN`, `Gaussian NB`, `Decision Tree`, `SVM`) di dalam 5-Fold Stratified CV dan menerapkan *Mid-Risk Tuning* (P0). Hasil pada data uji ($n = 91$) meningkatkan **Recall *Mid Risk* menjadi 52,38%** (dari 14,29% pada baseline), mempertahankan **Recall *High Risk* 82,61%** ($\ge 80\%$), serta mencapai **0 kasus *High Risk* yang lolos ke *Low Risk***.
4. **Kalibrasi Probabilitas, Skor Indeks Risiko ($0\text{–}100$), & *Explainable AI* (SHAP):**
   Mengonversi probabilitas terkalibrasi 3 kelas menjadi skor kontinu $S_{\text{risk}} = 100 \times (0{,}5 \cdot P(\text{Mid}) + 1{,}0 \cdot P(\text{High}))$ yang divalidasi dengan *Brier Score* dan ECE, dilengkapi grafik nilai Shapley (SHAP) per pasien agar bidan/dokter memahami faktor spesifik pendorong risiko (seperti lonjakan gula darah atau MAP).
5. ***Clinical Safety Net* (PNPK POGI 2016 / KMK RI No. 91/2017) & Ekspor Ringkasan Rujukan:**
   Menyediakan lapisan pengaman deterministik yang otomatis mengeskalasi status ke ***High Risk*** bila tekanan darah mencapai $\ge 140/90\text{ mmHg}$, disertai rekomendasi tindak lanjut FKTP dan tombol unduh ringkasan klinis rujukan dalam format **`.txt`** maupun **`.csv`**.
6. **Antarmuka Web Klinis Streamlit 2-Tab (`src/app.py`):**
   - **Tab 1 — Skrining Pasien Tunggal (Poli KIA / ANC):** Input 6 tanda vital dengan konversi satuan lokal (`mg/dL` dan `°C`), kalkulator otomatis `MAP` & `PulsePressure`, kartu Skor Risiko ($0\text{–}100$), grafik SHAP, dan ekspor rujukan.
   - **Tab 2 — Skrining Kolektif (*Batch Processing* Poli KIA):** Unggah berkas CSV daftar kunjungan ANC untuk menghitung kategori risiko, skor ($0\text{–}100$), dan prioritas rujukan banyak pasien secara serentak.

*(Catatan Arsitektur: Pemodelan Layanan Rujukan Lanjutan / FKRTL RS Rujukan yang sebelumnya memakai data sintetis dengan skor semu 100% telah dihapus demi integritas ilmiah dan diposisikan sebagai **Future Work** menunggu ketersediaan data rekam medis laboratorium RS asli.)*

---

## 4. Arsitektur Klinis & Metodologi Bebas *Data Leakage*

```mermaid
flowchart TD
    A["UCI Maternal Health Risk (Mentah: 1.014 baris x 7 kolom, 0 missing)"] --> B["Deduplikasi Penuh (-562 duplikat) -> 452 baris unik"]
    B --> C["Clinical Boundary Validation (CBV): -1 anomali HeartRate=7 bpm -> 451 baris bersih"]
    C --> D["Catat Temuan EDA Usia Ekstrem (30 baris Age < 15 & 45 baris Age > 50 dipertahankan)"]
    D --> E["Stratified 80:20 Split (seed=42) -> Train: 360 | Test Independen: 91"]
    E --> F["Rekayasa Hemodinamik (MAP & PulsePressure) + Diagnostik VIF & ACRFS pada X_train saja"]
    F --> G["Ablasi S1-S4 x 5 Algoritma + Tuning Mid Risk OOF (Cost Matrix, CalibratedClassifierCV Isotonic, OOF Threshold)"]
    G --> H["Evaluasi Test Independen (n=91): F1-Macro, Recall per Kelas, ROC-AUC, Brier Score, & ECE"]
    H --> I["Aplikasi FKTP Streamlit: Skrining Tunggal + Ekspor Rujukan (.txt/.csv) + Batch CSV Poli KIA + XAI + Safety Net"]
```

### 4.1. *Clinical Boundary Validation* (CBV) & Konversi Satuan FKTP Indonesia
- **Validasi Fisiologis Deterministik (`validate_patient_cbv`):** Menolak masukan mustahil secara fisiologis (`SystolicBP <= DiastolicBP` atau `HeartRate < 40` atau `HeartRate > 200` bpm), serta menampilkan peringatan verifikasi identitas/usia bila `Age < 15` atau `Age > 50` tahun.
- **Konversi Otomatis Praktik FKTP:**
  - Glukosa darah: $\text{BS}_{\text{mmol/L}} = \text{BS}_{\text{mg/dL}} / 18.0$.
  - Suhu tubuh: $T_{^\circ\text{F}} = (T_{^\circ\text{C}} \times 9/5) + 32$.

### 4.2. Rekayasa Hemodinamik & Diagnostik Multikolinearitas (VIF)
Pada himpunan latih (`n = 360`), diturunkan:
- **Mean Arterial Pressure:** $\text{MAP} = (\text{SystolicBP} + 2 \times \text{DiastolicBP}) / 3$
- **Pulse Pressure:** $\text{PulsePressure} = \text{SystolicBP} - \text{DiastolicBP}$

Menggabungkan ke-6 fitur asli dengan `MAP` dan `PulsePressure` sekaligus (`Full_8Fitur_Kolinear`) memicu multikolinearitas linear sempurna ($\text{VIF} = \infty$). Pemangkasan terstruktur pada **`S2_Pruned_MAP_6Fitur`** menekan seluruh nilai VIF di bawah `1.31` (`1.0558` – `1.3048`).

### 4.3. Seleksi Fitur ACRFS (*Aggregated Coefficient Ranking Feature Selection*)
Evaluasi **ACRFS** (*Sreehari & Babu, 2025*) dihitung **secara eksklusif pada `X_train` (`n = 360`)**:

| Peringkat ACRFS (`S2`) | Fitur | `\|r\| Pearson` | Rank Pearson | `Mutual Info` | Rank MI | `Chi2 Score` | Rank Chi2 | `R_final` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `BS` | `0.5463` | 1 | `0.2397` | 1 | `32.7127` | 1 | **`1.0000`** |
| **2** | `MAP` | `0.2963` | 2 | `0.1486` | 2 | `3.6366` | 3 | **`2.3333`** |
| **3** | `BodyTemp` | `0.2456` | 3 | `0.0155` | 5 | `12.9999` | 2 | **`3.3333`** |
| **4** | `HeartRate` | `0.2362` | 4 | `0.1082` | 3 | `2.7451` | 4 | **`3.6667`** |
| **5** | `Age` | `0.1833` | 6 | `0.0890` | 4 | `2.2911` | 5 | **`5.0000`** |
| **6** | `PulsePressure` | `0.2216` | 5 | `0.0000` | 6 | `1.3188` | 6 | **`5.6667`** |

### 4.4. Empat Skenario Ruang Fitur Studi Ablasi (`S1–S4`)
- **`S1_UCI_Asli_6Fitur`:** `Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate`
- **`S2_Pruned_MAP_6Fitur`:** `Age, BS, BodyTemp, HeartRate, MAP, PulsePressure`
- **`S3_ACRFS_Top5`:** `BS, MAP, BodyTemp, HeartRate, Age`
- **`S4_ACRFS_Top4`:** `BS, MAP, BodyTemp, HeartRate`

### 4.5. *Explainable AI* (*Exact Coalition Shapley*) & *Clinical Safety Net* PNPK POGI (2016) / KMK RI No. 91/2017
- **XAI Lokal Eksak (`src/xai_local.py`):** Evaluasi penuh $2^6 = 64$ koalisi secara vektorisasi di atas distribusi referensi `X_train` (`n = 360`) menggunakan probabilitas terkalibrasi murni dari `OOFThresholdClassifier.predict_proba`, menghasilkan galat aditivitas $< 10^{-15}$.
- **Clinical Safety Net (`apply_clinical_safety_net`):** Berdasarkan **PNPK POGI (2016) / KMK RI No. 91/2017**, apabila `SystolicBP >= 140` mmHg atau `DiastolicBP >= 90` mmHg sementara prediksi ML berada di bawah *High Risk*, status triase otomatis dinaikkan ke **`High Risk`** disertai alasan klinis transparan.

---

## 5. Audit Dataset Autentik UCI & Temuan EDA

| Tahapan Audit & Partisi | Jumlah Baris | Rincian Distribusi Kelas / Catatan |
| :--- | :---: | :--- |
| **Dataset Mentah UCI** (`data/Maternal Health Risk Data Set.csv`) | **`1.014`** (× 7 kolom) | `0` nilai kosong; `low risk`: 406, `mid risk`: 336, `high risk`: 272 |
| **Deduplikasi Penuh** (`drop_duplicates()`) | **`-562`** &rarr; **`452`** unik | Mencegah *duplicate record leakage* lintas partisi latih–uji |
| **Validasi Batas Fisiologis (CBV)** | **`-1`** &rarr; **`451`** bersih | `0` pelanggaran `SBP <= DBP`; `1` anomali ekstrem (`Age=16, 120/75, BS=7.9, Temp=98.0, HR=7 bpm`) dikeluarkan |
| **Distribusi Bersih Akhir** | **`451`** | `low risk`: **233** (51,7%), `high risk`: **112** (24,8%), `mid risk`: **106** (23,5%) |
| **Temuan EDA Usia Ekstrem (Dipertahankan)** | `Age < 15`: **30** \| `Age > 50`: **45** | `Age < 15` (`10–14` thn: 14 low, 9 mid, 7 high); `Age > 50` (`51–70` thn: 24 low, 13 high, 8 mid); `Age 15–50`: **376** baris |
| **Partisi *Stratified* 80:20 (`random_state=42`)** | **Train `360` / Test `91`** | Train (`Low: 186, Mid: 85, High: 89`) \| Test (`Low: 47, Mid: 21, High: 23`) |

---

## 6. Benchmark Studi Ablasi (`S1–S4`) & Mitigasi *Mid Risk*

Seluruh eksperimen dieksekusi pada data uji independen (`Test n = 91`) dengan validasi silang `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` di dalam `X_train` (`n = 360`, bebas *data leakage*).

### 6.1. Ringkasan Ablasi Dasar (`S1–S4 × 5` Algoritma)
Rekap lengkap 20 baris tersimpan di `reports/benchmark_uci_results.csv` (`Experiment_Track = Base_Ablation_S1_S4`). Pada tahap dasar ini, **SVM (`S1`)** mencatat `Test F1-Macro = 0.6267` (`Recall High = 0.7826`, `Recall Mid = 0.2381`), sedangkan **SVM (`S2_Pruned_MAP_6Fitur`)** mencatat `CV F1-Macro = 0.6477`, `Test Acc = 0.7143`, `Recall High = 0.8261`, `ECE = 0.0472`, namun `Recall Mid Risk = 0.1429` (`3/21`).

### 6.2. Diagnosis & Mitigasi *False Negative* Kelas *Mid Risk* + Kalibrasi (`S2` & `S3`)

| Skenario | Varian Model / Kalibrasi | Aturan Keputusan | CV F1-Macro OOF | Test Acc | Test F1-Macro | Recall Low | Recall Mid | Recall High | MC Brier | MC ECE | ECE High | Confusion Matrix `[Low, Mid, High]` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `S2_Pruned_MAP_6Fitur` | SVM (RBF Standard Default) | `argmax` | 0.6281 | 0.7143 | 0.6059 | 0.9149 | 0.1429 | 0.8261 | **0.4050** | 0.0569 | 0.0472 | `[[43, 3, 1], [13, 3, 5], [2, 2, 19]]` |
| `S2_Pruned_MAP_6Fitur` | SVM (`CW 1:1.5:1.5`) | `argmax` | 0.6465 | 0.7033 | 0.5998 | 0.8936 | 0.1429 | 0.8261 | 0.4130 | 0.0598 | 0.0439 | `[[42, 4, 1], [13, 3, 5], [2, 2, 19]]` |
| `S2_Pruned_MAP_6Fitur` | SVM (`CW 1:2.0:1.5`) | `argmax` | 0.6454 | 0.6813 | 0.5832 | 0.8723 | 0.1429 | 0.7826 | 0.4182 | 0.0566 | 0.0367 | `[[41, 5, 1], [13, 3, 5], [2, 3, 18]]` |
| `S2_Pruned_MAP_6Fitur` | SVM (`CW 1:2.0:2.0`) | `argmax` | **0.6533** | 0.6923 | 0.5938 | 0.8723 | 0.1429 | 0.8261 | 0.4197 | 0.0505 | 0.0370 | `[[41, 5, 1], [13, 3, 5], [2, 2, 19]]` |
| `S2_Pruned_MAP_6Fitur` | SVM + `CalibratedClassifierCV` (Sigmoid) | `argmax` | 0.5707 | **0.7253** | 0.6096 | **0.9362** | 0.1429 | 0.8261 | 0.4312 | 0.0504 | 0.0534 | `[[44, 1, 2], [13, 3, 5], [3, 1, 19]]` |
| `S2_Pruned_MAP_6Fitur` | SVM + `CalibratedClassifierCV` (Isotonic) | `argmax` | 0.6016 | **0.7253** | 0.6114 | 0.9149 | 0.1429 | **0.8696** | 0.4128 | 0.0540 | 0.0273 | `[[43, 1, 3], [13, 3, 5], [2, 1, 20]]` |
| `S2_Pruned_MAP_6Fitur` | SVM (`CW 1:1.5:1.5`) + Isotonic | `argmax` | 0.6481 | 0.7143 | 0.6029 | 0.8936 | 0.1429 | 0.8261 | 0.4313 | **0.0267** | **0.0263** | `[[42, 4, 1], [13, 3, 5], [2, 2, 19]]` |
| **`S2_Pruned_MAP_6Fitur`** | **SVM + Isotonic + OOF (Balanced) [Aktif]** | `tau_high=0.30, tau_mid=0.27` | **0.6229** | **0.7253** | **0.6279** | 0.8936 | **0.1905** | **0.8696** | 0.4128 | 0.0540 | **0.0273** | **`[[42, 2, 3], [12, 4, 5], [1, 2, 20]]`** |
| `S2_Pruned_MAP_6Fitur` | SVM + Isotonic + OOF (Mid-Sensitivity) | `tau_high=0.30, tau_mid=0.23` | 0.5797 | 0.6484 | 0.6032 | 0.7021 | **0.2857** | **0.8696** | 0.4128 | 0.0540 | **0.0273** | `[[33, 11, 3], [10, 6, 5], [1, 2, 20]]` |
| `S3_ACRFS_Top5` | SVM (RBF Standard Default) | `argmax` | 0.5758 | 0.6703 | 0.5215 | 0.9149 | 0.0000 | 0.7826 | 0.4489 | 0.0705 | 0.0886 | `[[43, 3, 1], [17, 0, 4], [3, 2, 18]]` |
| `S3_ACRFS_Top5` | SVM + Isotonic + OOF (Mid-Sensitivity) | `tau_high=0.27, tau_mid=0.25` | 0.5649 | 0.5604 | 0.5332 | 0.5532 | **0.2381** | **0.8696** | 0.4594 | 0.0527 | 0.0520 | `[[26, 16, 5], [12, 5, 4], [2, 1, 20]]` |

### Ringkasan Model Juara P0 Terpilih (`models/materna_uci_model.joblib`)
- **Algoritma & Skenario:** `SVM (CW 1:2.5:2.0, C=3.0) + Isotonic + Cost-Bayes OOF` pada **`S2_Pruned_MAP_6Fitur`** (`Age, BS, BodyTemp, HeartRate, MAP, PulsePressure`)
- **Aturan Keputusan (Seleksi 100% OOF-Only):** `cost_bayes(L|M=3.0, L|H=6.0, M|H=3.0, H|L=2.5, H|M=2.0)`
- **Perbaikan `Baseline` &rarr; `v3.1` &rarr; `Juara P0` (`S2`, Test `n = 91`):**
  - `Recall Mid Risk`: `14.29%` (`3/21`) &rarr; `19.05%` (`4/21`) &rarr; **`52.38%`** (`11/21`, **+175% relatif vs v3.1**)
  - `Recall High Risk`: `82.61%` (`19/23`) &rarr; `86.96%` (`20/23`) &rarr; **`82.61%`** (`19/23`, **`0` kasus *High Risk* lolos ke *Low Risk***)
  - `Binary_AtRisk Recall`: `65.91%` &rarr; `70.45%` &rarr; **`86.36%`** | `Binary_HighAlert Spec`: **`89.71%`**
  - `Test Accuracy / F1-Macro / QWK`: `58.24%` / `0.5889` / `0.6192`
  - `Test Kalibrasi`: `MC-Brier = 0.4097` (membaik vs v3.1 `0.4128`), `MC-ECE = 0.0476` (membaik vs v3.1 `0.0540`), `ECE High Risk = 0.0443`
  - `Confusion Matrix 3×3 [Low, Mid, High]`: `[[23, 21, 3], [6, 11, 4], [0, 4, 19]]`
- **Audit *Irreducible Feature Overlap*:** Lihat [reports/mid_risk_error_analysis.md](reports/mid_risk_error_analysis.md) (`k=5 NN` *disagreement* kelas *Mid Risk* = `69.4%`, **`81.2%`** non-*Mid* majority, **`54.1%`** dikelilingi mayoritas *Low Risk*).

---

## 7. Fitur Operasional CDSS FKTP (`src/app.py`)

1. **Tab 1 — Skrining Pasien Tunggal & Ekspor Surat Rujukan FKTP:**
   - Dilengkapi 3 tombol **Vignet Kasus Simulasi ANC** (**Kasus A** *Low Risk*, **Kasus B** *Mid Risk*, **Kasus C** *High Risk* $\ge 140/90$ & `MAP >= 105` mmHg), input 6 parameter tanda vital dengan opsi konversi otomatis glukosa (`mg/dL` &harr; `mmol/L`) dan suhu (`°C` &harr; `°F`), kalkulator `MAP` & `PulsePressure`, *Clinical Safety Net* PNPK POGI (2016) / KMK RI No. 91/2017, serta grafik *Exact Coalition Shapley*.
   - **Unduh Surat Rujukan Ringkas FKTP (`.txt`) & Ringkasan Triase (`.csv`):** Memuat waktu skrining, ID pasien, seluruh nilai tanda vital, `MAP`, `PulsePressure`, strata risiko hasil triase, rincian probabilitas 3 kelas, status *Clinical Safety Net*, kontribusi XAI lokal, dan rekomendasi tindak lanjut KIA.
2. **Tab 2 — Mode Skrining Kolektif Poli KIA (*Batch CSV*):**
   - Tombol **Unduh Template CSV Pasien ANC** (5 contoh baris realistis: `PatientID, Age, SystolicBP, DiastolicBP, BS_mgdl, BodyTemp_C, HeartRate`).
   - Unggah CSV Poli KIA (mendukung otomatis format FKTP `BS_mgdl`/`BodyTemp_C` maupun format UCI `BS`/`BodyTemp`).
   - Validasi batas fisiologis per baris tanpa menghentikan batch, perhitungan `MAP`/`PulsePressure`, inferensi model + *Clinical Safety Net*, ringkasan jumlah pasien per kategori risiko, dan tombol **Unduh Hasil Triase Kolektif (CSV)**.
3. **Panel Dokumentasi Riset (Expander) — Diagnostik VIF/ACRFS, Analisis *Mid Risk* & Kalibrasi, serta Transparansi UCI, Benchmark FKM UI, & Protokol FK/Bidan.**

---

## 8. Struktur Direktori Repositori

```text
MATERNA-AI/
├── .streamlit/
│   └── config.toml                                 # Konfigurasi tema klinis terang Streamlit FKTP
├── data/
│   └── Maternal Health Risk Data Set.csv           # 1 dataset publik tunggal UCI ID 863 (1.014 baris mentah)
├── models/
│   └── materna_uci_model.joblib                    # Bundel model S2 SVM + Isotonic + OOF Threshold
├── notebooks/
│   └── materna_uci_experiments.ipynb               # Notebook eksperimen reprodusibel end-to-end
├── references/
│   └── Machine Learning for Preeclampsia Prediction_ Enhancing Screening.pdf  # Paper referensi FKM UI
├── reports/
│   ├── uci_audit_summary.json                      # Ringkasan audit UCI, CBV, EDA usia ekstrem, & split
│   ├── vif_diagnostics.csv                         # Tabel perbandingan VIF (8 fitur, S1, S2)
│   ├── acrfs_ranking.csv                           # Peringkat ACRFS ruang S2 (X_train)
│   ├── acrfs_unpruned_8features.csv                # Komparasi ACRFS 8 fitur sebelum pruning VIF
│   ├── benchmark_uci_results.csv                   # Tabel metrik lengkap 40 eksperimen (20 base + 20 tuning)
│   ├── mid_risk_tuning_results.csv                 # Rekap 20 eksperimen tuning Mid Risk & kalibrasi (S2 & S3)
│   ├── best_model_metadata.json                    # Metadata & komparasi model terbaik terpilih
│   ├── confusion_matrix.png                        # 3-panel Confusion Matrix sebelum vs sesudah tuning (300 dpi)
│   ├── acrfs_ranking.png                           # Peringkat ACRFS & pengurangan VIF (300 dpi)
│   ├── model_comparison.png                        # Komparasi Test F1-Macro & Recall High Risk (300 dpi)
│   ├── calibration_reliability.png                 # Reliability diagram High Risk, Brier & ECE (300 dpi)
│   ├── clinical_validation_protocol_fk_bidan.md    # Lembar wawancara 4 aspek & validasi klinis FK/Bidan
│   ├── fkm_ui_literature_benchmark.md              # Tabel benchmark terstruktur studi FKM UI vs MATERNA-AI
│   └── mid_risk_error_analysis.md                  # Audit kuantitatif irreducible overlap (k=5 NN) & perbandingan Strategi A–D
├── src/
│   ├── __init__.py
│   ├── preprocess_and_acrfs.py                     # Audit UCI, CBV, Safety Net, OOFThresholdClassifier, VIF, ACRFS
│   ├── train_and_evaluate.py                       # Ablasi S1-S4, tuning Mid Risk OOF, kalibrasi, plot 300 dpi
│   ├── xai_local.py                                # Modul XAI Exact Coalition Shapley (2^d vectorized)
│   └── app.py                                      # Dashboard Streamlit CDSS FKTP (2 tab utama + rujukan + Batch CSV + expander riset)
├── tests/
│   └── test_pipeline.py                            # Suite unit test lengkap (pipeline, rujukan, batch, leakage)
├── requirements.txt
├── log.md
└── README.md
```

---

## 9. Panduan Instalasi & Eksekusi Sistem

```powershell
# 1. Verifikasi / pasang dependensi pada virtual environment (.venv)
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt

# 2. Jalankan pelatihan, tuning Mid Risk OOF, kalibrasi, & ekspor grafik 300 dpi
.\.venv\Scripts\python.exe src/train_and_evaluate.py

# 3. Verifikasi kompilasi aplikasi dan seluruh unit test
.\.venv\Scripts\python.exe -m py_compile src/app.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 4. Luncurkan antarmuka Streamlit CDSS FKTP
.\.venv\Scripts\streamlit.exe run src/app.py
```

---

## 10. Etika Klinis & Referensi Ilmiah

> **Pernyataan Etika Klinis:** MATERNA-AI dirancang semata-mata sebagai *Clinical Decision Support System* (CDSS) untuk skrining awal dan triase risiko maternal di FKTP, **bukan** sebagai alat diagnosis medis definitif maupun pengganti keputusan klinis bidan atau dokter. Seluruh evaluasi menggunakan dataset publik teranonimkan tanpa memuat data pribadi pasien (patuh terhadap prinsip privasi data kesehatan).

1. **Marzia Ahmed & Mohammod Abul Kashem (2020).** *Maternal Health Risk Data Set*. UCI Machine Learning Repository (ID 863). DOI: `10.24432/C5DP5D`.
2. **Perkumpulan Obstetri dan Ginekologi Indonesia (POGI) & Himpunan Kedokteran Feto Maternal (HKFM) (2016).** *Pedoman Nasional Pelayanan Kedokteran (PNPK): Diagnosis dan Tata Laksana Preeklampsia* (Ditetapkan melalui KMK RI No. HK.01.07/MENKES/91/2017, Lampiran II). Jakarta: POGI & Kementerian Kesehatan RI.
3. **Dwirani Amelia, Asri Adisasmita, Kemal N. Siregar, & Detty Siti Nurdiati (2025).** "Machine Learning for Preeclampsia Prediction: Enhancing Screening in Primary Health Care," *Kesmas: Jurnal Kesehatan Masyarakat Nasional (National Public Health Journal)*, vol. 20, no. 2, pp. 147–156. DOI: `10.7454/kesmas.v20i2.2243`.
4. **E. Sreehari & L. D. Dhinesh Babu (2025).** "A novel aggregated coefficient ranking based feature selection strategy for enhancing the diagnosis of breast cancer classification using machine learning," *Scientific Reports*, vol. 15, DOI: `10.1038/s41598-025-87826-7`.
5. **S. Kapoor & A. Narayanan (2023).** "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, vol. 4, no. 9, 100804. DOI: `10.1016/j.patter.2023.100804`.
6. **B. Van Calster, D. J. McLernon, M. van Smeden, L. Wynants, & E. W. Steyerberg (2019).** "Calibration: the Achilles heel of predictive analytics," *BMC Medicine*, vol. 17, 230. DOI: `10.1186/s12916-019-1466-7`.
7. **S. M. Lundberg & S.-I. Lee (2017).** "A unified approach to interpreting model predictions," *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, pp. 4765–4774.

---

<div align="center">

**© 2026 Kelompok Studi A11.4507 — Program Studi S1 Teknik Informatika, Fakultas Ilmu Komputer / Fakultas Teknologi Cerdas, Universitas Dian Nuswantoro (UDINUS), Semarang.**

</div>
