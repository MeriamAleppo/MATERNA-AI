# Matriks Komparasi Literatur Akademik FKM UI & Penyelarasan Klinis — MATERNA-AI

Dokumen ini menyajikan matriks perbandingan metodologis antara studi *peer-reviewed* doktoral Fakultas Kesehatan Masyarakat Universitas Indonesia (**FKM UI — D. Amelia dkk.**) dan arsitektur **MATERNA-AI (v3.1)** untuk layanan kesehatan primer (**FKTP — Puskesmas & Klinik Pratama**) berbasis dataset publik autentik **UCI Maternal Health Risk Data Set** (*Ahmed & Kashem, 2020*; DOI: `10.24432/C5DP5D`).

> [!IMPORTANT]
> Kolom bertanda **`[TODO: ...]`** disediakan secara terstruktur agar tim peneliti mengisi dan memverifikasi langsung rincian bibliometrik resmi (judul artikel, tahun terbit, DOI, ukuran sampel, variabel ANC primer, dan metrik kinerja) dari naskah publikasi *Kesmas: National Public Health Journal* sebelum finalisasi naskah Bab II & Bab IV.

---

## 1. Identitas Publikasi & Metadata Terstruktur Studi FKM UI

| Atribut Bibliometrik & Klinis | Studi Doktoral FKM UI (D. Amelia dkk.) | Sistem Riset MATERNA-AI (v3.1) |
| :--- | :--- | :--- |
| **Penulis Utama & Afiliasi** | **D. Amelia dkk.** (Fakultas Kesehatan Masyarakat, Universitas Indonesia) | **Nayyara Rauf Ghani Al Khayri** (`A11.2024.16055`, FIK UDINUS) |
| **Judul Artikel Jurnal** | `[TODO: SALIN JUDUL LENGKAP ARTIKEL JURNAL FKM UI D. AMELIA DKK.]` | *Sistem Bantu Triase Skrining Dini Risiko Maternal Berbasis Dataset Autentik UCI untuk FKTP* |
| **Nama Jurnal** | *Kesmas: National Public Health Journal* | Repositori Penelitian Data Mining CDSS FKTP (UDINUS) |
| **Tahun Publikasi** | `[TODO: TAHUN TERBIT, VOLUME, NOMOR, HALAMAN]` | `2026` |
| **DOI Resmi** | `[TODO: ISI DOI RESMI PUBLIKASI FKM UI]` | Dataset UCI: `10.24432/C5DP5D` (*Ahmed & Kashem, 2020*) |
| **Sampel & Wilayah Studi** | `[TODO: JUMLAH SAMPEL, RENTANG WAKTU, & LOKASI FASKES PRIMER]` | `1.014` baris mentah &rarr; **`451` observasi unik bersih** (Train `360` / Test `91`, split *stratified* 80:20, `seed=42`) |
| **Variabel ANC Primer** | `[TODO: DAFTAR VARIABEL KLINIS / ANAMNESIS / LAB ANC PRIMER]` | 6 parameter vital UCI (`Age, SystolicBP, DiastolicBP, BS, BodyTemp, HeartRate`) + fitur hemodinamik (`MAP`, `PulsePressure`) |
| **Acuan Pedoman Klinis** | Kebijakan skrining preeklamsia layanan primer Indonesia | **PNPK POGI (2021)** (*Diagnosis dan Tata Laksana Preeklamsia*) & **Buku KIA** |

---

## 2. Matriks Perbandingan Metodologis, Kalibrasi, & Operasional FKTP

| Dimensi Evaluasi | Studi FKM UI (D. Amelia dkk.) | MATERNA-AI v3.1 (Audit UCI + VIF + ACRFS + OOF Calibration) | Nilai Tambah & Penyelarasan Teknis |
| :--- | :--- | :--- | :--- |
| **Fokus Layanan Kesehatan** | Skrining dini preeklamsia berbasis *machine learning* pada layanan kesehatan primer Indonesia (`[TODO: VERIFIKASI KONTEKS FASKES]`) | Triase skrining awal risiko maternal & kewaspadaan preeklamsia di **Puskesmas & Klinik Pratama** bagi **Bidan & Dokter Umum** | Menegaskan batasan *CDSS scope*: bukan pengganti diagnosis Sp.OG karena dataset UCI tidak memuat proteinuria urin maupun usia gestasi. |
| **Integritas Data & Audit Kebocoran** | `[TODO: PROSEDUR PEMBERSIHAN DATA & SKEMA VALIDASI STUDI FKM UI]` | Deduplikasi penuh (`-562` duplikat identik) + *Clinical Boundary Validation* (`-1` anomali `HR=7 bpm`) sebelum partisi 80:20 (*zero data leakage*) | Mendokumentasikan secara transparan **`75` observasi usia ekstrem** (`30` `Age < 15`, `45` `Age > 50`) sebagai temuan EDA untuk validasi domain FK/Bidan. |
| **Pengendalian Multikolinearitas (VIF)** | `[TODO: METODE REKAYASA FITUR & UJI KOLINEARITAS STUDI FKM UI]` | Pemangkasan ruang kolinear 8 fitur (`VIF = inf` pada `SBP/DBP/MAP/PP`) menuju **`S2_Pruned_MAP_6Fitur`** (`VIF <= 1.3048`) | Menghilangkan redundansi linear sempurna sekaligus mempertahankan tekanan perfusi `MAP = (SBP+2·DBP)/3` dan `PulsePressure`. |
| **Seleksi Fitur** | `[TODO: METODE SELEKSI FITUR & PREDIKTOR TERATAS STUDI FKM UI]` | **ACRFS** (*Pearson + Mutual Information + Chi-Square dense rank*) dihitung eksklusif pada `X_train`: `#1 BS`, `#2 MAP`, `#3 BodyTemp`, `#4 HeartRate`, `#5 Age`, `#6 PulsePressure` | Memungkinkan studi ablasi sistematis `S1–S4` bebas kebocoran data lintas *fold*. |
| **Algoritma & Mitigasi *Mid Risk*** | `[TODO: ALGORITMA KLASIFIKASI & PENANGANAN KETIDAKSEIMBANGAN KELAS]` | Komparasi 5 keluarga model (`LogReg Baseline`, `KNN`, `Gaussian NB`, `Decision Tree`, `SVM`) + eksperimen *cost-matrix* `class_weight` + **`CalibratedClassifierCV (Isotonic)` + *OOF Threshold Tuning*** (`tau_high=0.30, tau_mid=0.27`) | Pada `S2`: `Recall Mid Risk` naik dari `14.29%` (`3/21`) &rarr; **`19.05%`** (`4/21`, mode Balanced) dan **`28.57%`** (`6/21`, mode Mid-Sensitivity), sambil menjaga `Recall High Risk = 86.96%` (`20/23`). |
| **Metrik Kinerja & Kalibrasi Probabilitas** | `[TODO: RINGKASAN METRIK: AKURASI, SENSITIVITAS, SPESIFISITAS, F1, & AUC]` | **Model Aktif (`SVM + Isotonic + OOF Balanced`, `S2`):** `Test Acc = 72.53%`, `Test F1-Macro = 0.6279`, `Recall High = 86.96%`, `Macro ROC-AUC = 0.7778`, **`Multiclass Brier = 0.4128`**, `Brier High = 0.0837`, **`Multiclass ECE = 0.0540`**, **`ECE High Risk = 0.0273`** | Kalibrasi isotonik menurunkan **`ECE High Risk` sebesar 42,2%** (dari `0.0472` &rarr; `0.0273`) dibanding SVM standar tanpa kalibrasi. |
| **Explainable AI (XAI)** | `[TODO: METODE INTERPRETASI / FEATURE IMPORTANCE JIKA ADA]` | **Exact Coalition Shapley** ($2^6 = 64$ koalisi vektorisasi penuh di atas `X_train`, galat aditivitas $< 10^{-15}$) | Memberikan atribusi lokal eksak secara matematis pada setiap pasien di FKTP. |
| **Pengaman Klinis & Operasional FKTP** | `[TODO: PROTOKOL RUJUKAN / IMPLEMENTASI KLINIS STUDI FKM UI]` | **Clinical Safety Net** PNPK POGI 2021 (`TD >= 140/90` mmHg eskalasi ke `High Risk`), konversi `mg/dL` & `°C`, ekspor rujukan `.txt`/`.csv`, & **Batch CSV Poli KIA** | Siap diuji langsung dalam alur kerja harian Bidan/Dokter Umum Puskesmas tanpa menunggu lab RS rujukan. |

---

## 3. Daftar Periksa Pengisian Final (Poin 5)

1. Buka naskah resmi artikel **D. Amelia dkk.** pada *Kesmas: National Public Health Journal*.
2. Salin **Judul Artikel**, **Tahun/Volume/Nomor/Halaman**, **DOI resmi**, **ukuran sampel**, **variabel ANC primer**, **algoritma**, dan **metrik kinerja** (Akurasi, Sensitivitas, Spesifisitas, AUC) ke seluruh penanda `[TODO: ...]` pada dokumen ini.
3. Sinkronkan sitasi lengkap tersebut pada daftar pustaka [README.md](file:///C:/Users/Admin/Documents/dm-UTS-A11.2024.16055-Nayyara%20Rauf%20Ghani%20Al%20Khayri/README.md) dan panel literatur di [src/app.py](file:///C:/Users/Admin/Documents/dm-UTS-A11.2024.16055-Nayyara%20Rauf%20Ghani%20Al%20Khayri/src/app.py).
