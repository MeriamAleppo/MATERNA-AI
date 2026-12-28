# Matriks Komparasi Literatur Akademik FKM UI & Penyelarasan Klinis — MATERNA-AI

Dokumen ini menyajikan sitasi resmi terverifikasi dan matriks perbandingan metrik langsung (*head-to-head*) antara studi doktoral Fakultas Kesehatan Masyarakat Universitas Indonesia (**FKM UI — D. Amelia dkk., 2025**) dan arsitektur **MATERNA-AI (v3.2 — Sprint Optimasi P0)** untuk layanan kesehatan primer (**FKTP — Puskesmas & Klinik Pratama**) berbasis dataset publik autentik **UCI Maternal Health Risk Data Set** (*Ahmed & Kashem, 2020*; DOI: `10.24432/C5DP5D`).

---

## 1. Sitasi Resmi Terverifikasi & Identitas Publikasi

> **Sitasi Lengkap (FKM UI — *Kesmas*, 2025):**  
> **Dwirani Amelia, Asri Adisasmita, Kemal N. Siregar, Detty Siti Nurdiati (2025).** *"Machine Learning for Preeclampsia Prediction: Enhancing Screening in Primary Health Care"*, *Kesmas: Jurnal Kesehatan Masyarakat Nasional*, Vol. 20, No. 2, hlm. 147–156, Mei 2025.  
> **DOI Resmi:** `10.7454/kesmas.v20i2.2243`  
> **URL:** `https://scholarhub.ui.ac.id/kesmas/vol20/iss2/8`

| Atribut Bibliometrik & Klinis | Studi Doktoral FKM UI (D. Amelia dkk., 2025) | Sistem Riset MATERNA-AI (v3.2 — P0) |
| :--- | :--- | :--- |
| **Penulis Utama & Afiliasi** | **Dwirani Amelia, Asri Adisasmita, Kemal N. Siregar, Detty Siti Nurdiati** (FKM Universitas Indonesia & FKKMK UGM) | **Kelompok Studi A11.4507** — 1. M. Jottie Ramadhan Putu Sigit (`A11.2024.16048`), 2. Nayyara Rauf Ghani Al Khayri (`A11.2024.16055`), 3. Yola Enova Sabilla (`A11.2024.16049`), 4. Najwa Handaria Suparna (`A11.2024.16039`) — Fakultas Ilmu Komputer / Fakultas Teknologi Cerdas, UDINUS |
| **Judul Artikel Jurnal** | *Machine Learning for Preeclampsia Prediction: Enhancing Screening in Primary Health Care* | *Sistem Bantu Triase Skrining Dini Risiko Maternal Berbasis Dataset Autentik UCI untuk FKTP* |
| **Nama Jurnal** | *Kesmas: Jurnal Kesehatan Masyarakat Nasional* | Repositori Penelitian Data Mining CDSS FKTP (UDINUS) |
| **Tahun Publikasi** | **2025**, Vol. 20, No. 2, hlm. 147–156 (Mei 2025) | **2026** |
| **DOI Resmi** | `10.7454/kesmas.v20i2.2243` ([UI Scholars Hub](https://scholarhub.ui.ac.id/kesmas/vol20/iss2/8)) | Dataset UCI: `10.24432/C5DP5D` (*Ahmed & Kashem, 2020*) |
| **Sampel & Wilayah Studi** | Kohort Jakarta: `n = 2.250` kehamilan &rarr; **`638` bersih** (`533 No PE`, `105 PE`; `-1.028` duplikat, `-584` *null* MCAR) | UCI ID 863: `n = 1.014` mentah &rarr; **`451` bersih unik** (`233 Low`, `106 Mid`, `112 High`; `-562` duplikat, `-1` anomali `HR=7 bpm`) |
| **Skema Partisi & Ruang Fitur** | Split `70:30`; IMT pra-hamil, `MAP >= 90 mmHg` trimester 1, primigravida, riwayat HTN/DM, riwayat keluarga, merokok aktif | Split *stratified* `80:20` (`Train = 360`, `Test = 91`, `seed = 42`); **`S2_Pruned_MAP_6Fitur`** (`Age`, `BS`, `BodyTemp`, `HeartRate`, `MAP`, `PulsePressure`; `VIF <= 1,3048`) + **ACRFS** (`#1 BS`, `#2 MAP`) |
| **Acuan Pedoman Klinis** | Kriteria ISSHP & Buku KIA (*Maternal and Child Health Handbook*) | **PNPK POGI (2016) / KMK RI No. 91/2017** (*Diagnosis dan Tata Laksana Preeklampsia*) & **Buku KIA** |

---

## 2. Tabel Pembanding Metrik Langsung (*Head-to-Head*)

| Komponen / Metrik Evaluasi | Kohort Jakarta — **Amelia dkk. (2025)** | MATERNA-AI — **Referensi `v3.1`** (`Isotonic + OOF Balanced`) | MATERNA-AI — **Model Juara P0** (`CW 1:2.5:2.0, C=3.0 + Isotonic + Cost-Bayes OOF`) |
| :--- | :---: | :---: | :---: |
| **Dataset & Pembersihan** | `n=2.250` &rarr; **`638` bersih** (`533 No PE`, `105 PE`) | `n=1.014` &rarr; **`451` bersih** (`233 Low`, `106 Mid`, `112 High`) | `n=1.014` &rarr; **`451` bersih** (`233 Low`, `106 Mid`, `112 High`) |
| **Skema Split** | `70:30` | `80:20` *stratified* (`Train=360`, `Test=91`) | `80:20` *stratified* (`Train=360`, `Test=91`) |
| **Rekayasa & Seleksi Fitur** | Korelasi + domain *knowledge* (`MAP >= 90` tr. 1) | `S2_Pruned_MAP_6Fitur` (`VIF <= 1,3048`) + ACRFS | `S2_Pruned_MAP_6Fitur` (`VIF <= 1,3048`) + ACRFS |
| **Model & Aturan Keputusan** | **SVM (*undersampling*) + *threshold* `0,43`** | `SVM + Isotonic + OOF Threshold` (`tau_H=0,30, tau_M=0,27`) | **`SVM (CW 1:2.5:2.0, C=3.0) + Isotonic + Cost-Bayes OOF`** |
| **Accuracy (Keseluruhan)** | **`59,37%`** | `72,53%` *(3-kelas)* / `80,22%` *(`AtRisk`)* / `87,91%` *(`HighAlert`)* | `58,24%` *(3-kelas)* / `67,03%` *(`AtRisk`)* / `87,91%` *(`HighAlert`)* |
| **Sensitivity / Recall** | **`67,50%`** *(biner PE)* | `Mid`: `19,05%` \| `High`: `86,96%` \| `AtRisk`: `70,45%` | **`Mid`: `52,38%`** \| **`High`: `82,61%`** \| **`AtRisk`: `86,36%`** |
| **Specificity** | **`57,23%`** *(biner Non-PE)* | `Low (AtRisk)`: `89,36%` \| `HighAlert`: `88,24%` | `Low (AtRisk)`: `48,94%` \| **`HighAlert`: `89,71%`** |
| **Precision** | **`29,34%`** *(positif PE)* | `Mid`: `50,00%` \| `High`: `71,43%` | `Mid`: `30,56%` \| **`High`: `73,08%`** |
| **AUC-ROC** | **`0,67–0,68`** | `Macro OvR`: `0,7778` | `Macro OvR`: **`0,7710`** |
| **Youden's Index / QWK** | **`Youden's Index = 0,24`** | `Test QWK = 0,7333` \| `Test F1-Macro = 0,6279` | `Test QWK = 0,6192` \| `Test F1-Macro = 0,5889` |
| **Kalibrasi (`Brier` / `ECE`)** | *Tidak dilaporkan* | `MC-Brier = 0,4128` \| `MC-ECE = 0,0540` \| `ECE-H = 0,0273` | **`MC-Brier = 0,4097`** \| **`MC-ECE = 0,0476`** \| `ECE-H = 0,0443` |
| **Interpretabilitas (XAI)** | **SHAP dominan `MAP` trimester 1** (`n=100` titik) | **Exact Coalition Shapley** (`#1 BS`, `#2 MAP`, err $< 10^{-15}$) | **Exact Coalition Shapley** (`#1 BS`, `#2 MAP`, err $< 10^{-15}$) |

---

## 3. Penyelarasan Visual & Implikasi Klinis FKTP

Visualisasi perbandingan metodologis **MATERNA-AI** telah diselaraskan langsung dengan struktur figur artikel **Amelia dkk. (2025)**:
1. **Selaras Figure 1 (Flowchart Audit Data):** [data_preprocessing_flowchart.png](file:///C:/Users/Admin/Documents/dm-UTS-A11.2024.16055-Nayyara%20Rauf%20Ghani%20Al%20Khayri/reports/data_preprocessing_flowchart.png) (`1.014` &rarr; `-562` duplikat & `-1` anomali `HR=7 bpm` &rarr; `451` unik bersih &rarr; split `80:20` &rarr; `S2_Pruned_MAP_6Fitur`).
2. **Selaras Figure 2 (Kurva ROC Multi-Algoritma):** [roc_curves_multialgorithm.png](file:///C:/Users/Admin/Documents/dm-UTS-A11.2024.16055-Nayyara%20Rauf%20Ghani%20Al%20Khayri/reports/roc_curves_multialgorithm.png) membandingkan 5 algoritma inti + Model Juara P0 terhadap garis acuan `AUC = 0,68` milik SVM Amelia dkk. (2025).
3. **Proporsi & Prevalensi Penanda Hemodinamik:** [patient_class_distribution.png](file:///C:/Users/Admin/Documents/dm-UTS-A11.2024.16055-Nayyara%20Rauf%20Ghani%20Al%20Khayri/reports/patient_class_distribution.png) mencatat `MAP >= 90 mmHg` pada **`259/451` (`57,43%`)** (selaras batas risiko Amelia dkk., 2025) dan `BP >= 140/90 mmHg` pada **`118/451` (`26,16%`)** (selaras ambang hipertensi & *Clinical Safety Net* **PNPK POGI (2016) / KMK RI No. 91/2017**).
4. **Analisis *Trade-Off* Ambang Keputusan:** [clinical_threshold_tradeoff.png](file:///C:/Users/Admin/Documents/dm-UTS-A11.2024.16055-Nayyara%20Rauf%20Ghani%20Al%20Khayri/reports/clinical_threshold_tradeoff.png) menegaskan kesamaan pola dengan Amelia dkk. (2025): pada data layanan primer tanpa biomarker RS rujukan, menaikkan sensitivitas skrining (`67,50%` pada Amelia dkk.; `Recall Mid Risk 52,38%` & `Binary_AtRisk Recall 86,36%` pada Juara P0) secara alami mengorbankan sebagian spesifisitas (*false positive* pemantauan ekstra di Puskesmas), sementara **Clinical Safety Net** memastikan **`0` pasien *High Risk* terlewat sebagai *Low Risk***.
