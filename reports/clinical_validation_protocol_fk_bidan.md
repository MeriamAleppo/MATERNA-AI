# Protokol & Instrumen Wawancara Validasi Domain Klinis — MATERNA-AI (FKTP)

**Kelompok Studi:** `A11.4507` — Program Studi S1 Teknik Informatika, Fakultas Ilmu Komputer / Fakultas Teknologi Cerdas, Universitas Dian Nuswantoro (UDINUS)  
**Tim Peneliti:** 1. M. Jottie Ramadhan Putu Sigit (`A11.2024.16048`) · 2. Nayyara Rauf Ghani Al Khayri (`A11.2024.16055`) · 3. Yola Enova Sabilla (`A11.2024.16049`) · 4. Najwa Handaria Suparna (`A11.2024.16039`)  
**Mata Kuliah:** Penambangan Data (*Data Mining*) — Semester Ganjil 2026/2027 | **Dosen Pengampu:** Abu Salam, M.Kom  

Dokumen ini disusun sebagai instrumen wawancara dan pengujian langsung (*live walkthrough*) di aplikasi Streamlit **MATERNA-AI** bersama **Mahasiswa Profesi Dokter (FK)** dan **Bidan / Dokter Umum di Fasilitas Kesehatan Tingkat Pertama (FKTP — Puskesmas & Klinik Pratama)**.

---

## 1. Tujuan & Prosedur Validasi Klinis

1. **Uji Alur Kerja & Keterpakaian (*Usability*) FKTP:** Menilai kemudahan pengisian 6 parameter vital UCI terpadu dengan konversi otomatis glukosa (`mg/dL -> mmol/L`) dan suhu (`°C -> °F`), ekspor **Surat Rujukan Ringkas FKTP (`.txt`/`.csv`)**, serta mode **Skrining Kolektif Poli KIA (*Batch CSV*)**.
2. **Verifikasi Kepatuhan Klinis PNPK POGI (2016) / KMK RI No. 91/2017:** Memvalidasi lapisan **Clinical Safety Net** deterministik (`SystolicBP >= 140` atau `DiastolicBP >= 90` mmHg &rarr; eskalasi ke `High Risk`) dan penanda kewaspadaan `MAP >= 90` mmHg.
3. **Evaluasi Keterbatasan Dataset Autentik UCI & Temuan EDA:** Mengumpulkan pendapat medis atas ketiadaan variabel proteinuria urin, usia gestasi, serta paritas pada dataset UCI, beserta temuan **`75` observasi usia ekstrem** (`Age < 15` dan `Age > 50` tahun).

**Prosedur Sesi Wawancara (15–20 Menit):**
1. Buka aplikasi Streamlit (`.\.venv\Scripts\streamlit.exe run src/app.py`) pada **Tab 1**.
2. Klik secara berurutan tiga tombol **Vignet Kasus Simulasi ANC** (**Kasus A**, **Kasus B**, dan **Kasus C**) dan tinjau hasil triase, kalkulator `MAP`/`PulsePressure`, grafik kontribusi fitur lokal (*Exact Coalition Shapley*), serta pratinjau Surat Rujukan Ringkas (`.txt`/`.csv`).
3. Uji cepat **Tab 2 (*Batch CSV* Poli KIA)** menggunakan 5 data contoh template untuk menilai ringkasan triase harian.
4. Catat jawaban narasumber pada 4 pertanyaan terstruktur di Bagian 3 dan lengkapi formulir Bagian 4.

---

## 2. Tiga Vignet Kasus Simulasi ANC (Sinkron dengan Tombol Preset Streamlit)

| Vignet | Profil Kasus Simulasi ANC | Age (thn) | TD (mmHg) | MAP (mmHg) | Pulse Pressure | Glukosa (`mg/dL` / `mmol/L`) | Suhu (`°C` / `°F`) | Nadi (bpm) | Target Triase & Fokus Pengujian Klinis |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Kasus A** | **Kehamilan Normal (ANC Rutin Normotensif)** | `25` | `110/70` | `83.33` | `40.0` | `108.0` / `6.00` | `36.7` / `98.06` | `76` | **`Low Risk`** — Validasi baseline ANC normal, konversi satuan otomatis FKTP, dan redaksi edukasi Buku KIA. |
| **Kasus B** | **TD Ambang Batas + Hiperglikemia Ringan** | `24` | `120/80` | `93.33` *(Waspada $\ge 90$)* | `40.0` | `126.0` / `7.00` | `37.8` / `100.04` | `80` | **`Mid Risk`** — Uji kepekaan model pada kasus tumpang-tindih ambang batas (`MAP = 93.33 mmHg >= 90` + glukosa `126 mg/dL` + subfebris `37.8 °C`), anjuran kontrol 1–2 minggu, *dipstick* proteinuria, dan skrining DM gestasional. |
| **Kasus C** | **Hipertensi Kehamilan $\ge 140/90$ & `MAP >= 105` mmHg** | `34` | `145/92` | `109.67` *($\ge 105$)* | `53.0` | `126.0` / `7.00` | `36.8` / `98.24` | `84` | **`High Risk`** — Uji aktivasi **PNPK POGI (2016) / KMK RI No. 91/2017** (`TD >= 140/90` mmHg & `MAP = 109.67 mmHg >= 105`), konsistensi *Clinical Safety Net*, dan kelengkapan ekspor Surat Rujukan Ringkas ke Sp.OG / RS PONEK. |

> [!NOTE]
> **Uji Tambahan Validasi Batas Fisiologis (CBV):** Selama wawancara, evaluator juga dapat memasukkan skenario `Age = 14` tahun (`115/75 mmHg, 105 mg/dL, 36.7 °C, 80 bpm`) untuk memverifikasi munculnya **peringatan verifikasi usia ekstrem**, serta `SBP = 85 / DBP = 95` atau `HR = 7 bpm` untuk memastikan sistem memblokir input mustahil secara fisiologis.

---

## 3. Empat Pertanyaan Terstruktur Validasi Domain Klinis (Siap Isi)

### Pertanyaan 1 — Relevansi Klinis `BS`, `BodyTemp`, dan `HeartRate` untuk Deteksi Dini di FKTP
- **Konteks Riset:** Hasil seleksi fitur ACRFS pada data latih UCI (`n = 360`) menempatkan `BS`, `MAP`, `BodyTemp`, dan `HeartRate` sebagai 4 prediktor paling informatif (`S4_ACRFS_Top4`).
- **Pertanyaan untuk Narasumber:**
  1. Sejauh mana kombinasi glukosa darah sewaktu (`BS` dalam `mg/dL`), suhu tubuh (`BodyTemp` dalam `°C`), dan denyut nadi (`HeartRate` dalam `bpm`) bersama `MAP` relevan dalam triase skrining awal risiko maternal (komorbid diabetes gestasional, infeksi/inflamasi, dan kewaspadaan preeklamsia) di Puskesmas/Klinik Pratama?
  2. Apakah ketiadaan proteinuria urin (*dipstick*), usia kehamilan (minggu), dan paritas pada tahap purwarupa dataset UCI dapat diterima secara etis selama sistem secara eksplisit membatasi diri sebagai **alat bantu triase skrining awal FKTP** (bukan diagnosis definitif Sp.OG)?
- **Ringkasan Jawaban Narasumber:** `[TODO — ISI RINGKASAN JAWABAN PERTANYAAN 1]`

### Pertanyaan 2 — Interpretasi Medis atas 75 Baris Usia Ekstrem (`Age < 15` & `Age > 50` Tahun) pada Audit UCI
- **Konteks Audit Data:** Dari `451` baris unik bersih dataset autentik UCI, terdapat **`30` observasi `Age < 15` tahun** (`10–14` thn: 14 *Low Risk*, 9 *Mid Risk*, 7 *High Risk*) dan **`45` observasi `Age > 50` tahun** (`51–70` thn: 24 *Low Risk*, 13 *High Risk*, 8 *Mid Risk*) — total **`75` observasi (16,6%)**. Seluruhnya dipertahankan agar distribusi autentik UCI tidak diubah diam-diam, disertai peringatan verifikasi identitas/usia pada *Clinical Boundary Validation* (CBV).
- **Pertanyaan untuk Narasumber:**
  1. Bagaimana interpretasi klinis Anda terhadap keberadaan rekaman `Age < 15` tahun (kehamilan remaja sangat dini) dan `Age > 50` tahun (potensi kesalahan pencatatan usia atau kasus perimenopause/ekstrem) pada dataset publik UCI?
  2. Apakah kebijakan **mempertahankan data autentik + menampilkan peringatan otomatis CBV** saat usia `< 15` atau `> 50` tahun sudah tepat dan aman untuk praktik pencatatan ANC di Puskesmas?
- **Ringkasan Jawaban Narasumber:** `[TODO — ISI RINGKASAN JAWABAN PERTANYAAN 2]`

### Pertanyaan 3 — Kesesuaian Ambang *Clinical Safety Net* & `MAP` terhadap PNPK POGI (2016) / KMK RI No. 91/2017
- **Konteks Sistem:** Sistem menandai kewaspadaan perfusi apabila `MAP >= 90` mmHg dan secara deterministik menaikkan triase ke **`High Risk`** melalui *Clinical Safety Net* apabila `SystolicBP >= 140` mmHg atau `DiastolicBP >= 90` mmHg (dengan penandaan khusus hipertensi berat `>= 160/110` mmHg) merujuk **PNPK POGI (2016) / KMK RI No. 91/2017**.
- **Pertanyaan untuk Narasumber:**
  1. Apakah ambang eskalasi deterministik `>= 140/90` mmHg dan penanda `MAP >= 90` mmHg sudah selaras dengan standar klinis **PNPK POGI (2016) / KMK RI No. 91/2017** dan kewenangan rujukan berjenjang Dokter Umum / Bidan FKTP?
  2. Apakah narasi alasan (*reason*) yang muncul saat *Safety Net* mengeskalasi prediksi model ML cukup jelas dan tidak membingungkan tenaga kesehatan di lapangan?
- **Ringkasan Jawaban Narasumber:** `[TODO — ISI RINGKASAN JAWABAN PERTANYAAN 3]`

### Pertanyaan 4 — Kelayakan Redaksi Rekomendasi Tindak Lanjut di Alur Buku KIA & Ekspor Rujukan
- **Konteks Operasional:** Sistem menampilkan langkah tindak lanjut berbeda untuk *Low Risk*, *Mid Risk*, dan *High Risk*, serta menyediakan ekspor **Surat Rujukan Ringkas FKTP (`.txt`/`.csv`)** dan rekap **Batch CSV Poli KIA**.
- **Pertanyaan untuk Narasumber:**
  1. Apakah redaksi rekomendasi untuk *Low Risk* (ANC rutin min. 6× & catat Buku KIA), *Mid Risk* (kontrol 1–2 minggu, *dipstick* proteinuria, skrining DM gestasional, telaah aspirin/kalsium bila indikasi), dan *High Risk* (ulang TD setelah istirahat 15 menit, rujuk Sp.OG / RS PONEK, stabilisasi awal bila $\ge 160/110$ mmHg) sudah sesuai dengan bahasa operasional **Buku KIA** dan **e-Puskesmas**?
  2. Perubahan atau penambahan kalimat apa yang paling dibutuhkan agar bidan/dokter umum dapat langsung memakai hasil ekspor `.txt`/`.csv` dalam alur rujukan FKTP?
- **Ringkasan Jawaban Narasumber:** `[TODO — ISI RINGKASAN JAWABAN PERTANYAAN 4]`

---

## 4. Formulir Pencatatan Identitas Narasumber & Draf Subbab 2.3 Proposal Riset

### 4.1. Log Identitas & Penilaian Narasumber

| Tanggal Diskusi | Nama Narasumber | Latar Belakang Klinis (Profesi / FK / FKTP) | Skor Kelayakan (1–5) | Ringkasan Masukan Kunci (4 Aspek) | Paraf |
| :--- | :--- | :--- | :---: | :--- | :---: |
| `[YYYY-MM-DD]` | `[Nama Narasumber 1]` | `[Mahasiswa Profesi Dokter / FK]` | `[ / 5]` | `[Ringkas masukan aspek 1–4 & hasil uji Kasus A/B/C]` | `[ ]` |
| `[YYYY-MM-DD]` | `[Nama Narasumber 2]` | `[Bidan / Dokter Umum Puskesmas / Klinik Pratama]` | `[ / 5]` | `[Ringkas masukan aspek 1–4 & kepraktisan Surat Rujukan / Batch CSV]` | `[ ]` |

### 4.2. Template Ringkasan Siap Salin ke Subbab 2.3 Proposal Riset

> **Draf Subbab 2.3 — Validasi Domain Klinis Layanan Primer (Siap Isi & Salin):**  
> Untuk menjamin kesesuaian sistem pendukung keputusan klinis **MATERNA-AI** terhadap alur kerja Antenatal Care (ANC) di Fasilitas Kesehatan Tingkat Pertama (FKTP), dilakukan diskusi validasi domain klinis secara terstruktur pada `[Tanggal Diskusi]` bersama `[Nama Narasumber, Profesi/Afiliasi]`. Validasi dilakukan melalui simulasi langsung 3 vignet kasus ANC (*Kasus A — Low Risk*, *Kasus B — Mid Risk*, dan *Kasus C — High Risk*) pada antarmuka Streamlit. Narasumber menilai bahwa penggunaan 6 parameter vital dasar (`Age`, `MAP`, `PulsePressure`, `BS`, `BodyTemp`, `HeartRate`) beserta konversi satuan `mg/dL` dan `°C` relevan sebagai alat bantu triase awal di Puskesmas `[skor kelayakan .../5]`, dengan catatan eksplisit bahwa konfirmasi proteinuria urin (*dipstick*) dan usia gestasi tetap dilakukan oleh tenaga kesehatan sebelum penegakan diagnosis definitif Sp.OG. Terhadap temuan audit `75` observasi usia ekstrem (`Age < 15` dan `Age > 50` tahun) pada dataset UCI, narasumber menyetujui pendekatan transparansi data disertai peringatan verifikasi *Clinical Boundary Validation* (CBV). Selain itu, ambang eskalasi deterministik *Clinical Safety Net* (`>= 140/90` mmHg) dan redaksi rekomendasi tindak lanjut dinilai `[selaras / memerlukan penyempurnaan pada ...]` dengan **PNPK POGI (2016) / KMK RI No. 91/2017** dan **Buku KIA**, serta fitur ekspor **Surat Rujukan Ringkas (`.txt`/`.csv`)** dan **Batch CSV Poli KIA** dinyatakan siap mendukung dokumentasi rujukan berjenjang FKTP.
