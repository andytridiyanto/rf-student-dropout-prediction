# Laporan Tugas Praktikum: Klasifikasi & Evaluasi Model Menggunakan Random Forest

**Studi Kasus:** Prediksi Risiko *Dropout* Mahasiswa (*Higher Education Student Retention*, UCI ID=697)  
**Nama Mahasiswa:** Andi Tridiyanto  
**NIM:** `221240001331`  
**Dataset:** `thedevastator/higher-education-predictors-of-student-retention` (4,424 mahasiswa, 34 fitur → 233 fitur pasca *One-Hot Encoding*)  
**Lingkungan Eksekusi:** Python (`criterion='entropy'`, `sklearn 1.6.1`, `pandas 2.3.3`, `random_state=42`)

---

## Ringkasan Eksekutif

| Indikator Utama | Hasil Eksperimen | Catatan Akademik |
| :--- | :---: | :--- |
| **Observasi & Split** | **4,424 mahasiswa** | Split 80:20 *stratified* (3,539 latih / 885 uji) |
| **Pemetaan Target Biner** | **Dropout (`1`): 1,421 (32,12%)** | `Non-Dropout (0)`: 3,003 (`Graduate` + `Enrolled`) |
| **Baseline Decision Tree** | Acc **83,39%** / F1 **74,07%** | Overfitting gap Acc **+16,61%** (`depth=26`, `402` leaves) |
| **RF Default (`n=100`, Entropy)** | Acc **88,02%** / ROC-AUC **0,9244** | **OOB Acc `86,75%`** vs Test Acc `88,02%` (`Δ = -1.27` pp) |
| **RF Tuned (`GridSearchCV`)** | Acc **88,02%** / F1 **80,15%** | `max_depth=None`, `max_features=0.3`, `n_estimators=50` (Recall **+4,23 pp**) |
| **Uji Ablasi Tanpa Sem. 2** | F1 **75,73%** (**−4,42 pp**) | Recall anjlok **−6,69 pp** → bukti ketergantungan pada data akhir semester |

---

## 1. Eksplorasi & Preprocessing Data

Dataset **Predict Students' Dropout and Academic Success** memuat **4,424 mahasiswa** dengan **35 kolom** (34 fitur akademik, demografis, dan makroekonomi; `0` *missing value* eksplisit; `0` duplikat). Distribusi target asli terdiri dari 3 kelas: `Graduate` (**2,209** / 49,93%), `Dropout` (**1,421** / 32,12%), dan `Enrolled` (**794** / 17,95%). Untuk evaluasi klasifikasi biner, target dipetakan menjadi **`Dropout = 1`** (1,421 / 32,12%) dan **`Non-Dropout = 0`** (3,003 / 67,88%).

### Preprocessing Sadar-Domain & Anti *Data Leakage*
Walaupun seluruh fitur tersimpan sebagai angka (`int64`/`float64`), audit skema UCI menunjukkan **9 fitur sesungguhnya adalah kode kategorikal nominal** (`Marital status`, `Application mode`, `Course`, `Previous qualification`, `Nacionality`, `Mother's qualification`, `Father's qualification`, `Mother's occupation`, `Father's occupation`). Memperlakukannya sebagai kontinu akan memicu pemisahan numerik arbitrer (seperti `Course <= 8.5`). Oleh sebab itu, ke-9 fitur tersebut di-*encode* dengan `OneHotEncoder(drop=None, handle_unknown='ignore')` di dalam `ColumnTransformer` + `Pipeline`, menghasilkan **233 fitur** (25 numerik/ordinal/biner + 208 kolom *dummy*), dan dibagi **80:20 *stratified*** (3,539 latih / 885 uji).

![EDA Student Retention Dataset](figures/fig1_eda_student_target.png)
*Gambar 1. Distribusi status akademik asli 3 kelas (kiri), target biner klasifikasi (tengah), dan sebaran jumlah mata kuliah lulus semester 2 terhadap status dropout (kanan).*

---

## 2. Baseline: Decision Tree (`criterion='entropy'`)

Pohon keputusan tunggal tanpa pemangkasan (`max_depth=None`, `criterion='entropy'`, `random_state=42`) mencapai **kedalaman 26 dengan 402 *leaf nodes*** (waktu latih `0.067` detik).

| Metrik Evaluasi | Data Latih | Data Uji | Overfitting Gap |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 100,00% | **83,39%** | **+16,61%** |
| **Precision (Dropout=1)** | 100,00% | 74,20% | +25,80% |
| **Recall (Dropout=1)** | 100,00% | 73,94% | +26,06% |
| **F1-Score (Dropout=1)** | 100,00% | **74,07%** | **+25,93%** |
| **F1-Macro** | 100,00% | 80,93% | +19,07% |
| **ROC-AUC** | — | 0,8090 | — |

Akurasi latih sempurna **100,00%** berbanding **83,39%** di data uji menegaskan terjadinya *overfitting* signifikan akibat kompleksitas pohon tunggal.

---

## 3. Model Random Forest & Evaluasi *Out-of-Bag* (OOB Score)

`RandomForestClassifier` dilatih dengan `n_estimators=100`, `criterion='entropy'`, `oob_score=True`, dan `random_state=42` (`0.375` detik).

| Evaluasi RF Default (`n=100`) | Accuracy | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: |
| **Estimasi OOB (Data Latih Internal)** | **86,75%** | 77,10% | 0,9106 |
| **Skor Test Set (Hold-out 20%, n=885)** | **88,02%** | 79,22% | 0,9244 |
| **Selisih (OOB − Test Set)** | **-1.27 pp** | -2.11 pp | -0.0139 |

![Reduksi Overfitting Gap dan Perbandingan DT vs RF](figures/fig2_dt_vs_rf_overfitting.png)
*Gambar 2. Reduksi overfitting gap Train vs Test (kiri) dan perbandingan performa uji Decision Tree vs Random Forest Default (kanan).*

Estimasi **OOB Accuracy (`86,75%`) sedikit lebih konservatif (`−1,27` pp) dibanding Test Accuracy (`88,02%`)**, mencerminkan fluktuasi sampling wajar pada *test set* berukuran 885 baris. Kurva stabilitas menunjukkan *OOB accuracy* melonjak tajam dari `82,37%` (`n=10`) hingga mendatar stabil di `86,8%–87,0%` mulai `n_estimators >= 75`.

![Stabilitas OOB vs Test Set](figures/fig3_oob_error_analysis.png)
*Gambar 3. Perbandingan apple-to-apple OOB vs Test Set (kiri) dan kurva stabilitas OOB Accuracy serta Test Accuracy terhadap jumlah pohon (kanan).*

---

## 4. Feature Importance (Top-5 Fitur Paling Berpengaruh)

| Rank | Fitur (Entropy MDI) | Skor MDI | Kontribusi |
| :-: | :--- | :---: | :---: |
| 1 | `Curricular units 2nd sem (grade)` | 0,1077 | 10,77% |
| 2 | `Curricular units 2nd sem (approved)` | 0,1013 | 10,13% |
| 3 | `Curricular units 1st sem (approved)` | 0,0776 | 7,76% |
| 4 | `Curricular units 1st sem (grade)` | 0,0553 | 5,53% |
| 5 | `Tuition fees up to date` | 0,0441 | 4,41% |

Validasi pendamping menggunakan **Permutation Importance** (penurunan F1-score pada data uji, `n_repeats=15`):

| Rank | Fitur Asli | Mean Δ F1-Score ± Std |
| :-: | :--- | :---: |
| 1 | `Curricular units 2nd sem (approved)` | 0,0528 ± 0,0116 |
| 2 | `Tuition fees up to date` | 0,0528 ± 0,0075 |
| 3 | `Curricular units 2nd sem (grade)` | 0,0257 ± 0,0102 |
| 4 | `Curricular units 1st sem (approved)` | 0,0162 ± 0,0079 |
| 5 | `Debtor` | 0,0076 ± 0,0026 |

![Top-5 Feature Importance MDI dan Permutation](figures/fig4_top5_feature_importance.png)
*Gambar 4. Bar chart Top-5 fitur paling berpengaruh menurut Entropy MDI (kiri) dan validasi Permutation Importance pada fitur asli di data uji (kanan).*

Empat dari lima fitur teratas MDI didominasi capaian akademik semester 1 & 2. Menariknya, fitur finansial **`Tuition fees up to date`** melonjak dari peringkat **#5 MDI (4,41%)** ke peringkat **#2 Permutation Importance (0,0528)** — hampir setara dengan `Curricular units 2nd sem (approved)` (`0,0528`) — dan **`Debtor`** muncul di #5! Ini menegaskan faktor kepatuhan biaya kuliah sebagai prediktor kausal yang sangat kuat bagi risiko putus studi.

---

## 5. Hyperparameter Tuning (`GridSearchCV`)

Pengujian dilakukan melalui `GridSearchCV` (5-Fold *Stratified CV*, `scoring='f1'`, `criterion='entropy'`) atas `n_estimators ∈ [50, 100, 200, 300]`, `max_depth ∈ [6, 10, 15, None]`, dan `max_features ∈ ['sqrt', 'log2', 0.3]` (**48 kombinasi × 5 fold = 240 fit** dalam `76.32` detik).

### Top-5 Konfigurasi Hasil `GridSearchCV`
| Rank | `n_estimators` | `max_depth` | `max_features` | Mean Train F1 | Mean CV F1 ± Std |
| :-: | :---: | :---: | :---: | :---: | :---: |
| 1 | `50` | `None` | `0.3` | 0,9990 | **0,7771** ± 0,0197 |
| 2 | `300` | `None` | `0.3` | 1,0000 | **0,7769** ± 0,0132 |
| 3 | `200` | `None` | `0.3` | 1,0000 | **0,7750** ± 0,0149 |
| 4 | `200` | `15` | `0.3` | 0,9803 | **0,7745** ± 0,0146 |
| 5 | `100` | `15` | `0.3` | 0,9797 | **0,7745** ± 0,0182 |

### Perbandingan Akhir Ketiga Model (Data Uji)

| Model | Train Acc | Test Acc | Precision | Recall | F1-Score | F1-Macro | ROC-AUC | Gap (Acc) | OOB Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DT Baseline** | 100,00% | 83,39% | 74,20% | 73,94% | 74,07% | 80,93% | 0,8090 | +16,61% | — |
| **RF Default** | 100,00% | 88,02% | **89,38%** | 71,13% | 79,22% | 85,40% | 0,9244 | +11,98% | 86,75% |
| **RF Tuned** | 99,97% | 88,02% | 85,60% | **75,35%** | **80,15%** | **85,79%** | **0,9280** | **+11,95%** | **87,00%** |

![Kurva GridSearchCV dan Perbandingan Sebelum vs Sesudah Tuning](figures/fig5_gridsearch_results.png)
*Gambar 5. Kurva CV F1-score pada `max_features=0.3` untuk setiap variasi `max_depth` (kiri) dan perbandingan metrik sebelum vs sesudah tuning (kanan).*

**Catatan Kritis Hasil Tuning:** `max_features=0.3` konsisten mendominasi seluruh 5 besar konfigurasi karena matriks pasca *One-Hot* memiliki 233 fitur yang sangat *sparse* (`sqrt(233) ≈ 15` fitur terlalu sempit dibanding `0.3 × 233 ≈ 70` fitur). Meskipun `n_estimators=50` unggul tipis pada rata-rata CV (`0,7771` vs `0,7769` untuk `n=300`), simpangan bakunya lebih besar (`std=0,0197` vs `0,0132`). Pada *test set*, RF Tuned memangkas **False Negative dari 82 menjadi 70 mahasiswa** (*recall* naik **+4,23 pp**, F1 naik **+0,93 pp**).

![Confusion Matrices dan Kurva Precision-Recall](figures/fig6_confusion_matrices_pr.png)
*Gambar 6. Matriks konfusi dan perbandingan kurva Precision–Recall pada data uji (`n=885`).*

---

## 6. Analisis Singkat (Wajib)

### 6.1 Mengapa Random Forest Mengurangi *Overfitting* dibanding Satu Decision Tree?
Pohon keputusan tunggal tanpa pemangkasan tumbuh dalam (*depth=26*, *402 leaves*) dan mencapai *train accuracy* 100%, sehingga sangat peka terhadap *noise* sampel latih (*low bias, high variance*). Random Forest menekan variansi tersebut melalui **Bagging** (melatih banyak pohon pada sampel *bootstrap* independen lalu melakukan agregasi suara/probabilitas) dan **Feature Randomness** (`max_features`, membatasi fitur kandidat per split untuk menurunkan korelasi pasangan antar-pohon $\rho$). Variansi ansambel sebesar:
$$\text{Var}\left(\frac{1}{B}\sum_{b=1}^{B} T_b(x)\right) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$$

menurun tajam dibanding variansi satu pohon ($\sigma^2$). Pada eksperimen ini, penggantian Decision Tree dengan Random Forest menaikkan *test accuracy* **+4,63 pp**, *ROC-AUC* **+0,1154**, serta menurunkan *overfitting gap* akurasi dari **+16,61%** menjadi **+11,98%**.

### 6.2 Keterbatasan Model yang Ditemukan dari Hasil Eksperimen
Keterbatasan utama yang terbukti secara empiris melalui **uji ablasi** adalah **ketergantungan kuat model pada performa akademik akhir (Semester 2)**, ditambah potensi *label noise* dari efek ***right-censoring*** (794 mahasiswa berstatus `Enrolled` yang *belum* lulus digabungkan ke kelas `Non-Dropout`). Ketika fitur Semester 2 dihapus untuk mensimulasikan sistem peringatan dini (*early warning*) sebelum semester 2 berakhir:

| Skenario Model (RF Tuned) | Test Acc | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Model Penuh (Dengan Fitur Sem. 2)** | **88,02%** | 85,60% | **75,35%** | **80,15%** | **0,9280** |
| **Uji Ablasi (Tanpa Fitur Sem. 2)** | 85,88% | 84,42% | 68,66% | 75,73% | 0,9022 |
| **Penurunan Performa (Δ)** | **-2.15 pp** | -1.18 pp | **-6.69 pp** | **-4.42 pp** | **-0.0257** |

Penurunan *recall* sebesar **−6,69 pp** (+19 *false negative* baru) menunjukkan bahwa model penuh sangat akurat secara retrospektif, tetapi daya deteksi dininya berkurang bila diterapkan pada mahasiswa baru. Di sisi lain, ekspansi *One-Hot* menjadi 233 fitur yang *sparse* membuat `max_depth=None` tetap mempertahankan *overfitting gap* sebesar **+11,95%**.
