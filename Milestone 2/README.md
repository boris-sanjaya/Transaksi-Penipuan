# Milestone 2: Model Tambahan dan Perbandingan

Deteksi Transaksi Penipuan Kartu Kredit - IF2116 Machine Learning

| | |
|---|---|
| **Project ID** | A11 |
| **Nama kelompok** | Kelompok Stella |
| **Kelas** | IF-A |
| **Dosen pengampu** | Al Hamidy, S.Kom., M.I.T., Ph.D. |
| **Anggota** | Dhaifan Al Ghani (231111650), Boris Sanjaya Siregar (231111783), Rasidin Harahap (231110869) |
| **Notebook Milestone 2 (Google Colab)** |  |
| **Laporan Milestone 2 (PDF)** |  |

## 1. Ringkasan

Milestone 2 melanjutkan Milestone 1 pada project, dataset (Credit Card Fraud Detection, MLG-ULB), target (`Class`), dan rumusan masalah yang sama. Ditambahkan tiga model dari keluarga algoritma yang berbeda dari Milestone 1: **Gaussian Naive Bayes** (probabilistik), **Linear SVM** (berbasis margin), dan **HistGradientBoosting** (boosting). Masing-masing dievaluasi dalam versi default dan versi hasil tuning hyperparameter, lalu dibandingkan dengan baseline dan model Milestone 1 pada protokol evaluasi yang sama.

## 2. Isi folder

```
.
├── README.md                                        # dokumen ini
├── Milestone2_Deteksi_Transaksi_Penipuan.ipynb      # notebook eksperimen Milestone 2
├── laporan/                                         # PDF laporan Milestone 2
└── outputs/
    ├── cv_results_m2.csv                            # hasil CV 5-fold model tambahan
    ├── test_results_m2.csv                          # hasil data uji model tambahan
    ├── tuning_results_m2.csv                        # seluruh kombinasi tuning dan skornya
    ├── best_params_m2.json                          # parameter terbaik hasil tuning
    ├── comparison_cv_all.csv                        # perbandingan CV: Milestone 1 + 2
    ├── comparison_test_all.csv                      # perbandingan data uji: Milestone 1 + 2
    ├── overlap_rf_vs_hgb.csv                        # tumpang tindih deteksi Random Forest vs HistGradientBoosting
    ├── permutation_importance_hgb.csv               # permutation importance HistGradientBoosting
    ├── svm_top_coefficients.csv                     # koefisien terbesar Linear SVM
    ├── env_m2.json                                  # versi Python dan library
    └── fig_m2_*.png                                 # kurva PR, perbandingan, importance
```

## 3. Konfigurasi eksperimen

Protokol sama dengan Milestone 1: split 80/20 stratified (`random_state=42`; latih 227.845 baris dengan 394 fraud, uji 56.962 baris dengan 98 fraud), `RobustScaler` pada `Time` dan `Amount` di dalam `Pipeline` (mencegah leakage), validasi silang 5-fold stratified pada data latih, evaluasi satu kali pada data uji dengan threshold bawaan, dan PR-AUC sebagai metrik utama. Tuning hanya memakai data latih (validasi dalam 3-fold, scoring `average_precision`); data uji tidak dipakai untuk tuning. Fitur turunan Milestone 1 (`Amount_log`, `Hour`) tidak dipakai karena tidak memberi peningkatan.

| Model | Konfigurasi default | Ruang tuning | Hasil tuning |
|---|---|---|---|
| Gaussian Naive Bayes | `var_smoothing=1e-9` | `var_smoothing` ∈ {1e-11, 1e-9, 1e-7, 1e-5, 1e-3} (grid) | `var_smoothing=1e-3` |
| Linear SVM (`LinearSVC`) | `C=1`, `class_weight=balanced`, `dual=False`, `max_iter=5000` | `C` ∈ {0,001; 0,01; 0,1; 1; 10} (grid) | `C=10` |
| HistGradientBoosting | `learning_rate=0,1`, `max_iter=100`, `max_leaf_nodes=31`, `min_samples_leaf=20`, `class_weight=balanced` | `learning_rate`, `max_iter`, `max_leaf_nodes`, `min_samples_leaf`, `l2_regularization` (10 kombinasi acak) | `learning_rate=0,2`, `max_iter=200`, `max_leaf_nodes=15`, `min_samples_leaf=20`, `l2_regularization=10` |

## 4. Hasil

### 4.1 Validasi silang 5-fold (data latih, diurutkan PR-AUC)

| Model | Sumber | PR-AUC | Recall | Precision | F1 | Waktu CV (dtk) |
|---|---|---|---|---|---|---|
| Random Forest + FE | M1 | 0,844 ± 0,028 | 0,736 ± 0,037 | 0,946 | 0,827 | 1243 |
| Random Forest | M1 | 0,842 ± 0,019 | 0,744 ± 0,039 | 0,947 | 0,832 | 1354 |
| Logistic Regression + FE | M1 | 0,758 ± 0,052 | 0,911 ± 0,033 | 0,059 | 0,111 | 18 |
| Logistic Regression | M1 | 0,757 ± 0,051 | 0,914 ± 0,023 | 0,063 | 0,118 | 17 |
| HistGradientBoosting (tuned) | M2 | 0,751 ± 0,037 | 0,868 ± 0,046 | 0,266 | 0,406 | 13 |
| HistGradientBoosting (default) | M2 | 0,746 ± 0,029 | 0,835 ± 0,044 | 0,398 | 0,536 | 15 |
| Linear SVM (tuned) | M2 | 0,734 ± 0,053 | 0,906 ± 0,028 | 0,072 | 0,133 | 16 |
| Linear SVM (default) | M2 | 0,734 ± 0,053 | 0,906 ± 0,028 | 0,072 | 0,133 | 16 |
| Decision Tree | M1 | 0,508 ± 0,065 | 0,840 ± 0,032 | 0,060 | 0,111 | 65 |
| Gaussian NB (tuned) | M2 | 0,087 ± 0,008 | 0,825 ± 0,056 | 0,063 | 0,117 | 2 |
| Gaussian NB (default) | M2 | 0,087 ± 0,008 | 0,825 ± 0,056 | 0,061 | 0,114 | 2 |
| Baseline Dummy (prior) | M1 | 0,002 ± 0,000 | 0,000 ± 0,000 | 0,000 | 0,000 | 2 |

Sumber: `outputs/comparison_cv_all.csv`.

### 4.2 Data uji (threshold bawaan, diurutkan PR-AUC)

| Model | Sumber | PR-AUC | ROC-AUC | Precision | Recall | F1 | MCC | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|
| Random Forest + FE | M1 | 0,875 | 0,957 | 0,961 | 0,745 | 0,839 | 0,846 | 73 | 3 | 25 |
| Random Forest | M1 | 0,862 | 0,968 | 0,962 | 0,765 | 0,852 | 0,858 | 75 | 3 | 23 |
| Linear SVM (default) | M2 | 0,734 | 0,975 | 0,072 | 0,918 | 0,133 | 0,253 | 90 | 1168 | 8 |
| Linear SVM (tuned) | M2 | 0,734 | 0,975 | 0,072 | 0,918 | 0,133 | 0,253 | 90 | 1168 | 8 |
| HistGradientBoosting (default) | M2 | 0,728 | 0,968 | 0,330 | 0,888 | 0,481 | 0,540 | 87 | 177 | 11 |
| Logistic Regression + FE | M1 | 0,723 | 0,973 | 0,057 | 0,908 | 0,106 | 0,223 | 89 | 1486 | 9 |
| HistGradientBoosting (tuned) | M2 | 0,718 | 0,970 | 0,219 | 0,898 | 0,352 | 0,442 | 88 | 314 | 10 |
| Logistic Regression | M1 | 0,717 | 0,972 | 0,061 | 0,918 | 0,114 | 0,233 | 90 | 1388 | 8 |
| Decision Tree | M1 | 0,464 | 0,912 | 0,060 | 0,867 | 0,112 | 0,224 | 85 | 1338 | 13 |
| Gaussian NB (tuned) | M2 | 0,083 | 0,963 | 0,060 | 0,847 | 0,112 | 0,222 | 83 | 1302 | 15 |
| Gaussian NB (default) | M2 | 0,082 | 0,963 | 0,059 | 0,847 | 0,110 | 0,220 | 83 | 1329 | 15 |
| Baseline Dummy (prior) | M1 | 0,002 | 0,500 | 0,000 | 0,000 | 0,000 | 0,000 | 0 | 0 | 98 |

Sumber: `outputs_m_2/comparison_test_all.csv`.

![Kurva precision-recall pada data uji](outputs/fig_m2_pr_curve.png)

![Perbandingan PR-AUC validasi silang](outputs/fig_m2_comparison.png)

![Permutation importance HistGradientBoosting](outputs/fig_m2_perm_importance.png)

## 5. Temuan utama

- **Random Forest tetap terbaik pada PR-AUC.** Validasi silang 0,842 dan data uji 0,862, dibanding model tambahan terbaik (HistGradientBoosting tuned, 0,751 pada validasi silang; Linear SVM, 0,734 pada data uji). Hasil ini dianalisis lengkap di laporan.
- **Model tambahan unggul pada recall, tetapi precision jauh lebih rendah.** Recall 0,85 sampai 0,92 (Random Forest 0,765), namun alarm palsu jauh lebih banyak (HistGradientBoosting default 177, Random Forest 3).
- **HistGradientBoosting default** adalah alternatif terbaik bila recall diutamakan (F1 data uji 0,481) dan sekitar 92 kali lebih cepat daripada Random Forest pada validasi silang.
- **Tuning tidak memberi manfaat yang berarti.** Linear SVM dan Gaussian Naive Bayes hampir tidak berubah, dan HistGradientBoosting tuned justru lebih rendah pada data uji (F1 0,481 menjadi 0,352).
- **Gaussian Naive Bayes** paling lemah (PR-AUC 0,087) meskipun ROC-AUC-nya tinggi (0,963), contoh bahwa ROC-AUC terlalu optimis pada data sangat tidak seimbang.
- **Fitur paling berpengaruh** pada HistGradientBoosting: V14, V10, dan V12, konsisten dengan Random Forest pada Milestone 1.

## 6. Cara menjalankan

**Google Colab (disarankan)**
1. Buka notebook melalui tautan Colab di bagian atas, atau unggah `Milestone2_Deteksi_Transaksi_Penipuan.ipynb` ke Colab (File, Open notebook, Upload).
2. Pastikan hasil Milestone 1 (`cv_results.csv` dan `test_results.csv`) tersedia di repositori; notebook memuatnya dari GitHub (alamat pada variabel `M1_RAW`) dan memakai berkas lokal bila gagal.
3. Pilih **Runtime lalu Run all**. Data dimuat otomatis melalui `kagglehub`; bila gagal, unggah `creditcard.csv` ketika diminta.
4. Perkiraan waktu 45 sampai 75 menit (tuning HistGradientBoosting dan verifikasi Random Forest paling lama). Hasil tersimpan di `outputs/` dan terunduh sebagai `outputs_m2.zip`.

**Lokal**
```bash
pip install -r requirements.txt
jupyter notebook
```
Letakkan `creditcard.csv` di folder notebook, atau ubah `DATA_PATH` pada sel konfigurasi.

**Lingkungan eksperimen:** Google Colab, Python 3.13.18, scikit-learn 1.6.1, pandas 2.2.3, numpy 2.4.6. Seluruh eksperimen memakai `random_state = 42`.

## 7. Keterbatasan

Data uji hanya memuat 98 fraud sehingga selisih kecil antar model tidak boleh ditafsirkan berlebihan. Evaluasi memakai satu pembagian data dan satu seed, threshold belum dioptimalkan, ruang tuning dibatasi (10 kombinasi acak untuk boosting), 1.081 baris duplikat belum dihapus, dan data hanya mencakup dua hari transaksi. Rincian dan analisis ada di laporan Milestone 2.

## 8. Rencana Pertemuan 10-14

| Pertemuan | Kegiatan |
|---|---|
| 10 | Optimasi threshold dan kalibrasi probabilitas model terbaik (tanpa memakai data uji) |
| 11 | Uji penghapusan duplikat dan resampling (misalnya SMOTE) di dalam pipeline |
| 12 | Repeated stratified CV, beberapa seed, dan analisis kesalahan |
| 13 | Pemilihan model final berdasarkan PR-AUC, recall pada precision minimum, waktu, dan interpretabilitas |
| 14 | Laporan akhir dan perapihan repositori |
