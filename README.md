# Prediksi Skor Kesehatan Mental Mahasiswa dari Perilaku Media Sosial

Repositori ini memprediksi skor kesehatan mental mahasiswa dari data perilaku
penggunaan media sosial, kebiasaan belajar, tidur, dan aktivitas fisik. Data
memuat 5.000 rekam dan 13 kolom. Target adalah `Mental_Health_Score` (skor
3,6–9,4); tugasnya regresi berganda.

Proyek ini adalah basis laporan skripsi, bukan artikel jurnal yang telah terbitan.
Hasil utama adalah perbandingan tiga model dengan validasi silang dan evaluasi
data uji 20%.

## Ringkasan hasil

Random Forest terbaik. Pada validasi silang 5 fold, MAE rata-ratanya 0,3640
(RMSE 0,4830, R² 0,8535). Ridge MAEnya 0,5347 dan Dummy 1,0508. Pada data uji
1.000 rekaman, Random Forest mencapai MAE 0,3456, RMSE 0,4651, MSE 0,2163,
MAPE 5,817%, dan R² 0,8788; bias rata-rata -0,0360.

Fitur terpenting adalah jam penggunaan media sosial harian (0,690), jam tidur
(0,108), jumlah unlock harian (0,054), jam belajar (0,031), dan aktivitas fisik
(0,029). Ini pola yang diharapkan, tetapi bukan bukti kausal.

Dengan pembersihan 2 baris duplikat dan 10 nilai aktivitas fisik negatif, data
akhir berisi 4.998 baris. `Country` tidak dipakai sebagai fitur karena 111
kategori dengan dominansi "Other".

## Dataset dan pembersihan

- 5.000 baris, 13 kolom, tanpa missing pada data awal.
- Sumber: Kaggle `shivasingh4945/student-social-media-and-mental-health-impact`.
- Dua baris duplikat dihapus; sepuluh nilai `Physical_Activity_Hours` negatif
  dibulatkan ke nol; hasilnya 4.998 baris.
- `Country` dikeluarkan dari fitur karena sangat banyak kategori dan didominasi
  "Other". Ini pilihan analitis, bukan klaim bahwa negara tidak relevan.
- Target: `Mental_Health_Score`, bukan kelas. Data tidak di-split waktu karena
  ini data cross-sectional.

Lihat `data/README.md` untuk rincian lisensi dan catatan redistribusi. Halaman
Kaggle mencantumkan CC BY 4.0 dan CC BY-SA 4.0 di bagian berbeda; verifikasi
sebelum redistribusi.

## Metodologi

### Preprocessing

- Numerik: imputasi median dan standardisasi.
- Nominal (`Gender`, `Most_Used_Platform`, `Purpose_Of_Use`): one-hot encoding.
- Ordinal (`Academic_Level`, `Stress_Level`): ordinal encoding dengan urutan
  domain.
- Semua langkah berada dalam `Pipeline`, sehingga encoder/scaler hanya dilatih
  pada data latih.

### Model

| Model | Deskripsi |
|---|---|
| Dummy | Prediksi rata-rata latih; batas bawah |
| Ridge | Regresi linear dengan regularisasi L2 |
| RandomForest | Random Forest 200 pohon, `random_state=42` |

Model dipilih berdasarkan MAE rata-rata cross-validation 5 fold. Data uji 20%
hanya dipakai sekali untuk evaluasi akhir.

### Metrik

MAE, RMSE, MSE, MAPE, R², dan bias rata-rata. MAPE pada skor 3,6–9,4 stabil
karena tidak ada nol, tetapi MAE/RMSE tetap metrik utama.

## Hasil

### 5.1 Validasi silang 5 fold

| Model | MAE mean | RMSE mean | R² mean |
|---|---:|---:|---:|
| RandomForest | 0,3640 | 0,4830 | 0,8535 |
| Ridge | 0,5347 | 0,6758 | 0,7134 |
| Dummy | 1,0508 | 1,2631 | -0,0012 |

### 5.2 Data uji (1.000 rekaman)

| Model | MAE | RMSE | MSE | MAPE | R² | Bias |
|---|---:|---:|---:|---:|---:|---:|
| RandomForest | 0,3456 | 0,4651 | 0,2163 | 5,817% | 0,8788 | -0,0360 |

Ini sebanding dengan notebook asli (MAE 0,3454, MSE 0,2148, R² 0,8761), meski
pembersihan dan pipeline preprocessing lebih eksplisit.

### 5.3 Fitur terpenting

| Fitur | Importance |
|---|---:|
| `numeric__Avg_Daily_Usage_Hours` | 0,6897 |
| `numeric__Sleep_Hours_Per_Night` | 0,1082 |
| `numeric__Daily_Unlocks` | 0,0543 |
| `numeric__Study_Hours` | 0,0310 |
| `numeric__Physical_Activity_Hours` | 0,0292 |
| `numeric__Age` | 0,0202 |
| `nominal__Purpose_Of_Use_Entertainment` | 0,0107 |
| `ordinal__Stress_Level` | 0,0067 |
| `nominal__Most_Used_Platform_Instagram` | 0,0060 |
| `nominal__Most_Used_Platform_WhatsApp` | 0,0047 |

Seluruh daftar ada di `results/tables/feature_importance.csv`.

## Pembahasan

Random Forest mengalahkan Ridge dan Dummy secara jelas, menunjukkan non-linearitas
dan interaksi fitur. Penggunaan media sosial dan tidur mendominasi, sesuai
dugaan substantif. Namun, data cross-sectional dan kemungkinan variabel
pengganggu mencegah klaim kausal. Fitur platform/gender dan sebagian kategori
memiliki importance kecil; ini tidak berarti tidak relevan, hanya kontribusi
linear tambahan yang kecil pada model ini.

Keterbatasan: data representatif/sintetis menurut keterangan dataset, bukan
sampel publik terdokumentasi; tidak ada validasi temporal atau data eksternal;
hyperparameter tidak di-tuning luas; satu split uji; `Country` tidak dipakai;
lisensi data perlu verifikasi.

## Struktur direktori

```text
student-social-media-mental-health/
├── src/student_health/
│   ├── config.py
│   ├── data.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── evaluation.py
│   ├── visualization.py
│   └── pipeline.py
├── notebooks/
│   ├── original/
│   │   ├── Student_Social_Media_&_Mental_Health_Impact_full.ipynb
│   │   └── Student_Social_Media_&_Mental_Health_Impact_earlier.ipynb
│   └── cleaned/01_kesehatan_mental_media_sosial.ipynb
├── scripts/run_experiment.py
├── tests/
├── data/raw/
├── results/tables/
├── results/figures/
├── docs/
└── publications/
```

`notebooks/original/` dipertahankan apa adanya: versi full (60 sel) dan
versi earlier (36 sel). Notebook bersih memuat package yang sama dan tidak
memodifikasi salinan asli.

## Instalasi dan cara menjalankan

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Jalankan eksperimen:

```bash
python scripts/run_experiment.py \
  --data data/raw/student_social_media_mental_health.csv \
  --output results
```

Jalankan notebook bersih, lalu uji:

```bash
pytest -q
```

atau `make run` dan `make test`.

## Reproduksi

Pipeline memakai `random_state=42`, 200 pohon Random Forest, dan pembagian 80/20.
Tabel dan figur di `results/` dihasilkan ulang oleh skrip di atas. Uji pytest
memakai data sintetis untuk kecepatan, sedangkan uji data memakai dataset asli.

## Keterbatasan dan pengembangan

- Data cross-sectional; tidak ada dinamika waktu.
- Data representatif/sintetis; generalisasi terbatas.
- Tidak ada tuning hyperparameter yang luas atau validasi eksternal.
- `Country` tidak dipakai; alternatif: pengelompokan negara atau model efek.
- Pengembangan: tuning, exploratory SHAP, perbandingan gradient boosting, dan
  validasi pada data lapisan waktu.

## Referensi

1. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
2. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of
   Statistical Learning* (2nd ed.). Springer.
3. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python.
   *Journal of Machine Learning Research*, 12, 2825–2830.
4. Singh, S. (2026). *Student Social Media & Mental Health Impact* [Dataset].
   Kaggle. Diakses 21 Desember 2026.

## Lisensi dan sitasi

Kode: MIT (`LICENSE`). Data: lihat catatan lisensi di `data/README.md`; verifikasi
lisensi resmi sebelum redistribusi. Sitasi kode:

```
roomforsaa. (2026). student-social-media-mental-health: Prediksi skor kesehatan
mental mahasiswa. GitHub repository.
https://github.com/roomforsaa/student-social-media-mental-health
```
