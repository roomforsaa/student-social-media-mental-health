# Metodologi

## 1. Pertanyaan dan keterbatasan klaim

Pertanyaan: apakah perilaku media sosial, belajar, tidur, dan aktivitas fisik
mampu memprediksi skor kesehatan mental mahasiswa? Tugas ini regresi
berganda, bukan klasifikasi. Klaim yang boleh dibuat adalah prediksi dan
asosiasi pada data ini; kausal dan generalisasi ke populasi luas tidak
dijamin.

Data bersifat cross-sectional dan, menurut keterangan dataset, representatif
atau sintetis. Tidak ada pengamatan berulang, sehingga efek dinamika dan
kausalitas tidak dapat diuji.

## 2. Data dan unit analisis

- Sumber: Kaggle `shivasingh4945/student-social-media-and-mental-health-impact`.
- Unit analisis: satu rekam mahasiswa.
- 5.000 baris, 13 kolom.
- Target: `Mental_Health_Score`, skor 3,6–9,4 (rata-rata 6,231).
- Fitur: Age, Gender, Country, Academic_Level, Most_Used_Platform,
  Purpose_Of_Use, Avg_Daily_Usage_Hours, Daily_Unlocks, Study_Hours,
  Physical_Activity_Hours, Sleep_Hours_Per_Night, Stress_Level.
- `Country` tidak dipakai sebagai fitur karena 111 kategori dan dominansi
  "Other" (1.880 baris). Ini keputusan analitis; alternatifnya adalah
  pengelompokan negara atau model efek.

## 3. Pembersihan data

Tiga tindakan otomatis:

1. Menghapus baris duplikat persis (2 baris).
2. Membulatkan `Physical_Activity_Hours` negatif ke nol (10 baris), karena
   jam aktivitas fisik tidak mungkin negatif. Pembulatan ini eksplisit dan
   dapat diulang; tidak ada imputasi tambahan.
3. Tidak menghapus nilai hilang karena data awal tanpa missing; validator
   tetap menolak data yang mengandung missing setelah pembersihan.

Hasil: 4.998 baris, 13 kolom, tanpa missing. Target tidak dimodifikasi.
`Country` tetap di data tetapi dikeluarkan saat pembentukan fitur.

Pemisahan data latih/uji dilakukan setelah pembersihan. Tidak ada trining
data pada data uji; seluruh encoder/scaler berada dalam pipeline dan hanya
dilatih pada data latih.

## 4. Preprocessing

### 4.1 Fitur numerik

Enam fitur numerik: Age, Avg_Daily_Usage_Hours, Daily_Unlocks, Study_Hours,
Physical_Activity_Hours, Sleep_Hours_Per_Night.

Imputasi median (tidak aktif karena data tanpa missing) dan standardisasi
`z = (x - mean) / standard_deviation`. Standardisasi tidak diperlukan untuk
Random Forest, tetapi diperlukan untuk Ridge dan konsisten antara model.

### 4.2 Fitur nominal

`Gender` (2 kategori), `Most_Used_Platform` (12 kategori), dan
`Purpose_Of_Use` (4 kategori) di-one-hot encoding. `handle_unknown="ignore"`
agar kategori baru tidak gagal saat prediksi; representasinya nol.
`sparse_output=False` menghasilkan matrix padat untuk kelengkapan.

### 4.3 Fitur ordinal

`Academic_Level` (High School < Undergraduate < Graduate < Postgraduate) dan
`Stress_Level` (Low < Medium < High < Very High) di-ordinal encoding dengan
`dtype=float`, `handle_unknown="use_encoded_value"`, dan `unknown_value=-1`.
Urutan ini domain, bukan pembelajaran dari frekuensi.

### 4.4 Matrix fitur

Dari 12 fitur non-target (termasuk Country) setelah drop Country, matrix fitur
latih memiliki 26 kolom: 6 numerik, 2 gender, 12 platform, 4 tujuan, 1 tingkat
akademik, dan 1 tingkat stres. Jumlah ini dapat berubah bila kategori observasi
berubah.

## 5. Model

### 5.1 Dummy

`DummyRegressor(strategy="mean")` memprediksi rata-rata target latih untuk
semua observasi. Ini batas bawah dan mengukur seberapa baik model memberi
informasi di atas baseline.

### 5.2 Ridge

Regresi linear dengan penalti L2:

`beta = argmin_b (1/(2n)) ||y - Xb||^2 + (alpha/2) ||b||^2`

Dipakai `alpha=1.0` dan standardisasi numerik. Ridge mengatasi multikolinearitas
ringan dan memberikan pembanding linear.

### 5.3 Random Forest

`RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)`. Setiap
pohon dibangun pada bootstrap dengan pemilihan fitur sub-kandidat. Model ini
menangkap non-linearitas dan interaksi; pentingnya fitur dari
`feature_importances_` adalah impurity decrease, bukan kausalitas.

Hyperparameter lain memakai default scikit-learn. Tidak ada tuning grid pada
proyek ini; ini keterbatasan dan area pengembangan.

### 5.4 Pipeline

Setiap model adalah `Pipeline` dengan tahap `prep` (ColumnTransformer) dan
`model`. Konsistensi preprocessing antar model dan pencegahan leakage dicapai
dengan menyalin pipeline pada setiap fold (`clone`). Data uji tidak pernah
digunakan untuk fit encoder/scaler.

## 6. Validasi dan pemilihan model

- Pembagian: 80% latih, 20% uji, `random_state=42`.
- Validasi: `KFold(n_splits=5, shuffle=True, random_state=42)` pada data latih.
- Setiap fold melatih dan memprediksi model yang di-clone.
- Metrik fold: MAE, RMSE, MSE, MAPE, R², bias.
- Ringkasan: rata-rata dan simpulan baku metrik per model.
- Pemilihan: model dengan MAE rata-rata terkecil.
- Setelah pemilihan, model terbaik dilatih ulang pada seluruh data latih dan
  dievaluasi pada data uji sekali.

Pemilihan berbasis MAE karena lebih interpretable dalam satuan skor dan kurang
sensitif terhadap outlier daripada MSE/RMSE. RMSE dan R² dilaporkan sebagai
pendukung.

## 7. Metrik

Untuk `y` aktual dan `yhat` prediksi:

`MAE = (1/n) sum |y_i - yhat_i|`

`MSE = (1/n) sum (y_i - yhat_i)^2`

`RMSE = sqrt(MSE)`

`R^2 = 1 - sum (y_i - yhat_i)^2 / sum (y_i - ybar)^2`

`MAPE = 100/n sum |(y_i - yhat_i)/y_i|`

`bias = mean(yhat_i - y_i)`

MAPE hanya dihitung pada nilai aktual tidak nol; skor data tidak memiliki nol.
Bias positif berarti prediksi cenderung melebih-lebihkan.

## 8. Reproduksi dan lingkungan

- Python 3.14, pandas, numpy, scikit-learn, matplotlib.
- `random_state=42` untuk pembagian, KFold, dan Random Forest.
- `n_estimators=200`; `n_jobs=-1`.
- Uji pytest memakai data sintetis dan `n_estimators=20`, `cv_folds=3`.
- Pipeline penuh memakai data asli dan 5 fold.

Perintah:

```bash
python scripts/run_experiment.py --data data/raw/student_social_media_mental_health.csv --output results
pytest -q
```

## 9. Asumsi dan keterbatasan

- Relasi bersifat asosiatif, bukan kausal.
- Data representatif/sintetis; generalisasi terbatas.
- Cross-sectional; tidak ada efek waktu atau dinamika.
- Hyperparameter tidak di-tuning luas; pemilihan model hanya berdasarkan MAE CV.
- `Country` tidak dipakai; hasil bisa berubah jika negara penting.
- Fitur hanya perilaku yang tercatat; variabel pengganggu tidak teramati.
- Importance fitur adalah feature importance model, bukan kontribusi kausal.
- Lisensi data perlu verifikasi karena halaman Kaggle menampilkan CC BY 4.0 dan
  CC BY-SA 4.0 di bagian berbeda.
