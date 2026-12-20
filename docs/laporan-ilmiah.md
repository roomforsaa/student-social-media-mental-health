# Prediksi Skor Kesehatan Mental Mahasiswa dari Perilaku Media Sosial

**Laporan ilmiah basis skripsi**

## Abstrak

Penelitian ini membangun model regresi untuk memprediksi skor kesehatan mental
mahasiswa dari data perilaku penggunaan media sosial dan kebiasaan belajar,
tidur, serta aktivitas fisik. Data memuat 5.000 rekam mahasiswa dengan 13 kolom.
Dua baris duplikat dihapus dan sepuluh nilai aktivitas fisik negatif dibulatkan
ke nol, menghasilkan 4.998 rekam. `Country` tidak dipakai karena 111 kategori
dengan dominansi "Other". Tiga model dibandingkan: Dummy mean, Ridge, dan Random
Forest. Model dipilih berdasarkan MAE cross-validation 5 fold, kemudian
dievaluasi pada data uji 20%. Random Forest terbaik dengan MAE 0,3640 dan R²
0,8535 pada validasi silang; pada data uji, MAE 0,3456, RMSE 0,4651, MSE 0,2163,
MAPE 5,817%, dan R² 0,8788. Jam penggunaan media sosial dan jam tidur adalah
fitur paling penting. Keterbatasan meliputi data cross-sectional, karakter data
representatif/sintetis, tidak ada tuning luas, dan risiko variabel pengganggu;
hasilnya asosiatif, bukan kausal.

**Kata kunci:** kesehatan mental, media sosial, regresi, Random Forest,
validasi silang.

## 1. Pendahuluan

Penggunaan media sosial di kalangan mahasiswa meningkat, tetapi hubungannya
dengan kesehatan mental tidak sederhana: pola penggunaan, tujuan, waktu, dan
pola tidur berperan. Data ini memuat perilaku penggunaan harian, jumlah unlock
layar, jam belajar, aktivitas fisik, jam tidur, dan tingkat stres. Pertanyaan
penelitian adalah apakah variabel-variabel tersebut memprediksi skor kesehatan
mental dan apakah model Random Forest lebih baik daripada pembanding linear
sekaligus baseline mean.

Kontribusi kerja ini bukan klaim kausal, melainkan perbandingan model yang
reproducible: preprocessing yang eksplisit, validasi silang, baseline, evaluasi
data uji terpisah, dan pentingnya fitur. Notebook asli menunjukkan hasil yang
sangat dekat (MAE 0,3454, MSE 0,2148, R² 0,8761), tetapi laporan ini merapikan
pembersihan, pipeline, dan dokumentasi.

Struktur: bagian 2 kerangka teori, bagian 3 metode, bagian 4 hasil, bagian 5
pembahasan dan keterbatasan, bagian 6 kesimpulan.

## 2. Kerangka teori

Regresi berganda memodelkan `y` sebagai fungsi linear/linear/non-linear fitur.
Random Forest merupakan kumpulan pohon keputusan yang dilatih pada bootstrap;
prediksinya rata-rata pohon. Model mampu menangkap non-linearitas dan interaksi,
tetapi pentingnya fitur tidak berarti kausal.

Preprocessing dipisah dari pelatihan agar encoder dan scaler tidak melihat data
uji. Numerik di-standardisasi, nominal di-one-hot, dan ordinal di-ordinal
encoding dengan urutan domain. Ini menjaga konsistensi dan keseragaman antar
model.

Metrik regresi meliputi MAE, RMSE, MSE, MAPE, R², dan bias. MAE dipilih sebagai
kriteria pemilihan karena dalam satuan skor dan tidak terlalu sensitif terhadap
outlier; RMSE dan R² menjadi pendukung. MAPE hanya sah bila nilai aktual tidak
nol; skor data tidak nol.

## 3. Metodologi

### 3.1 Data dan pembersihan

Data: 5.000 baris, 13 kolom. Tindakan: hapus 2 duplikat persis; bulatkan 10
nilai `Physical_Activity_Hours` negatif ke nol; tidak ada missing. Hasil: 4.998
baris. Target dimodifikasi? Tidak. `Country` dikeluarkan dari fitur karena
111 kategori dan dominansi "Other" (1.880 baris); ini keputusan analitis, bukan
klaim bahwa negara tidak relevan.

### 3.2 Fitur dan preprocessing

Fitur numerik: Age, Avg_Daily_Usage_Hours, Daily_Unlocks, Study_Hours,
Physical_Activity_Hours, Sleep_Hours_Per_Night. Nominal: Gender, Most_Used_Platform,
Purpose_Of_Use. Ordinal: Academic_Level, Stress_Level.

Pipeline: imputasi median (tidak aktif), standardisasi numerik, one-hot nominal,
ordinal encoding ordinal. Matrix fitur latih memiliki 26 kolom. Semua langkah
dalam `Pipeline` dan di-clone per fold.

### 3.3 Model dan validasi

Dummy mean; Ridge `alpha=1.0`; Random Forest 200 pohon, `random_state=42`.
Pembagian 80/20 dengan `random_state=42`; `KFold(5, shuffle=True,
random_state=42)` pada data latih. Model dipilih berdasarkan MAE rata-rata CV;
kemudian dilatih ulang pada seluruh latih dan dievaluasi pada uji sekali.

### 3.4 Metrik

`MAE = (1/n) Σ|y_i − ŷ_i|`; `MSE = (1/n) Σ(y_i − ŷ_i)²`; `RMSE = √MSE`;
`R² = 1 − Σ(y_i − ŷ_i)² / Σ(y_i − ȳ)²`; `MAPE = 100/n Σ|(y_i − ŷ_i)/y_i|`;
bias = mean(ŷ − y).

## 4. Hasil

### 4.1 Pembersihan

| Item | Nilai |
|---|---:|
| Baris mentah | 5.000 |
| Duplikat dihapus | 2 |
| Aktivitas fisik negatif ditanam ke nol | 10 |
| Baris bersih | 4.998 |

### 4.2 Validasi silang 5 fold

| Model | MAE mean | RMSE mean | R² mean |
|---|---:|---:|---:|
| RandomForest | 0,3640 | 0,4830 | 0,8535 |
| Ridge | 0,5347 | 0,6758 | 0,7134 |
| Dummy | 1,0508 | 1,2631 | −0,0012 |

### 4.3 Data uji (1.000 rekam)

| Model | MAE | RMSE | MSE | MAPE | R² | Bias |
|---|---:|---:|---:|---:|---:|---:|
| RandomForest | 0,3456 | 0,4651 | 0,2163 | 5,817% | 0,8788 | −0,0360 |

Hasil uji sebanding dengan notebook asli (MAE 0,3454, MSE 0,2148, R² 0,8761),
meski pembersihan dan pipeline berbeda. Perbedaan kecil yang dapat diterima
dalam kerangka perbandingan; tidak ada klaim bahwa kedua angka identik.

### 4.4 Pentingnya fitur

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

Figur hasil tersedia di `results/figures/`: distribusi target, matriks korelasi,
aktual-versi-prediksi, residual, pentingnya fitur, dan frekuensi stres.

## 5. Pembahasan dan keterbatasan

Random Forest mengalahkan Ridge dan Dummy pada CV dan uji. Pola fitur konsisten
dengan dugaan: penggunaan media sosial dan tidur mendominasi, diikuti unlock,
belajar, dan aktivitas fisik. Namun, hubungan ini asosiatif. Data cross-sectional
tidak menjelaskan arah sebab-akibat; variabel pengganggu seperti ekonomi,
tugas akademik, kesehatan fisik, dan dukungan sosial tidak tercatat. Data
representatif/sintetis membatasi generalisasi.

`Country` tidak dipakai; hasil bisa berubah jika faktor negara penting.
Hyperparameter tidak di-tuning luas, dan hanya satu split uji dipakai.
Feature importance berasal dari impurity decrease, bukan kontribusi kausal.
Lisensi data perlu verifikasi karena halaman Kaggle menampilkan CC BY 4.0 dan
CC BY-SA 4.0 di bagian berbeda.

Pengembangan: tuning hyperparameter, validasi temporal, data eksternal, SHAP,
dan pengujian perangkat lunak untuk uji keberlanjutan.

## 6. Kesimpulan

Random Forest unggul dari Ridge dan Dummy dengan MAE CV 0,3640 dan MAE uji
0,3456; R² uji 0,8788. Jam penggunaan media sosial dan jam tidur adalah fitur
terpenting. Kerangka pipeline dan uji ini membuat hasil dapat direproduksi.
Penelitian ini masih berbasis asosiasi dan bukan dasar keputusan kausal.

## Daftar pustaka

1. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
2. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of
   Statistical Learning* (2nd ed.). Springer.
3. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python.
   *Journal of Machine Learning Research*, 12, 2825–2830.
4. Singh, S. (2026). *Student Social Media & Mental Health Impact* [Dataset].
   Kaggle. Diakses 21 Desember 2026.
