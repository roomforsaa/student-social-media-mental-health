# Jam Media Sosial dan Tidur: Prediksi Skor Kesehatan Mental Mahasiswa

**Analisis regresi pada 5.000 rekam mahasiswa — dan apa yang tidak bisa dibilang**

Media sosial sering jadi tersangka ketika diskusi kesehatan mental. Namun,
data perilaku tidak memberi jawaban sederhana seperti "lebih lama pakai =
lebih buruk". Pada dataset 5.000 mahasiswa, skor kesehatan mental lebih baik
diprediksi oleh kombinasi penggunaan media sosial, tidur, unlock layar, jam
belajar, dan aktivitas fisik. Dalam percobaan ini, model Random Forest mengalahkan
regresi linear dan baseline rata-rata.

## Apa yang dilatih

Tugasnya regresi, bukan klasifikasi: memprediksi skor kesehatan mental dari
karakteristik perilaku. Data memuat 13 kolom: umur, gender, negara, tingkat
akademik, platform utama, tujuan penggunaan, jam penggunaan harian, jumlah unlock,
jam belajar, aktivitas fisik, jam tidur, dan stres. Target skornya 3,6–9,4.

Dua baris duplikat dihapus dan sepuluh nilai aktivitas fisik negatif dibulatkan
ke nol. Hasil akhirnya 4.998 rekam. Negara tidak dipakai sebagai fitur karena
111 kategori dan didominasi "Other" — pilihan analitis, bukan klaim bahwa
negara tidak relevan.

## Cara dibandingkan

Tiga model: baseline rata-rata (Dummy), regresi linear Ridge, dan Random Forest
200 pohon. Data dibagi 80% latih dan 20% uji. Model dipilih berdasarkan MAE
rata-rata validasi silang 5 fold, lalu dievaluasi pada data uji sekali.
Preprocessing — imputasi, standardisasi, one-hot, ordinal encoding — ada di
dalam pipeline agar tidak ada informasi data uji yang bocor ke latih.

Metriknya MAE, RMSE, MSE, MAPE, R², dan bias. MAE dipilih sebagai pembeda utama
karena dalam satuan skor dan tidak terlalu sensitif terhadap outlier.

## Hasil

| Model | MAE CV | R² CV |
|---|---:|---:|
| RandomForest | 0,3640 | 0,8535 |
| Ridge | 0,5347 | 0,7134 |
| Dummy | 1,0508 | −0,0012 |

Pada data uji 1.000 rekam, Random Forest mendapat MAE 0,3456, RMSE 0,4651,
MSE 0,2163, MAPE 5,817%, dan R² 0,8788. Bias rata-ratanya −0,0360, artinya
prediksi cenderung sedikit lebih rendah dari aktual. Ini sebanding dengan
notebook asli (MAE 0,3454, MSE 0,2148, R² 0,8761), meski pembersihan dan
pipeline lebih eksplisit.

Fitur paling penting adalah jam penggunaan media sosial harian (0,690), jam
tidur (0,108), jumlah unlock harian (0,054), jam belajar (0,031), dan aktivitas
fisik (0,029). Platform dan gender menyumbang kecil dalam model ini. Bukan
artinya tidak relevan; itu artinya kontribusinya kecil di luar sinyal utama
ini.

## Pembacaan yang wajar

Penggunaan media sosial dan tidur muncul konsisten di sisi pentingnya fitur.
Ini mendukung dugaan bahwa pola penggunaan dan istirahat berhubungan dengan
skor kesehatan mental. Tetapi data cross-sectional: satu titik waktu, tidak ada
pengamatan berulang. Kausal tidak bisa disimpulkan. Mungkin tidur pendek
mengurangi fokus dan mengubah perilaku media sosial, atau faktor lain
mengarahkan keduanya. Data juga tidak mencatat harga, beban akademik, kesehatan
fisik, atau dukungan sosial.

Data ini describe sebagai representatif/sintetis, bukan sampel publik yang
terdokumentasi. Jadi jangan langsung generalisasikan ke semua mahasiswa Indonesia.
Hyperparameter tidak di-tuning luas, dan hanya satu split uji dipakai; hasil
bergantung seed dan pembagian data.

## Yang sebaiknya dilakukan

Untuk laporan atau portofolio, tempel pipeline dan uji, bukan hanya angka tunggal.
Jalankan:

```bash
python scripts/run_experiment.py
pytest -q
```

Hasilnya menghasilkan tabel CV, metrik uji, pentingnya fitur, dan figur. Bagi
yang ingin meneliti lebih jauh: tuning hyperparameter, validasi temporal, data
eksternal, dan analisis SHAP. Untuk keputusan klinis atau kebijakan, butuh data
etis, akses, dan validasi lanjutan.

## Kesimpulan

Pada data ini, Random Forest mengalahkan pembanding dan baseline, dengan jam
penggunaan media sosial dan tidur sebagai sinyal terkuat. Ini temuan asosiatif
dan berguna sebagai baseline, bukan bukti bahwa media sosial menyebabkan
penurunan kesehatan mental. Reproduksi dan keterbatasannya ada di repositori.

*Repositori: roomforsaa/student-social-media-mental-health*
