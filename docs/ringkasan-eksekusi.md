# Ringkasan Eksekusi

Tanggal: 21 Desember 2026 (WIB/UTC+07:00).

## Data

- Sumber: Kaggle `shivasingh4945/student-social-media-and-mental-health-impact`.
- 5.000 baris, 13 kolom.
- 2 baris duplikat dihapus.
- 10 nilai `Physical_Activity_Hours` negatif dibulatkan ke nol.
- Hasil: 4.998 baris, tanpa missing.
- `Country` tidak dipakai sebagai fitur (111 kategori, dominansi "Other").

## Hasil utama

| Model | MAE CV | RMSE CV | R² CV |
|---|---:|---:|---:|
| RandomForest | 0,3640 | 0,4830 | 0,8535 |
| Ridge | 0,5347 | 0,6758 | 0,7134 |
| Dummy | 1,0508 | 1,2631 | −0,0012 |

Data uji (1.000 rekam), Random Forest: MAE 0,3456, RMSE 0,4651, MSE 0,2163,
MAPE 5,817%, R² 0,8788, bias −0,0360.

Fitur teratas: penggunaan media sosial harian (0,6897), jam tidur (0,1082),
unlock harian (0,0543), jam belajar (0,0310), aktivitas fisik (0,0292).

Perbandingan notebook asli: MAE 0,3454, MSE 0,2148, R² 0,8761. Angka baru
sedikit berbeda karena pembersihan, pipeline preprocessing, dan konfigurasi
validasi; tidak ada klaim identitas angka.

## Verifikasi

- `pytest -q`: 13 lulus.
- `ruff check .`: lulus.
- Notebook bersih: 19 sel (8 kode), 9 gambar, 0 error.
- Pipeline: menghasilkan 6 tabel dan 6 figur di `results/`.

## Perintah

```bash
python scripts/run_experiment.py \
  --data data/raw/student_social_media_mental_health.csv \
  --output results

pytest -q
```

Notebook bersih: `notebooks/cleaned/01_kesehatan_mental_media_sosial.ipynb`.

## Catatan original

Dua salinan asli dipertahankan di `notebooks/original/`: versi full (60 sel)
dan versi earlier (36 sel). Tidak ada yang dimodifikasi atau dihapus.
