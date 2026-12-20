# Data: perilaku media sosial dan kesehatan mental mahasiswa

## File

- `student_social_media_mental_health.csv` — 5.000 baris dan 13 kolom.
- Nama file asli pada dataset Kaggle:
  `Student Social Media And Mental Health Impact.csv`.

## Sumber

Kaggle: `shivasingh4945/student-social-media-and-mental-health-impact`.
Dataset dibuat untuk analisis edukatif dan penelitian perilaku mahasiswa.

## Lisensi data

Halaman Kaggle mencantumkan **CC BY 4.0** pada bagian About dan **CC BY-SA 4.0**
pada bagian License. Karena ada perbedaan tersebut, verifikasi ketentuan
lisensi resmi sebelum redistribusi. Atributasi kepada pencipta dataset
diperlukan dalam kedua lisensi. Berkas CSV disertakan untuk reproduksi
pekerjaan ini, bukan untuk klaim distribusi ulang yang bebas lisensi.

## Isi dan pembersihan

Kolom: Age, Gender, Country, Academic_Level, Most_Used_Platform,
Purpose_Of_Use, Avg_Daily_Usage_Hours, Daily_Unlocks, Study_Hours,
Physical_Activity_Hours, Sleep_Hours_Per_Night, Stress_Level, dan
Mental_Health_Score.

Pembersihan otomatis:

- menghapus 2 baris duplikat persis;
- membulatkan 10 nilai `Physical_Activity_Hours` negatif ke nol;
- tidak menghapus nilai hilang karena data awal tanpa missing.

`Country` tidak dipakai sebagai fitur karena memiliki 111 kategori dan
dominansi "Other" (1.880 baris). Ini pilihan analitis, bukan klaim bahwa
negara tidak relevan.

## Target

`Mental_Health_Score` skor kesehatan mental dari 3,6 sampai 9,4 (rata-rata
6,231). Tugas regresi, bukan klasifikasi.

## Catatan

Data bersifat sintetis/representatif menurut keterangan dataset, bukan
hasil pengambilan sampel publik yang terdokumentasi. Tidak ada klaim
generalisasi ke populasi mahasiswa Indonesia atau populasi mana pun.
