# NLP Academic Document Classification

Proyek ini adalah pipeline NLP untuk mengumpulkan, membersihkan, dan melatih model klasifikasi dokumen akademik (skripsi, jurnal, proposal) menggunakan dataset lokal.

## Struktur Proyek

- `scrapping.py`
  - Mengumpulkan data dari Google Scholar menggunakan Playwright.
  - Menggunakan teknik anti-CAPTCHA dasar dengan browser nyata dan jeda acak.
  - Memproduksi dataset awal dari judul, cuplikan teks, dan tautan.

- `dataset_laporan_250.csv`
  - Dataset laporan awal yang sudah tersedia.

- `dataset_scrapping.csv`
  - Hasil scraping Google Scholar.

- `penggabungan_dataset.py`
  - Menggabungkan dataset dari `dataset_laporan_250.csv` dan `dataset_scrapping.csv`.
  - Membersihkan koma di awal baris yang tidak diinginkan.
  - Menyimpan hasil ke `dataset_final.csv`.

- `dataset_final.csv`
  - Hasil gabungan mentah yang siap dibersihkan lebih lanjut.

- `dataset_final_clean.csv`
  - Dataset bersih yang digunakan untuk training model.

- `training.py`
  - Skrip training utama untuk memuat data, melakukan preprocessing, ekstraksi fitur TF-IDF, dan melatih model `MultinomialNB`.
  - Menampilkan laporan evaluasi pada data latihan.

- `training2.py`
  - Versi alternatif dari training dengan alur dan parameter yang serupa.
  - Menampilkan informasi training tambahan dan pelaporan evaluasi.

## Cara Pakai

### 1. Aktifkan virtual environment

```bash
source env/bin/activate
```

### 2. Install dependensi

Jika belum ada `requirements.txt`, install paket berikut:

```bash
pip install pandas scikit-learn Sastrawi playwright
```

> Untuk `playwright`, jalankan juga:

```bash
playwright install
```

### 3. Scraping dataset (opsional)

Jalankan `scrapping.py` untuk mengumpulkan data Google Scholar.

```bash
python scrapping.py
```

> Catatan: `scrapping.py` berjalan dalam mode browser nyata (`headless=False`) agar proses monitoring dan anti-CAPTCHA lebih mudah.

### 4. Gabungkan dataset

Setelah scraping selesai, jalankan `penggabungan_dataset.py`:

```bash
python penggabungan_dataset.py
```

File keluaran: `dataset_final.csv`

### 5. Training model

Gunakan dataset bersih di `dataset_final_clean.csv` untuk melatih model:

```bash
python training.py
```

atau

```bash
python training2.py
```

## Detail Pemrosesan

- Preprocessing teks:
  - Menghapus URL dan DOI
  - Menghapus karakter non-alfabet
  - Case folding (lowercase)
  - Stopword removal dengan `Sastrawi`
  - Stemming bahasa Indonesia dengan `Sastrawi`

- Ekstraksi fitur:
  - `TfidfVectorizer` dengan `max_features=1500`
  - `sublinear_tf=True`

- Model:
  - `MultinomialNB(alpha=1.0)`

## Tips

- Pastikan dataset `dataset_final_clean.csv` ada sebelum menjalankan training.
- Untuk percobaan lebih lanjut, coba tambahkan validasi silang atau split data train/test.
- Jika ingin membersihkan data secara manual, periksa `dataset_final.csv` sebelum dijadikan input training.

## Kontak

Jika ingin mengembangkan proyek ini lebih lanjut, kamu bisa menambahkan:
- pipeline preprocessing tambahan (lemmatization, n-grams, stopword kustom)
- evaluasi model dengan split data dan cross-validation
- model lain seperti SVM atau Logistic Regression
