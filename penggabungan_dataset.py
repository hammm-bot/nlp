import pandas as pd

print("=== MEMULAI PENGGABUNGAN & PEMBERSIHAN KOMA DI DEPAN ===")

try:
    # 1. Membaca kedua file CSV apa adanya sebagai data teks mentah (per baris)
    # Kita buka menggunakan fungsi open() biasa agar tidak merusak format koma di tengah kalimat
    with open('dataset_laporan_250.csv', 'r', encoding='utf-8') as f1:
        baris_laporan = f1.readlines()
        
    with open('dataset_scrapping.csv', 'r', encoding='utf-8') as f2:
        baris_scraping = f2.readlines()

    print(f"-> Berhasil membaca dataset_laporan_250.csv ({len(baris_laporan)} baris)")
    print(f"-> Berhasil membaca dataset_scrapping.csv ({len(baris_scraping)} baris)")

    # 2. Proses Penggabungan dan Pembersihan Koma di Depan
    baris_gabungan_total = []

    # Masukkan data laporan apa adanya
    for baris in baris_laporan:
        if baris.strip(): # Pastikan bukan baris kosong
            baris_gabungan_total.append(baris)

    # Masukkan data scraping sambil membuang koma di awal kalimat saja
    for baris in baris_scraping:
        if baris.strip():
            # lstrip(',') hanya menghapus koma yang menempel di urutan paling depan baris
            baris_bersih = baris.lstrip(',')
            baris_gabungan_total.append(baris_bersih)

    # 3. Menyimpan semuanya ke dalam satu file CSV baru
    nama_file_baru = 'dataset_final.csv'
    with open(nama_file_baru, 'w', encoding='utf-8') as f_out:
        f_out.writelines(baris_gabungan_total)

    print("\n=== PROSES SELESAI ===")
    print(f"-> File berhasil digabungkan dan dibersihkan ke: '{nama_file_baru}'")
    print(f"-> Total keseluruhan data saat ini: {len(baris_gabungan_total)} baris.")

except FileNotFoundError as e:
    print(f"\n[Error] File CSV tidak ditemukan di folder ini. Cek kembali nama filenya.\n{e}")