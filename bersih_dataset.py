import csv
import re

print("="*60)
print("🧹 PEMBERSIHAN DATASET: MENGHILANGKAN BOM & KARAKTER GAIB")
print("="*60)

raw_data = []
with open("dataset_final.csv", "r", encoding="utf-8-sig", errors="ignore") as f:
    # PENTING: gunakan 'utf-8-sig' untuk otomatis remove BOM
    reader = csv.reader(f)
    for row in reader:
        if not row:
            continue
        
        # 1. Bersihkan label dari BOM dan whitespace tersembunyi
        label = row[0].strip()
        # Hapus BOM jika masih ada
        label = label.replace('\ufeff', '')  
        # Hapus whitespace lainnya (spasi, tab, newline)
        label = re.sub(r'[\s\xa0]+', '', label)
        label = label.lower()
        
        if len(row) == 3:
            teks_dokumen = row[2]
        elif len(row) == 4:
            teks_dokumen = row[1] + " " + row[2]
        else:
            continue
        
        raw_data.append({'jenis_dokumen': label, 'isi_dokumen': teks_dokumen})

# Simpan ke CSV baru
with open("dataset_final_clean.csv", "w", encoding="utf-8", newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['jenis_dokumen', 'isi_dokumen'])
    writer.writeheader()
    writer.writerows(raw_data)

print(f"\n✅ Dataset berhasil dibersihkan!")
print(f"   - Total baris: {len(raw_data)}")

# Tampilkan distribusi setelah pembersihan
import pandas as pd
df = pd.DataFrame(raw_data)
print(f"\n📊 DISTRIBUSI KELAS (SETELAH PEMBERSIHAN):")
print(df['jenis_dokumen'].value_counts().sort_values(ascending=False))
print("="*60)
