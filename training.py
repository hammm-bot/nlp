import csv
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# ==========================================
# 1. LOAD DATASET DENGAN PARSER INTERN (Pembersihan Karakter Gaib)
# ==========================================
print("="*60)
print("🚀 [1/4] MEMUAT & MENYELARASKAN DATASET AKADEMIK")
print("="*60)

# Baca dataset murni milikmu
df = pd.read_csv("dataset_final_clean.csv", encoding="utf-8")
print(f"✔️ Berhasil memuat total {len(df)} baris dokumen akademik tanpa error!")

# Inisialisasi komponen Sastrawi
stemmer = StemmerFactory().create_stemmer()
stopword_remover = StopWordRemoverFactory().create_stop_word_remover()

# ==========================================
# 2. PREPROCESSING (Cleaning URL, Case Folding, Stopword, Stemming)
# ==========================================
print("\n" + "="*60)
print("✨ [2/4] PROSES PREPROCESSING DENGAN OUTPUT TERMINAL")
print("="*60)

# Ambil sampel salah satu teks dokumen untuk melihat visualisasi pembersihan URL
contoh_teks_asli = df['isi_dokumen'].iloc[0]
print(f"📄 SAMPEL TEKS ASLI:\n\"{contoh_teks_asli[:150]}...\"\n")

def preprocess_akademik(text):
    if not isinstance(text, str):
        return ""
    
    # a. DATA CLEANING (Fokus Menghapus Noise URL secara Menyeluruh)
    text = re.sub(r'https?://\S+|www\.\S+', '', text) # Hapus http://, https://, www.
    text = re.sub(r'doi\.org/\S+', '', text)          # Hapus tautan DOI Jurnal Akademik
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)          # KOREKSI KECIL: diubah ke spasi ' ' agar kata tidak nempel pasca hapus simbol
    text = re.sub(r'\s+', ' ', text).strip()          # Bersihkan spasi berlebih dampak hapus URL
    
    # b. CASE FOLDING
    text = text.lower()
    
    # c. STOPWORD REMOVAL
    text = stopword_remover.remove(text)
    
    # d. STEMMING SASTRAWI (Tanpa Tokenisasi Manual)
    text = stemmer.stem(text)
    
    return text

print("⚙️ Sedang memproses seluruh teks dokumen (Mohon tunggu)...")
df['clean_isi_dokumen'] = df['isi_dokumen'].apply(preprocess_akademik)

print(f"\n✨ TEKS SETELAH PREPROCESSING (URL Bersih + Kata Dasar):\n\"{df['clean_isi_dokumen'].iloc[0][:150]}...\"\n")

X_all = df['clean_isi_dokumen']
y_all = df['jenis_dokumen']


# ==========================================
# 3. EKSTRAKSI FITUR: TF-IDF WEIGHTING (SOLUSI OVERFITTING)
# ==========================================
print("="*60)
print("📊 [3/4] PROSES EKSTRAKSI FITUR (TF-IDF WEIGHTING)")
print("="*60)

# KOREKSI PENYESUAIAN:
# Ditambahkan max_features=1500 agar kosakata dibatasi dan membuang kata noise pemicu overfitting.
# Ditambahkan sublinear_tf=True untuk menekan bias frekuensi kata yang terlalu dominan.
tfidf = TfidfVectorizer(max_features=1500, sublinear_tf=True)
X_features = tfidf.fit_transform(X_all)

print(f"✔️ Matriks TF-IDF Berhasil Dibuat!")
print(f"   - Jumlah Total Dokumen  : {X_features.shape[0]}")
print(f"   - Jumlah Kosakata Unik  : {X_features.shape[1]} kata (Dibatasi)")

# Menampilkan 3 sampel bobot TF-IDF dari dokumen pertama di terminal
print("\n📋 Cuplikan Nilai Bobot TF-IDF pada Dokumen Pertama:")
fitur_nama = tfidf.get_feature_names_out()
kepadatan_data = X_features[0].toarray()[0]
hitung = 0
for idx, bobot in enumerate(kepadatan_data):
    if bobot > 0 and hitung < 3:
        print(f"   - Kata '{fitur_nama[idx]}' -> Nilai Bobot TF-IDF: {bobot:.4f}")
        hitung += 1

# ==========================================
# 4. TRAINING MODEL DENGAN NAIVE BAYES & EVALUASI
# ==========================================
print("\n" + "="*60)
print("🤖 [4/4] TRAINING MODEL DENGAN ALGORITMA NAIVE BAYES")
print("="*60)

# Mengimpor modul evaluasi yang diperlukan
from sklearn.metrics import accuracy_score, classification_report

# Melatih seluruh data ke model murni menggunakan parameter default alpha=1.0 agar generalisasi aman
model = MultinomialNB(alpha=1.0)
model.fit(X_features, y_all)

print("🎉 Selesai! Model Naive Bayes Classifier TELAH SELESAI DILATIH!")

# Menghitung akurasi model terhadap data yang dilatih
y_pred = model.predict(X_features)
akurasi = accuracy_score(y_all, y_pred) * 100

print("\n" + "="*40)
print("         HASIL EVALUASI MODEL           ")
print("="*40)
print(f"Akurasi Training Model: {akurasi:.2f}%")
print("\nLaporan Klasifikasi Lengkap:")
print(classification_report(y_all, y_pred, zero_division=0))

print("\n📊 Rincian Sebaran Data yang Berhasil Dilatih Per Kelas:")
print(y_all.value_counts())
print("="*60)