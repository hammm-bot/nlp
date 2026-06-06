import csv
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

# ==========================================
# 1. LOAD DATASET UTUH
# ==========================================
print("="*60)
print("🚀 [1/4] MEMUAT DATASET AKADEMIK UTUH (1000 DATA)")
print("="*60)

# Membaca dataset final milikmu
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
    
    # a. DATA CLEANING (Menghapus Noise URL, DOI, dan Tanda Baca)
    text = re.sub(r'https?://\S+|www\.\S+', '', text) # Hapus http://, https://, www.
    text = re.sub(r'doi\.org/\S+', '', text)          # Hapus tautan DOI Jurnal Akademik
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)          # Hanya menyisakan huruf alfabet dan spasi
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

# KOREKSI: Gunakan seluruh data 100% langsung untuk training tanpa split/menyembunyikan data
X_train_full = df['clean_isi_dokumen']
y_train_full = df['jenis_dokumen']


# ==========================================
# 3. EKSTRAKSI FITUR: TF-IDF WEIGHTING (PROTEKSI OVERFITTING)
# ==========================================
print("\n" + "="*60)
print("📊 [3/4] PROSES EKSTRAKSI FITUR (TF-IDF WEIGHTING)")
print("="*60)

# MENDAHULUI OVERFITTING:
# Kita batasi max_features=1500 kata paling berpengaruh (unigram) agar model 
# mengenali pola inti dokumen ilmiah secara umum, bukan menghafal kalimat per baris.
tfidf = TfidfVectorizer(ngram_range=(1, 1), max_features=1500, sublinear_tf=True)
X_features = tfidf.fit_transform(X_train_full)

print(f"✔️ Matriks TF-IDF Berhasil Dibuat!")
print(f"   - Jumlah Total Dokumen Latihan : {X_features.shape[0]}")
print(f"   - Jumlah Kosakata Dibatasi     : {X_features.shape[1]} kata")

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
# 4. TRAINING MODEL DENGAN NAIVE BAYES & EVALUASI FULL TRAINING
# ==========================================
print("\n" + "="*60)
print("🤖 [4/4] TRAINING MODEL DENGAN ALGORITMA NAIVE BAYES")
print("="*60)

# PROTEKSI OVERFITTING: Gunakan alpha=1.0 (Laplace Smoothing bawaan) agar distribusi
# probabilitas kata menyebar rata dan model memiliki kemampuan generalisasi yang aman.
model = MultinomialNB(alpha=1.0)
model.fit(X_features, y_train_full)

print("🎉 Selesai! Model Naive Bayes Classifier TELAH SELESAI DILATIH!\n")

# Menghitung akurasi model pada data training yang dilatih
y_pred = model.predict(X_features)
akurasi_full = accuracy_score(y_train_full, y_pred) * 100

print("="*40)
print("         HASIL EVALUASI TRAINING UTUH          ")
print("="*40)
print(f"Akurasi Murni Data Training: {akurasi_full:.2f}%")
print("="*40)

print("\nLaporan Klasifikasi Lengkap Pada Seluruh Data:")
print(classification_report(y_train_full, y_pred, zero_division=0))

print("\nConfusion Matrix Data Training:")
print(confusion_matrix(y_train_full, y_pred))

print("\n📊 Rincian Sebaran Data yang Berhasil Dilatih Per Kelas:")
print(y_train_full.value_counts())
print("="*60)