import time
import random
import pandas as pd
import re
from playwright.sync_api import sync_playwright

def clean_text(text):
    if not text:
        return "Tidak ada data"
    text = re.sub(r'\[.*?\]\s*', '', text)
    return " ".join(text.split())

def scrape_scholar_anticaptcha(kelas_utama, variasi_kata, target_count=250):
    results = []
    judul_tercatat = set()
    
    print(f"\n==================================================")
    print(f" Memulai Anti-CAPTCHA Scholar - Kelas: {kelas_utama.upper()}")
    print(f"==================================================")
    
    # Membuka browser asli lewat Playwright
    with sync_playwright() as p:
        # headless=False artinya browser akan muncul di layar Mac kamu (Bagus untuk bypass & monitoring)
        browser = p.chromium.launch(headless=False) 
        
        # Mengatur dimensi layar dan User-Agent agar seperti manusia asli
        context = browser.new_context(
            viewport={'width': 1280, 'height': 800},
            user_agent='Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        )
        page = context.new_page()
        
        for kata in variasi_kata:
            if len(results) >= target_count:
                break
                
            query = f'"{kelas_utama}" {kata}'
            print(f"\n--> Mencari dengan Query: '{query}'")
            
            start_index = 0
            while len(results) < target_count:
                url = f"https://scholar.google.com/scholar?start={start_index}&q={query}"
                print(f"[Scholar] Mengakses data index {start_index}... | Terkumpul: {len(results)}/{target_count}")
                
                try:
                    page.goto(url, wait_until="domcontentloaded", timeout=30000)
                    
                    # Trik Manusiawi 1: Gerakkan layar (Scroll) pelan-pelan ke bawah
                    page.evaluate("window.scrollTo(0, document.body.scrollHeight / 2);")
                    time.sleep(random.uniform(1.0, 2.5))
                    page.evaluate("window.scrollTo(0, document.body.scrollHeight);")
                    
                    # Cek apakah Google memunculkan verifikasi CAPTCHA (melihat adanya form robot)
                    if "not a robot" in page.content().lower() or page.locator("#gs_captcha_ccl").count() > 0:
                        print("\n[PERINGATAN] Google memunculkan CAPTCHA!")
                        print("Silakan KLIK/SELESAIKAN CAPTCHA secara manual pada jendela browser yang terbuka!")
                        # Memberikan waktu 30 detik bagi kamu untuk nge-klik captcha-nya langsung di browser
                        time.sleep(30) 
                        continue
                    
                    # Mengambil element hasil pencarian (.gs_ri)
                    items = page.locator(".gs_ri").all()
                    
                    if not items or start_index > 200:
                        print(f"Selesai untuk kata kunci '{query}'.")
                        break
                        
                    for item in items:
                        if len(results) >= target_count:
                            break
                            
                        # Ambil Judul & Link
                        title_el = item.locator(".gs_rt a")
                        if title_el.count() == 0:
                            continue
                            
                        title = clean_text(title_el.inner_text())
                        link = title_el.get_attribute("href")
                        
                        # Ambil Snippet
                        snippet_el = item.locator(".gs_rs")
                        snippet = clean_text(snippet_el.inner_text()) if snippet_el.count() > 0 else "Tidak ada deskripsi"
                        
                        # Simpan jika unik
                        if title.lower() not in judul_tercatat:
                            judul_tercatat.add(title.lower())
                            results.append({
                                'Kategori/Kelas': kelas_utama,
                                'Judul': title,
                                'Cuplikan_Teks': snippet,
                                'Link': link
                            })
                    
                    # Pindah halaman berikutnya (Google Scholar kelipatan 10)
                    start_index += 10
                    
                    # Trik Manusiawi 2: Jeda waktu acak yang agak lama agar tidak dicurigai sistem Google
                    time.sleep(random.uniform(5.0, 10.0))
                    
                except Exception as e:
                    print(f"Terjadi kesalahan pada halaman ini: {e}")
                    break
                    
        browser.close()
    return results

# --- KONTROL EKSEKUSI ---

kata_sambung_umum = [
    "analisis", "pengaruh", "studi", "implementasi", "penerapan",
    "hubungan", "perancangan", "efektivitas", "evaluasi", "faktor"
]

target_kelas = ["Skripsi", "Jurnal", "Proposal"]
dataset_akhir = []

for kelas in target_kelas:
    data_kelas = scrape_scholar_anticaptcha(kelas_utama=kelas, variasi_kata=kata_sambung_umum, target_count=250)
    dataset_akhir.extend(data_kelas)

# Simpan ke CSV
if dataset_akhir:
    df = pd.DataFrame(dataset_akhir)
    output_filename = 'dataset_scrapping.csv'
    df.to_csv(output_filename, index=False, encoding='utf-8')
    print(f"\n[SUKSES] Berhasil mengumpulkan total {len(df)} data unik dari Google Scholar!")
else:
    print("\nGagal mengumpulkan data.")