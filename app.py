import streamlit as st
import pytesseract
from pytesseract import Output  # Tambahan: Untuk ambil koordinat
import cv2                      # Tambahan: Untuk gambar kotak
import numpy as np              # Tambahan: Untuk olah gambar
from PIL import Image
import pandas as pd
from pdf2image import convert_from_bytes
import os
from datetime import datetime
import altair as alt 

# --- KONFIGURASI PATH ---
# Pastikan path ini sesuai dengan komputer Anda
POPPLER_PATH = r"C:\Users\User\Documents\Tugas Kuliah Kevin\Semester 3\AI\poppler\poppler-25.12.0\Library\bin" 
pytesseract.pytesseract.tesseract_cmd = r'C:\Users\User\AppData\Local\Programs\Tesseract-OCR\tesseract.exe'

HISTORY_FILE = 'history_listrik.csv'

# --- KONSTANTA ---
EMISSION_FACTOR = 0.87 
TARIFF_RATES = {
    "R1 - 450 VA": 415, "R1 - 900 VA": 1352,
    "R1 - 1300 VA": 1444, "R1 - 2200 VA": 1444,
    "R2 - 3500 VA s/d 5500 VA": 1699, "R3 - 6600 VA Ke Atas": 1699
}

# --- 1. MODUL DATA ---
def get_benchmark_average(house_type):
    benchmarks = {
        "R1 - 450 VA": 80.0, "R1 - 900 VA": 150.0,
        "R1 - 1300 VA": 300.0, "R1 - 2200 VA": 450.0,
        "R2 - 3500 VA s/d 5500 VA": 800.0, "R3 - 6600 VA Ke Atas": 1500.0 
    }
    return benchmarks.get(house_type, 200.0)

def load_history():
    required_cols = ['Tanggal_Input', 'Bulan_Tagihan', 'kWh', 'Biaya_Rp', 'Emisi_kgCO2', 'Tipe_Rumah']
    if os.path.exists(HISTORY_FILE):
        try:
            df = pd.read_csv(HISTORY_FILE)
            for col in required_cols:
                if col not in df.columns:
                    df[col] = 0
            return df
        except: pass 
    return pd.DataFrame(columns=required_cols)

def save_to_history(bulan_tagihan, kwh, house_type):
    df = load_history()
    tarif = TARIFF_RATES.get(house_type, 1444)
    biaya = kwh * tarif
    emisi = kwh * EMISSION_FACTOR
    
    new_data = pd.DataFrame({
        'Tanggal_Input': [datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
        'Bulan_Tagihan': [bulan_tagihan.strftime("%B %Y")],
        'kWh': [kwh],
        'Biaya_Rp': [biaya],
        'Emisi_kgCO2': [emisi],
        'Tipe_Rumah': [house_type]
    })
    df = pd.concat([df, new_data], ignore_index=True)
    df.to_csv(HISTORY_FILE, index=False)

def update_database(new_df):
    new_df.to_csv(HISTORY_FILE, index=False)

# --- 2. MODUL OCR & VISION (DI-UPDATE UNTUK KOTAK MERAH) ---
def process_file(uploaded_file):
    uploaded_file.seek(0)
    if "image" in uploaded_file.type:
        return Image.open(uploaded_file)
    elif "pdf" in uploaded_file.type:
        if POPPLER_PATH:
            images = convert_from_bytes(uploaded_file.read(), poppler_path=POPPLER_PATH)
        else:
            images = convert_from_bytes(uploaded_file.read())
        return images[0] if images else None
    return None

def extract_with_vision(image):
    """
    Fungsi baru: OCR + Menggambar Kotak Merah di sekitar angka kWh
    """
    # 1. Konversi Image ke Format OpenCV
    img_array = np.array(image)
    
    # Cek apakah gambar RGB atau sudah Grayscale
    if len(img_array.shape) == 3:
        # Konversi RGB ke BGR (format OpenCV) lalu ke Grayscale
        # Note: Streamlit upload biasanya RGB, OpenCV butuh BGR untuk warna, tapi Grayscale untuk OCR
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        # Kita butuh versi warna (RGB) untuk digambari kotak merah nanti
        annotated_img = img_array.copy() 
    else:
        gray = img_array
        annotated_img = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)

    # 2. Pre-processing (Thresholding) untuk memperjelas teks
    _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)

    # 3. OCR dengan Detail Data (Box Coordinates)
    d = pytesseract.image_to_data(thresh, output_type=Output.DICT)
    
    n_boxes = len(d['text'])
    detected_kwh = 0.0
    box_coords = None 

    # Filter hanya data yang ada teksnya (bukan spasi kosong)
    valid_indices = [i for i in range(n_boxes) if d['text'][i].strip() != '']

    # 4. Logika Mencari Kata "kWh" dan Angka di sekitarnya
    for k in range(len(valid_indices)):
        idx = valid_indices[k] # Index asli di pytesseract data
        word = d['text'][idx].lower().strip()

        if "kwh" in word:
            # Cek Kiri (idx sebelumnya di list valid)
            if k > 0:
                prev_idx = valid_indices[k-1]
                try:
                    text_val = d['text'][prev_idx].replace(',', '.').replace(':', '')
                    val = float(text_val)
                    detected_kwh = val
                    # Simpan Koordinat
                    box_coords = (d['left'][prev_idx], d['top'][prev_idx], d['width'][prev_idx], d['height'][prev_idx])
                    break 
                except: pass
            
            # Cek Kanan (idx setelahnya di list valid)
            if k < len(valid_indices) - 1:
                next_idx = valid_indices[k+1]
                try:
                    text_val = d['text'][next_idx].replace(',', '.').replace(':', '')
                    val = float(text_val)
                    detected_kwh = val
                    # Simpan Koordinat
                    box_coords = (d['left'][next_idx], d['top'][next_idx], d['width'][next_idx], d['height'][next_idx])
                    break
                except: pass
                
            # Cek Kanan Jauh (2 kata setelahnya)
            if k < len(valid_indices) - 2:
                next_idx2 = valid_indices[k+2]
                try:
                    text_val = d['text'][next_idx2].replace(',', '.').replace(':', '')
                    val = float(text_val)
                    detected_kwh = val
                    # Simpan Koordinat
                    box_coords = (d['left'][next_idx2], d['top'][next_idx2], d['width'][next_idx2], d['height'][next_idx2])
                    break
                except: pass

    # 5. Gambar Kotak Merah
    if box_coords:
        (x, y, w, h) = box_coords
        # Gambar kotak: (gambar, titik_awal, titik_akhir, warna_rgb, tebal)
        # Warna Merah di RGB adalah (255, 0, 0)
        cv2.rectangle(annotated_img, (x, y), (x + w, y + h), (255, 0, 0), 5)
        
        # Tambahan: Label Teks Kecil diatas kotak
        cv2.putText(annotated_img, "AI DETECTED", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    return detected_kwh, annotated_img


# --- 3. UI UTAMA ---
def main():
    st.set_page_config(page_title="EcoBill AI", page_icon="🌱", layout="wide")

    if 'ocr_kwh' not in st.session_state: st.session_state.ocr_kwh = 0.0
    if 'last_filename' not in st.session_state: st.session_state.last_filename = ""
    # Simpan gambar hasil scan kotak merah di session state
    if 'annotated_img' not in st.session_state: st.session_state.annotated_img = None

    # =========================================================================
    # 🎨 CSS (Dark Mode & Sticky Navbar)
    # =========================================================================
    st.markdown("""
        <style>
            header[data-testid="stHeader"] { display: none; }
            .block-container { padding-top: 5rem; }

            .logo-container {
                position: fixed; top: 15px; left: 30px; z-index: 99999;
                display: flex; align-items: center; gap: 10px; pointer-events: none;
            }
            .logo-text {
                font-size: 22px; font-weight: 700; color: #4CAF50;
                background: rgba(0,0,0,0.5); padding: 2px 10px; border-radius: 8px; font-family: sans-serif;
            }

            div[data-baseweb="tab-list"] {
                position: fixed; top: 0; left: 0; width: 100%; z-index: 9999;
                background-color: rgba(14, 17, 23, 0.95); backdrop-filter: blur(10px);
                border-bottom: 1px solid #333; padding: 15px 0;
                justify-content: center; box-shadow: 0 4px 15px rgba(0,0,0,0.3);
            }

            div[data-baseweb="tab"] { font-size: 16px; font-weight: 600; padding: 0 25px; color: #e0e0e0; }
            div[data-baseweb="tab"][aria-selected="true"] { color: #4CAF50 !important; background-color: transparent !important; }
            div[data-baseweb="tab-highlight"] { background-color: #4CAF50 !important; }
        </style>
        <div class="logo-container">
            <img src="https://img.icons8.com/color/48/leaf.png" width="35"> 
            <span class="logo-text">EcoBill AI</span>
        </div>
    """, unsafe_allow_html=True)

    # --- EXPANDER SETTING ---
    with st.expander("⚙️ Konfigurasi Tarif & Reset Data"):
        col_conf1, col_conf2 = st.columns([2, 1])
        with col_conf1:
            house_type = st.selectbox("Pilih Golongan Tarif Listrik:", list(TARIFF_RATES.keys()))
        with col_conf2:
            st.write("") 
            st.write("") 
            if st.button("⚠️ Reset Data"):
                if os.path.exists(HISTORY_FILE):
                    os.remove(HISTORY_FILE)
                    st.toast("Data di-reset!", icon="🗑️")
                    st.rerun()

    # --- TABS ---
    tab_home, tab_analysis, tab_stat, tab_manage = st.tabs([
        "Home", "Analysis", "Statistic", "Manage Data"
    ])

    # --- HOME ---
    with tab_home:
        st.markdown("### 🌍 Dashboard Energi & SDG 13")
        col1, col2 = st.columns([3, 2])
        with col1:
            st.markdown("""
            Selamat datang di **EcoBill AI**. 
            Aplikasi ini membantu Anda melacak tagihan listrik dan menghitung dampak lingkungan.
            """)
            st.info("💡 Gunakan Navbar di atas untuk berpindah menu.")
        with col2:
            st.image("https://sdgs.un.org/sites/default/files/goals/E_SDG_Icons-13.jpg", width=180)

    # --- ANALYSIS (DENGAN KOTAK MERAH) ---
    with tab_analysis:
        st.subheader("Input & OCR Tagihan")
        col1, col2 = st.columns(2)
        with col1:
            st.info("📸 Upload Tagihan")
            uploaded_file = st.file_uploader("", type=['png', 'jpg', 'pdf'], key="uploader")
            if uploaded_file:
                if uploaded_file.name != st.session_state.last_filename:
                    with st.spinner("AI sedang Memindai & Menggambar Kotak..."):
                        image = process_file(uploaded_file)
                        
                        # --- PANGGIL FUNGSI VISION BARU ---
                        val, ann_img = extract_with_vision(image)
                        
                        st.session_state.ocr_kwh = val
                        st.session_state.annotated_img = ann_img # Simpan gambar kotak merah
                        st.session_state.last_filename = uploaded_file.name
                        
                    if val > 0: st.toast(f"Terdeteksi: {val} kWh", icon="✅")
                
                # TAMPILKAN GAMBAR HASIL SCAN (YANG ADA KOTAKNYA)
                if st.session_state.annotated_img is not None:
                    st.image(st.session_state.annotated_img, caption='Hasil Deteksi AI (Bounding Box)', use_container_width=True)
                else:
                    # Fallback jika belum discan
                    img = process_file(uploaded_file)
                    st.image(img, caption='Preview Invoice', use_container_width=True)
        
        with col2:
            st.info("📝 Verifikasi")
            with st.form("entry"):
                bulan = st.date_input("Periode Tagihan", datetime.now())
                input_kwh = st.number_input("Total kWh", value=st.session_state.ocr_kwh, step=0.1)
                est_biaya = input_kwh * TARIFF_RATES[house_type]
                est_emisi = input_kwh * EMISSION_FACTOR
                st.write(f"💰 **Rp {est_biaya:,.0f}** | 🏭 **{est_emisi:.2f} kg CO2**")
                
                if st.form_submit_button("Simpan Data"):
                    if input_kwh > 0:
                        save_to_history(bulan, input_kwh, house_type)
                        st.success("Tersimpan!")

    # --- STATISTIC (UPDATED: LOGIKA NORMAL RANGE +/- 30) ---
    with tab_stat:
        st.subheader("Dashboard Statistik")
        df = load_history()
        
        if not df.empty:
            # --- DATA 1: BULAN SAAT INI ---
            last = df.iloc[-1]
            kwh = last['kWh']
            biaya = last['Biaya_Rp']
            emisi = last['Emisi_kgCO2']
            bulan_ini = last['Bulan_Tagihan']
            bench = get_benchmark_average(house_type)
            
            # LOGIKA STATUS BARU (TOLERANSI 30 kWh)
            status_text = ""
            if kwh < (bench - 30):
                status_text = "Hemat"
            elif kwh > (bench + 30):
                status_text = "Boros"
            else:
                status_text = "Normal"
            
            # Hitung Selisih
            prev_val = 0
            diff_history = 0
            if len(df) > 1:
                prev_val = float(df.iloc[-2]['kWh'])
                diff_history = kwh - prev_val
            
            # TAMPILAN ATAS: BULAN INI
            st.markdown(f"#### 📅 Performa Bulan Ini ({bulan_ini})")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Pemakaian", f"{kwh} kWh", f"{diff_history:.1f} vs Lalu", delta_color="inverse")
            m2.metric("Status", status_text, f"{kwh-bench:.1f} vs Normal", delta_color="inverse")
            m3.metric("Est. Biaya", f"Rp {biaya:,.0f}")
            m4.metric("Jejak Karbon", f"{emisi:.1f} kg CO2")
            
            # --- DATA 2: BULAN LALU ---
            if len(df) > 1:
                st.markdown("---") 
                
                prev_row = df.iloc[-2] 
                p_bulan = prev_row['Bulan_Tagihan']
                p_kwh = prev_row['kWh']
                p_biaya = prev_row['Biaya_Rp']
                p_emisi = prev_row['Emisi_kgCO2']
                
                # Logika Status untuk Bulan Lalu juga
                p_status_text = ""
                if p_kwh < (bench - 30):
                    p_status_text = "Hemat"
                elif p_kwh > (bench + 30):
                    p_status_text = "Boros"
                else:
                    p_status_text = "Normal"
                
                st.markdown(f"#### ⏮️ Performa Bulan Lalu ({p_bulan})")
                
                p1, p2, p3, p4 = st.columns(4)
                p1.metric("Pemakaian Lalu", f"{p_kwh} kWh")
                p2.metric("Status Lalu", p_status_text) 
                p3.metric("Biaya Lalu", f"Rp {p_biaya:,.0f}")
                p4.metric("Emisi Lalu", f"{p_emisi:.1f} kg CO2")
            
            else:
                st.info("💡 Data bulan lalu akan muncul di sini setelah Anda mengupload tagihan bulan kedua.")

            st.markdown("---")
            
            # GRAFIK
            c1, c2 = st.columns(2)
            with c1: 
                st.write("**Tren Pemakaian**")
                line_chart = alt.Chart(df).mark_line(point=True).encode(
                    x=alt.X('Bulan_Tagihan', sort=None, axis=alt.Axis(labelAngle=0)), 
                    y='kWh', tooltip=['Bulan_Tagihan', 'kWh']
                )
                st.altair_chart(line_chart, use_container_width=True)
            
            with c2: 
                st.write(f"**Posisi vs Rata-rata**")
                chart_data = pd.DataFrame({
                    'Kategori': ['Anda', 'Normal', 'Target'],
                    'kWh': [kwh, bench, bench * 0.8]
                })
                bar_chart = alt.Chart(chart_data).mark_bar().encode(
                    x=alt.X('Kategori', sort=None, axis=alt.Axis(labelAngle=0)), y='kWh',
                    color=alt.Color('Kategori', scale=alt.Scale(range=['#FF4B4B', '#808080', '#4CAF50'])),
                    tooltip=['Kategori', 'kWh']
                )
                st.altair_chart(bar_chart, use_container_width=True)

        else:
            st.warning("Belum ada data.")

    # --- MANAGE DATA ---
    with tab_manage:
        st.subheader("Kelola Database")
        df = load_history()
        if not df.empty:
            st.write("Centang kotak **Hapus?** untuk menghapus baris data.")
            df.insert(0, "Hapus?", False)
            data_cols = [c for c in df.columns if c != "Hapus?"]
            
            edited_df = st.data_editor(df, num_rows="fixed", disabled=data_cols, hide_index=True, use_container_width=True)
            
            col_btn, col_dl = st.columns([1, 4])
            with col_btn:
                if st.button("🗑️ Hapus", type="primary"):
                    final_df = edited_df[edited_df["Hapus?"] == False].drop(columns=["Hapus?"])
                    update_database(final_df)
                    st.success("Dihapus!")
                    st.rerun()
            with col_dl:
                csv = df.drop(columns=["Hapus?"]).to_csv(index=False).encode('utf-8')
                st.download_button("⬇️ Download CSV", csv, "laporan.csv", "text/csv")
        else:
            st.info("Database kosong.")

if __name__ == "__main__":
    main()