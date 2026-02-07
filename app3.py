import streamlit as st
import pandas as pd
import numpy as np
import pickle
import tensorflow as tf
from tensorflow import keras
import plotly.graph_objects as go
import os

# --- 1. KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="Credit Scoring AI Pro", 
    page_icon="🏦", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. CUSTOM CSS (TAMPILAN) ---
st.markdown("""
    <style>
    .stButton>button {
        background-color: #2e7d32; 
        color: white; 
        width: 100%; 
        font-weight: bold; 
        padding: 10px;
        border-radius: 10px;
    }
    .stButton>button:hover {
        background-color: #1b5e20;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #2e7d32;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 3. LOAD MODEL & PREPROCESSOR ---
@st.cache_resource
def load_assets():
    # Cek keberadaan file
    if not os.path.exists('credit_model_small.h5') or not os.path.exists('preprocessor_small.pkl'):
        return None, None
    try:
        # Load Model H5
        model = keras.models.load_model('credit_model_small.h5')
        # Load Preprocessor PKL
        with open('preprocessor_small.pkl', 'rb') as f:
            preprocessor = pickle.load(f)
        return model, preprocessor
    except Exception as e:
        st.error(f"Error loading assets: {e}")
        return None, None

model, preprocessor = load_assets()

# --- 4. FUNGSI VISUALISASI GAUGE ---
def plot_gauge(probability):
    score = probability * 100
    
    # Tentukan warna berdasarkan skor
    if score >= 80: color = "#4CAF50" # Hijau Tua
    elif score >= 60: color = "#8BC34A" # Hijau Muda
    elif score >= 40: color = "#FFC107" # Kuning
    elif score >= 20: color = "#FF9800" # Oranye
    else: color = "#F44336" # Merah
    
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = score,
        title = {'text': "Skor Kelayakan Kredit", 'font': {'size': 20}},
        gauge = {
            'axis': {'range': [0, 100]},
            'bar': {'color': color},
            'bgcolor': "white",
            'steps': [
                {'range': [0, 20], 'color': '#ffebee'}, 
                {'range': [20, 40], 'color': '#ffccbc'},
                {'range': [40, 60], 'color': '#fff3e0'},
                {'range': [60, 80], 'color': '#f1f8e9'},
                {'range': [80, 100], 'color': '#e8f5e9'}
            ],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': score
            }
        }
    ))
    fig.update_layout(height=350, margin=dict(l=20, r=20, t=50, b=20))
    return fig

# --- 5. UI UTAMA ---
if model is None:
    st.error("⚠️ **File Model Tidak Ditemukan!**")
    st.info("Pastikan file `credit_model_small.h5` dan `preprocessor_small.pkl` ada di folder yang sama dengan `app.py`.")
else:
    # Header
    st.title("🏦 AI Credit Scoring System")
    st.markdown("Sistem prediksi kelayakan pinjaman menggunakan **Deep Neural Network**.")
    
    with st.form("main_form"):
        # Kolom Input
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("👤 Data Profil")
            gender = st.selectbox("Gender", ["Male", "Female"])
            married = st.selectbox("Status Pernikahan", ["Yes", "No"])
            dep = st.selectbox("Jumlah Tanggungan", ["0", "1", "2", "3+"])
            edu = st.selectbox("Pendidikan", ["Graduate", "Not Graduate"])
            
        with col2:
            st.subheader("🏠 Aset & Riwayat")
            emp = st.selectbox("Wiraswasta (Self Employed)", ["No", "Yes"])
            prop = st.selectbox("Lokasi Properti", ["Urban", "Semiurban", "Rural"])
            hist_txt = st.selectbox("Riwayat Kredit (BI Checking)", ["1.0 - Lancar/Baik", "0.0 - Buruk/Macet"])
            # Konversi Riwayat ke Float untuk logika
            hist_val = 1.0 if "1.0" in hist_txt else 0.0
            
        with col3:
            st.subheader("💰 Keuangan")
            inc_app = st.number_input("Pendapatan Pemohon ($/bln)", min_value=0, value=5000, step=100)
            inc_co = st.number_input("Pendapatan Pasangan ($/bln)", min_value=0, value=0, step=100)
            loan_val = st.number_input("Jumlah Pinjaman (Ribuan $)", min_value=0, value=150, step=10)
            term = st.selectbox("Tenor Pinjaman (Bulan)", [360, 180, 120, 84, 60])
            
        submit = st.form_submit_button("🚀 Analisis Kelayakan Kredit")

    # --- 6. LOGIKA PREDIKSI ---
    if submit:
        # A. PERSIAPAN DATA (Matematika Dasar)
        # Kita gunakan angka asli untuk logika bisnis (Rule-Based)
        total_income_raw = inc_app + inc_co
        real_loan_amount = loan_val * 1000
        term_int = int(term)
        
        # Hitung Cicilan (EMI) Asli
        emi_real = real_loan_amount / term_int
        
        # Hitung Sisa Gaji Asli
        # Asumsi biaya hidup per orang $300 (bisa disesuaikan)
        num_dep = 3 if dep == "3+" else int(dep)
        family_size = 1 + (1 if married == "Yes" else 0) + num_dep
        living_cost = family_size * 300
        balance_income_real = total_income_raw - (emi_real + living_cost)
        
        # --- B. FEATURE ENGINEERING UNTUK AI (CRITICAL STEP) ---
        # Bagian ini harus 100% sama dengan proses Training
        
        # 1. Total Income & EMI (Versi Model)
        # Model dilatih dengan loan dalam Ribuan, Income dalam satuan biasa
        model_emi = loan_val / term_int # EMI dalam skala ribuan (agar rasio konsisten dengan training)
        
        # 2. Balance Income (Versi Model)
        # Rumus Training: Total_Income - (EMI * 1000)
        model_balance = total_income_raw - (model_emi * 1000)
        
        # 3. Loan to Income Ratio
        model_lti = (loan_val * 1000) / total_income_raw if total_income_raw > 0 else 0

        # --- C. LOG TRANSFORMATION ---
        # Menggunakan np.log1p agar aman dari nilai 0 atau negatif
        input_total_inc_log = np.log1p(total_income_raw)
        input_loan_log = np.log1p(loan_val)
        input_balance_log = np.log1p(max(0, model_balance)) # Max 0 handle negatif
        input_emi_log = np.log1p(model_emi)
        # LTI ratio belum dihitung di script training lama, 
        # TAPI di script baru (yang 85%) ini mungkin ada. 
        # Jika Anda pakai script 'Small Data', biasanya:
        # ['Total_Income_Log', 'LoanAmount_Log', 'Balance_Income_Log', 'EMI_Log']
        # Pastikan kolom ini sesuai dengan `numeric_features` di training.py
        
        # --- D. LOGIKA RULE-BASED (Filter Awal) ---
        reject = False
        reject_reason = []
        penalty = 0.0
        boost = 0.0
        
        # Rule 1: Riwayat Kredit Buruk (Blacklist)
        if hist_val == 0.0:
            reject = True
            reject_reason.append("Riwayat Kredit Buruk (Blacklist)")
            
        # Rule 2: Pendapatan Nol
        if total_income_raw <= 0:
            reject = True
            reject_reason.append("Tidak ada pendapatan")
            
        # Rule 3: Defisit Cashflow (Gaji tidak cukup bayar cicilan + hidup)
        if balance_income_real < 0:
            penalty += 0.3 # Kurangi skor 30%
            reject_reason.append(f"Defisit Cashflow (-${abs(balance_income_real):.0f}/bln)")

        # Boost: Sultan (Kekayaan Tinggi)
        if total_income_raw > real_loan_amount:
            boost += 0.2
            
        # --- E. PREDIKSI NEURAL NETWORK ---
        ai_prob = 0.0
        try:
            # Buat DataFrame Input (Format HARUS sama dengan Training)
            # Kolom-kolom ini diambil dari preprocessor yang Anda save
            input_df = pd.DataFrame([{
                # Numeric Features (Pastikan urutan dan nama sama)
                'Total_Income_Log': input_total_inc_log,
                'LoanAmount_Log': input_loan_log,
                'Balance_Income_Log': input_balance_log,
                'EMI_Log': input_emi_log,
                
                # Categorical Features
                'Gender': gender,
                'Married': married,
                'Dependents': dep,
                'Education': edu,
                'Self_Employed': emp,
                'Property_Area': prop,
                'Credit_History': str(hist_val), # Ubah jadi string "1.0"/"0.0"
                'Loan_Amount_Term': str(term)    # Ubah jadi string "360"/"180"
            }])
            
            # Preprocessing (Scaling & Encoding)
            processed_input = preprocessor.transform(input_df)
            
            # Prediksi
            prediction = model.predict(processed_input)
            ai_prob = float(prediction[0][0])
            
        except Exception as e:
            st.error(f"Error pada Model AI: {e}")
            st.warning("Periksa apakah fitur input `app.py` sama persis dengan `training.py`")
            ai_prob = 0.5 # Default jika error

        # --- F. FINAL SCORE CALCULATION ---
        if reject:
            final_score = 0.01
        else:
            final_score = ai_prob + boost - penalty
            # Clamp result between 0 and 1
            final_score = max(0.0, min(1.0, final_score))

        # --- 7. TAMPILAN HASIL ---
        st.markdown("---")
        res_col1, res_col2 = st.columns([2, 1])
        
        with res_col1:
            st.subheader("📊 Hasil Analisis")
            
            if final_score > 0.7:
                st.success(f"✅ **DISETUJUI (RECOMMENDED)**")
                st.balloons()
                msg = "Profil nasabah sangat sehat dan berisiko rendah."
            elif final_score > 0.4:
                st.warning(f"⚠️ **PERLU TINJAUAN MANUAL (WARNING)**")
                msg = "Ada risiko terdeteksi, periksa kapasitas pembayaran manual."
            else:
                st.error(f"❌ **DITOLAK (REJECTED)**")
                msg = "Profil nasabah berisiko tinggi atau masuk daftar hitam."
                
            st.write(msg)
            
            # Detail Penilaian
            st.markdown("#### 📝 Detail Faktor")
            if reject:
                for r in reject_reason:
                    st.error(f"⛔ {r}")
            else:
                st.info(f"🧠 Skor Murni AI: {ai_prob*100:.1f}%")
                if boost > 0: st.success(f"📈 Bonus Profil: +{boost*100:.0f}%")
                if penalty > 0: st.warning(f"📉 Penalti Risiko: -{penalty*100:.0f}%")
            
            # Financial Breakdown
            with st.expander("buka Analisis Keuangan (Cashflow)"):
                st.write(f"**Total Pendapatan:** ${total_income_raw:,.2f}")
                st.write(f"**Estimasi Biaya Hidup:** -${living_cost:,.2f}")
                st.write(f"**Cicilan Pinjaman:** -${emi_real:,.2f}")
                st.markdown("---")
                if balance_income_real >= 0:
                    st.write(f"**✅ Surplus Bulanan:** ${balance_income_real:,.2f}")
                else:
                    st.write(f"**❌ Defisit Bulanan:** -${abs(balance_income_real):,.2f}")

        with res_col2:
            st.plotly_chart(plot_gauge(final_score), use_container_width=True)