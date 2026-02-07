import streamlit as st
import pandas as pd
import numpy as np
import pickle
import tensorflow as tf
from tensorflow import keras
import plotly.graph_objects as go
import os

# --- Konfigurasi ---
st.set_page_config(page_title="Credit Scoring AI", page_icon="🏦", layout="wide")

# --- Custom CSS ---
st.markdown("""
    <style>
    .stButton>button {background-color: #4CAF50; color: white; width: 100%; font-weight: bold;}
    </style>
    """, unsafe_allow_html=True)

# --- Load Aset ---
@st.cache_resource
def load_assets():
    if not os.path.exists('credit_model.h5') or not os.path.exists('preprocessor.pkl'):
        return None, None
    try:
        model = keras.models.load_model('credit_model.h5')
        preprocessor = pickle.load(open('preprocessor.pkl', 'rb'))
        return model, preprocessor
    except Exception:
        return None, None

model, preprocessor = load_assets()

# --- Fungsi Gauge ---
def plot_gauge(probability):
    score = probability * 100
    if score >= 80: color = "#4CAF50" 
    elif score >= 60: color = "#8BC34A" 
    elif score >= 40: color = "#FFC107" 
    elif score >= 20: color = "#FF9800" 
    else: color = "#F44336" 
    
    fig = go.Figure(go.Indicator(
        mode = "gauge+number", value = score,
        title = {'text': "Skor Kelayakan (%)"},
        gauge = {
            'axis': {'range': [0, 100]}, 'bar': {'color': color},
            'steps': [
                {'range': [0, 20], 'color': '#ffebee'}, 
                {'range': [20, 40], 'color': '#ffccbc'},
                {'range': [40, 60], 'color': '#fff3e0'},
                {'range': [60, 80], 'color': '#f1f8e9'},
                {'range': [80, 100], 'color': '#e8f5e9'}
            ],
            'threshold': {'line': {'color': "black", 'width': 4}, 'thickness': 0.75, 'value': score}
        }
    ))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
    return fig

# --- UI Utama ---
if model is None:
    st.error("⚠️ Model belum ditemukan! Jalankan 'python train_model.py' terlebih dahulu.")
else:
    st.title("AI Credit Scoring Pro")
    st.markdown("Sistem Cerdas: **Capping Strategy (Menangani Pendapatan Ekstrem)**")
    
    with st.form("main_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Profil")
            gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
            married = st.radio("Menikah", ["Yes", "No"], horizontal=True)
            dep = st.selectbox("Tanggungan", ["0", "1", "2", "3+"])
            edu = st.selectbox("Pendidikan", ["Graduate", "Not Graduate"])
        with c2:
            st.subheader("Aset")
            emp = st.selectbox("Wiraswasta", ["No", "Yes"])
            prop = st.selectbox("Properti", ["Urban", "Semiurban", "Rural"])
            hist_txt = st.selectbox("Riwayat Kredit", ["1.0 - Baik", "0.0 - Buruk"])
            hist = 1.0 if "1.0" in hist_txt else 0.0
        with c3:
            st.subheader("Keuangan")
            inc_app = st.number_input("Pendapatan Diri", min_value=0, value=5000, step=100)
            inc_co = st.number_input("Pendapatan Pasangan", min_value=0, value=0, step=100)
            loan_val = st.number_input("Pinjaman (dlm Ribuan)", min_value=0, value=140, step=10)
            term = st.selectbox("Tenor (Bulan)", [360, 180, 120, 60])
        
        submit = st.form_submit_button("Analisis Risiko")

    if submit:
        # --- 1. Matematika Dasar & CAPPING ---
        total_inc = inc_app + inc_co
        
        # --- TEKNIK CAPPING (SOLUSI PENDAPATAN 50RB) ---
        # Untuk input ke AI, kita batasi maksimal di 20.000.
        # Kenapa? Agar Scaler tidak rusak dan AI tidak bingung.
        # Angka 20.000 sudah cukup untuk dianggap "Sangat Kaya" oleh AI.
        ai_income_input = min(total_inc, 20000) 
        
        # Hitung Logaritma dari nilai yang sudah di-Cap
        total_inc_log = np.log(ai_income_input + 1)
        loan_log = np.log(loan_val + 1)
        
        # --- 2. Financial Check (Tetap Pakai Nilai Asli) ---
        # Untuk logika keuangan, kita WAJIB pakai total_inc ASLI (50.000)
        # agar hitungan cashflow dan rasio hutang akurat.
        
        num_dep = 3 if dep == "3+" else int(dep)
        family = 1 + (1 if married == "Yes" else 0) + num_dep
        living_cost = family * 300 
        
        real_loan = loan_val * 1000
        installment = real_loan / int(term)
        disposable = total_inc - living_cost 
        
        # --- 3. Logika Penilaian ---
        reject = False 
        reject_reason = ""
        penalty = 0.0
        penalty_list = []
        
        # A. Aturan Mutlak
        if hist == 0.0:
            reject, reject_reason = True, "Blacklist / Riwayat Kredit Buruk"
        elif total_inc <= 0:
            reject, reject_reason = True, "Tidak Ada Pendapatan (0)"
            
        # B. Kalkulasi Penalti Keuangan
        if not reject:
            coverage_ratio = disposable / installment if installment > 0 else 0
            
            if coverage_ratio < 1.0:
                shortfall = 1.0 - coverage_ratio 
                calc_penalty = 0.15 + (shortfall * 0.8)
                penalty += calc_penalty
                penalty_list.append(f"Defisit Cashflow {shortfall*100:.1f}% (Penalti -{calc_penalty*100:.1f}%)")

            dsr = installment / total_inc if total_inc > 0 else 999
            if dsr > 0.40: 
                dsr_penalty = (dsr - 0.40) * 1.5
                penalty += dsr_penalty
                penalty_list.append(f"Beban Cicilan Berat (Penalti -{dsr_penalty*100:.1f}%)")

        # 4. Boost Logic (Bonus)
        boost = 0.0
        boost_reasons = []
        if not reject and penalty == 0:
            # a. Boost Sultan (Pakai total_inc asli!)
            # Jika Pendapatan Asli (50k) > Pinjaman (20k), ini pasti dapet boost
            if (total_inc / real_loan) >= 1.0: 
                boost += 0.35
                boost_reasons.append("Sultan (Likuiditas Tinggi)")
            
            # b. Boost Cicilan Ringan
            elif (installment / total_inc) < 0.1: 
                boost += 0.15
                boost_reasons.append("Cicilan Sangat Ringan")
            
            # c. Boost Khusus Single
            if num_dep == 0 and coverage_ratio > 2.0:
                boost += 0.15
                boost_reasons.append("Bonus Lajang: Beban Minim")
            
            # d. Boost Graduate
            if edu == "Graduate" and disposable > installment * 1.5:
                boost += 0.05
                boost_reasons.append("Bonus Pendidikan")

        # 5. Prediksi AI
        prob = 0.01
        if not reject:
            try:
                # Masukkan data ke AI (Perhatikan Total_Income_Log pakai yg sudah di-cap)
                data = pd.DataFrame([{
                    'Total_Income_Log': total_inc_log, 'LoanAmount_Log': loan_log,
                    'Loan_Amount_Term': float(term), 'Gender': gender, 'Married': married,
                    'Dependents': dep, 'Education': edu, 'Self_Employed': emp,
                    'Property_Area': prop, 'Credit_History': float(hist)
                }])
                
                raw_prob = float(model.predict(preprocessor.transform(data))[0][0])
                
                final_score = raw_prob + boost - penalty
                prob = min(0.99, max(0.01, final_score)) 
                
            except: prob = 0.0

        # --- Tampilan Hasil ---
        col_res, col_g = st.columns([2, 1])
        with col_res:
            if reject:
                st.error(f"❌ DITOLAK MUTLAK: {reject_reason}")
                st.metric("Skor Kelayakan", "0.0%")
            else:
                st.metric("Skor Kelayakan Final", f"{prob*100:.2f}%")
                
                if prob > 0.5:
                    st.success("✅ REKOMENDASI: DISETUJUI")
                elif prob > 0.2:
                    st.warning("⚠️ REKOMENDASI: PERTIMBANGKAN ULANG")
                else:
                    st.error("❌ REKOMENDASI: DITOLAK")

                if penalty > 0:
                    st.markdown("### 📉 Faktor Pengurang:")
                    for p in penalty_list:
                        st.write(f"- {p}")
                
                if boost > 0:
                    st.info(f"ℹ️ Faktor Penambah: {', '.join(boost_reasons)}")
            
            with st.expander("🔍 Analisis Angka"):
                st.write(f"**Pemasukan (AI Capped):** ${ai_income_input:,.0f} (Asli: ${total_inc:,.0f})")
                st.write(f"**Biaya Hidup:** -${living_cost:,.0f}")
                st.write(f"**Sisa Uang:** ${disposable:,.0f}")
                st.write(f"**Cicilan:** -${installment:,.0f}")
                
                cashflow = disposable - installment
                if cashflow >= 0:
                    st.success(f"💰 Surplus: +${cashflow:,.0f}")
                else:
                    st.error(f"💸 Defisit: -${abs(cashflow):,.0f}")

        with col_g:
            st.plotly_chart(plot_gauge(prob), use_container_width=True)
