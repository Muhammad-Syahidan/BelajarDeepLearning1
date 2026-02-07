import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import pickle

# --- 1. Konfigurasi Halaman ---
st.set_page_config(page_title="Prediksi Pinjaman AI", page_icon="💰")

# --- 2. Load Model & Preprocessor ---
@st.cache_resource
def load_assets():
    try:
        # Pastikan nama file sesuai dengan yang disimpan di script training
        model = tf.keras.models.load_model('credit_model_small.h5')
        with open('preprocessor_small.pkl', 'rb') as f:
            preprocessor = pickle.load(f)
        return model, preprocessor
    except Exception as e:
        st.error(f"Gagal memuat model: {e}")
        return None, None

model, preprocessor = load_assets()

# --- 3. Antarmuka (UI) Form Input ---
st.title("🤖 AI Penilai Kelayakan Kredit")
st.write("Masukkan data nasabah untuk melihat prediksi persetujuan pinjaman.")

col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ['Male', 'Female'])
    married = st.selectbox("Menikah?", ['Yes', 'No'])
    dependents = st.selectbox("Jumlah Tanggungan", ['0', '1', '2', '3+'])
    education = st.selectbox("Pendidikan", ['Graduate', 'Not Graduate'])
    self_employed = st.selectbox("Wiraswasta?", ['No', 'Yes'])

with col2:
    property_area = st.selectbox("Lokasi Properti", ['Urban', 'Semiurban', 'Rural'])
    credit_history = st.selectbox("Riwayat Kredit (Credit History)", [1.0, 0.0], help="1.0 = Baik, 0.0 = Buruk")
    loan_term = st.selectbox("Tenor Pinjaman (Bulan)", [360, 180, 120, 84, 60])

st.markdown("---")
st.subheader("💰 Informasi Keuangan")
app_income = st.number_input("Pendapatan Pemohon (per bulan)", min_value=0, value=5000)
co_income = st.number_input("Pendapatan Pasangan (per bulan)", min_value=0, value=0)
loan_amount = st.number_input("Jumlah Pinjaman (dalam ribuan)", min_value=0, value=150)

# --- 4. Logika Prediksi ---
if st.button("🔍 Analisis Kelayakan", type="primary"):
    if model is not None:
        # A. Buat DataFrame dari Input User
        data_input = pd.DataFrame({
            'Gender': [gender],
            'Married': [married],
            'Dependents': [dependents],
            'Education': [education],
            'Self_Employed': [self_employed],
            'ApplicantIncome': [app_income],
            'CoapplicantIncome': [co_income],
            'LoanAmount': [loan_amount],
            'Loan_Amount_Term': [str(loan_term)], # Harus string sesuai training
            'Credit_History': [str(credit_history)], # Harus string sesuai training
            'Property_Area': [property_area]
        })

        # B. Feature Engineering (SAMA PERSIS DENGAN TRAINING)
        # Hati-hati: Rumus di sini harus 100% sama dengan script training
        data_input['Total_Income'] = data_input['ApplicantIncome'] + data_input['CoapplicantIncome']
        data_input['EMI'] = data_input['LoanAmount'] / int(loan_term)
        data_input['Balance_Income'] = data_input['Total_Income'] - (data_input['EMI'] * 1000)
        
        # Log Transformation
        cols_to_log = ['Total_Income', 'LoanAmount', 'Balance_Income', 'EMI']
        for col in cols_to_log:
            val = data_input[col].values[0]
            # Handle nilai negatif agar tidak error saat di-Log
            data_input[f'{col}_Log'] = np.log1p(max(val, 0))

        # C. Preprocessing (Scaling & Encoding)
        try:
            # Transformasi data mentah menjadi angka siap saji untuk AI
            final_input = preprocessor.transform(data_input)
            
            # D. Prediksi
            prediction = model.predict(final_input)
            probability = prediction[0][0]

            # E. Tampilkan Hasil
            st.markdown("---")
            if probability > 0.5:
                st.success(f"✅ **PINJAMAN DISETUJUI**")
                st.balloons()
                st.write(f"Skor Kepercayaan AI: **{probability*100:.2f}%**")
                st.info("Profil nasabah dinilai aman.")
            else:
                st.error(f"❌ **PINJAMAN DITOLAK**")
                st.write(f"Skor Kepercayaan AI: **{probability*100:.2f}%** (Terlalu Rendah)")
                st.warning("Profil nasabah dinilai berisiko tinggi.")
                
        except Exception as e:
            st.error(f"Terjadi kesalahan saat memproses data: {e}")
            st.write("Cek apakah input 'Feature Engineering' di app.py sudah sama persis dengan di training script.")