import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout, BatchNormalization
from tensorflow.keras.callbacks import Callback
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import plotly.graph_objects as go
import pickle
import os

# --- Konfigurasi Halaman ---
st.set_page_config(page_title="Deep Learning - Credit Scoring (2 Files)", page_icon="🧠", layout="wide")

# --- Custom CSS ---
st.markdown("""
    <style>
    .stButton>button {background-color: #1565C0; color: white; width: 100%; font-weight: bold; border-radius: 8px;}
    .stProgress > div > div > div > div { background-color: #1565C0; }
    </style>
    """, unsafe_allow_html=True)

# ==========================================
# BAGIAN 1: FUNGSI UTILITAS & MODEL
# ==========================================

# --- Custom Callback untuk Visualisasi Real-time ---
class StreamlitCallback(Callback):
    def __init__(self, plot_loss, plot_acc, progress_bar, status_text, epochs):
        self.plot_loss = plot_loss
        self.plot_acc = plot_acc
        self.progress_bar = progress_bar
        self.status_text = status_text
        self.epochs = epochs
        self.history = {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': []}

    def on_epoch_end(self, epoch, logs=None):
        self.history['loss'].append(logs.get('loss'))
        self.history['val_loss'].append(logs.get('val_loss'))
        self.history['accuracy'].append(logs.get('accuracy'))
        self.history['val_accuracy'].append(logs.get('val_accuracy'))
        
        df_loss = pd.DataFrame({'Train Loss': self.history['loss'], 'Val Loss': self.history['val_loss']})
        df_acc = pd.DataFrame({'Train Acc': self.history['accuracy'], 'Val Acc': self.history['val_accuracy']})
        
        self.plot_loss.line_chart(df_loss)
        self.plot_acc.line_chart(df_acc)
        
        progress = min((epoch + 1) / self.epochs, 1.0)
        self.progress_bar.progress(progress)
        self.status_text.text(f"🧠 Epoch {epoch+1}/{self.epochs} | Train Acc: {logs.get('accuracy')*100:.2f}% | Val Acc: {logs.get('val_accuracy')*100:.2f}%")

# --- Generator Dummy Data ---
def generate_dummy_data(n_samples=500):
    return pd.DataFrame({
        'Loan_ID': [f'LP{i}' for i in range(n_samples)],
        'Gender': np.random.choice(['Male', 'Female'], n_samples),
        'Married': np.random.choice(['Yes', 'No'], n_samples),
        'Dependents': np.random.choice(['0', '1', '2', '3+'], n_samples),
        'Education': np.random.choice(['Graduate', 'Not Graduate'], n_samples),
        'Self_Employed': np.random.choice(['No', 'Yes'], n_samples),
        'ApplicantIncome': np.random.randint(2000, 20000, n_samples),
        'CoapplicantIncome': np.random.randint(0, 10000, n_samples),
        'LoanAmount': np.random.randint(50, 500, n_samples),
        'Loan_Amount_Term': np.random.choice([360, 180, 120], n_samples),
        'Credit_History': np.random.choice([1.0, 0.0], n_samples, p=[0.8, 0.2]),
        'Property_Area': np.random.choice(['Urban', 'Rural', 'Semiurban'], n_samples),
        'Loan_Status': np.random.choice(['Y', 'N'], n_samples)
    })

# --- Fungsi Validasi Kolom ---
def validate_columns(df):
    required_cols = [
        'Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
        'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 
        'Loan_Amount_Term', 'Credit_History', 'Property_Area', 'Loan_Status'
    ]
    missing = [col for col in required_cols if col not in df.columns]
    return missing

# --- MODIFIED: Fungsi Training Menerima 2 DF Terpisah ---
def train_model_process(df_train, df_test, epochs, batch_size, nodes_l1, nodes_l2, nodes_l3):
    
    # 1. Feature Engineering (Lakukan pada kedua DF)
    for df in [df_train, df_test]:
        df['ApplicantIncome_Log'] = np.log(df['ApplicantIncome'] + 1)
        df['CoapplicantIncome_Log'] = np.log(df['CoapplicantIncome'] + 1)
        df['LoanAmount_Log'] = np.log(df['LoanAmount'] + 1)
    
    # Target
    y_train = df_train['Loan_Status'].map({'Y': 1, 'N': 0})
    y_val = df_test['Loan_Status'].map({'Y': 1, 'N': 0}) # Validasi dari file Test

    # Fitur Input
    numeric_features = ['ApplicantIncome_Log', 'CoapplicantIncome_Log', 'LoanAmount_Log', 'Loan_Amount_Term']
    categorical_features = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area', 'Credit_History']

    preprocessor = ColumnTransformer(transformers=[
        ('num', Pipeline(steps=[('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), numeric_features),
        ('cat', Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))]), categorical_features)
    ])

    # 2. Preprocessing
    # PENTING: Fit hanya pada TRAIN, Transform pada TRAIN dan TEST
    X_train_processed = preprocessor.fit_transform(df_train)
    X_val_processed = preprocessor.transform(df_test)
    
    input_dim = X_train_processed.shape[1]

    # 3. Arsitektur Model
    model = Sequential([
        Input(shape=(input_dim,)),
        
        # Layer 1
        Dense(nodes_l1, activation='relu'), 
        BatchNormalization(), 
        Dropout(0.3),
        
        # Layer 2
        Dense(nodes_l2, activation='relu'), 
        BatchNormalization(), 
        Dropout(0.3),
        
        # Layer 3
        Dense(nodes_l3, activation='relu'), 
        BatchNormalization(), 
        Dropout(0.2),
        
        # Output
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model, preprocessor, X_train_processed, y_train, X_val_processed, y_val

# --- Fungsi Gauge ---
def plot_gauge(probability):
    score = probability * 100
    color = "#4CAF50" if score >= 80 else "#8BC34A" if score >= 60 else "#FFC107" if score >= 40 else "#FF9800" if score >= 20 else "#F44336"
    fig = go.Figure(go.Indicator(
        mode = "gauge+number", value = score, title = {'text': "Skor Kelayakan"},
        gauge = {'axis': {'range': [0, 100]}, 'bar': {'color': color}}
    ))
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
    return fig

# ==========================================
# BAGIAN 2: UI UTAMA
# ==========================================

st.title("🧠 Deep Learning: Train & Test Separated")
st.markdown("Arsitektur Sequential dengan input **Training File** dan **Testing File** terpisah.")

tab1, tab2 = st.tabs(["⚙️ Upload & Training", "🚀 Simulasi Prediksi"])

# --- TAB 1: TRAINING CENTER ---
with tab1:
    col_input, col_vis = st.columns([1, 2])
    
    with col_input:
        st.subheader("1. Sumber Data")
        
        # --- INPUT FILE 1: TRAIN ---
        file_train = st.file_uploader("📂 Upload Data Training (CSV)", type=['csv'], key="train")
        # --- INPUT FILE 2: TEST ---
        file_test = st.file_uploader("📂 Upload Data Testing/Validasi (CSV)", type=['csv'], key="test")
        
        df_train = None
        df_test = None
        ready_to_train = False

        # Logika Load Data
        if file_train and file_test:
            try:
                df_train = pd.read_csv(file_train)
                df_test = pd.read_csv(file_test)
                
                # Validasi Kolom kedua file
                miss_tr = validate_columns(df_train)
                miss_ts = validate_columns(df_test)
                
                if miss_tr or miss_ts:
                    st.error(f"❌ Kolom hilang (Train): {miss_tr} | (Test): {miss_ts}")
                else:
                    st.success(f"✅ Data Ready! Train: {df_train.shape[0]}, Test: {df_test.shape[0]}")
                    ready_to_train = True
            except Exception as e:
                st.error(f"Error: {e}")
        
        elif not file_train and not file_test:
            st.info("ℹ️ Menggunakan Dummy Data jika tidak ada upload.")
            df_train = generate_dummy_data(600)
            df_test = generate_dummy_data(150)
            ready_to_train = True
        else:
            st.warning("⚠️ Harap upload kedua file (Train & Test) untuk memulai.")

        st.divider()
        st.subheader("2. Konfigurasi Model")
        
        l1 = st.number_input("Hidden Layer 1", 8, 512, 128, 8)
        l2 = st.number_input("Hidden Layer 2", 8, 256, 64, 8)
        l3 = st.number_input("Hidden Layer 3", 4, 128, 32, 4)
        
        epochs_input = st.slider("Epochs", 10, 200, 50)
        batch_input = st.selectbox("Batch Size", [32, 64, 128], index=0)
        
        btn_train = st.button("🔥 MULAI TRAINING", disabled=not ready_to_train)

    with col_vis:
        st.subheader("Visualisasi Training Real-time")
        if btn_train and ready_to_train:
            with st.spinner("Preprocessing Data Train & Test..."):
                
                # Panggil fungsi training yang sudah dimodifikasi
                model, preprocessor, X_tr, y_tr, X_val, y_val = train_model_process(
                    df_train, df_test, epochs_input, batch_input, l1, l2, l3
                )
                
                prog_bar = st.progress(0)
                status_txt = st.empty()
                c_loss, c_acc = st.columns(2)
                with c_loss: st.write("📉 Grafik Loss"); chart_loss = st.empty()
                with c_acc: st.write("📈 Grafik Akurasi"); chart_acc = st.empty()
                
                st_cb = StreamlitCallback(chart_loss, chart_acc, prog_bar, status_txt, epochs_input)
                
                # Fit Model (Validation data diambil dari X_val yang berasal dari File Test)
                hist = model.fit(X_tr, y_tr, 
                                 validation_data=(X_val, y_val), 
                                 epochs=epochs_input, 
                                 batch_size=batch_input, 
                                 callbacks=[st_cb], 
                                 verbose=0)
                
                st.session_state['model'] = model
                st.session_state['preprocessor'] = preprocessor
                model.save('credit_model_v2.h5')
                with open('preprocessor_v2.pkl', 'wb') as f: pickle.dump(preprocessor, f)
                
                st.success(f"✅ Training Selesai! Validasi Akurasi (Data Test): {hist.history['val_accuracy'][-1]*100:.2f}%")
        
        elif 'model' in st.session_state:
            st.info("Model sudah terlatih dan tersimpan di memori.")

# --- TAB 2: APP PREDIKSI ---
with tab2:
    if 'model' not in st.session_state:
        # Coba load file lokal jika ada
        if os.path.exists('credit_model_v2.h5'):
            try:
                st.session_state['model'] = keras.models.load_model('credit_model_v2.h5')
                st.session_state['preprocessor'] = pickle.load(open('preprocessor_v2.pkl', 'rb'))
            except: st.session_state['model'] = None
        else: st.session_state['model'] = None

    model = st.session_state['model']
    prep = st.session_state.get('preprocessor')

    if model is None:
        st.error("⚠️ Model belum ada! Silakan latih model dahulu di Tab 1.")
    else:
        st.subheader("Formulir Pengajuan Kredit")
        with st.form("pred_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                gen = st.radio("Gender", ["Male", "Female"], horizontal=True)
                mar = st.radio("Menikah", ["Yes", "No"], horizontal=True)
                dep = st.selectbox("Tanggungan", ["0", "1", "2", "3+"])
                edu = st.selectbox("Pendidikan", ["Graduate", "Not Graduate"])
            with c2:
                emp = st.selectbox("Wiraswasta", ["No", "Yes"])
                prop = st.selectbox("Properti", ["Urban", "Semiurban", "Rural"])
                hist_raw = st.selectbox("Riwayat Kredit", ["1.0 - Baik", "0.0 - Buruk"])
                hist = 1.0 if "1.0" in hist_raw else 0.0
            with c3:
                inc1 = st.number_input("Pendapatan Diri", 0, value=5000)
                inc2 = st.number_input("Pendapatan Pasangan", 0, value=0)
                loan = st.number_input("Pinjaman (Ribuan)", 0, value=140)
                term = st.selectbox("Tenor", [360, 180, 120, 60])
            submit = st.form_submit_button("Analisis Risiko")

        if submit:
            # Preprocessing Manual Single Row
            inc1_log = np.log(inc1 + 1)
            inc2_log = np.log(inc2 + 1)
            loan_log = np.log(loan + 1)
            
            reject = False
            msg = ""
            if hist == 0.0: reject, msg = True, "Blacklist BI Checking"
            if (inc1 + inc2) == 0: reject, msg = True, "Tidak Ada Income"
            
            prob = 0.0
            if not reject:
                try:
                    df_input = pd.DataFrame([{
                        'ApplicantIncome_Log': inc1_log, 
                        'CoapplicantIncome_Log': inc2_log,
                        'LoanAmount_Log': loan_log,
                        'Loan_Amount_Term': float(term), 'Gender': gen, 'Married': mar,
                        'Dependents': dep, 'Education': edu, 'Self_Employed': emp,
                        'Property_Area': prop, 'Credit_History': float(hist)
                    }])
                    # Transform menggunakan preprocessor yang sudah di-fit saat training
                    prob = float(model.predict(prep.transform(df_input))[0][0])
                except Exception as e:
                    st.error(f"Error: {e}")

            cr, cg = st.columns([2,1])
            with cr:
                if reject: st.error(f"AUTO REJECT: {msg}")
                else:
                    st.metric("Probability of Approval", f"{prob*100:.2f}%")
                    if prob > 0.5: st.success("Recommendation: APPROVE")
                    else: st.error("Recommendation: REJECT")
            with cg:
                st.plotly_chart(plot_gauge(prob), use_container_width=True)
                