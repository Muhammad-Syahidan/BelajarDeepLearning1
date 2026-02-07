import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout, BatchNormalization
from tensorflow.keras.callbacks import Callback
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import plotly.graph_objects as go
import pickle
import os

# --- Konfigurasi Halaman ---
st.set_page_config(page_title="Deep Learning - Credit Scoring", page_icon="🧠", layout="wide")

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
        self.status_text.text(f"🧠 Epoch {epoch+1}/{self.epochs} | Akurasi: {logs.get('accuracy')*100:.2f}%")

# --- Generator Dummy Data ---
def generate_dummy_data():
    return pd.DataFrame({
        'Loan_ID': [f'LP{i}' for i in range(500)],
        'Gender': np.random.choice(['Male', 'Female'], 500),
        'Married': np.random.choice(['Yes', 'No'], 500),
        'Dependents': np.random.choice(['0', '1', '2', '3+'], 500),
        'Education': np.random.choice(['Graduate', 'Not Graduate'], 500),
        'Self_Employed': np.random.choice(['No', 'Yes'], 500),
        'ApplicantIncome': np.random.randint(2000, 20000, 500),
        'CoapplicantIncome': np.random.randint(0, 10000, 500),
        'LoanAmount': np.random.randint(50, 500, 500),
        'Loan_Amount_Term': np.random.choice([360, 180, 120], 500),
        'Credit_History': np.random.choice([1.0, 0.0], 500, p=[0.8, 0.2]),
        'Property_Area': np.random.choice(['Urban', 'Rural', 'Semiurban'], 500),
        'Loan_Status': np.random.choice(['Y', 'N'], 500)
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

# --- Fungsi Training Model (Sesuai Gambar: 128 -> 64 -> 32) ---
def train_model_process(df_train, epochs, batch_size, nodes_l1, nodes_l2, nodes_l3):
    
    # 1. Feature Engineering
    # Kita pisahkan Income sesuai gambar (meskipun log transform tetap disarankan untuk performa)
    df_train['ApplicantIncome_Log'] = np.log(df_train['ApplicantIncome'] + 1)
    df_train['CoapplicantIncome_Log'] = np.log(df_train['CoapplicantIncome'] + 1)
    df_train['LoanAmount_Log'] = np.log(df_train['LoanAmount'] + 1)
    
    y = df_train['Loan_Status'].map({'Y': 1, 'N': 0})

    # Fitur Input (11 Fitur Dasar ditransformasi)
    numeric_features = ['ApplicantIncome_Log', 'CoapplicantIncome_Log', 'LoanAmount_Log', 'Loan_Amount_Term']
    categorical_features = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area', 'Credit_History']

    preprocessor = ColumnTransformer(transformers=[
        ('num', Pipeline(steps=[('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), numeric_features),
        ('cat', Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))]), categorical_features)
    ])

    # Split Data
    X = df_train.copy()
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)
    input_dim = X_train_processed.shape[1]

    # 2. ARSITEKTUR SESUAI GAMBAR
    model = Sequential([
        Input(shape=(input_dim,)),
        
        # Hidden Layer 1 (Gambar: 128)
        Dense(nodes_l1, activation='relu'), 
        BatchNormalization(), 
        Dropout(0.3),
        
        # Hidden Layer 2 (Gambar: 64)
        Dense(nodes_l2, activation='relu'), 
        BatchNormalization(), 
        Dropout(0.3),
        
        # Hidden Layer 3 (Gambar: 32)
        Dense(nodes_l3, activation='relu'), 
        BatchNormalization(), 
        Dropout(0.2),
        
        # Output Layer (Gambar: Output Sigmoid)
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

st.title("🧠 Deep Learning Architecture: 128-64-32")
st.markdown("Implementasi ANN Keras Sequential berdasarkan desain arsitektur 3 Hidden Layers.")

tab1, tab2 = st.tabs(["⚙️ Upload & Training", "🚀 Simulasi Prediksi"])

# --- TAB 1: TRAINING CENTER ---
with tab1:
    col_input, col_vis = st.columns([1, 2])
    
    with col_input:
        st.subheader("1. Sumber Data")
        uploaded_file = st.file_uploader("Upload Dataset (CSV/Excel)", type=['csv', 'xlsx'])
        
        df_ready = None
        
        if uploaded_file is not None:
            try:
                if uploaded_file.name.endswith('.csv'):
                    df_ready = pd.read_csv(uploaded_file)
                else:
                    df_ready = pd.read_excel(uploaded_file)
                
                missing_cols = validate_columns(df_ready)
                if missing_cols:
                    st.error(f"❌ File kurang kolom: {', '.join(missing_cols)}")
                    df_ready = None
                else:
                    st.success(f"✅ Data Loaded: {df_ready.shape[0]} baris")
            except Exception as e:
                st.error(f"Error: {e}")
        else:
            df_ready = generate_dummy_data()

        st.divider()
        st.subheader("2. Arsitektur ANN")
        st.caption("Default disesuaikan dengan gambar arsitektur Anda.")
        
        # DEFAULT VALUES DIUBAH SESUAI GAMBAR (128, 64, 32)
        l1 = st.number_input("Hidden Layer 1 (Nodes)", 8, 512, 128, 8)
        l2 = st.number_input("Hidden Layer 2 (Nodes)", 8, 256, 64, 8)
        l3 = st.number_input("Hidden Layer 3 (Nodes)", 4, 128, 32, 4)
        
        st.subheader("3. Parameter")
        epochs_input = st.slider("Epochs", 10, 200, 50)
        batch_input = st.selectbox("Batch Size", [32, 64, 128], index=0)
        
        btn_train = st.button("🔥 MULAI TRAINING")

    with col_vis:
        st.subheader("Visualisasi Training")
        if btn_train and df_ready is not None:
            with st.spinner("Membangun model Input -> 128 -> 64 -> 32 -> Output..."):
                
                model, preprocessor, X_tr, y_tr, X_val, y_val = train_model_process(
                    df_ready, epochs_input, batch_input, l1, l2, l3
                )
                
                prog_bar = st.progress(0)
                status_txt = st.empty()
                c_loss, c_acc = st.columns(2)
                with c_loss: st.write("📉 Grafik Loss"); chart_loss = st.empty()
                with c_acc: st.write("📈 Grafik Akurasi"); chart_acc = st.empty()
                
                st_cb = StreamlitCallback(chart_loss, chart_acc, prog_bar, status_txt, epochs_input)
                
                hist = model.fit(X_tr, y_tr, validation_data=(X_val, y_val), 
                                 epochs=epochs_input, batch_size=batch_input, 
                                 callbacks=[st_cb], verbose=0)
                
                st.session_state['model'] = model
                st.session_state['preprocessor'] = preprocessor
                model.save('credit_model.h5')
                with open('preprocessor.pkl', 'wb') as f: pickle.dump(preprocessor, f)
                
                st.success(f"✅ Training Selesai! Akurasi: {hist.history['val_accuracy'][-1]*100:.2f}%")
        
        elif btn_train and df_ready is None:
            st.error("Data tidak valid.")
            
        elif 'model' in st.session_state:
            st.info("Model aktif tersedia. Layer: 128-64-32.")
        else:
            st.warning("Silakan upload data lalu klik tombol training.")

# --- TAB 2: APP PREDIKSI ---
with tab2:
    if 'model' not in st.session_state:
        if os.path.exists('credit_model.h5'):
            try:
                st.session_state['model'] = keras.models.load_model('credit_model.h5')
                st.session_state['preprocessor'] = pickle.load(open('preprocessor.pkl', 'rb'))
            except: st.session_state['model'] = None
        else: st.session_state['model'] = None

    model = st.session_state['model']
    prep = st.session_state.get('preprocessor')

    if model is None:
        st.error("⚠️ Model belum ada! Silakan latih model dahulu.")
    else:
        st.subheader("Formulir Pengajuan")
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
                inc1 = st.number_input("Pendapatan Diri (Applicant)", 0, value=5000)
                inc2 = st.number_input("Pendapatan Pasangan (Co-App)", 0, value=0)
                loan = st.number_input("Pinjaman (Ribuan)", 0, value=140)
                term = st.selectbox("Tenor", [360, 180, 120, 60])
            submit = st.form_submit_button("Analisis")

        if submit:
            # Preprocessing Manual untuk Prediksi Single
            inc1_log = np.log(inc1 + 1)
            inc2_log = np.log(inc2 + 1)
            loan_log = np.log(loan + 1)
            
            reject = False
            msg = ""
            if hist == 0.0: reject, msg = True, "Blacklist Bank"
            if (inc1 + inc2) == 0: reject, msg = True, "Tanpa Pendapatan"
            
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
                    prob = float(model.predict(prep.transform(df_input))[0][0])
                except Exception as e:
                    st.error(f"Error Prediksi: {e}")

            cr, cg = st.columns([2,1])
            with cr:
                if reject: st.error(f"DITOLAK: {msg}")
                else:
                    st.metric("Skor Risiko (Probabilitas)", f"{prob*100:.2f}%")
                    if prob > 0.5: st.success("Disetujui")
                    else: st.error("Ditolak")
            with cg:
                st.plotly_chart(plot_gauge(prob), use_container_width=True)