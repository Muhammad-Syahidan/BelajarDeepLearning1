import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout
from tensorflow.keras.callbacks import TensorBoard
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import datetime

# --- 1. Muat Data ---
try:
    df_train = pd.read_csv("train.csv")
    # df_test = pd.read_csv("test.csv") # (Diperlukan nanti untuk prediksi akhir)
except FileNotFoundError:
    print("Pastikan file train.csv dan test.csv ada di direktori yang sama.")
    exit()

# --- 2. Persiapan Data ---
# ... (load data) ...

# [BARU] Buat Fitur Baru: Total Income
# Alasan: Bank melihat total gaji suami+istri, bukan cuma satu orang.
# Ini akan membuat faktor "Uang" lebih kuat daripada "Pendidikan".
df_train['Total_Income'] = df_train['ApplicantIncome'] + df_train['CoapplicantIncome']

# Kita bisa drop kolom lama agar model fokus ke Total (Opsional, tapi disarankan)
X = df_train.drop(columns=['Loan_ID', 'Loan_Status', 'ApplicantIncome', 'CoapplicantIncome']).copy()
y = df_train['Loan_Status'].map({'Y': 1, 'N': 0})

# ...

# --- 3. Update List Fitur ---
# Ganti 'ApplicantIncome' dan 'CoapplicantIncome' dengan 'Total_Income'
numeric_features = ['Total_Income', 'LoanAmount', 'Loan_Amount_Term'] # Hapus income terpisah
categorical_features = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area', 'Credit_History']

# --- 4. Buat Preprocessing Pipelines (Sama seperti sebelumnya) ---
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# --- 5. Bagi Data dan Terapkan Preprocessing ---
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Terapkan preprocessor
# PENTING: fit_transform pada data latih, transform pada data validasi
X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)

print(f"Data siap. Jumlah fitur setelah preprocessing: {X_train_processed.shape[1]}")

# --- 6. Membangun Model MLP TensorFlow/Keras ---
# Dapatkan jumlah fitur input dari data yang telah diproses
input_dim = X_train_processed.shape[1]

model = Sequential([
    # Layer Input: Tentukan bentuk input
    Input(shape=(input_dim,), name='input_layer'),
    
    # Hidden Layer 1: 100 neuron, aktivasi ReLU
    Dense(100, activation='relu', name='hidden_layer_1'),
    # Dropout untuk mengurangi overfitting
    Dropout(0.3, name='dropout_1'),
    
    # Hidden Layer 2: 50 neuron, aktivasi ReLU
    Dense(50, activation='relu', name='hidden_layer_2'),
    
    # Output Layer: 1 neuron (prediksi biner), aktivasi sigmoid
    Dense(1, activation='sigmoid', name='output_layer')
])

# Tampilkan arsitektur model
model.summary()

# --- 7. Kompilasi Model ---
model.compile(
    optimizer='adam',                # Optimizer yang umum digunakan
    loss='binary_crossentropy',      # Loss function untuk klasifikasi biner
    metrics=['accuracy']             # Metrik yang ingin dipantau
)

# --- 8. Siapkan Callback TensorBoard ---
# Buat direktori log unik berdasarkan waktu
log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

tensorboard_callback = TensorBoard(
    log_dir=log_dir,
    histogram_freq=1,  # Aktifkan histogram untuk bobot (weights)
    write_graph=True   # Tulis graf model
)

print(f"Menyiapkan log TensorBoard di: {log_dir}")

# --- 9. Latih Model ---
print("Memulai pelatihan model TensorFlow/Keras...")
history = model.fit(
    X_train_processed,
    y_train,
    epochs=10000,                      # Jumlah epoch (bisa disesuaikan)
    batch_size=32,
    validation_data=(X_val_processed, y_val),
    callbacks=[tensorboard_callback] # Sertakan callback TensorBoard
)

print("Pelatihan TensorFlow/Keras selesai.")

# --- 10. Evaluasi Model ---
loss, accuracy = model.evaluate(X_val_processed, y_val)
print(f"\nAkurasi Model TensorFlow pada Data Validasi: {accuracy * 100:.2f}%")

# ==========================================
# TAMBAHAN: SIMPAN MODEL DAN PREPROCESSOR
# ==========================================

import pickle # Import library untuk menyimpan preprocessor

# 1. Simpan Model Neural Network (.h5)
print("\nMenyimpan model...")
model.save('credit_model.h5')
print("✅ Model berhasil disimpan sebagai 'credit_model.h5'")

# 2. Simpan Preprocessor (.pkl)
# Ini PENTING agar app.py bisa memproses input user dengan cara yang sama
print("Menyimpan preprocessor...")
with open('preprocessor.pkl', 'wb') as f:
    pickle.dump(preprocessor, f)
print("✅ Preprocessor berhasil disimpan sebagai 'preprocessor.pkl'")