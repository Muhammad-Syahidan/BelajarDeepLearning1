import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout, BatchNormalization
from tensorflow.keras.callbacks import TensorBoard, EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import datetime
import pickle
import os

# --- 1. Muat Data ---
file_path = "dataset.csv"

if not os.path.exists(file_path):
    print(f"Error: File '{file_path}' tidak ditemukan.")
    # Fallback untuk demonstrasi jika file tidak ada (membuat dummy data)
    print("Membuat dummy data untuk demonstrasi struktur...")
    data = {
        'Loan_ID': ['LP01']*100,
        'Gender': np.random.choice(['Male', 'Female'], 100),
        'Married': np.random.choice(['Yes', 'No'], 100),
        'Dependents': np.random.choice(['0', '1', '2', '3+'], 100),
        'Education': np.random.choice(['Graduate', 'Not Graduate'], 100),
        'Self_Employed': np.random.choice(['No', 'Yes'], 100),
        'ApplicantIncome': np.random.randint(2000, 10000, 100),
        'CoapplicantIncome': np.random.randint(0, 5000, 100),
        'LoanAmount': np.random.randint(50, 500, 100),
        'Loan_Amount_Term': np.random.choice([360, 180], 100),
        'Credit_History': np.random.choice([1.0, 0.0], 100),
        'Property_Area': np.random.choice(['Urban', 'Rural', 'Semiurban'], 100),
        'Loan_Status': np.random.choice(['Y', 'N'], 100)
    }
    df_train = pd.DataFrame(data)
else:
    df_train = pd.read_csv(file_path)

print(f"Data dimuat. Ukuran: {df_train.shape}")

# --- 2. Feature Engineering (Logika Matematika) ---
# PENTING: Logika ini harus SAMA PERSIS dengan di app.py nanti

# 1. Buat Total Income
df_train['Total_Income'] = df_train['ApplicantIncome'] + df_train['CoapplicantIncome']

# 2. Log Transformation (Mengubah angka ribuan menjadi skala logaritma kecil)
# log(x+1) agar tidak error jika nilai 0
df_train['Total_Income_Log'] = np.log(df_train['Total_Income'] + 1)
df_train['LoanAmount_Log'] = np.log(df_train['LoanAmount'] + 1)

# Target
y = df_train['Loan_Status'].map({'Y': 1, 'N': 0})

# --- 3. Definisi Kolom untuk Preprocessor ---
# Kita hanya mengambil kolom hasil Log, bukan kolom asli
numeric_features = ['Total_Income_Log', 'LoanAmount_Log', 'Loan_Amount_Term'] 
categorical_features = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area', 'Credit_History']

# --- 4. Pipeline ---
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

# --- 5. Split & Transform ---
X = df_train.copy() # Kita kirim semua kolom dulu, preprocessor yang akan pilih
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)

input_dim = X_train_processed.shape[1]

# --- 6. Model Training ---
model = Sequential([
    Input(shape=(input_dim,)),
    Dense(64, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(32, activation='relu'),
    BatchNormalization(),
    Dropout(0.2),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Early Stopping agar tidak membuang waktu 10000 epoch
early_stopping = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)

print("Melatih model...")
model.fit(
    X_train_processed, y_train,
    epochs=200, # Cukup 200 dengan early stopping
    batch_size=32,
    validation_data=(X_val_processed, y_val),
    callbacks=[early_stopping],
    verbose=1
)

# --- 7. Simpan Aset ---
print("Menyimpan model dan preprocessor...")
model.save('credit_model.h5')
with open('preprocessor.pkl', 'wb') as f:
    pickle.dump(preprocessor, f)

print("✅ SELESAI. Silakan jalankan 'streamlit run app.py'")