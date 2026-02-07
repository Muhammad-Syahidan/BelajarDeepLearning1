import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout, BatchNormalization
from tensorflow.keras.callbacks import TensorBoard, EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import datetime
import pickle
import os

# --- 1. Konfigurasi File ---
FILE_PATH = "dataset.csv" 

# --- 2. Muat Data ---
if not os.path.exists(FILE_PATH):
    print(f"❌ Error: File '{FILE_PATH}' tidak ditemukan.")
    # Dummy data darurat agar script tidak error saat dicoba
    data = {
        'Loan_ID': [f'LP{i}' for i in range(100)],
        'Gender': np.random.choice(['Male', 'Female'], 100),
        'Married': np.random.choice(['Yes', 'No'], 100),
        'Dependents': np.random.choice(['0', '1', '2', '3+'], 100),
        'Education': np.random.choice(['Graduate', 'Not Graduate'], 100),
        'Self_Employed': np.random.choice(['No', 'Yes'], 100),
        'ApplicantIncome': np.random.randint(2000, 20000, 100),
        'CoapplicantIncome': np.random.randint(0, 10000, 100),
        'LoanAmount': np.random.randint(50, 500, 100),
        'Loan_Amount_Term': np.random.choice([360, 180, 120], 100),
        'Credit_History': np.random.choice([1.0, 0.0], 100),
        'Property_Area': np.random.choice(['Urban', 'Rural', 'Semiurban'], 100),
        'Loan_Status': np.random.choice(['Y', 'N'], 100)
    }
    df_train = pd.DataFrame(data)
else:
    print(f"📂 Sedang memuat '{FILE_PATH}'...")
    df_train = pd.read_csv(FILE_PATH)
    print(f"✅ Data berhasil dimuat. Total Baris: {df_train.shape[0]:,}")

# A. Total Income
df_train['Total_Income'] = df_train['ApplicantIncome'] + df_train['CoapplicantIncome']

# B. Log Transformation (Wajib untuk Neural Network pada data uang)
df_train['Total_Income_Log'] = np.log(df_train['Total_Income'] + 1)
df_train['LoanAmount_Log'] = np.log(df_train['LoanAmount'] + 1)

# Target (Y=1, N=0)
y = df_train['Loan_Status'].map({'Y': 1, 'N': 0})

# --- 4. Definisi Kolom ---
# Menggunakan kolom yang sudah di-Log
numeric_features = ['Total_Income_Log', 'LoanAmount_Log', 'Loan_Amount_Term'] 
categorical_features = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area', 'Credit_History']

# --- 5. Pipeline Preprocessing ---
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

# --- 6. Split Data ---
print("✂️ Membagi data latih dan validasi...")
X = df_train.copy()
# Stratify memastikan proporsi data seimbang
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("🧹 Melatih pembersih data (Preprocessor)...")
X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)

input_dim = X_train_processed.shape[1]

# --- 7. Arsitektur Neural Network (Deep Learning) ---
print("🧠 Membangun model AI...")
model = Sequential([
    Input(shape=(input_dim,)),
    
    # Layer 1 (Besar)
    Dense(128, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    
    # Layer 2 (Sedang)
    Dense(64, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    
    # Layer 3 (Kecil)
    Dense(32, activation='relu'),
    BatchNormalization(),
    Dropout(0.2),
    
    # Output Layer
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# --- 8. Callbacks ---
callbacks_list = [
    EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=0.0001, verbose=1)
]

# --- 9. Training ---
print("🚀 MEMULAI PELATIHAN...")
history = model.fit(
    X_train_processed, y_train,
    epochs=100,
    batch_size=128, # Optimal untuk data besar (100k+)
    validation_data=(X_val_processed, y_val),
    callbacks=callbacks_list,
    verbose=1
)

# --- 10. Simpan ---
print("\n Menyimpan hasil...")
model.save('credit_model.h5')
with open('preprocessor.pkl', 'wb') as f:
    pickle.dump(preprocessor, f)

loss, accuracy = model.evaluate(X_val_processed, y_val)
print(f"\n TRAINING SELESAI! Akurasi Validasi: {accuracy * 100:.2f}%")
print(" Sekarang Anda bisa menjalankan 'streamlit run app.py'")