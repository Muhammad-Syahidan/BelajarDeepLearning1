import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import pickle
import os

# --- 1. Konfigurasi ---
FILE_PATH = "train.csv"  # Pastikan file asli ada di sini
MODEL_SAVE_PATH = 'credit_model_small.h5'
PREPROCESSOR_SAVE_PATH = 'preprocessor_small.pkl'

# --- 2. Muat Data ---
if not os.path.exists(FILE_PATH):
    raise FileNotFoundError(f"❌ File '{FILE_PATH}' tidak ditemukan! Harap masukkan file dataset asli.")

print(f"📂 Memuat '{FILE_PATH}'...")
df_train = pd.read_csv(FILE_PATH)
print(f"✅ Total Data: {df_train.shape[0]} baris")

# --- 3. Feature Engineering (Sangat Penting untuk Data Kecil) ---
# Kita bantu model menemukan pola karena datanya sedikit
df_train['LoanAmount'] = df_train['LoanAmount'].fillna(df_train['LoanAmount'].median())
df_train['Loan_Amount_Term'] = df_train['Loan_Amount_Term'].fillna(360)
df_train['Credit_History'] = df_train['Credit_History'].fillna(1.0) # Mayoritas punya credit history bagus

# Fitur Baru
df_train['Total_Income'] = df_train['ApplicantIncome'] + df_train['CoapplicantIncome']
df_train['EMI'] = df_train['LoanAmount'] / df_train['Loan_Amount_Term']
df_train['Balance_Income'] = df_train['Total_Income'] - (df_train['EMI'] * 1000)

# Log Transformation (Agar sebaran data normal)
cols_to_log = ['Total_Income', 'LoanAmount', 'Balance_Income', 'EMI']
for col in cols_to_log:
    # Menggunakan log1p untuk menangani nilai 0
    df_train[f'{col}_Log'] = np.log1p(np.maximum(df_train[col], 0))

# Ubah Credit History & Loan Term jadi String (Kategori)
df_train['Credit_History'] = df_train['Credit_History'].astype(int).astype(str)
df_train['Loan_Amount_Term'] = df_train['Loan_Amount_Term'].astype(int).astype(str)

# Target
y = df_train['Loan_Status'].map({'Y': 1, 'N': 0})

# --- 4. Pipeline Preprocessing ---
numeric_features = ['Total_Income_Log', 'LoanAmount_Log', 'Balance_Income_Log', 'EMI_Log']
categorical_features = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area', 'Credit_History', 'Loan_Amount_Term']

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

# --- 5. Split Data ---
# Test size diperbesar sedikit (0.25) karena datanya sedikit, agar validasi valid
X = df_train.copy()
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

print("🧹 Preprocessing...")
X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)

input_dim = X_train_processed.shape[1]

# --- 6. Arsitektur "Small but Mighty" ---
# Model disederhanakan agar tidak overfitting pada 600 data
model = Sequential([
    Input(shape=(input_dim,)),
    
    # Layer 1: Kecil (32 neuron cukup)
    Dense(32, activation='relu'),
    Dropout(0.5), # Dropout BESAR (50%) karena data sedikit, paksa model belajar general
    
    # Layer 2: Sangat Kecil
    Dense(16, activation='relu'),
    Dropout(0.3),
    
    # Output
    Dense(1, activation='sigmoid')
])

# learning kecil
model.compile(optimizer=Adam(learning_rate=0.001), 
              loss='binary_crossentropy', 
              metrics=['accuracy'])

# --- 7. Training ---
callbacks_list = [
    EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True, verbose=1),
]

print("🚀 Training Model (Mode Data Kecil)...")
history = model.fit(
    X_train_processed, y_train,
    epochs=150, 
    batch_size=16, 
    validation_data=(X_val_processed, y_val),
    callbacks=callbacks_list,
    verbose=1
)

# --- 8. Simpan & Evaluasi ---
model.save(MODEL_SAVE_PATH)
with open(PREPROCESSOR_SAVE_PATH, 'wb') as f:
    pickle.dump(preprocessor, f)

loss, accuracy = model.evaluate(X_val_processed, y_val)
print(f"\n📊 HASIL AKHIR DATA ASLI:")
print(f"Akurasi Validasi: {accuracy * 100:.2f}%")