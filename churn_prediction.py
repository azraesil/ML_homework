"""
Müşteri Ayrılma Tahmini Ödevi
Amaç: Veri oluşturma, ön işleme ve model kurma adımlarını baştan sona uygulamak.
Kütüphaneler: pandas, numpy, sklearn
Önce kütüphaneleri kurup, sonra dosyayı çalıştırabilirsiniz.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# rastgele bir veri seti oluşturuldu
print("Veriler hazırlanıyor...")
np.random.seed(42)
n_samples = 150

data = {
    'yas': np.random.randint(18, 65, n_samples),
    'gelir': np.random.randint(5000, 30000, n_samples),
    'abonelik_suresi': np.random.randint(1, 60, n_samples), # Ay cinsinden
    'destek_talebi_sayisi': np.random.randint(0, 10, n_samples),
    'sehir': np.random.choice(['Istanbul', 'Ankara', 'Izmir', 'Mugla', 'Antalya'], n_samples),
    'uyelik_tipi': np.random.choice(['Basic', 'Premium', 'Pro'], n_samples),
    'churn': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]) # %70 kalır, %30 ayrılır
}

df = pd.DataFrame(data)

# veriye göz atalım
print("\nİlk 5 satır:")
print(df.head())
print(f"\nVeri Seti Boyutu (Satır, Sütun): {df.shape}")
print("\nHedef Değişken (Churn) Dağılımı:")
print(df['churn'].value_counts())

#  bilerek bir tane boş değer (NaN) ekleyelim ki doldurmayı test edelim
df.loc[0, 'gelir'] = np.nan
print(f"\nEksik değerler:\n{df.isnull().sum()}")
df['gelir'] = df['gelir'].fillna(df['gelir'].mean())

# one-hot encoding
df = pd.get_dummies(df, columns=['sehir', 'uyelik_tipi'], drop_first=True)

# destek talebi sayısına bakarak yeni bir sütun üreteldi
df['destek_talebi_var_mi'] = (df['destek_talebi_sayisi'] > 0).astype(int)

# veriyi train, validation ve test diye üçe böldüm
X = df.drop('churn', axis=1)
y = df['churn']

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)

print(f"\nTrain seti boyutu: {X_train.shape[0]}")
print(f"Validation seti boyutu: {X_val.shape[0]}")
print(f"Test seti boyutu: {X_test.shape[0]}")

# sayısal değerleri aynı ölçeğe getirdim (scaling işlemi)
scaler = StandardScaler()
cols_to_scale = ['yas', 'gelir', 'abonelik_suresi', 'destek_talebi_sayisi']

X_train[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
X_val[cols_to_scale] = scaler.transform(X_val[cols_to_scale])
X_test[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

# modelleri tanımlayıp eğitmeye başladık
models = {
    "Logistic Regression": LogisticRegression(random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42)
}

print("\nModellerin validation başarıları:")
best_model_name = ""
best_val_score = 0
best_model = None

for name, model in models.items():
    model.fit(X_train, y_train)
    y_val_pred = model.predict(X_val)
    val_acc = accuracy_score(y_val, y_val_pred)
    print(f"{name} Validation Accuracy: {val_acc:.4f}")
    
    if val_acc > best_val_score:
        best_val_score = val_acc
        best_model_name = name
        best_model = model

print(f"\nEn iyi model {best_model_name} çıktı, şimdi bunu test setinde deneyelim.")

# test seti sonuçları
print("\nTest sonuçları:")
y_test_pred = best_model.predict(X_test)

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_test_pred))
print(f"Accuracy : {accuracy_score(y_test, y_test_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_test_pred, zero_division=0):.4f}")
print(f"Recall   : {recall_score(y_test, y_test_pred, zero_division=0):.4f}")
print(f"F1-Score : {f1_score(y_test, y_test_pred, zero_division=0):.4f}")

# sonuca ufak bir yorum 
print("\nSonuç:")
print(f"Modeller arasında en iyisi {best_model_name} oldu. Veriler rastgele üretildiği için basit modeller daha iyi sonuç verdi sanırım.")