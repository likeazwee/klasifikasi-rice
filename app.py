import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# KONFIGURASI
# ==========================================
DATA_DIR = 'Rice_Image_Dataset'
MAX_IMAGES_PER_CLASS = 2000 # Batasi sampel per kelas untuk uji coba awal. Ubah ke None untuk seluruh dataset.

def extract_morphological_features(img_path):
    """
    Membaca citra (Grayscale), melakukan thresholding,
    dan mengekstrak fitur morfologi (bentuk) dari beras.
    """
    # 1. Grayscale: Membaca gambar langsung dalam hitam-putih
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    
    if img is None:
        return None
        
    # Opsional: Jika instruksi wajib menuntut resize, bisa ditambahkan di sini.
    # Namun untuk morfologi, ukuran asli lebih baik agar proporsi piksel akurat.
    # img = cv2.resize(img, (250, 250)) 
    
    # 2. Thresholding: Memisahkan objek (beras) dari background
    _, thresh = cv2.threshold(img, 128, 255, cv2.THRESH_BINARY)
    
    # 3. Pencarian Kontur (Garis Tepi)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if len(contours) == 0:
        return None
        
    # Ambil kontur terbesar (mengabaikan noise berupa titik-titik kecil)
    c = max(contours, key=cv2.contourArea)
    
    # 4. Ekstraksi Fitur Geometri
    area = cv2.contourArea(c)
    perimeter = cv2.arcLength(c, True)
    
    # Memastikan kontur memiliki minimal 5 titik untuk membuat elips (syarat cv2.fitEllipse)
    if len(c) >= 5: 
        (x, y), (MA, ma), angle = cv2.fitEllipse(c)
        eccentricity = np.sqrt(1 - (ma/MA)**2) if MA > ma else np.sqrt(1 - (MA/ma)**2)
    else:
        MA, ma, eccentricity = 0, 0, 0

    return [area, perimeter, MA, ma, eccentricity]

def load_data(data_dir, max_per_class=None):
    """
    Fungsi untuk melooping folder, memuat citra, dan mengubahnya 
    menjadi dataset tabular berbasis fitur morfologi.
    """
    data = []
    labels = []
    classes = []
    
    if not os.path.exists(data_dir):
        print(f"Error: Direktori '{data_dir}' tidak ditemukan.")
        return None, None, None

    class_folders = [f for f in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, f))]
    
    for label_idx, class_name in enumerate(class_folders):
        classes.append(class_name)
        class_path = os.path.join(data_dir, class_name)
        
        image_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if max_per_class:
            image_files = image_files[:max_per_class]

        print(f"Mengekstrak fitur morfologi dari {len(image_files)} citra kelas: {class_name} ...")
        
        for img_name in image_files:
            img_path = os.path.join(class_path, img_name)
            
            # Panggil fungsi ekstraksi fitur
            features = extract_morphological_features(img_path)
            
            if features is not None:
                data.append(features)
                labels.append(label_idx)

    X = np.array(data)
    y = np.array(labels)
    
    return X, y, classes

def plot_confusion_matrix(y_true, y_pred, classes):
    """Visualisasi Confusion Matrix menggunakan Seaborn Heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title('Map Confusion Matrix (Random Forest - Morphology)')
    plt.ylabel('Label Aktual / Sebenarnya')
    plt.xlabel('Label Prediksi')
    plt.tight_layout()
    
    filename = 'map_confusion_matrix_ml.png'
    plt.savefig(filename)
    print(f"[INFO] Map confusion matrix telah disimpan sebagai '{filename}'")

def plot_learning_curve(estimator, X, y):
    """
    Membuat Learning Curve untuk menganalisa terjadinya Overfitting.
    Pengganti grafik loss/akurasi epoch yang umumnya ada di Deep Learning.
    """
    print("Menghitung data untuk grafik analisa Overfitting (Learning Curve)...")
    train_sizes, train_scores, test_scores = learning_curve(
        estimator=estimator,
        X=X, y=y,
        cv=5, # 5-fold Cross Validation
        n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 5)
    )

    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)

    plt.figure(figsize=(8, 6))
    plt.plot(train_sizes, train_mean, color='blue', marker='o', markersize=5, label='Akurasi Training')
    plt.fill_between(train_sizes, train_mean + train_std, train_mean - train_std, alpha=0.15, color='blue')

    plt.plot(train_sizes, test_mean, color='green', marker='s', linestyle='--', markersize=5, label='Akurasi Validasi')
    plt.fill_between(train_sizes, test_mean + test_std, test_mean - test_std, alpha=0.15, color='green')

    plt.title('Learning Curve (Analisa Overfitting Machine Learning)')
    plt.xlabel('Jumlah Data Training')
    plt.ylabel('Akurasi')
    plt.legend(loc='lower right')
    plt.grid()
    plt.tight_layout()
    
    filename = 'grafik_overfitting_ml.png'
    plt.savefig(filename)
    print(f"[INFO] Grafik analisa overfitting telah disimpan sebagai '{filename}'")

def main():
    print("==========================================================")
    print("KLASIFIKASI CITRA BERAS - MORPHOLOGY & ENSEMBLE LEARNING")
    print("==========================================================")
    
    # 1. PERSIAPAN DATA & EKSTRAKSI FITUR
    print("\n>>> TAHAP 1: PERSIAPAN DATA (Grayscale & Ekstraksi Fitur Morfologi)")
    
    X, y, class_names = load_data(DATA_DIR, MAX_IMAGES_PER_CLASS)
    
    if X is None or len(X) == 0:
        return
    
    num_samples, num_features = X.shape
    print(f"\nTotal Sampel Citra Berhasil Diekstrak : {num_samples}")
    print(f"Jumlah Fitur per Citra                : {num_features} (Area, Perimeter, Major, Minor, Eccentricity)")
    print(f"Kelas Dataset                         : {class_names}")

    # 2. PEMBAGIAN DATASET
    print("\n>>> TAHAP 2: MEMBAGI DATASET")
    print("Membagi data menjadi 80% Training dan 20% Validasi (Test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Data Training : {len(X_train)} sampel tabular")
    print(f"Data Validasi : {len(X_test)} sampel tabular")

    # 3. PEMBUATAN & TRAINING MODEL
    print("\n>>> TAHAP 3: PEMBUATAN & TRAINING MODEL RANDOM FOREST")
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    print("Training Model selesai!")

    # 4. EVALUASI MODEL
    print("\n>>> TAHAP 4: EVALUASI KINERJA (CONFUSION MATRIX & METRIK)")
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted')
    rec = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    print("\n" + "-"*40)
    print("       HASIL AKHIR EVALUASI METRIK")
    print("-"*40)
    print(f"Akurasi   (Accuracy)  : {acc:.4f} ({acc*100:.2f}%)")
    print(f"Presisi   (Precision) : {prec:.4f}")
    print(f"Recall    (Recall)    : {rec:.4f}")
    print(f"F1-Score  (F1-Score)  : {f1:.4f}")
    print("-"*40)

    print("\nLaporan Detail Klasifikasi Per Kelas:")
    print(classification_report(y_test, y_pred, target_names=class_names))

    # 5. VISUALISASI
    print("\n>>> TAHAP 5: PENYIMPANAN VISUALISASI GRAFIK")
    plot_confusion_matrix(y_test, y_pred, class_names)
    
    
    print("\nCatatan: Karena algoritma tradisional (bukan Deep Learning) tidak memiliki epoch,")
    print("grafik loss iteratif diganti dengan Learning Curve untuk deteksi Overfitting.")
    plot_learning_curve(model, X, y)
    
    print("\n==========================================================")
    print("Program selesai dieksekusi dengan sukses.")
    print("Silakan periksa folder ini untuk melihat file gambar grafik.")

if __name__ == "__main__":
    main()