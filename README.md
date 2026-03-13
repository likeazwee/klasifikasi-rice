# 🌾 Klasifikasi Citra Beras (Rice Image Classification) - Machine Learning

Repositori ini berisi implementasi proyek klasifikasi jenis beras menggunakan algoritma **Machine Learning Tradisional (Random Forest)**. 

Sesuai dengan instruksi tugas (menghindari penggunaan *Deep Learning*), pendekatan yang digunakan dalam proyek ini adalah mengekstrak fitur morfologi (bentuk fisik) dari citra beras, lalu melatihnya menggunakan teknik *Ensemble Learning*.

## 📌 Metodologi & Fitur Utama

**1. Preprocessing:**
* Mengonversi citra menjadi *Grayscale*.
* Melakukan *Thresholding* biner untuk memisahkan objek beras (putih) dari latar belakang (hitam).

**2. Ekstraksi Fitur Morfologi (OpenCV):**
* Mencari kontur objek terbesar pada citra.
* Mengekstrak 5 fitur geometri utama: `Area` (Luas), `Perimeter` (Keliling), `Major Axis Length`, `Minor Axis Length`, dan `Eccentricity` (Ke-elips-an).

**3. Model Klasifikasi:**
* Algoritma: **Random Forest Classifier** (Scikit-Learn).

**4. Metrik Evaluasi:**
* *Accuracy, Precision, Recall, F1-Score*, *Confusion Matrix*, dan *Learning Curve*.

---

## 📊 Hasil Evaluasi dan Analisis

Karena algoritma *Machine Learning* tradisional (Random Forest) tidak melakukan *training* secara iteratif per *epoch* seperti *Deep Learning*, evaluasi grafik akurasi/loss per epoch diganti menggunakan pendekatan **Learning Curve**.

### 1. Map Confusion Matrix
Model berhasil mengklasifikasikan 5 jenis beras (*Arborio, Basmati, Ipsala, Jasmine, Karacadag*) dengan tingkat akurasi yang sangat tinggi.
* **True Positives Tinggi:** Sebagian besar prediksi tepat sasaran (angka besar pada garis diagonal gelap).
* **Misklasifikasi Wajar:** Terdapat sedikit kesalahan prediksi (contoh: beberapa *Karacadag* ditebak sebagai *Arborio*), yang sangat wajar terjadi pada *Machine Learning* karena adanya kemiripan bentuk fisik antar jenis beras.

![Map Confusion Matrix](map_confusion_matrix_ml.png)

### 2. Analisis Overfitting (Learning Curve)
Grafik *Learning Curve* digunakan untuk menganalisa apakah model mengalami *overfitting* atau *underfitting* seiring bertambahnya jumlah data *training*.
* **Akurasi Training (Garis Biru):** Stabil di angka 1.0 (100%), yang merupakan karakteristik normal dari Random Forest dalam mengingat pola data latih.
* **Akurasi Validasi (Garis Hijau):** Terus meningkat seiring bertambahnya jumlah sampel data. 
* **Kesimpulan:** Pada titik maksimal data, jarak (*gap*) antara garis biru dan hijau menjadi sangat sempit/hampir menyentuh. Hal ini membuktikan bahwa **model memiliki kemampuan generalisasi yang sangat baik dan TIDAK mengalami *overfitting*** saat diberikan dataset yang penuh.

![Grafik Overfitting](grafik_overfitting_ml.png)

---

## 🚀 Panduan Instalasi dan Penggunaan

**Catatan Penting:** Karena alasan ukuran file, dataset citra **tidak disertakan** di dalam repositori ini, jadi download datasetnya terlebih dahulu pada kaggle. Link: https://www.kaggle.com/datasets/muratkokludataset/rice-image-dataset. 

### 1. Persiapan Dataset
Unduh "Rice Image Dataset" dan letakkan di dalam *root* folder proyek ini dengan nama folder `Rice_Image_Dataset`. Struktur foldernya wajib seperti ini:

```text
klasifikasi-rice/
├── Rice_Image_Dataset/
│   ├── Arborio/
│   ├── Basmati/
│   ├── Ipsala/
│   ├── Jasmine/
│   └── Karacadag/
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

### 2. Clone Repositori
```bash
git clone [https://github.com/likeazwee/klasifikasi-rice.git](https://github.com/likeazwee/klasifikasi-rice.git)
cd klasifikasi-rice
```

### 3. Setup Environment (Sangat Disarankan)
Buat dan aktifkan *virtual environment* agar *dependency* tidak bentrok:

**Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**Mac/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Jalankan Program
```bash
python app.py
```
