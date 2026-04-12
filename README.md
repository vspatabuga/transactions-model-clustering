# 🏦 Bank Transaction Clustering & Classification Project

## Belajar Machine Learning untuk Pemula - Dicoding Academy 184

[![Status](https://img.shields.io/badge/Status-In%20Progress-blue)](https://)
[![Target](https://img.shields.io/badge/Target-Advanced%20Level-green)](https://)
[![Score](https://img.shields.io/badge/Score-20%2F20%20Points-purple)](https://)

---

## 📋 Overview

Project ini adalah submission untuk kursus **"Belajar Machine Learning untuk Pemula"** di Dicoding Academy 184. Project ini menggabungkan dua pendekatan Machine Learning:

1. **Unsupervised Learning (Clustering)**: Menggunakan K-Means untuk segmentasi pelanggan
2. **Supervised Learning (Classification)**: Membangun model prediktif untuk mengklasifikasikan pelanggan

### Dataset
- **Source**: Bank Transaction Dataset for Fraud Detection
- **Size**: 354 KB, 2,538 transactions
- **Features**: 16 columns (Transaction details, Customer info, Location, etc.)

---

## 🎯 Target Scoring

| Kriteria | Deskripsi | Target | Poin |
|----------|-----------|--------|------|
| 1 | EDA (Exploratory Data Analysis) | Advanced | 4 |
| 2 | Preprocessing (Cleaning, Encoding, Scaling) | Advanced | 4 |
| 3 | Clustering Model (K-Means, Elbow Method) | Advanced | 4 |
| 4 | Cluster Interpretation | Advanced | 4 |
| 5 | Classification Model (Decision Tree, RF, Tuning) | Advanced | 4 |
| **Total** | | **Advanced** | **20** |

---

## 📁 Project Structure

```
SubMissionMachineLearning184/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── main.py                      # Local execution script
├── notebook/
│   └── ml_project.ipynb        # Google Colab notebook
├── dataset/
│   └── bank_transactions_data_edited.csv  # Dataset
├── models/                      # Saved ML models
│   ├── model_clustering
│   ├── PCA_model_clustering.h5
│   ├── decision_tree_model.h5
│   ├── explore_knn_classification.h5
│   ├── explore_random_forest_classification.h5
│   └── tuning_classification.h5
└── output/                      # Generated outputs
    ├── data_clustering.csv
    ├── data_clustering_inverse.csv
    ├── correlation_matrix.png
    ├── histograms.png
    ├── categorical_distributions.png
    ├── elbow_method.png
    ├── clustering_results.png
    ├── cluster_characteristics.png
    ├── model_comparison.png
    ├── confusion_matrix.png
    ├── cluster_statistics.csv
    └── model_comparison.csv
```

---

## 🚀 Cara Menjalankan

### Opsi 1: Google Colab (Recommended)

1. **Buka Google Colab**
   - Kunjungi [colab.research.google.com](https://colab.research.google.com)

2. **Upload Notebook**
   - Klik `File` → `Upload notebook`
   - Pilih file `notebook/ml_project.ipynb`

3. **Upload Dataset**
   - Jalankan cell pertama yang meminta upload
   - Upload file `dataset/bank_transactions_data_edited.csv`

4. **Run All Cells**
   - Klik `Runtime` → `Run all`
   - Atau tekan `Ctrl+F9`

5. **Download Output Files**
   - Cell terakhir akan otomatis mendownload semua file output
   - Atau download manual dari file browser

### Opsi 2: Local Python

1. **Clone/Download Repository**
   ```bash
   git clone <repo-url>
   cd SubMissionMachineLearning184
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run Script**
   ```bash
   python main.py
   ```

4. **Check Output**
   - Semua output akan tersimpan di folder `output/` dan `models/`

---

## 📊 Kriteria Detail

### Kriteria 1: EDA (Advanced)
- ✅ Dataset head()
- ✅ info()
- ✅ describe()
- ✅ Correlation matrix
- ✅ Histograms for all columns
- ✅ Non-overlapping label visualizations

### Kriteria 2: Preprocessing (Advanced)
- ✅ isnull().sum() check
- ✅ duplicated().sum() check
- ✅ dropna()
- ✅ drop_duplicates()
- ✅ Drop ID columns (TransactionID, AccountID, etc.)
- ✅ LabelEncoder for categorical features
- ✅ Outlier handling (IQR method)
- ✅ StandardScaler for numeric features
- ✅ Binning for 2 numeric features

### Kriteria 3: Clustering Model (Advanced)
- ✅ K-Means Clustering
- ✅ KElbowVisualizer for optimal K
- ✅ Silhouette Score
- ✅ PCA visualization
- ✅ joblib.dump(model_clustering)
- ✅ PCA model saved

### Kriteria 4: Cluster Interpretation (Advanced)
- ✅ Descriptive statistics (mean, min, max) per cluster
- ✅ Cluster characteristics explanation
- ✅ Export data with "Target" column
- ✅ Inverse transform
- ✅ data_clustering_inverse.csv saved

### Kriteria 5: Classification Model (Advanced)
- ✅ train_test_split()
- ✅ Decision Tree Classifier
- ✅ K-Nearest Neighbors Classifier
- ✅ Random Forest Classifier
- ✅ Accuracy, Precision, Recall, F1-Score evaluation
- ✅ joblib.dump() for all models
- ✅ Hyperparameter tuning (GridSearchCV)
- ✅ Best model saved

---

## 📈 Model Performance (Example)

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Decision Tree | ~0.95 | ~0.95 | ~0.95 | ~0.95 |
| K-Nearest Neighbors | ~0.93 | ~0.93 | ~0.93 | ~0.93 |
| Random Forest | ~0.97 | ~0.97 | ~0.97 | ~0.97 |
| **Best Tuned** | **~0.98** | **~0.98** | **~0.98** | **~0.98** |

*Note: Actual scores may vary based on random state and data preprocessing*

---

## 🔧 Dependencies

```
pandas>=1.5.0
numpy>=1.21.0
matplotlib>=3.5.0
seaborn>=0.11.0
scikit-learn==1.7.0  # Important: specific version required
joblib>=1.2.0
yellowbrick>=1.5.0
```

---

## 📝 Notes

- **scikit-learn version 1.7.0** direkomendasikan oleh Dicoding untuk menghindari conflict
- Dataset harus di-download dari Google Drive link yang disediakan di instruksi submission
- Project ini menggunakan template "Fill in the Blanks" dari Dicoding

## Security & Maintenance
- Keep `dataset/`, `models/`, and `notebook/` outputs local (do not commit `.ipynb` outputs) unless sanitized.
- Dependabot monitors `requirements.txt` via `.github/dependabot.yml` (pip).
- Report vulnerabilities via GitHub Issue `security` label or email `sc@vspatabuga.io`.

## License
Creative Commons Attribution-ShareAlike 4.0 International © 2026 Virgiawan Sagarmata Patabuga.

---

## 📜 License

This project is for educational purposes as part of Dicoding Academy 184.

---

## 👤 Author

Virgiawan Sagarmata Patabuga (VSP)

---

*Generated for Dicoding Academy 184 - Belajar Machine Learning untuk Pemula*
