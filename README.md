# PRCP-1002: End-to-End Handwritten Digits Recognition (MNIST)

**Project ID:** `PRCP-1002-HandwrittenDigits`  
**Domain:** Computer Vision, Optical Character Recognition (OCR) & Pattern Classification  
**Dataset:** MNIST (`70,000` grayscale images, `28 x 28` pixels = `784` features, `10` classes `0–9`)  
**Tech Stack:** Python, NumPy, Pandas, SciPy, Matplotlib, Seaborn, Scikit-Learn, TensorFlow / Keras

---

## 1. Project Overview
Automated handwritten digit recognition powers real-world OCR workflows including bank check processing, postal ZIP/PIN sorting, and automated form digitization. This project delivers a complete, zero-leakage end-to-end computer vision and machine learning benchmark comparing **8 classical & MLP pipelines** against a **2D Convolutional Neural Network (CNN)** on the MNIST dataset.

---

## 2. Dataset & Key EDA Findings
* **Splits & Dimensions:** `60,000` training images (`54,000` train + `6,000` validation) and `10,000` untouched holdout test images, each `28 x 28` grayscale (`0–255`).
* **Data Integrity:** `0` NaN/Inf values, `0` blank images, `0` exact duplicates within partitions, and all `10` classes verified.
* **Extreme Sparsity:** **`80.88%`** of training pixels are exact background zeros (`19.12%` active ink pixels; mean intensity `33.32`, std `78.57`).
* **Class Balance:** Well-balanced across digits `0–9` with a max-to-min imbalance ratio of **`1.244`** (Digit `1`: `6,742` / `11.24%`; Digit `5`: `5,421` / `9.04%`), requiring no synthetic oversampling.
* **Visual & Statistical Diagnostics:** Includes `10 x 8` digit sample gallery, class-wise mean prototypes & standard deviation heatmaps, prototype cosine similarity (identifying `4 vs. 9`, `3 vs. 5`, `3 vs. 8`, and `7 vs. 9` as highest-overlap pairs), PCA cumulative variance (`95%` variance retained in ~`154` components), 2D `t-SNE` projection, and FDR-corrected Kruskal-Wallis H-tests with Epsilon-Squared effect sizes.

---

## 3. Preprocessing & Modeling Architecture

### Zero-Leakage Preprocessing (`sklearn.pipeline.Pipeline`)
1. **Custom `MNISTFeatureEngineer` (`BaseEstimator, TransformerMixin`):** Scales `[0, 255]` pixels to `[0.0, 1.0]` and appends **8 morphological/spatial features** (active ink ratio, mean intensity, horizontal/vertical center of mass, left-right & top-bottom asymmetry, and quadrant ink ratios).
2. **Fold-Safe Scaling & Compression:** Applies `StandardScaler()` and `PCA(n_components=0.95)` strictly inside cross-validation folds for linear, kernel, distance, and MLP models.

### Models Benchmarked
* **Classical & Neural Tabular Pipelines (8 Families + Tuning):** Multinomial Logistic Regression, Decision Tree, Random Forest, Extra Trees, K-Nearest Neighbors (`GridSearchCV` tuned), Linear SVM, RBF SVM (`GridSearchCV` tuned), and MLP Neural Network (`256-128`, ReLU + Adam + Early Stopping).
* **Deep Learning Computer Vision Model:** 2D Convolutional Neural Network (`Conv2D(32) x2` → `BatchNorm` → `MaxPool` → `Dropout(0.20)` → `Conv2D(64) x2` → `BatchNorm` → `MaxPool` → `Dropout(0.25)` → `Dense(128)` → `Dropout(0.40)` → `Softmax(10)`) with `EarlyStopping` and `ReduceLROnPlateau`.

---

## 4. Evaluation Metrics & Production Recommendation
All models are evaluated once on the untouched `10,000`-image holdout test set using **Accuracy (with 95% Bootstrap CI)**, **Macro Precision/Recall/F1**, **One-vs-Rest ROC-AUC**, **Multi-Class Log-Loss**, **Multi-Class Brier Calibration Score**, **Confidence Reliability Diagram**, **10 x 10 Confusion Matrix**, **Hardest Misclassified Digits Gallery**, and **Inference Latency (`ms` per 1,000 images)**.

* **Primary Production Model:** **2D Convolutional Neural Network (CNN)** — preserves 2D spatial stroke locality for highest accuracy, lowest log-loss/Brier score, and fast batched inference.
* **Lightweight CPU-Only Alternative:** **Tuned SVM (RBF Kernel)** with `PCA(95%)` + morphological features — strong accuracy without deep learning runtime dependencies.
* **Inference Guardrails:** Includes `predict_handwritten_digit()` with shape/range validation, automatic white-background polarity inversion (`1.0 - img`), and a `<85%` confidence human-review flag.

---

## 5. Repository Structure & How to Run

```text
PRCP-1002-HandwrittenDigits/
├── PRCP-1002-HandwrittenDigits-Final.ipynb   # Complete EDA, Modeling & Evaluation Notebook
├── README.md                                 # Project Documentation
└── Data/                                     # Optional local CSV / IDX / NPZ archive (auto-fallback to Keras/OpenML)

Setup & Execution
Bash
pip install numpy pandas scipy matplotlib seaborn scikit-learn tensorflow jupyter
Open PRCP-1002-HandwrittenDigits-Final.ipynb in Jupyter Notebook, JupyterLab, or VS Code and run Kernel → Restart & Run All (RANDOM_STATE = 42 ensures full reproducibility).
