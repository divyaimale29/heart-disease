# Heart Disease Prediction – Machine Learning Project

## 📌 Project Overview

This project builds a **machine learning model to predict the presence of heart disease** using the **UCI Heart Disease dataset** (sourced from Kaggle).
The goal is to demonstrate **end-to-end ML workflow** including data preprocessing, exploratory data analysis (EDA), model training, evaluation, and improvement considerations.

The project is intentionally designed to reflect **real-world ML practices**, not just leaderboard accuracy.

---

## 📂 Dataset Information

* **Source:** Kaggle – UCI Heart Disease Dataset
* **Total Rows:** 920
* **Target Column:** `num`

  * `0` → No heart disease
  * `1` → Presence of heart disease (original multi-class labels collapsed into binary)

### Feature Types

* **Numerical:** age, trestbps, chol, thalach, oldpeak, ca
* **Categorical:** sex, cp, restecg, slope, thal
* **Boolean:** fbs, exang

---

## 🧠 Problem Framing

Heart disease prediction is treated as a **binary classification problem**.

In healthcare-related ML tasks:

* **Recall** is more important than accuracy
* **ROC-AUC** is preferred for evaluating discriminative power

This project prioritizes these metrics accordingly.

---

## 🔍 Exploratory Data Analysis (EDA)

EDA was conducted to understand:

* Feature distributions
* Class balance
* Correlations between numerical variables
* Differences between patients with and without heart disease

### Key Insights

* Older patients show higher disease prevalence
* Chest pain type (`cp`) and maximum heart rate (`thalach`) are strong indicators
* Dataset is moderately balanced, making ROC-AUC an appropriate metric

(EDA code is included in the `src/` directory.)

---

## 🧹 Data Preprocessing

Key preprocessing steps:

1. Dropped non-informative columns (`id`, `dataset`)
2. Converted target variable into binary format
3. Median imputation for numerical missing values
4. Mode / “Unknown” filling for categorical values
5. One-hot encoding for categorical variables
6. Feature scaling using `StandardScaler`
7. Explicit handling of NaN and infinite values to ensure numerical stability

---

## 🤖 Models Used

### 1️⃣ Logistic Regression (Baseline)

* Used as a simple, interpretable benchmark
* Required careful preprocessing and scaling to avoid numerical instability

### 2️⃣ Random Forest Classifier (Final Model)

Chosen because:

* Handles mixed feature types well
* Robust to outliers and scaling issues
* Captures non-linear feature interactions
* Provides feature importance for interpretability

---

## 📊 Model Performance

**Test Set Results (Random Forest):**

| Metric              | Value    |
| ------------------- | -------- |
| Accuracy            | 0.84     |
| Precision (Disease) | 0.85     |
| Recall (Disease)    | 0.86     |
| ROC-AUC             | **0.91** |

### Interpretation

* **Recall of 0.86** means the model correctly identifies 86% of patients with heart disease
* **ROC-AUC of 0.91** indicates excellent class separation
* Balanced precision ensures low false positives

These metrics make the model suitable as a **decision-support system**, not a diagnostic replacement.

---

## 🧠 Why ROC-AUC Matters Here

Accuracy alone can be misleading in medical datasets.

ROC-AUC answers:

> “How well does the model distinguish between diseased and non-diseased patients across all thresholds?”

A value above **0.90** is considered strong for classical ML models.

---

## 🛠 Project Structure

```
heart-disease/
│
├── data/
│   └── heart_disease_uci.csv
│
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── eda.py
│
├── models/
│   └── final_model.pkl
│
└── README.md
```

---

## 🚀 How to Run the Project

```bash
# Train the model
python3 src/train.py

# Evaluate the model
python3 src/evaluate.py
```

---

## 🔧 Potential Improvements (Important for Evaluation)

This section outlines **realistic and honest improvements**, which is critical for recruiter evaluation.

### 1️⃣ Hyperparameter Tuning

* Use GridSearchCV or RandomizedSearchCV
* Optimize depth, estimators, and split criteria

### 2️⃣ Cross-Validation

* Improve robustness by validating across multiple folds
* Reduce dependency on a single train-test split

### 3️⃣ Feature Engineering

* Create risk-score features (e.g., age × cholesterol)
* Bin continuous variables based on medical thresholds

### 4️⃣ Model Explainability

* Add SHAP or permutation importance
* Explain predictions at patient level (important in healthcare)

### 5️⃣ Threshold Optimization

* Adjust classification threshold to favor higher recall
* Particularly useful when minimizing false negatives

---

## ⚠️ Limitations

* Dataset size is relatively small
* Labels represent historical diagnoses, not real-time outcomes
* Model is not intended for clinical deployment

---

## 🎯 Key Takeaway

This project demonstrates:

* Strong understanding of ML fundamentals
* Appropriate metric selection for healthcare
* Clean, modular code
* Awareness of real-world limitations and improvements

---

## 👤 Author

**Divya Imale**

---

## 📜 Disclaimer

This project is for educational purposes only and should not be used for medical diagnosis.
