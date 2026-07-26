# ❤️ Heart Disease Prediction

A machine learning project that predicts the likelihood of heart disease based on clinical parameters like age, cholesterol, blood pressure, and more.

## 📊 Dataset

- **Source:** Heart Disease Dataset (Kaggle)
- **Size:** 918 rows × 12 columns
- **Target:** HeartDisease (0 = No Disease, 1 = Disease)

## ⚙️ How It Works

1. **EDA** — Distribution plots, countplots, heatmap, boxplots, violin plots
2. **Data Cleaning** — Replaced 0 values in Cholesterol and RestingBP with column mean
3. **Preprocessing** — One-Hot Encoding for categorical columns, StandardScaler for numerical
4. **Model Training** — Trained and compared 5 ML classification algorithms
5. **Deployment** — Interactive web app built with Streamlit

## 📈 Model Comparison

| Model | Accuracy | F1 Score |
|-------|----------|----------|
| **Logistic Regression** | **86.96%** 🏆 | 0.8857 |
| KNN | 86.41% | 0.8815 |
| Naive Bayes | 85.33% | 0.8683 |
| SVM | 84.78% | 0.8679 |
| Decision Tree | 77.72% | 0.7960 |

**Deployed Model:** KNN (86.41% accuracy)

## ✨ Features

- Interactive sliders and dropdowns for patient data input
- Real-time heart disease prediction
- Probability score displayed alongside prediction

## 🛠️ Tech Stack

- **Python**
- **Pandas, NumPy** — data manipulation
- **Matplotlib, Seaborn** — visualization
- **Scikit-learn** — ML models, StandardScaler, One-Hot Encoding
- **Joblib** — model serialization
- **Streamlit** — web application

## 🚀 Run Locally

```bash
git clone https://github.com/Lakshyagupta5532/heart-disease-prediction.git
cd heart-disease-prediction
pip install -r requirements.txt
streamlit run app.py
```

## 🧠 What I Learned

- Handling real-world medical data (zero values in Cholesterol/BP)
- Comparing multiple ML models on same dataset
- Saving expected columns separately for consistent One-Hot Encoding at inference time
- Building end-to-end ML pipeline with Streamlit deployment
