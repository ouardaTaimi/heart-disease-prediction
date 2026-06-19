
# 🫀 Heart Disease Prediction
## Description
Heart disease prediction using Machine Learning (Python, Scikit-learn) with a PHP web interface

## 📊 Dataset
- Source: [Kaggle - Heart Failure Prediction](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction)
- 918 patients, 11 clinical features

## 🤖 Model
- Algorithm: Random Forest Classifier
- Hyperparameter tuning: GridSearchCV (5-fold cross-validation)
- Preprocessing: StandardScaler + LabelEncoder

## 📁 Project Structure
Projet_Prediction/

├── Trainandsave.py          # Train and save the model

├── predict.py               # Inference script (called by PHP)

├── index.php                # Web interface

├── heart.csv                # Dataset

├── model.pkl                # Saved model (generated)

├── scaler.pkl               # Saved scaler (generated)

├── heart_disease_prediction.py  # EDA & exploration

├── confusion_matrix.png     # Model evaluation

├── roc_curve.png            # ROC curve

├── feature_importance.png   # Feature importance

├── correlation_heatmap.png  # Correlation heatmap

└── model_comparison.png     # Models comparison

## ⚙️ Installation

```bash
pip install scikit-learn pandas numpy
```

## 🚀 Quick Start

**Step 1 — Train the model (run this FIRST)**
```bash
python Trainandsave.py
```
Generates `model.pkl` and `scaler.pkl`

> ⚠️ You must run this before launching the app.

**Step 2 — Launch the web app**

Open `index.php` via XAMPP in your browser:
