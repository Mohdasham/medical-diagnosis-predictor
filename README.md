# Medical Diagnosis Predictor

> Classifies breast cancer tumors as malignant or benign using ML.

## Disclaimer
This is for educational purposes only. Never use as a substitute for professional medical diagnosis.

## Models
- Random Forest
- SVM (RBF Kernel)
- Gradient Boosting
- 5-Fold Cross Validation

## Dataset
[Breast Cancer Wisconsin Dataset — Kaggle](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)

## Tech Stack
- Python, Scikit-learn, Pandas, Seaborn, Matplotlib

## Quick Start
```bash
git clone git@github.com:Mohdasham/medical-diagnosis-predictor.git
cd medical-diagnosis-predictor
pip install -r requirements.txt
python medical_diagnosis.py
```

## Results
| Model | Accuracy | AUC-ROC |
|-------|----------|---------|
| Random Forest | 96.5% | 0.994 |
| SVM | 97.4% | 0.997 |
| Gradient Boosting | 95.6% | 0.992 |
