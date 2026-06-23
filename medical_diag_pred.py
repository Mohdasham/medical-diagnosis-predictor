import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Load Breast Cancer dataset (built-in sklearn)
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['diagnosis'] = data.target  # 0=malignant, 1=benign

print("Breast Cancer Dataset")
print(f"Features: {df.shape[1]-1}")
print(f"Samples: {df.shape[0]}")
print(f"Malignant: {(df['diagnosis']==0).sum()}, Benign: {(df['diagnosis']==1).sum()}")

X = df.drop('diagnosis', axis=1)
y = df['diagnosis']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(probability=True, kernel='rbf', random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
}

print("\n Model Evaluation:")
best_model = None
best_auc = 0

for name, model in models.items():
    model.fit(X_train_s, y_train)
    preds = model.predict(X_test_s)
    proba = model.predict_proba(X_test_s)[:, 1]
    auc = roc_auc_score(y_test, proba)
    cv = cross_val_score(model, X_train_s, y_train, cv=5, scoring='roc_auc').mean()
    acc = (preds == y_test).mean()
    print(f"\n{name}: Acc={acc*100:.1f}%, AUC={auc:.4f}, CV-AUC={cv:.4f}")
    print(classification_report(y_test, preds, target_names=['Malignant', 'Benign']))
    if auc > best_auc:
        best_auc = auc
        best_model = (name, model)

print(f"\n Best Model: {best_model[0]} (AUC={best_auc:.4f})")

#Feature Importance (from RF)
rf = models['Random Forest']
feat_imp = pd.Series(rf.feature_importances_, index=X.columns)
top_features = feat_imp.nlargest(15)
top_features.plot(kind='barh', figsize=(10,6), title='Top 15 Important Features')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=100)

#Confusion Matrix Heatmap
cm = confusion_matrix(y_test, rf.predict(X_test_s))
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Malignant', 'Benign'],
            yticklabels=['Malignant', 'Benign'])
plt.title('Confusion Matrix — Breast Cancer Classifier')
plt.savefig('confusion_matrix.png', dpi=100)
print(" Plots saved!")

# Ethical Disclaimer
print("\n DISCLAIMER: This model is for educational purposes only.")
print("   Never use ML models as a substitute for professional medical diagnosis.")