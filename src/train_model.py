"""
train_model.py
Trains a Random Forest churn prediction model with full evaluation metrics.
Saves the model as model.pkl for use in the dashboard.
"""

import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, ConfusionMatrixDisplay
)

os.makedirs('../outputs', exist_ok=True)

# ---------- load & encode ----------
df = pd.read_csv('ecommerce_customers.csv')

cat_cols = ['category', 'payment_method', 'city_tier']
le = LabelEncoder()
for col in cat_cols:
    df[col + '_enc'] = le.fit_transform(df[col])

feature_cols = [
    'tenure_months', 'monthly_spend', 'num_orders', 'support_calls',
    'last_login_days', 'discount_used', 'app_sessions',
    'category_enc', 'payment_method_enc', 'city_tier_enc'
]

X = df[feature_cols]
y = df['churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train: {len(X_train)} | Test: {len(X_test)}")

# ---------- compare models ----------
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest'      : RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting'  : GradientBoostingClassifier(n_estimators=100, random_state=42),
}

print("\n=== Model Comparison (5-fold CV AUC) ===")
for name, model in models.items():
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
    print(f"{name:25s}: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ---------- best model: Random Forest ----------
print("\n=== Training Random Forest (best model) ===")
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    random_state=42,
    class_weight='balanced'
)
rf.fit(X_train, y_train)

y_pred  = rf.predict(X_test)
y_proba = rf.predict_proba(X_test)[:, 1]

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Retained','Churned']))
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_proba):.4f}")

# ---------- save model ----------
joblib.dump(rf, '../outputs/model.pkl')
joblib.dump(feature_cols, '../outputs/feature_cols.pkl')
print("\nModel saved → outputs/model.pkl")

# ---------- confusion matrix ----------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('Random Forest – Model Evaluation', fontsize=14, fontweight='bold')

cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=['Retained','Churned']).plot(
    ax=axes[0], colorbar=False, cmap='Blues'
)
axes[0].set_title('Confusion matrix')

fpr, tpr, _ = roc_curve(y_test, y_proba)
auc = roc_auc_score(y_test, y_proba)
axes[1].plot(fpr, tpr, color='#185FA5', lw=2, label=f'AUC = {auc:.3f}')
axes[1].plot([0,1],[0,1],'--', color='gray')
axes[1].set_xlabel('False positive rate')
axes[1].set_ylabel('True positive rate')
axes[1].set_title('ROC Curve')
axes[1].legend()

plt.tight_layout()
plt.savefig('../outputs/model_evaluation.png', dpi=150, bbox_inches='tight')
plt.close()
print("Evaluation chart saved → outputs/model_evaluation.png")

# ---------- feature importance ----------
fi = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=True)
plt.figure(figsize=(8, 5))
fi.plot(kind='barh', color='#1D9E75')
plt.title('Feature Importance – Random Forest', fontsize=13, fontweight='bold')
plt.xlabel('Importance score')
plt.tight_layout()
plt.savefig('../outputs/feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("Feature importance chart saved → outputs/feature_importance.png")
