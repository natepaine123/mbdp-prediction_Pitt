import pandas as pd
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix

# Load the predictions we just made
df = pd.read_csv("data/processed/synthetic_predictions.csv")

# The true labels are in 'mbdp', the model's guesses are in 'mbdp_flag'
y_true = df['mbdp']
y_pred = df['mbdp_flag']
y_prob = df['mbdp_risk_prob']

print("=== Synthetic Data Evaluation ===")
print(f"Total Synthetic Patients: {len(df)}")
print(f"Actual MBDP cases: {y_true.sum()}")
print(f"Model Flagged as High Risk: {y_pred.sum()}")

print("\nROC-AUC Score:")
print(f"{roc_auc_score(y_true, y_prob):.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=["No MBDP", "Healthy"], zero_division=0))