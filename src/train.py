import yaml
import joblib
import pandas as pd
from pathlib import Path
import logging
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

def train_and_save(X, y, features, model_name, out_dir):
    """Helper function to train, evaluate, and save a specific model."""
    log.info(f"\nTraining {model_name} on {len(features)} features...")
    
    X_sub = X[features]
    X_train, X_test, y_train, y_test = train_test_split(
        X_sub, y, test_size=0.2, random_state=42, stratify=y
    )
    
    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    model.fit(X_train, y_train)
    
    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    
    print(f"--> {model_name} ROC-AUC: {auc:.4f}")
    
    # Save the bundle
    bundle = {"model": model, "features": features, "target": "mbdp"}
    joblib.dump(bundle, out_dir / f"{model_name}.joblib")
    
    # Save the threshold (0.5 default)
    joblib.dump(0.5, out_dir / f"{model_name}_threshold.joblib")

def main():
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    df = pd.read_csv(config["data"]["train_path"])
    y = df["mbdp"]
    
    out_dir = Path("models")
    out_dir.mkdir(exist_ok=True)

    full_features = config["feature_columns"]

    # 1. Full Model (All 21 features)
    train_and_save(df, y, full_features, "mbdp_model_full", out_dir)

    # 2. Strict No-Labs Model (Drops raw labs AND their engineered derivatives)
    # This is the true "early warning" model.
    strict_drop = [
        'last_alp', 'last_phosphate', 
        'alp_per_pn_day', 'alp_to_phos_ratio', 'ca_phos_product'
    ]
    strict_nolabs_features = [f for f in full_features if f not in strict_drop]
    train_and_save(df, y, strict_nolabs_features, "mbdp_model_nolabs", out_dir)

    # 3. Partial No-Labs Model (Drops ONLY the raw lab values)
    # Keeps the engineered derivatives (alp_per_pn_day, ca_phos_product, etc.)
    partial_drop = ['last_alp', 'last_phosphate']
    partial_nolabs_features = [f for f in full_features if f not in partial_drop]
    train_and_save(df, y, partial_nolabs_features, "mbdp_model_partial_nolabs", out_dir)

    log.info("\nAll 3 models trained and saved successfully.")

if __name__ == "__main__":
    main()