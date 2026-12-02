import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.utils import resample
import argparse
import warnings

warnings.filterwarnings("ignore")

def calculate_auroc_ci(y_true, y_prob, n_bootstraps=1000, alpha=0.05):
    """Calculates the 95% Confidence Interval for AUROC using bootstrapping."""
    bootstrapped_scores = []
    y_true_np = np.array(y_true)
    y_prob_np = np.array(y_prob)
    
    for _ in range(n_bootstraps):
        indices = resample(np.arange(len(y_true_np)), replace=True)
        if len(np.unique(y_true_np[indices])) < 2:
            continue
        score = roc_auc_score(y_true_np[indices], y_prob_np[indices])
        bootstrapped_scores.append(score)
        
    sorted_scores = np.array(bootstrapped_scores)
    sorted_scores.sort()
    lower_bound = sorted_scores[int((alpha/2) * len(sorted_scores))]
    upper_bound = sorted_scores[int((1 - alpha/2) * len(sorted_scores))]
    return lower_bound, upper_bound

def run_ablation(data_path, dataset_name):
    df = pd.read_csv(data_path)
    target = "mbdp"
    
    # Define the feature sets to test
        # Replace the feature_sets dictionary in src/ablation_study.py:
    feature_sets = {
        "Peak ALP alone": ["last_alp"],
        "Birth characteristics alone": ["ga", "bw", "sga", "sex"],
        "Mineral Metabolism alone": ["last_calcium", "last_phosphate", "ca_phos_product"],
        "Comorbidities alone": ["bpd", "nec", "sepsis", "comorbidity_count"],
        "Original 7-feature model": ["ga", "bw", "sga", "sex", "last_alp", "last_phosphate", "cum_pn_days"],
        "No-Labs Model (Clinical only)": [
            "ga", "bw", "sga", "sex", "cum_pn_days", "los_days", "milk_type", 
            "cholestasis", "bpd", "nec", "sepsis", 
            "high_risk_demo", "comorbidity_count", "bw_ga_ratio", "pn_per_kg", "is_breastfed"
        ],
        "Partial No-Labs (Derivatives Only)": [
            "ga", "bw", "sga", "sex", "cum_pn_days", "los_days", "milk_type", 
            "cholestasis", "bpd", "nec", "sepsis", 
            "high_risk_demo", "comorbidity_count", "bw_ga_ratio", "pn_per_kg", "is_breastfed",
            "alp_per_pn_day", "alp_to_phos_ratio", "ca_phos_product"  # <-- The kept derivatives
        ],
        "Full 21-feature model": [
            "ga", "bw", "sga", "sex", 
            "last_alp", "last_phosphate", "cum_pn_days", 
            "last_calcium", "los_days", "cholestasis", "bpd", "nec", "sepsis",
            "alp_per_pn_day", "alp_to_phos_ratio", "high_risk_demo",
            "ca_phos_product", "comorbidity_count", "bw_ga_ratio", "pn_per_kg", "is_breastfed"
        ]
    }
    
    # Ensure all columns exist (protects against missing features in synthetic data)
    available_features = [c for c in df.columns if c != target and c != 'infant_id']
    
    X = df[available_features]
    y = df[target]
    
    # Use the exact same seed and stratify logic for consistency
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n=======================================================")
    print(f"  Ablation Study Results ({dataset_name})")
    print(f"=======================================================\n")
    print("| Model | Predictors | Holdout AUROC (95% CI) |")
    print("| :--- | :--- | :--- |")
    
    for name, features in feature_sets.items():
        # Skip if a feature set isn't available in this dataset
        if not all(f in available_features for f in features):
            print(f"| {name} | {len(features)} | SKIPPED (missing features) |")
            continue
            
        X_tr_sub = X_train[features]
        X_te_sub = X_test[features]
        
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
        clf.fit(X_tr_sub, y_train)
        
        y_prob = clf.predict_proba(X_te_sub)[:, 1]
        
        auroc = roc_auc_score(y_test, y_prob)
        ci_lower, ci_upper = calculate_auroc_ci(y_test, y_prob)
        
        print(f"| {name} | {len(features)} | {auroc:.3f} [{ci_lower:.3f}, {ci_upper:.3f}] |")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ablation study on real or synthetic data.")
    parser.add_argument("--input", type=str, default="data/processed/train.csv", help="Path to dataset")
    parser.add_argument("--name", type=str, default="Real Data", help="Name of dataset for display")
    args = parser.parse_args()
    
    run_ablation(args.input, args.name)