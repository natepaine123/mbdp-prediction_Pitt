import yaml
import joblib
import pandas as pd
import argparse
import os
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

def load_model_and_threshold(config):
    model_path = "models/mbdp_model.joblib"
    threshold_path = "models/threshold.joblib"
    
    bundle = joblib.load(model_path)
    model = bundle["model"]
    features = bundle["features"]
    
    if os.path.exists(threshold_path):
        threshold = joblib.load(threshold_path)
    else:
        log.warning("Threshold file not found. Defaulting to 0.5.")
        threshold = 0.5
        
    return model, features, threshold

def main():
    parser = argparse.ArgumentParser(description="Predict MBDP risk for new data.")
    parser.add_argument("--input", type=str, required=True, help="Path to input CSV file with features.")
    parser.add_argument("--output", type=str, default="predictions.csv", help="Path to output CSV file.")
    parser.add_argument("--model", type=str, default="mbdp_model_full", 
                        choices=["mbdp_model_full", "mbdp_model_nolabs", "mbdp_model_partial_nolabs"],
                        help="Which model to use for prediction.")
    args = parser.parse_args()

    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    model, features, threshold = load_model_and_threshold(config)

    log.info(f"Loading data from {args.input}...")
    input_df = pd.read_csv(args.input)
    
    # 1. Grab just the features for the model to make predictions
    X = input_df[features]
    
    # 2. Predict probabilities and flags
    proba = model.predict_proba(X)[:, 1]
    flag = (proba >= threshold).astype(int)
    
    # 3. Create the output by copying the ORIGINAL input_df, 
    # so we keep the true 'mbdp' labels if they are present!
    result = input_df.copy()
    result['mbdp_risk_prob'] = proba
    result['mbdp_flag'] = flag
    
    result.to_csv(args.output, index=False)
    
    print("\n" + "="*40)
    print(f"Predictions saved to {args.output}")
    print(f"Flagged {result['mbdp_flag'].sum()} out of {len(result)} patients.")
    print("="*40 + "\n")

if __name__ == "__main__":
    main()