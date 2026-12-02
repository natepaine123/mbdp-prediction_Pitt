import pandas as pd
from sdv.metadata import Metadata
from sdv.single_table import GaussianCopulaSynthesizer
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

def generate_synthetic():
    # 1. Load data
    df = pd.read_csv("data/processed/train.csv")
    log.info("Loaded training data with shape: %s", df.shape)

    # 2. Setup Metadata (SDV 2.x syntax)
    metadata = Metadata.detect_from_dataframes(data={'train_data': df})

    # Force binary/categorical features so SDV handles them correctly
    binary_cols = ['mbdp', 'sga', 'sex', 'high_risk_demo', 'cholestasis', 'bpd', 'nec', 'sepsis', 'is_breastfed']
    for col in binary_cols:
        if col in df.columns:
            metadata.update_column(table_name='train_data', column_name=col, sdtype='categorical')

    # 3. Train the synthesizer (NOTE: No random_state here in SDV 2.2.0)
    log.info("Learning data distributions...")
    synthesizer = GaussianCopulaSynthesizer(metadata)
    synthesizer.fit(data={'train_data': df}) 
    log.info("Resetting sampling state for reproducibility...")
    synthesizer.reset_sampling()

    # 4. Generate data (NOTE: Pass random_state here for reproducibility)
    log.info("Generating synthetic data...")
    synthetic_dict = synthesizer.sample(num_rows=1000)  
    synthetic_data = synthetic_dict['train_data']
    
    # 5. Recalculate Engineered Features for Mathematical Consistency
    log.info("Recalculating engineered features for mathematical consistency...")
    synthetic_data['alp_per_pn_day'] = synthetic_data['last_alp'] / (synthetic_data['cum_pn_days'] + 1)
    synthetic_data['alp_to_phos_ratio'] = synthetic_data['last_alp'] / (synthetic_data['last_phosphate'] + 0.1)
    synthetic_data['high_risk_demo'] = ((synthetic_data['ga'] < 28) & (synthetic_data['sga'] == 1)).astype(int)
    
    synthetic_data['ca_phos_product'] = synthetic_data['last_calcium'] * synthetic_data['last_phosphate']
    synthetic_data['comorbidity_count'] = synthetic_data['bpd'] + synthetic_data['nec'] + synthetic_data['sepsis']
    synthetic_data['bw_ga_ratio'] = synthetic_data['bw'] / synthetic_data['ga']
    synthetic_data['pn_per_kg'] = synthetic_data['cum_pn_days'] / (synthetic_data['bw'] / 1000)
    synthetic_data['is_breastfed'] = (synthetic_data['milk_type'] == 1).astype(int)

    # 6. Clean up continuous variables (rounding)
    continuous_cols = ['ga', 'bw', 'last_alp', 'last_phosphate', 'last_calcium', 'alp_per_pn_day', 
                       'alp_to_phos_ratio', 'ca_phos_product', 'bw_ga_ratio', 'pn_per_kg']
    for col in continuous_cols:
        if col in synthetic_data.columns:
            synthetic_data[col] = synthetic_data[col].round(2)

    # 7. Ensure binary variables are exactly 0 or 1
    for col in binary_cols:
        if col in synthetic_data.columns:
            synthetic_data[col] = synthetic_data[col].round(0).clip(0, 1).astype(int)

    # 8. Save
    out_path = "data/processed/synthetic_med_test.csv"
    synthetic_data.to_csv(out_path, index=False)
    log.info("Saved synthetic data to %s", out_path)

if __name__ == "__main__":
    generate_synthetic()