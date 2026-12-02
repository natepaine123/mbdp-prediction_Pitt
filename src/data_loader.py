"""
Load the MBDP-labelled cohort from 1.xlsx (sheet 'total') and prepare a
training CSV that matches the model's (reduced) schema.

Data comes from the Phosphorus Homeostasis dataset (Mendeley, DOI: 10.17632/6m32bh6rjt.1)
"""
from pathlib import Path
import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

RAW_PATH = Path("data/raw/Mendeley/1.xlsx")
OUT_PATH = Path("data/processed/train.csv")

# Updated Source column -> model name
COLUMN_MAP = {
    "no":           "infant_id",
    "gender":       "sex_raw",       # 1=boy, 2=girl
    "GA":           "ga",
    "bw":           "bw",
    "SGA":          "sga_raw",       # 1=no, 2=yes
    "MBDP":         "mbdp",          # target
    "allday":       "cum_pn_days",
    "ALPmax":       "last_alp",
    "sp":           "last_phosphate",
    "sca":          "last_calcium",  # NEW
    "day":          "los_days",      # NEW
    "milk":         "milk_type",     # NEW
    "cholestasis":  "cholestasis",   # NEW
    "BPD":          "bpd",           # NEW
    "NEC":          "nec",           # NEW
    "sepsis":       "sepsis",        # NEW
}

# Updated KEEP list
KEEP = ["infant_id", "ga", "bw", "sga", "sex", 
        "last_alp", "last_phosphate", "last_calcium", "cum_pn_days", "los_days", "milk_type",
        "cholestasis", "bpd", "nec", "sepsis", "mbdp",
        # Engineered features
        "alp_per_pn_day", "alp_to_phos_ratio", "high_risk_demo",
        "ca_phos_product", "comorbidity_count", "bw_ga_ratio", "pn_per_kg", "is_breastfed"]


def load_and_engineer() -> pd.DataFrame:
    raw = pd.read_excel(RAW_PATH, sheet_name="total")
    log.info("Raw shape: %s", raw.shape)

    df = raw.rename(columns=COLUMN_MAP)

    # 1. Basic Encodings
    df["sex"] = df["sex_raw"].map({1: 0, 2: 1})      # boy=0, girl=1
    df["sga"] = df["sga_raw"].map({1: 0, 2: 1})      # no=0, yes=1
    df["is_breastfed"] = (df["milk_type"] == 1).astype(int) # 1 if breast, 0 if formula/mixed

    # 2. Engineered Features (from previous step)
    df["alp_per_pn_day"] = df["last_alp"] / (df["cum_pn_days"] + 1)
    df["alp_to_phos_ratio"] = df["last_alp"] / (df["last_phosphate"] + 0.1)
    df["high_risk_demo"] = ((df["ga"] < 28) & (df["sga"] == 1)).astype(int)

    # 3. NEW Engineered Features
    # Calcium-Phosphorus Product (Clinical marker for bone mineralization)
    df["ca_phos_product"] = df["last_calcium"] * df["last_phosphate"]
    
    # Comorbidity Count (Sum of major illnesses)
    df["comorbidity_count"] = df["bpd"] + df["nec"] + df["sepsis"]
    
    # Birth Weight to GA Ratio
    df["bw_ga_ratio"] = df["bw"] / df["ga"]
    
    # PN exposure normalized by weight (in kg)
    df["pn_per_kg"] = df["cum_pn_days"] / (df["bw"] / 1000)

    # Select columns
    df = df[KEEP].copy()

    # Drop missing target
    before = len(df)
    df = df.dropna(subset=["mbdp"])
    df["mbdp"] = df["mbdp"].astype(int)
    log.info("Dropped %d rows missing MBDP; %d remain", before - len(df), len(df))

    log.info("Class balance: %s", df["mbdp"].value_counts().to_dict())
    log.info("Final shape: %s", df.shape)
    return df


if __name__ == "__main__":
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = load_and_engineer()
    df.to_csv(OUT_PATH, index=False)
    log.info("Wrote %s", OUT_PATH)