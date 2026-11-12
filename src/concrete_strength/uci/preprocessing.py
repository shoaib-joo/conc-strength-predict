"""Data cleaning, scaling, and train/test split helpers."""

import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,RobustScaler
from sklearn.model_selection import train_test_split

from concrete_strength.paths import RAW_DIR

UCI_COLUMNS = [
    "cement", "slag", "fly_ash", "water",
    "superplasticizer", "coarse_agg",
    "fine_agg", "age", "strength",
]
UCI_TARGET = "strength"


def load_uci(filepath=RAW_DIR / "uci_concrete_data.csv") -> pd.DataFrame:
    """Load the raw UCI csv, drop missing/duplicate rows and apply the short column names."""
    df = clean_data(pd.read_csv(filepath))
    df.columns = UCI_COLUMNS
    return df


def split_train_val_test(X, y, random_state=42):
    """60/20/20 train/val/test split (same as notebooks/uci/01_PreProcessing)."""
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def add_engineered_features(df: pd.DataFrame, drop_raw=True) -> pd.DataFrame:
    """Yeh's ratio features: water/cement, water/binder and cement/aggregate."""
    df = df.copy()
    df["w_c_ratio"] = round(df["water"] / df["cement"], 2)
    df["w_b_ratio"] = round(df["water"] / (df["cement"] + df["slag"] + df["fly_ash"]), 2)
    df["cement_aggregate_ratio"] = round(df["cement"] / (df["coarse_agg"] + df["fine_agg"]), 2)
    if drop_raw:
        df = df.drop(columns=["water", "cement", "slag", "fly_ash", "coarse_agg", "fine_agg"])
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop missing values and duplicate rows, then reset the index."""
    df = df.dropna()
    df = df.drop_duplicates()

    return df.reset_index(drop=True)

def scale_data(X_train, scaler_type="RobustScaler"):
    """Fit a scaler on X_train and return the scaled dataframe along with the scaler."""
    scaler = RobustScaler() if scaler_type == "RobustScaler" else StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns
    )
    return X_train_scaled, scaler

def load_and_prepare_kfold_data(
    filepath, target, columns=None, test_size=0.2, random_state=42
):
    """Load a CSV, clean it, and return a train/test split for the given target column."""
    df = pd.read_csv(filepath)
    df = clean_data(df)

    if columns is not None:
        df.columns = columns

    X = df.drop(target, axis=1)
    y = df[target]

    return train_test_split(X, y, test_size=test_size, random_state=random_state)
