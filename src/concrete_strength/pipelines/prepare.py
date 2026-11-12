"""Stage 1 - raw csv files -> processed, model-ready datasets under data/processed/."""

from concrete_strength.paths import PROCESSED_DIR, load_config
from concrete_strength.uci.preprocessing import (
    UCI_TARGET,
    add_engineered_features,
    load_uci,
    split_train_val_test,
)
from concrete_strength.uhpc.cleaning import clean_uhpc
from concrete_strength.uhpc.recoding import build_modeling_dataset

UHPC_DATASET_FILE = "semantic_recoding_features_50_with_publications.csv"


def prepare_uci(out_dir=PROCESSED_DIR / "uci"):
    """Clean the UCI data, write the 60/20/20 splits and the engineered-feature table."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_uci(load_config("uci")["filepath"])

    X, y = df.drop(columns=UCI_TARGET), df[UCI_TARGET]
    splits = split_train_val_test(X, y)
    names = ["X_train", "X_val", "X_test", "y_train", "y_val", "y_test"]
    for name, part in zip(names, splits):
        part.to_csv(out_dir / f"{name}.csv", index=False)

    add_engineered_features(df).to_csv(out_dir / "engineered_features.csv", index=False)
    print(f"[uci] {len(df)} rows -> {out_dir}")
    return df


def prepare_uhpc(out_dir=PROCESSED_DIR / "uhpc"):
    """Clean the raw UHPC sheet and build the semantically recoded modelling dataset."""
    out_dir.mkdir(parents=True, exist_ok=True)
    config = load_config("uhpc")

    cleaned = clean_uhpc(config, keep_publication=True)
    cleaned.drop(columns="paper_reference").to_csv(out_dir / "initial_cleaned.csv")

    dataset = build_modeling_dataset(cleaned, config["amount_type_twins"], threshold_pct=0.5)
    dataset.to_csv(out_dir / UHPC_DATASET_FILE, index=False)
    print(f"[uhpc] {dataset.shape[0]} rows x {dataset.shape[1]} columns -> {out_dir / UHPC_DATASET_FILE}")
    return dataset


PREPARE = {"uci": prepare_uci, "uhpc": prepare_uhpc}
