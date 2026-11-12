import pandas as pd
import pytest

from concrete_strength.paths import PROCESSED_DIR
from concrete_strength.pipelines.prepare import UHPC_DATASET_FILE
from concrete_strength.registry import load_bundle

UCI_MIX = {
    "cement": 540, "slag": 0, "fly_ash": 0, "water": 162, "superplasticizer": 2.5,
    "coarse_agg": 1040, "fine_agg": 676, "age": 28,
}


def test_uci_model_quality(uci_bundle):
    card = uci_bundle.card
    assert card["metrics"]["test"]["R2"] > 0.80
    assert card["metrics"]["test"]["RMSE"] < 8.0
    assert 0.80 <= card["conformal"]["test_coverage"] <= 1.0


def test_uhpc_model_quality(uhpc_bundle):
    metrics = uhpc_bundle.card["metrics"]
    assert metrics["test"]["R2"] > 0.75
    # Generalising to an unseen publication is a harder problem and must be reported.
    assert metrics["unseen_publication_test"]["R2"] < metrics["test"]["R2"]


def test_saved_model_round_trips(uci_bundle, models_dir):
    loaded = load_bundle("uci", models_dir)
    assert loaded.card == uci_bundle.card
    assert loaded.predict([UCI_MIX]).equals(uci_bundle.predict([UCI_MIX]))


def test_prediction_has_interval_and_follows_age(uci_bundle):
    young, old = uci_bundle.predict([{**UCI_MIX, "age": 3}, {**UCI_MIX, "age": 28}]).itertuples()
    assert old.lower <= old.prediction <= old.upper
    assert old.prediction > young.prediction  # concrete gains strength as it cures


def test_input_validation(uci_bundle):
    with pytest.raises(ValueError, match="Missing required feature: 'age'"):
        uci_bundle.predict([{k: v for k, v in UCI_MIX.items() if k != "age"}])
    with pytest.raises(ValueError, match="Unknown feature"):
        uci_bundle.predict([{**UCI_MIX, "sugar": 1}])
    with pytest.raises(ValueError, match="must be numeric"):
        uci_bundle.predict([{**UCI_MIX, "water": "lots"}])


def test_uhpc_predicts_with_missing_and_unseen_values(uhpc_bundle):
    row = pd.read_csv(PROCESSED_DIR / "uhpc" / UHPC_DATASET_FILE).iloc[0]
    mix = row.drop(["cs_28d", "paper_reference"]).to_dict()
    full = uhpc_bundle.predict([mix]).prediction[0]
    assert 50 < full < 300

    partial = {**mix, "cement_type": "never seen before"}
    del partial["sand_max_size"], partial["curing_method"]
    assert 50 < uhpc_bundle.predict([partial]).prediction[0] < 300
