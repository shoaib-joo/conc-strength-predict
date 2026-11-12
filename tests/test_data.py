import numpy as np
import pandas as pd

from concrete_strength.paths import PROCESSED_DIR, load_config
from concrete_strength.pipelines.prepare import UHPC_DATASET_FILE, prepare_uci, prepare_uhpc
from concrete_strength.uci.preprocessing import UCI_COLUMNS, add_engineered_features, load_uci
from concrete_strength.uhpc.cleaning import categorize_curing, categorize_fiber
from concrete_strength.uhpc.recoding import recode_semantic_missingness


def test_load_uci_is_clean():
    df = load_uci()
    assert list(df.columns) == UCI_COLUMNS
    assert not df.isna().any().any()
    assert not df.duplicated().any()


def test_engineered_features():
    df = pd.DataFrame([{
        "cement": 400.0, "slag": 50.0, "fly_ash": 50.0, "water": 200.0,
        "superplasticizer": 2.0, "coarse_agg": 1000.0, "fine_agg": 600.0,
        "age": 28, "strength": 40.0,
    }])
    out = add_engineered_features(df).iloc[0]
    assert out["w_c_ratio"] == 0.5
    assert out["w_b_ratio"] == 0.4
    assert out["cement_aggregate_ratio"] == 0.25
    assert "water" not in out.index


def test_prepare_uci_writes_splits(tmp_path):
    df = prepare_uci(out_dir=tmp_path)
    sizes = [len(pd.read_csv(tmp_path / f"X_{s}.csv")) for s in ("train", "val", "test")]
    assert sum(sizes) == len(df)
    assert sizes[0] > sizes[1] == sizes[2]


def test_semantic_recoding_distinguishes_unused_from_unknown():
    df = pd.DataFrame({
        "fly_ash": [100.0, 0.0, np.nan, 80.0],
        "fly_ash_type": [np.nan, np.nan, np.nan, "class F"],
    }).astype({"fly_ash_type": object})
    out = recode_semantic_missingness(df, "fly_ash", "fly_ash_type")
    assert out["fly_ash_type"].tolist() == [
        "unknown_type", "not_applicable", "not_applicable", "class F"
    ]
    assert out["fly_ash"].tolist() == [100.0, 0.0, 0.0, 80.0]


def test_free_text_categories_are_standardised():
    assert categorize_fiber("hooked-end steel fibre") == "Hooked Steel Fiber"
    assert categorize_fiber(" PVA ") == "PVA Fiber"
    assert categorize_curing("Steam curing at 90C") == "Steam Curing"
    assert categorize_curing("warm water bath") == "Hot Water Curing"


def test_prepare_uhpc_reproduces_committed_dataset(tmp_path):
    """The pipeline must rebuild exactly the dataset the notebooks were run on."""
    prepare_uhpc(out_dir=tmp_path)
    rebuilt = pd.read_csv(tmp_path / UHPC_DATASET_FILE)
    committed = pd.read_csv(PROCESSED_DIR / "uhpc" / UHPC_DATASET_FILE)
    pd.testing.assert_frame_equal(rebuilt, committed)


def test_config_paths_resolve_to_existing_files():
    for name in ("uci", "uhpc"):
        assert pd.read_csv(load_config(name)["filepath"], encoding="latin-1", nrows=2) is not None
