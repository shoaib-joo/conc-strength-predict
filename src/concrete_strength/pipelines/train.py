"""Stage 2 - train KNN / SVR / NuSVR, select one, calibrate intervals, save the model.

For each dataset the three candidates are compared by cross-validated RMSE on the
training split only. The winner is refit on the training split, the validation split
calibrates the 90% split-conformal interval, and the test split is touched once for
the reported metrics.
"""

from datetime import datetime, timezone

import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR, NuSVR

from concrete_strength.paths import MODELS_DIR, PROCESSED_DIR, load_best_params, load_config
from concrete_strength.pipelines.prepare import UHPC_DATASET_FILE, prepare_uhpc
from concrete_strength.registry import ModelBundle, feature_schema, save_bundle
from concrete_strength.uci.preprocessing import UCI_TARGET, load_uci, split_train_val_test
from concrete_strength.uhpc.modeling import (
    create_preprocessor,
    evaluate_model,
    identify_column_types,
    prepare_data,
)
from concrete_strength.uhpc.uncertainty import conformal_quantile, prepare_data_group

MODEL_CLASSES = {"knn": KNeighborsRegressor, "svr": SVR, "nusvr": NuSVR}
COVERAGE = 0.90
SEED = 42


def _metrics(pipeline, X, y):
    return {k: float(v) for k, v in evaluate_model(y, pipeline.predict(X)).items()}


def _finalize(dataset, target, name, pipeline, params, leaderboard, splits, extra_metrics=None):
    """Fit the selected pipeline, calibrate the interval and assemble the model card."""
    X_train, X_val, X_test, y_train, y_val, y_test = splits
    pipeline.fit(X_train, y_train)
    q = conformal_quantile(pipeline, X_val, y_val, alpha=COVERAGE)

    pred_test = pipeline.predict(X_test)
    covered = ((y_test >= pred_test - q) & (y_test <= pred_test + q)).mean()

    card = {
        "dataset": dataset,
        "target": target,
        "unit": "MPa",
        "model": name,
        "params": params,
        "selection": {"criterion": "cross-validated RMSE on the training split",
                      "leaderboard": leaderboard},
        "metrics": {
            "train": _metrics(pipeline, X_train, y_train),
            "validation": _metrics(pipeline, X_val, y_val),
            "test": _metrics(pipeline, X_test, y_test),
            **(extra_metrics or {}),
        },
        "conformal": {"coverage_target": COVERAGE, "quantile": q,
                      "test_coverage": float(covered)},
        "features": feature_schema(X_train, required=(dataset == "uci")),
        "n_rows": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
    }
    return ModelBundle(pipeline, card)


def _report(bundle):
    card = bundle.card
    test = card["metrics"]["test"]
    print(pd.DataFrame(card["selection"]["leaderboard"]).to_string(index=False))
    print(f"[{card['dataset']}] selected {card['model']}: test RMSE {test['RMSE']:.2f} MPa, "
          f"R2 {test['R2']:.3f}, 90% interval +/-{card['conformal']['quantile']:.1f} MPa "
          f"(test coverage {card['conformal']['test_coverage']:.1%})")


def _uci_grids(config):
    knn = config["knn"]["grid"]
    return {
        "knn": {
            "model__n_neighbors": list(range(knn["k_range"]["start"], knn["k_range"]["stop"])),
            "model__weights": knn["weights"],
            "model__p": knn["p"],
        },
        "svr": {"model__C": config["svr"]["grid"]["C"],
                "model__epsilon": config["svr"]["grid"]["epsilon"]},
        "nusvr": {"model__C": config["nusvr"]["grid"]["C"],
                  "model__nu": config["nusvr"]["grid"]["nu"]},
    }


def train_uci(models_dir=MODELS_DIR, candidates=tuple(MODEL_CLASSES)):
    """Grid-search each candidate on the raw 8 mix features of the UCI dataset."""
    config = load_config("uci")
    df = load_uci(config["filepath"])
    splits = split_train_val_test(df.drop(columns=UCI_TARGET), df[UCI_TARGET], random_state=SEED)
    X_train, y_train = splits[0], splits[3]

    grids = _uci_grids(config)
    cv = KFold(n_splits=3, shuffle=True, random_state=SEED)
    searches = {}
    for name in candidates:
        pipeline = Pipeline([("scaler", StandardScaler()), ("model", MODEL_CLASSES[name]())])
        searches[name] = GridSearchCV(
            pipeline, grids[name], cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1
        ).fit(X_train, y_train)

    leaderboard = sorted(
        ({"model": n, "cv_rmse": float(-s.best_score_)} for n, s in searches.items()),
        key=lambda row: row["cv_rmse"],
    )
    best = leaderboard[0]["model"]
    bundle = _finalize("uci", UCI_TARGET, best, clone(searches[best].best_estimator_),
                       searches[best].best_params_, leaderboard, splits)
    save_bundle(bundle, "uci", models_dir)
    _report(bundle)
    return bundle


def train_uhpc(models_dir=MODELS_DIR, candidates=tuple(MODEL_CLASSES)):
    """Fit the candidates with the hyperparameters tuned in notebooks/uhpc."""
    data_path = PROCESSED_DIR / "uhpc" / UHPC_DATASET_FILE
    df = pd.read_csv(data_path) if data_path.exists() else prepare_uhpc()
    target, group = "cs_28d", "paper_reference"
    best_params = load_best_params("recoded_50")

    features = df.drop(columns=[target, group])
    numerical, one_hot, target_encoded = identify_column_types(features)

    def make_pipeline(name):
        pipeline = Pipeline([
            ("preprocessor", create_preprocessor(numerical, one_hot, target_encoded)),
            ("model", MODEL_CLASSES[name]()),
        ])
        return pipeline.set_params(**best_params[name])

    splits = prepare_data(df.drop(columns=group), target_col=target, random_state=SEED)
    X_train, y_train = splits[0], splits[3]

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    leaderboard = sorted(
        ({"model": n, "cv_rmse": float(-cross_val_score(
            make_pipeline(n), X_train, y_train, cv=cv,
            scoring="neg_root_mean_squared_error", n_jobs=-1).mean())}
         for n in candidates),
        key=lambda row: row["cv_rmse"],
    )
    best = leaderboard[0]["model"]

    # Honest generalisation check: same model, but no publication shared between
    # train and test. This is the number to expect for a mix from a new lab.
    Xg_train, _, Xg_test, yg_train, _, yg_test = prepare_data_group(df, target, group_col=group)
    grouped = make_pipeline(best).fit(Xg_train, yg_train)
    extra = {"unseen_publication_test": _metrics(grouped, Xg_test, yg_test)}

    bundle = _finalize("uhpc", target, best, make_pipeline(best), best_params[best],
                       leaderboard, splits, extra_metrics=extra)
    save_bundle(bundle, "uhpc", models_dir)
    _report(bundle)
    unseen = extra["unseen_publication_test"]
    print(f"[uhpc] on publications never seen in training: RMSE {unseen['RMSE']:.2f} MPa, "
          f"R2 {unseen['R2']:.3f}")
    return bundle


TRAIN = {"uci": train_uci, "uhpc": train_uhpc}
