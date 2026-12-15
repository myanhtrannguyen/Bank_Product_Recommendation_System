"""Unweighted logistic and LightGBM baseline estimators."""

from pathlib import Path
import warnings

import numpy as np

from .data import UNKNOWN


def import_lightgbm():
    try:
        import lightgbm
    except (ImportError, OSError) as error:
        raise RuntimeError(
            "LightGBM is unavailable. Install the baseline requirements and the OpenMP runtime "
            "required by your LightGBM build."
        ) from error
    return lightgbm


def fit_logistic(train, valid, columns, args, path):
    import joblib
    from sklearn.compose import ColumnTransformer
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from threadpoolctl import threadpool_limits

    categories = [index for index, name in enumerate(columns) if name.startswith("category__")]
    numeric = [index for index in range(len(columns)) if index not in categories]
    transformer = ColumnTransformer([
        ("numeric", StandardScaler(with_mean=False), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore", dtype=np.float32), categories),
    ], sparse_threshold=1.0)
    train_labels = train.labels[:, 0]
    valid_labels = valid.labels[:, 0]
    if np.unique(train_labels).size != 2 or np.unique(valid_labels).size != 2:
        raise ValueError("Logistic Regression requires both churn labels in train and validation.")
    trials = []
    selected = None
    best_ap = -np.inf
    with threadpool_limits(limits=args.threads):
        train_x = transformer.fit_transform(train.features)
        valid_x = transformer.transform(valid.features)
        for c in args.logistic_c:
            estimator = LogisticRegression(
                C=c, solver="saga", tol=0.001, max_iter=args.logistic_max_iter, random_state=args.seed,
            )
            with warnings.catch_warnings(record=True) as messages:
                warnings.simplefilter("always", ConvergenceWarning)
                estimator.fit(train_x, train_labels)
            score = float(average_precision_score(valid_labels, estimator.predict_proba(valid_x)[:, 1]))
            trials.append({
                "C": c, "validation_average_precision": score, "iterations": int(estimator.n_iter_[0]),
                "converged": not any(issubclass(message.category, ConvergenceWarning) for message in messages),
            })
            if score > best_ap:
                selected, best_ap = estimator, score
    result = Pipeline([("features", transformer), ("logistic", selected)])
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(result, path)
    return result, {"selected_C": float(selected.C), "trials": trials, "class_weight": None}


def lightgbm_parameters(args, metric):
    return {
        "objective": "binary", "metric": metric, "learning_rate": 0.05,
        "num_leaves": 31, "min_data_in_leaf": 100, "max_bin": 63,
        "bin_construct_sample_cnt": 50_000, "num_threads": args.threads,
        "verbosity": -1, "deterministic": True, "force_col_wise": True,
        "seed": args.seed,
    }


def fit_lightgbm(train, valid, target_column, features, args, metric, path):
    lgb = import_lightgbm()

    class SelectedRows(lgb.Sequence):
        batch_size = args.batch_size

        def __init__(self, values, rows):
            self.values = values
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, item):
            values = self.values[self.rows[item]]
            # LightGBM uses double precision for its scalar binning samples.
            return np.asarray(values, dtype=np.float64) if np.isscalar(item) else np.ascontiguousarray(values)

    y_train = train.labels[:, target_column]
    y_valid = valid.labels[:, target_column]
    train_rows = np.flatnonzero(y_train != UNKNOWN).astype(np.int32)
    valid_rows = np.flatnonzero(y_valid != UNKNOWN).astype(np.int32)
    positive = int((y_train == 1).sum())
    known = len(train_rows)
    rate = positive / known if known else 0.0
    stats = {
        "known_train_rows": known, "positive_train_rows": positive,
        "known_validation_rows": len(valid_rows), "fallback_probability": rate,
        "selection_metric": metric, "best_iteration": 0,
    }
    if not positive or positive == known:
        stats["method"] = "train_rate"
        return None, stats

    params = lightgbm_parameters(args, metric)
    categorical = [index for index, name in enumerate(features) if name.startswith("category__")]
    train_set = lgb.Dataset(
        SelectedRows(train.features, train_rows), label=y_train[train_rows],
        feature_name=list(features), categorical_feature=categorical, params=params,
    )
    valid_sets, callbacks = [], []
    if len(valid_rows):
        valid_sets.append(lgb.Dataset(
            SelectedRows(valid.features, valid_rows), label=y_valid[valid_rows],
            reference=train_set,
        ))
        callbacks.append(lgb.early_stopping(args.early_stopping_rounds, first_metric_only=True, verbose=False))
    booster = lgb.train(
        params, train_set, num_boost_round=args.boost_rounds,
        valid_sets=valid_sets or None, valid_names=["validation"] if valid_sets else None,
        callbacks=callbacks,
    )
    stats["method"] = "lightgbm"
    stats["best_iteration"] = int(booster.best_iteration or booster.current_iteration())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(path), num_iteration=stats["best_iteration"])
    return booster, stats


def booster_scores(model, values, threads, iteration=None):
    return model.predict(values, num_iteration=iteration, num_threads=threads)
