
"""M2 WHERE prediction models for Dark Fleet."""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin

class RareCategoryBucketer(BaseEstimator, TransformerMixin):
    """Keep categories seen at least min_count times in this training fold."""
    def __init__(self, min_count=5):
        self.min_count = min_count

    def fit(self, X, y=None):
        X = pd.DataFrame(X).copy()
        self.keep_ = {}
        for col in X.columns:
            counts = X[col].fillna("Missing").astype(str).value_counts()
            self.keep_[col] = set(counts[counts >= self.min_count].index)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for col in X.columns:
            values = X[col].fillna("Missing").astype(str)
            X[col] = values.where(values.isin(self.keep_[col]), "OTHER")
        return X

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

import geo


def normalize_categories(X):
    """Convert array-valued categorical features into strings."""
    X = X.copy()

    for col in X.columns:
        X[col] = X[col].map(
            lambda value: (
                "|".join(map(str, value.tolist()))
                if isinstance(value, np.ndarray)
                else value
            )
        )

    return X


def build_preprocessor(features, categorical_features, model_type):
    """Create preprocessing fitted only on the training data."""
    numerical_features = [
        col for col in features if col not in categorical_features
    ]

    categorical_pipeline = Pipeline([
        ("normalize", FunctionTransformer(
            normalize_categories, validate=False
        )),
        ("rare_categories", RareCategoryBucketer(min_count=5)),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    if model_type == "rf":
        numerical_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy="median", add_indicator=True
            ))
        ])
    elif model_type == "xgb":
        numerical_pipeline = "passthrough"
    else:
        raise ValueError("model_type must be 'rf' or 'xgb'")

    return ColumnTransformer([
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ])


def build_model(model_type, params, seed, features, categorical_features):
    """Build the same RF or XGBoost model used in M2 experiments."""
    preprocessor = build_preprocessor(
        features, categorical_features, model_type
    )

    if model_type == "rf":
        regressor = RandomForestRegressor(
            random_state=seed,
            n_jobs=1,
            **params
        )
    elif model_type == "xgb":
        regressor = XGBRegressor(
            objective="reg:squarederror",
            random_state=seed,
            n_jobs=1,
            device="cpu",
            tree_method="hist",
            **params
        )
    else:
        raise ValueError("Unsupported model type")

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", MultiOutputRegressor(regressor))
    ])


def prepare_where_targets(train_df, target_type):
    """Prepare WHERE training labels using M1's geodesic functions."""

    if target_type == "absolute":
        # Directly predict reappearance coordinates
        return train_df[["on_lat", "on_lon"]].to_numpy()

    elif target_type == "displacement":
        # Predict east/north movement from the last AIS position
        return np.array([
            geo.geodesic_east_north_km(
                (row.off_lat, row.off_lon),
                (row.on_lat, row.on_lon)
            )
            for row in train_df.itertuples()
        ])

    raise ValueError(
        "target_type must be 'absolute' or 'displacement'"
    )


def convert_where_predictions(predict_df, predictions, target_type):
    """Convert model predictions to latitude/longitude coordinates."""

    if target_type == "absolute":
        # Predictions already contain latitude and longitude
        return np.asarray(predictions)

    elif target_type == "displacement":
        # Convert predicted east/north movement back to coordinates
        positions = [
            geo.east_north_to_lat_lon(
                (row.off_lat, row.off_lon),
                east, north
            )
            for row, (east, north) in zip(
                predict_df.itertuples(), predictions
            )
        ]

        return np.asarray(positions)

    raise ValueError(
        "target_type must be 'absolute' or 'displacement'"
    )


def predict_knn(train, valid, k):
    train = train.copy()

    train["east_km"], train["north_km"] = zip(*train.apply(
        lambda row: geo.geodesic_east_north_km(
            (row["off_lat"], row["off_lon"]),
            (row["on_lat"], row["on_lon"])
        ),
        axis=1
    ))

    predictions = []

    for _, gap in valid.iterrows():
        # Vectorized distances to training gaps
        distances = pd.Series(
            geo.haversine_km(
                gap["off_lat"],
                gap["off_lon"],
                train["off_lat"].to_numpy(),
                train["off_lon"].to_numpy()
            ),
            index=train.index
        )

        neighbors = train.loc[distances.nsmallest(k).index]

        # Apply median neighbor displacement
        east = neighbors["east_km"].median()
        north = neighbors["north_km"].median()

        position = geo.east_north_to_lat_lon(
            (gap["off_lat"], gap["off_lon"]), east, north
        )

        predictions.append(position)

    return predictions



def predict_naive(predict_df):
    """Predict reappearance at the last known AIS position."""

    return predict_df[["off_lat", "off_lon"]].to_numpy()


def predict_mean_displacement(train_df, predict_df):
    """Apply the training-fold mean displacement to new gaps."""

    # Calculate displacement using training labels only
    displacements = prepare_where_targets(
        train_df, "displacement"
    )

    mean_east, mean_north = np.mean(displacements, axis=0)

    positions = [
        geo.east_north_to_lat_lon(
            (row.off_lat, row.off_lon),
            mean_east,
            mean_north
        )
        for row in predict_df.itertuples()
    ]

    return np.asarray(positions)

from scipy.optimize import minimize

def predict_constant_location(train_df, predict_df):
    locations = train_df[["on_lat", "on_lon"]].to_numpy(dtype=float)

    # Minimize the sum of Haversine distances
    def objective(position):
        return np.sum(
            geo.haversine_km(
                locations[:, 0],
                locations[:, 1],
                position[0],
                position[1]
            )
        )

    initial_position = np.median(locations, axis=0)

    solution = minimize(
        objective,
        initial_position,
        method="Powell",
        bounds=[(-90, 90), (-180, 180)],
        options={"xtol": 1e-8, "ftol": 1e-10}
    )

    if not solution.success:
        raise RuntimeError("Geometric median optimization failed.")

    return np.tile(solution.x, (len(predict_df), 1))




from itertools import product
from sklearn.model_selection import GroupKFold

INNER_FOLDS = 3

rf_param_grid = [
    dict(zip(
        ["max_depth", "max_features", "min_samples_leaf", "n_estimators"],
        values
    ))
    for values in product(
        [3, 4, 6], [0.8, 1.0], [1, 5], [200, 500]
    )
]

xgb_param_grid = [
    dict(zip(
        ["learning_rate", "max_depth", "min_child_weight",
         "n_estimators", "subsample"],
        values
    ))
    for values in product(
        [0.03, 0.1], [3, 4, 6], [1, 5], [200, 500], [0.8]
    )
]


def tune_rf(train, target_type, seed, model_features, categorical_features):
    inner_cv = GroupKFold(n_splits=INNER_FOLDS)

    best_score = float("inf")
    best_params = None

    for params in rf_param_grid:
        errors = []

        for train_idx, val_idx in inner_cv.split(
            train, groups=train["ssvid"]
        ):
            inner_train = train.iloc[train_idx]
            inner_valid = train.iloc[val_idx]

            # Fit using inner training data only
            model = build_model("rf", params, seed, model_features, categorical_features)
            y_train = prepare_where_targets(inner_train, target_type)

            model.fit(inner_train[model_features], y_train)
            predictions = model.predict(inner_valid[model_features])

            # Convert displacement predictions to coordinates
            if target_type == "displacement":
                positions = [
                    geo.east_north_to_lat_lon(
                        (row.off_lat, row.off_lon),
                        east, north
                    )
                    for row, (east, north) in zip(
                        inner_valid.itertuples(), predictions
                    )
                ]
            else:
                positions = predictions

            # Vectorized validation errors
            positions = np.asarray(positions)

            errors.extend(
                geo.haversine_km(
                    inner_valid["on_lat"].to_numpy(),
                    inner_valid["on_lon"].to_numpy(),
                    positions[:, 0],
                    positions[:, 1]
                )
            )

        # Select parameters with the lowest median error
        score = np.median(errors)

        if score < best_score:
            best_score = score
            best_params = params.copy()

    return best_params, best_score


def tune_xgb(train, target_type, seed, model_features, categorical_features):
    inner_cv = GroupKFold(n_splits=INNER_FOLDS)

    best_score = float("inf")
    best_params = None

    for params in xgb_param_grid:
        errors = []

        for train_idx, val_idx in inner_cv.split(
            train, groups=train["ssvid"]
        ):
            inner_train = train.iloc[train_idx]
            inner_valid = train.iloc[val_idx]

            # Prepare targets and fit on inner training data
            y_train = prepare_where_targets(inner_train, target_type)

            model = build_model("xgb", params, seed, model_features, categorical_features)
            model.fit(inner_train[model_features], y_train)

            predictions = model.predict(inner_valid[model_features])

            # Convert displacement predictions to coordinates
            if target_type == "displacement":
                positions = [
                    geo.east_north_to_lat_lon(
                        (row.off_lat, row.off_lon),
                        east, north
                    )
                    for row, (east, north) in zip(
                        inner_valid.itertuples(), predictions
                    )
                ]
            else:
                positions = predictions

            # Vectorized validation errors
            positions = np.asarray(positions)

            errors.extend(
                geo.haversine_km(
                    inner_valid["on_lat"].to_numpy(),
                    inner_valid["on_lon"].to_numpy(),
                    positions[:, 0],
                    positions[:, 1]
                )
            )

        # Select parameters with the lowest median error
        score = np.median(errors)

        if score < best_score:
            best_score = score
            best_params = params.copy()

    return best_params, best_score

WHERE_CATEGORICAL_FEATURES = ['region_eez', 'region_fao', 'vessel_flag', 'vessel_type']


from load import feature_columns


def default_config(schema, model="xgb", allow_grp=()):
    """Build the default WHERE configuration without fixed parameters."""

    features = [
        feature for feature in feature_columns(schema)
        if not feature.lower().startswith("grp_")
        or feature in allow_grp
    ]

    categorical_features = [
        feature for feature in features
        if feature in WHERE_CATEGORICAL_FEATURES
    ]

    return {
        "model": model,
        "features": features,
        "categorical_features": categorical_features
    }


def fit_predict_where(train_df, predict_df, config: dict,
                      seed: int) -> pd.DataFrame:
    """Train a WHERE model using only the supplied training data."""

    model_name = config["model"]
    fit_info = {"model": model_name}

    if model_name == "naive":
        positions = predict_naive(predict_df)

    elif model_name == "mean-disp":
        positions = predict_mean_displacement(
            train_df, predict_df
        )

    elif model_name == "constant-location":
        positions = predict_constant_location(
            train_df, predict_df
        )

    elif model_name == "knn":
        k = config.get("k")

        # Tune k using inner CV when not supplied
        if k is None:
            inner_cv = GroupKFold(n_splits=INNER_FOLDS)
            best_score = float("inf")

            for candidate_k in [5, 10, 20]:
                errors = []

                for train_idx, val_idx in inner_cv.split(
                    train_df, groups=train_df["ssvid"]
                ):
                    inner_train = train_df.iloc[train_idx]
                    inner_valid = train_df.iloc[val_idx]

                    candidate_positions = np.asarray(
                        predict_knn(
                            inner_train,
                            inner_valid,
                            candidate_k
                        )
                    )

                    errors.extend(
                        geo.haversine_km(
                            inner_valid["on_lat"].to_numpy(),
                            inner_valid["on_lon"].to_numpy(),
                            candidate_positions[:, 0],
                            candidate_positions[:, 1]
                        )
                    )

                score = np.median(errors)

                if score < best_score:
                    best_score = score
                    k = candidate_k

        positions = np.asarray(
            predict_knn(train_df, predict_df, k)
        )

        fit_info["k"] = int(k)

    elif model_name in ("rf", "xgb") or model_name.startswith(
        ("rf-", "xgb-")
    ):
        features = config["features"]
        categorical_features = config["categorical_features"]

        params = config.get("hparams")
        inner_score = None
        tuning_performed = params is None

        # Joint target selection for RF-best and XGB-best
        if model_name in ("rf", "xgb"):
            model_type = model_name
            target_type = config.get("target_type")

            tune_function = (
                tune_rf if model_type == "rf"
                else tune_xgb
            )

            if params is None:
                candidates = []

                # Compare both target types inside inner CV
                for candidate_target in [
                    "absolute", "displacement"
                ]:
                    candidate_params, candidate_score = tune_function(
                        train_df,
                        candidate_target,
                        seed,
                        features,
                        categorical_features
                    )

                    candidates.append({
                        "target_type": candidate_target,
                        "hparams": candidate_params,
                        "score": float(candidate_score)
                    })

                # Select the best target and parameter pair
                best = min(
                    candidates,
                    key=lambda candidate: candidate["score"]
                )

                target_type = best["target_type"]
                params = best["hparams"]
                inner_score = best["score"]

            elif target_type not in [
                "absolute", "displacement"
            ]:
                raise ValueError(
                    f"Fixed {model_type} parameters require target_type."
                )

        # Fixed-formulation comparison models
        else:
            model_type, target_type = model_name.split("-", 1)

            if params is None:
                tune_function = (
                    tune_rf if model_type == "rf"
                    else tune_xgb
                )

                params, inner_score = tune_function(
                    train_df,
                    target_type,
                    seed,
                    features,
                    categorical_features
                )

        # Refit using the full supplied training fold
        model = build_model(
            model_type,
            params,
            seed,
            features,
            categorical_features
        )

        targets = prepare_where_targets(
            train_df, target_type
        )

        model.fit(train_df[features], targets)

        # Predict without accessing validation labels
        raw_outputs = model.predict(predict_df[features])

        positions = convert_where_predictions(
            predict_df,
            raw_outputs,
            target_type
        )

        # Record the selected model configuration
        fit_info.update({
            "target_type": target_type,
            "hparams": params,
            "tuning_performed": tuning_performed,
            "inner_cv_median_km": (
                float(inner_score)
                if inner_score is not None
                else None
            )
        })

    else:
        raise ValueError(
            f"Unsupported WHERE model: {model_name}"
        )

    # Preserve raw predictions
    positions = np.asarray(
        positions, dtype=float
    ).reshape(-1, 2)

    result = pd.DataFrame({
        "gap_id": predict_df["gap_id"].to_numpy(),
        "where_lat_raw": positions[:, 0],
        "where_lon_raw": positions[:, 1]
    })

    # Apply land clipping
    clipped_positions = []

    for lat, lon in positions:
        if geo.is_on_land(lat, lon):
            lat, lon = geo.nearest_sea_point(lat, lon)

        clipped_positions.append((lat, lon))

    clipped_positions = np.asarray(
        clipped_positions
    ).reshape(-1, 2)

    result["where_lat"] = clipped_positions[:, 0]
    result["where_lon"] = clipped_positions[:, 1]

    # Preserve the required output contract
    result = result[
        ["gap_id", "where_lat", "where_lon",
         "where_lat_raw", "where_lon_raw"]
    ]

    result.attrs["fit_info"] = fit_info

    return result
