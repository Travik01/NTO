import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from . import config, constants
from .features import add_aggregate_features, handle_missing_values
from .temporal_split import get_split_date_from_ratio, temporal_split_by_date


def train() -> None:
    processed_path = config.PROCESSED_DATA_DIR / constants.PROCESSED_DATA_FILENAME
    if not processed_path.exists():
        raise FileNotFoundError(
            f"Processed data not found at {processed_path}. "
            "Please run 'python -m src.baseline.prepare_data' first."
        )
    print(f"Loading prepared data from {processed_path}...")
    featured_df = pd.read_parquet(processed_path, engine="pyarrow")
    print(f"Loaded {len(featured_df):,} rows with {len(featured_df.columns)} features")

    train_set = featured_df[featured_df[constants.COL_SOURCE] == constants.VAL_SOURCE_TRAIN].copy()

    if constants.COL_TIMESTAMP not in train_set.columns:
        raise ValueError(
            f"Timestamp column '{constants.COL_TIMESTAMP}' not found in train set."
        )
    if not pd.api.types.is_datetime64_any_dtype(train_set[constants.COL_TIMESTAMP]):
        train_set[constants.COL_TIMESTAMP] = pd.to_datetime(train_set[constants.COL_TIMESTAMP])

    print(f"\nPerforming temporal split with ratio {config.TEMPORAL_SPLIT_RATIO}...")
    split_date = get_split_date_from_ratio(train_set, config.TEMPORAL_SPLIT_RATIO, constants.COL_TIMESTAMP)
    print(f"Split date: {split_date}")

    train_mask, val_mask = temporal_split_by_date(train_set, split_date, constants.COL_TIMESTAMP)
    train_split = train_set[train_mask].copy()
    val_split = train_set[val_mask].copy()

    print(f"Train split: {len(train_split):,} rows")
    print(f"Validation split: {len(val_split):,} rows")

    max_train_ts = train_split[constants.COL_TIMESTAMP].max()
    min_val_ts = val_split[constants.COL_TIMESTAMP].min()
    print(f"Max train timestamp: {max_train_ts}")
    print(f"Min validation timestamp: {min_val_ts}")

    if min_val_ts <= max_train_ts:
        raise ValueError(
            f"Temporal split failed: min val ({min_val_ts}) ≤ max train ({max_train_ts})"
        )
    print("✅ Temporal split validation passed")

    # 🔥 КЛЮЧЕВОЕ ИЗМЕНЕНИЕ: считаем агрегаты НА ВСЕМ train_set — как в predict.py
    print("\nComputing aggregate features on FULL train set (for consistency)...")
    train_split = add_aggregate_features(train_split, train_set)
    val_split = add_aggregate_features(val_split, train_set)

    print("Handling missing values...")
    train_split = handle_missing_values(train_split, train_set)
    val_split = handle_missing_values(val_split, train_set)

    exclude_cols = [
        constants.COL_SOURCE,
        config.TARGET,
        constants.COL_PREDICTION,
        constants.COL_TIMESTAMP,
    ]
    features = [col for col in train_split.columns if col not in exclude_cols]
    features = [f for f in features if not pd.api.types.is_object_dtype(train_split[f])]

    X_train = train_split[features]
    y_train = train_split[config.TARGET]
    X_val = val_split[features]
    y_val = val_split[config.TARGET]
    print(f"Training features: {len(features)}")

    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("\nTraining LightGBM model...")
    model = lgb.LGBMRegressor(**config.LGB_PARAMS)
    callbacks = [lgb.early_stopping(stopping_rounds=config.EARLY_STOPPING_ROUNDS, verbose=False)]

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="rmse",
        callbacks=callbacks,
    )

    val_preds = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, val_preds))
    mae = mean_absolute_error(y_val, val_preds)
    print(f"\nValidation RMSE: {rmse:.4f}, MAE: {mae:.4f}")

    model_path = config.MODEL_DIR / config.MODEL_FILENAME
    model.booster_.save_model(str(model_path))
    print(f"Model saved to {model_path}")
    print("\nTraining complete.")


if __name__ == "__main__":
    train()
