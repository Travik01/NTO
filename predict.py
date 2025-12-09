import lightgbm as lgb
import numpy as np
import pandas as pd
from . import config, constants
from .features import add_aggregate_features, handle_missing_values


def predict() -> None:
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
    test_set = featured_df[featured_df[constants.COL_SOURCE] == constants.VAL_SOURCE_TEST].copy()
    print(f"Train set: {len(train_set):,} rows")
    print(f"Test set: {len(test_set):,} rows")

    # 🔥 ИСПРАВЛЕНО: теперь согласовано с train.py — агрегаты на train_set
    print("\nComputing aggregate features on FULL train set (same as in train.py)...")
    test_set = add_aggregate_features(test_set, train_set)

    print("Handling missing values...")
    test_set = handle_missing_values(test_set, train_set)

    exclude_cols = [
        constants.COL_SOURCE,
        config.TARGET,
        constants.COL_PREDICTION,
        constants.COL_TIMESTAMP,
    ]
    features = [col for col in test_set.columns if col not in exclude_cols]
    features = [f for f in features if not pd.api.types.is_object_dtype(test_set[f])]

    X_test = test_set[features]
    print(f"Prediction features: {len(features)}")

    model_path = config.MODEL_DIR / config.MODEL_FILENAME
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Please run train.py first."
        )
    print(f"\nLoading model from {model_path}...")
    model = lgb.Booster(model_file=str(model_path))

    print("Generating predictions...")
    test_preds = model.predict(X_test)
    clipped_preds = np.clip(test_preds, 1.0, 10.0)
    # 🔥 ДОБАВЬТЕ/ПРОВЕРЬТЕ ЭТУ СТРОКУ:
    clipped_preds = np.clip(test_preds, constants.PREDICTION_MIN_VALUE, constants.PREDICTION_MAX_VALUE)

    submission_df = test_set[[constants.COL_USER_ID, constants.COL_BOOK_ID]].copy()
    submission_df[constants.COL_PREDICTION] = clipped_preds

    config.SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    submission_path = config.SUBMISSION_DIR / constants.SUBMISSION_FILENAME
    submission_df.to_csv(submission_path, index=False)
    print(f"\nSubmission file created at: {submission_path}")
    print(f"Predictions: min={clipped_preds.min():.4f}, max={clipped_preds.max():.4f}, mean={clipped_preds.mean():.4f}")


if __name__ == "__main__":
    predict()
