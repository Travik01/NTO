from . import config, constants
from .data_processing import load_and_merge_data
from .features import create_features


def prepare_data() -> None:
    print("=" * 60)
    print("Data Preparation Pipeline")
    print("=" * 60)

    merged_df, book_genres_df, _, descriptions_df = load_and_merge_data()

    featured_df = create_features(merged_df, book_genres_df, descriptions_df, include_aggregates=False)

    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    processed_path = config.PROCESSED_DATA_DIR / constants.PROCESSED_DATA_FILENAME

    print(f"\nSaving processed data to {processed_path}...")
    featured_df.to_parquet(processed_path, index=False, engine="pyarrow", compression="snappy")
    print("Processed data saved successfully!")

    train_rows = len(featured_df[featured_df[constants.COL_SOURCE] == constants.VAL_SOURCE_TRAIN])
    test_rows = len(featured_df[featured_df[constants.COL_SOURCE] == constants.VAL_SOURCE_TEST])
    total_features = len(featured_df.columns)

    print("\nData preparation complete!")
    print(f"  - Train rows: {train_rows:,}")
    print(f"  - Test rows: {test_rows:,}")
    print(f"  - Total features: {total_features}")
    print(f"  - Output file: {processed_path}")


if __name__ == "__main__":
    prepare_data()
