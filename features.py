import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from . import config, constants

def add_aggregate_features(df: pd.DataFrame, full_train_df: pd.DataFrame) -> pd.DataFrame:
    # User stats — группируем по user_id И сразу делаем именованные агрегаты
    user_agg = full_train_df.groupby(constants.COL_USER_ID, as_index=False).agg(
        **{
            constants.F_USER_MEAN_RATING: (config.TARGET, "mean"),
            constants.F_USER_RATINGS_COUNT: (config.TARGET, "count"),
        }
    )

    book_agg = full_train_df.groupby(constants.COL_BOOK_ID, as_index=False).agg(
        **{
            constants.F_BOOK_MEAN_RATING: (config.TARGET, "mean"),
            constants.F_BOOK_RATINGS_COUNT: (config.TARGET, "count"),
        }
    )

    author_agg = full_train_df.groupby(constants.COL_AUTHOR_ID, as_index=False).agg(
        **{constants.F_AUTHOR_MEAN_RATING: (config.TARGET, "mean")}
    )

    df = df.merge(user_agg, on=constants.COL_USER_ID, how="left")
    df = df.merge(book_agg, on=constants.COL_BOOK_ID, how="left")
    df = df.merge(author_agg, on=constants.COL_AUTHOR_ID, how="left")

    return df
def add_genre_features(df: pd.DataFrame, book_genres_df: pd.DataFrame) -> pd.DataFrame:
    genre_counts = book_genres_df.groupby(constants.COL_BOOK_ID)[constants.COL_GENRE_ID].count().reset_index()
    genre_counts.columns = [
        constants.COL_BOOK_ID,
        constants.F_BOOK_GENRES_COUNT,
    ]
    return df.merge(genre_counts, on=constants.COL_BOOK_ID, how="left")

def add_text_features(df: pd.DataFrame, train_df: pd.DataFrame, descriptions_df: pd.DataFrame) -> pd.DataFrame:
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    vectorizer_path = config.MODEL_DIR / constants.TFIDF_VECTORIZER_FILENAME
    train_books = train_df[constants.COL_BOOK_ID].unique()
    train_descriptions = descriptions_df[descriptions_df[constants.COL_BOOK_ID].isin(train_books)].copy()
    train_descriptions[constants.COL_DESCRIPTION] = train_descriptions[constants.COL_DESCRIPTION].fillna("")
    if vectorizer_path.exists():
        vectorizer = joblib.load(vectorizer_path)
    else:
        vectorizer = TfidfVectorizer(
            max_features=500,
            min_df=2,
            max_df=0.95,
            ngram_range=(1, 2),
            stop_words=["и", "в", "на", "с", "к", "а", "но"],
        )
        vectorizer.fit(train_descriptions[constants.COL_DESCRIPTION])
        joblib.dump(vectorizer, vectorizer_path)
    all_descriptions = descriptions_df[[constants.COL_BOOK_ID, constants.COL_DESCRIPTION]].copy()
    all_descriptions[constants.COL_DESCRIPTION] = all_descriptions[constants.COL_DESCRIPTION].fillna("")
    description_map = dict(
        zip(all_descriptions[constants.COL_BOOK_ID], all_descriptions[constants.COL_DESCRIPTION])
    )
    df_descriptions = df[constants.COL_BOOK_ID].map(description_map).fillna("")
    tfidf_matrix = vectorizer.transform(df_descriptions)
    tfidf_feature_names = [f"tfidf_{i}" for i in range(tfidf_matrix.shape[1])]
    tfidf_df = pd.DataFrame(
        tfidf_matrix.toarray(),
        columns=tfidf_feature_names,
        index=df.index,
    )
    return pd.concat([df.reset_index(drop=True), tfidf_df.reset_index(drop=True)], axis=1)

def handle_missing_values(df: pd.DataFrame, train_df: pd.DataFrame) -> pd.DataFrame:
    global_mean = train_df[config.TARGET].mean()
    age_median = df[constants.COL_AGE].median()
    df[constants.COL_AGE] = df[constants.COL_AGE].fillna(age_median)
    for col in [
        constants.F_USER_MEAN_RATING,
        constants.F_BOOK_MEAN_RATING,
        constants.F_AUTHOR_MEAN_RATING,
    ]:
        if col in df.columns:
            df[col] = df[col].fillna(global_mean)
    for col in [
        constants.F_USER_RATINGS_COUNT,
        constants.F_BOOK_RATINGS_COUNT,
        constants.F_BOOK_GENRES_COUNT,
    ]:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    df[constants.COL_AVG_RATING] = df[constants.COL_AVG_RATING].fillna(global_mean)
    tfidf_cols = [col for col in df.columns if col.startswith("tfidf_")]
    for col in tfidf_cols:
        df[col] = df[col].fillna(0.0)
    for col in config.CAT_FEATURES:
        if col in df.columns:
            if df[col].dtype.name in ("category", "object") and df[col].isna().any():
                df[col] = df[col].astype(str).fillna(constants.MISSING_CAT_VALUE).astype("category")
            elif pd.api.types.is_numeric_dtype(df[col].dtype) and df[col].isna().any():
                df[col] = df[col].fillna(constants.MISSING_NUM_VALUE)
    return df


def create_features(
    df: pd.DataFrame,
    book_genres_df: pd.DataFrame,
    descriptions_df: pd.DataFrame,
    include_aggregates: bool = False,
    full_train_df: pd.DataFrame = None,  # ← ДОБАВЛЕНО
) -> pd.DataFrame:
    # ← full_train_df должен быть передан извне (например, из train.py / predict.py)
    if include_aggregates:
        if full_train_df is None:
            raise ValueError("full_train_df must be provided when include_aggregates=True")
        df = add_aggregate_features(df, full_train_df)

    df = add_genre_features(df, book_genres_df)
    df = add_text_features(df, full_train_df if full_train_df is not None else df[
        df[constants.COL_SOURCE] == constants.VAL_SOURCE_TRAIN], descriptions_df)
    df = handle_missing_values(df, full_train_df if full_train_df is not None else df[
        df[constants.COL_SOURCE] == constants.VAL_SOURCE_TRAIN])

    for col in config.CAT_FEATURES:
        if col in df.columns:
            df[col] = df[col].astype("category")
    return df
