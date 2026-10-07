from src.config import (
    TRAIN_SEASONS,
    VALIDATION_SEASON,
    TEST_SEASON,
)


def chronological_split(
    df,
    feature_columns,
    target_column,
):
    train_df = df[df["season"].isin(TRAIN_SEASONS)].copy()

    val_df = df[df["season"] == VALIDATION_SEASON].copy()

    test_df = df[df["season"] == TEST_SEASON].copy()

    X_train = train_df[feature_columns]
    y_train = train_df[target_column]

    X_val = val_df[feature_columns]
    y_val = val_df[target_column]

    X_test = test_df[feature_columns]
    y_test = test_df[target_column]

    return (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
    )
