FEATURE_COLUMNS = [
    "home_points_per_game_5",
    "home_goals_for_per_game_5",
    "home_goals_against_per_game_5",
    "home_venue_points_per_game_5",
    "home_season_points_per_game",
    "home_season_goals_for_per_game",
    "home_season_goals_against_per_game",
    "away_points_per_game_5",
    "away_goals_for_per_game_5",
    "away_goals_against_per_game_5",
    "away_venue_points_per_game_5",
    "away_season_points_per_game",
    "away_season_goals_for_per_game",
    "away_season_goals_against_per_game",
    "ppg_diff_last_5",
    "season_points_diff",
    "goals_for_diff_last_5",
]

TARGET_COLUMN = "result"

TRAIN_SEASONS = [
    "2016/17",
    "2017/18",
    "2018/19",
    "2019/20",
    "2020/21",
    "2021/22",
    "2022/23",
    "2023/24",
]

VALIDATION_SEASON = "2024/25"
TEST_SEASON = "2025/26"

import pandas as pd

df = pd.read_csv("../data/processed/match_features.csv", parse_dates=["date"])


def chronological_split(df):
    train_df = df[df["season"].isin(TRAIN_SEASONS)].copy()
    val_df = df[df["season"] == VALIDATION_SEASON].copy()
    test_df = df[df["season"] == TEST_SEASON].copy()

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]

    X_val = val_df[FEATURE_COLUMNS]
    y_val = val_df[TARGET_COLUMN]

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN]

    return X_train, y_train, X_val, y_val, X_test, y_test
