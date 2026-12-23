import numpy as np
import pandas as pd

from src.config import BASE_FEATURES
from src.feature_engineering import build_match_features


def build_fixture_features(
    matches,
    season,
    date,
    home_team,
    away_team,
):
    date = pd.Timestamp(date)

    if home_team == away_team:
        raise ValueError("A team cannot play itself.")

    history = matches.loc[
        (matches["season"] == season)
        & (matches["date"] < date)
        & matches["result"].isin(["H", "D", "A"])
        & matches["home_goals"].notna()
        & matches["away_goals"].notna()
    ].copy()

    fixture = pd.DataFrame(
        [
            {
                "season": season,
                "date": date,
                "matchweek": 0,
                "home_team": home_team,
                "away_team": away_team,
                "home_goals": np.nan,
                "away_goals": np.nan,
                "result": None,
            }
        ]
    )

    combined = pd.concat(
        [history, fixture],
        ignore_index=True,
    )

    features = build_match_features(combined)

    X = features.loc[
        features["date"] == date,
        BASE_FEATURES,
    ]

    if X.isna().any().any():
        raise ValueError(
            "Both teams must have played at least one "
            "match in this season before the fixture date."
        )

    return X.reset_index(drop=True)
