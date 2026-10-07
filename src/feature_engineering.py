"""

build the model-ready dataset and engineering the features based on cleaned raw match data.
All of the code logic is explained in notebooks/03_feature_engineering.ipynb

"""

import pandas as pd

FEATURE_COLUMNS_EACH_TEAM = [
    "points_per_game_5",
    "goals_for_per_game_5",
    "goals_against_per_game_5",
    "venue_points_per_game_5",
    "season_points_per_game",
    "season_goals_for_per_game",
    "season_goals_against_per_game",
]


def create_team_matches(df: pd.DataFrame):

    home_team_view = df[
        [
            "season",
            "date",
            "matchweek",
            "home_team",
            "away_team",
            "home_goals",
            "away_goals",
            "result",
        ]
    ].copy()

    away_team_view = df[
        [
            "season",
            "date",
            "matchweek",
            "away_team",
            "home_team",
            "away_goals",
            "home_goals",
            "result",
        ]
    ].copy()

    home_team_view = home_team_view.rename(
        columns={
            "home_team": "team",
            "away_team": "opponent",
            "home_goals": "goals_for",
            "away_goals": "goals_against",
        }
    )
    home_team_view["venue"] = "Home"

    away_team_view = away_team_view.rename(
        columns={
            "away_team": "team",
            "home_team": "opponent",
            "away_goals": "goals_for",
            "home_goals": "goals_against",
        }
    )
    away_team_view["venue"] = "Away"

    home_team_view["points"] = home_team_view["result"].map({"H": 3, "D": 1, "A": 0})

    away_team_view["points"] = away_team_view["result"].map({"A": 3, "D": 1, "H": 0})

    team_matches = pd.concat([home_team_view, away_team_view], ignore_index=True)

    team_matches = team_matches.sort_values(
        ["season", "team", "date", "matchweek"]
    ).reset_index(drop=True)

    return team_matches


def add_team_features(team_matches: pd.DataFrame):

    team_matches = team_matches.copy()

    # points last 5 games
    team_matches["points_per_game_5"] = team_matches.groupby(["season", "team"])[
        "points"
    ].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())

    # goals scored last 5 games
    team_matches["goals_for_per_game_5"] = team_matches.groupby(["season", "team"])[
        "goals_for"
    ].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())

    # goals conceded last 5 games
    team_matches["goals_against_per_game_5"] = team_matches.groupby(["season", "team"])[
        "goals_against"
    ].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())

    # points per game for last 5 games in the same venue
    team_matches["venue_points_per_game_5"] = team_matches.groupby(
        ["season", "team", "venue"]
    )["points"].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())

    # season points per game
    team_matches["season_points_per_game"] = team_matches.groupby(["season", "team"])[
        "points"
    ].transform(lambda x: x.shift(1).expanding().mean())

    # season goals scored per game
    team_matches["season_goals_for_per_game"] = team_matches.groupby(
        ["season", "team"]
    )["goals_for"].transform(lambda x: x.shift(1).expanding().mean())

    # season goals conceded per game
    team_matches["season_goals_against_per_game"] = team_matches.groupby(
        ["season", "team"]
    )["goals_against"].transform(lambda x: x.shift(1).expanding().mean())

    return team_matches


def build_match_features(df: pd.DataFrame):

    team_matches = create_team_matches(df)
    team_matches = add_team_features(team_matches)

    home_team_features = team_matches[team_matches["venue"] == "Home"][
        ["season", "date", "matchweek", "team"] + FEATURE_COLUMNS_EACH_TEAM
    ].copy()

    home_features = home_team_features.rename(
        columns={
            "team": "home_team",
            **{feature: f"home_{feature}" for feature in FEATURE_COLUMNS_EACH_TEAM},
        }
    )

    away_team_features = team_matches[team_matches["venue"] == "Away"][
        ["season", "date", "matchweek", "team"] + FEATURE_COLUMNS_EACH_TEAM
    ].copy()

    away_features = away_team_features.rename(
        columns={
            "team": "away_team",
            **{feature: f"away_{feature}" for feature in FEATURE_COLUMNS_EACH_TEAM},
        }
    )

    # merging two feature tables
    match_features = df.merge(
        home_features, on=["season", "date", "matchweek", "home_team"], how="left"
    )
    match_features = match_features.merge(
        away_features, on=["season", "date", "matchweek", "away_team"], how="left"
    )

    match_features["home_venue_points_per_game_5"] = match_features[
        "home_venue_points_per_game_5"
    ].fillna(match_features["home_points_per_game_5"])

    match_features["away_venue_points_per_game_5"] = match_features[
        "away_venue_points_per_game_5"
    ].fillna(match_features["away_points_per_game_5"])

    # Matchup closeness features
    # match_features["ppg_diff_last_5"] = (
    #     match_features["home_points_per_game_5"]
    #     - match_features["away_points_per_game_5"]
    # ).abs()

    # match_features["season_points_diff"] = (
    #     match_features["home_season_points_per_game"]
    #     - match_features["away_season_points_per_game"]
    # ).abs()

    # match_features["goals_for_diff_last_5"] = (
    #     match_features["home_goals_for_per_game_5"]
    #     - match_features["away_goals_for_per_game_5"]
    # ).abs()

    return match_features
