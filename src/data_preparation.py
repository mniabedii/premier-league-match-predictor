"""
Load and standardize raw Premier League JSON match data.

Produces a consistent schema across seasons and normalizes
inconsistent team names.

"""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

TEAM_NAME_MAP = {
    "AFC Bournemouth": "Bournemouth",
    "Arsenal FC": "Arsenal",
    "Aston Villa FC": "Aston Villa",
    "Brentford FC": "Brentford",
    "Brighton & Hove Albion": "Brighton",
    "Brighton & Hove Albion FC": "Brighton",
    "Burnley FC": "Burnley",
    "Chelsea FC": "Chelsea",
    "Crystal Palace FC": "Crystal Palace",
    "Everton FC": "Everton",
    "Fulham FC": "Fulham",
    "Ipswich Town FC": "Ipswich Town",
    "Leeds United FC": "Leeds United",
    "Leicester City FC": "Leicester City",
    "Liverpool FC": "Liverpool",
    "Luton Town FC": "Luton Town",
    "Manchester City FC": "Manchester City",
    "Manchester United FC": "Manchester United",
    "Middlesbrough FC": "Middlesbrough",
    "Newcastle United FC": "Newcastle United",
    "Norwich City FC": "Norwich City",
    "Nottingham Forest FC": "Nottingham Forest",
    "Sheffield United FC": "Sheffield United",
    "Southampton FC": "Southampton",
    "Sunderland AFC": "Sunderland",
    "Tottenham Hotspur FC": "Tottenham Hotspur",
    "Watford FC": "Watford",
    "West Bromwich Albion": "West Bromwich",
    "West Bromwich Albion FC": "West Bromwich",
    "West Ham United FC": "West Ham United",
    "Wolverhampton Wanderers FC": "Wolverhampton Wanderers",
}


def normalize_team_name(team_name):
    return TEAM_NAME_MAP.get(team_name, team_name)


def clean_match(match: dict, season: str):
    """
    clean one match in terms of dict structure
    """

    cleaned_match = dict()

    cleaned_match["season"] = season

    cleaned_match["matchweek"] = int(match["round"].split()[-1])
    cleaned_match["date"] = match["date"]

    home_team = normalize_team_name(match["team1"])
    away_team = normalize_team_name(match["team2"])

    cleaned_match["home_team"] = home_team
    cleaned_match["away_team"] = away_team

    home_goals = match["score"]["ft"][0]
    away_goals = match["score"]["ft"][1]

    cleaned_match["home_goals"] = home_goals
    cleaned_match["away_goals"] = away_goals

    if home_goals > away_goals:
        result = "H"
    elif home_goals < away_goals:
        result = "A"
    else:
        result = "D"

    cleaned_match["result"] = result

    return cleaned_match


def load_and_clean_season(season: str):
    """
    load and clean all the matches of one season
    """

    matches_of_season = []

    season_first_year, season_second_year = season.split("/")

    file_path = RAW_DATA_DIR / (
        f"premier_league_{season_first_year}_{season_second_year}.json"
    )

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    for match in data["matches"]:
        matches_of_season.append(clean_match(match, season))

    return matches_of_season


def load_all_seasons():
    seasons = [
        "2016/17",
        "2017/18",
        "2018/19",
        "2019/20",
        "2020/21",
        "2021/22",
        "2022/23",
        "2023/24",
        "2024/25",
        "2025/26",
    ]

    all_matches = list()

    for season in seasons:
        all_matches.extend(load_and_clean_season(season))

    return all_matches
