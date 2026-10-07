ALL_SEASONS = [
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

BASE_FEATURES = [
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
]

CLOSENESS_FEATURES = [
    "ppg_diff_last_5",
    "season_points_diff",
    "goals_for_diff_last_5",
]

RESULT_TARGET = "result"
