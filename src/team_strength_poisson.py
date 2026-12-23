import numpy as np
from scipy.stats import poisson


def build_team_mapping(train_df):
    teams = sorted(set(train_df["home_team"]) | set(train_df["away_team"]))

    team_to_idx = {team: idx for idx, team in enumerate(teams)}

    return teams, team_to_idx


def encode_fixtures(df, team_to_idx, allow_unknown=False):
    home = df["home_team"].map(team_to_idx)
    away = df["away_team"].map(team_to_idx)

    if allow_unknown:
        unknown_idx = len(team_to_idx)

        home = home.fillna(unknown_idx)
        away = away.fillna(unknown_idx)

    return (
        home.to_numpy(dtype=int),
        away.to_numpy(dtype=int),
    )


def initialize_params(n_teams, home_goals, away_goals):
    attack = np.zeros(n_teams)
    defense = np.zeros(n_teams)

    mu = np.log(away_goals.mean())

    h = np.log(home_goals.mean() / away_goals.mean())

    return np.concatenate(
        [
            attack,
            defense,
            [mu, h],
        ]
    )


def unpack_params(params, n_teams):
    attack = params[:n_teams]
    defense = params[n_teams : 2 * n_teams]

    mu = params[2 * n_teams]
    h = params[2 * n_teams + 1]

    return attack, defense, mu, h


def expected_goals(
    attack,
    defense,
    mu,
    h,
    home_indices,
    away_indices,
):
    lambda_home = np.exp(mu + h + attack[home_indices] - defense[away_indices])

    lambda_away = np.exp(mu + attack[away_indices] - defense[home_indices])

    return lambda_home, lambda_away


def negative_log_likelihood(
    params,
    n_teams,
    home_indices,
    away_indices,
    home_goals,
    away_goals,
):
    attack, defense, mu, h = unpack_params(params, n_teams)

    lambda_home, lambda_away = expected_goals(
        attack,
        defense,
        mu,
        h,
        home_indices,
        away_indices,
    )

    home_log_probs = poisson.logpmf(home_goals, lambda_home)

    away_log_probs = poisson.logpmf(away_goals, lambda_away)

    return -np.sum(home_log_probs + away_log_probs)


def make_strength_constraints(n_teams):
    return [
        {
            "type": "eq",
            "fun": lambda params: np.sum(params[:n_teams]),
        },
        {
            "type": "eq",
            "fun": lambda params: np.sum(params[n_teams : 2 * n_teams]),
        },
    ]
