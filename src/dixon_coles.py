import numpy as np
import pandas as pd

from scipy.stats import poisson

from src.team_strength_poisson import (
    unpack_params,
    expected_goals,
    encode_fixtures,
    make_strength_constraints,
)

CLASS_ORDER = ["A", "D", "H"]


def tau_correction(
    home_goals,
    away_goals,
    lambda_home,
    lambda_away,
    rho,
):
    conditions = [
        (home_goals == 0) & (away_goals == 0),
        (home_goals == 0) & (away_goals == 1),
        (home_goals == 1) & (away_goals == 0),
        (home_goals == 1) & (away_goals == 1),
    ]

    corrections = [
        1 - lambda_home * lambda_away * rho,
        1 + lambda_home * rho,
        1 + lambda_away * rho,
        1 - rho,
    ]

    return np.select(
        conditions,
        corrections,
        default=1.0,
    )


def minimum_tau_factors(
    lambda_home,
    lambda_away,
    rho,
):
    return np.array(
        [
            np.min(1 - lambda_home * lambda_away * rho),
            np.min(1 + lambda_home * rho),
            np.min(1 + lambda_away * rho),
            1 - rho,
        ]
    )


def dc_negative_log_likelihood(
    params,
    n_teams,
    home_indices,
    away_indices,
    home_goals,
    away_goals,
    weights,
):
    attack, defense, mu, h = unpack_params(params, n_teams)

    rho = params[-1]

    lambda_home, lambda_away = expected_goals(
        attack,
        defense,
        mu,
        h,
        home_indices,
        away_indices,
    )

    factors = minimum_tau_factors(
        lambda_home,
        lambda_away,
        rho,
    )

    if not np.all(np.isfinite(factors)):
        return np.inf

    if np.any(factors <= 0):
        return np.inf

    tau = tau_correction(
        home_goals,
        away_goals,
        lambda_home,
        lambda_away,
        rho,
    )

    home_log_probs = poisson.logpmf(home_goals, lambda_home)

    away_log_probs = poisson.logpmf(away_goals, lambda_away)

    log_probs = home_log_probs + away_log_probs + np.log(tau)

    return -np.sum(weights * log_probs)


def dc_probability_constraints(
    params,
    n_teams,
    home_indices,
    away_indices,
):
    attack, defense, mu, h = unpack_params(params, n_teams)

    rho = params[-1]

    lambda_home, lambda_away = expected_goals(
        np.append(attack, 0.0),
        np.append(defense, 0.0),
        mu,
        h,
        home_indices,
        away_indices,
    )

    return (
        minimum_tau_factors(
            lambda_home,
            lambda_away,
            rho,
        )
        - 1e-8
    )


def make_dc_constraints(n_teams):
    home, away = np.indices((n_teams + 1, n_teams + 1))

    mask = (home != away) | (home == n_teams)

    constraints = make_strength_constraints(n_teams)

    constraints.append(
        {
            "type": "ineq",
            "fun": dc_probability_constraints,
            "args": (
                n_teams,
                home[mask],
                away[mask],
            ),
        }
    )

    return constraints


def dixon_coles_probabilities(
    lambda_home,
    lambda_away,
    rho,
    max_goals=10,
):
    goal_range = np.arange(max_goals + 1)

    home_probs = poisson.pmf(goal_range, lambda_home)

    away_probs = poisson.pmf(goal_range, lambda_away)

    score_matrix = np.outer(home_probs, away_probs)

    home_grid, away_grid = np.meshgrid(
        goal_range,
        goal_range,
        indexing="ij",
    )

    correction = tau_correction(
        home_grid,
        away_grid,
        lambda_home,
        lambda_away,
        rho,
    )

    if not np.all(np.isfinite(correction)) or np.any(correction <= 0):
        raise ValueError("Invalid Dixon-Coles correction")

    score_matrix *= correction
    score_matrix /= score_matrix.sum()

    return {
        "A": np.triu(score_matrix, k=1).sum(),
        "D": np.trace(score_matrix),
        "H": np.tril(score_matrix, k=-1).sum(),
    }


def predict_dc_probabilities(
    params,
    fixtures,
    team_to_idx,
):
    n_teams = len(team_to_idx)

    attack, defense, mu, h = unpack_params(params, n_teams)

    rho = params[-1]

    home_idx, away_idx = encode_fixtures(
        fixtures,
        team_to_idx,
        allow_unknown=True,
    )

    lambda_home, lambda_away = expected_goals(
        np.append(attack, 0.0),
        np.append(defense, 0.0),
        mu,
        h,
        home_idx,
        away_idx,
    )

    return pd.DataFrame(
        [
            dixon_coles_probabilities(lh, la, rho)
            for lh, la in zip(lambda_home, lambda_away)
        ],
        columns=CLASS_ORDER,
        index=fixtures.index,
    )
