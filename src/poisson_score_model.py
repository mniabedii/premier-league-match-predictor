from scipy.stats import poisson
import numpy as np


def poisson_probabilities(
    lambda_home,
    lambda_away,
    max_goals=10,
):
    home_probs = [poisson.pmf(goals, mu=lambda_home) for goals in range(max_goals + 1)]

    away_probs = [poisson.pmf(goals, mu=lambda_away) for goals in range(max_goals + 1)]

    score_matrix = np.outer(home_probs, away_probs)

    p_home = np.tril(score_matrix, k=-1).sum()
    p_draw = np.trace(score_matrix)
    p_away = np.triu(score_matrix, k=1).sum()

    total = p_home + p_draw + p_away

    return {
        "A": p_away / total,
        "D": p_draw / total,
        "H": p_home / total,
    }
