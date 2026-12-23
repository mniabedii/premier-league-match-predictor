import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import BASE_FEATURES, TRAIN_SEASONS, VALIDATION_SEASON
from src.data_preparation import PROJECT_ROOT
from src.main import build_fixture_features
from src.poisson_score_model import poisson_probabilities


class MatchPredictor:
    """Serve the selected model using the latest season's available form."""

    def __init__(self):
        data_dir = PROJECT_ROOT / "data" / "processed"
        features = pd.read_csv(data_dir / "match_features.csv")

        # Match the final fit in notebooks/09_final_evaluation.ipynb.
        fit_seasons = [*TRAIN_SEASONS, VALIDATION_SEASON]
        training = features.loc[features["season"].isin(fit_seasons)]
        self._goal_models = []
        for target in ("home_goals", "away_goals"):
            model = Pipeline([
                ("scaler", StandardScaler()),
                ("model", PoissonRegressor(alpha=0.0, max_iter=1000)),
            ])
            model.fit(training[BASE_FEATURES], training[target])
            self._goal_models.append(model)

        matches = pd.read_csv(data_dir / "matches.csv", parse_dates=["date"])
        completed = matches.loc[
            matches["result"].isin(["H", "D", "A"])
            & matches["home_goals"].notna()
            & matches["away_goals"].notna()
        ]
        latest_match = completed.loc[completed["date"].idxmax()]
        self._season = latest_match["season"]
        self._fixture_date = latest_match["date"] + pd.Timedelta(days=1)
        self._history = completed.loc[completed["season"] == self._season]
        self.teams = tuple(sorted(
            set(self._history["home_team"]) | set(self._history["away_team"])
        ))

    def predict(self, home_team, away_team):
        features = build_fixture_features(
            self._history, self._season, self._fixture_date, home_team, away_team
        )
        home_goals, away_goals = (
            model.predict(features)[0] for model in self._goal_models
        )
        probabilities = poisson_probabilities(home_goals, away_goals)
        return {
            "home": float(probabilities["H"]),
            "draw": float(probabilities["D"]),
            "away": float(probabilities["A"]),
        }
