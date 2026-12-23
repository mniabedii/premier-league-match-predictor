# Premier League Match Predictor

From the repository root, install the project dependencies and start the local web server.

```sh
python -m pip install -r requirements.txt
python -m src.web
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000), select two different teams, and click **Predict**.

If port 8000 is in use, run `python -m src.web --port 0` to choose an available port, then open the URL printed in the terminal.

The app uses the selected feature-based Poisson pipeline from `notebooks/09_final_evaluation.ipynb`. It fits the two goal models once per server process using the notebook's training and validation seasons. The dropdowns list teams from the latest season in `data/processed/matches.csv`, and predictions use that season's form through its latest completed match. Restart the server after updating the processed data.

`src/prediction.py` provides the team list and home, draw, and away probabilities. Future models can use the same interface without changes to the page.
