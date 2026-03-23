# Name: Indra Varma 

import mlflow
import pandas as pd
import numpy as np
import time
import joblib
import os

mlflow.set_experiment("SKCT_XXXXX_Portfolio")

df = pd.read_csv("data.csv")
returns = df.pct_change().dropna()

best_sharpe = -999
best_model = None

for i in range(12):
    with mlflow.start_run():
        start = time.time()

        np.random.seed(i)
        weights = np.random.random(len(returns.columns))
        weights /= np.sum(weights)

        mean_returns = returns.mean()
        cov_matrix = returns.cov()

        portfolio_return = np.dot(weights, mean_returns)
        portfolio_risk = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        sharpe = portfolio_return / portfolio_risk

        end = time.time()

        joblib.dump(weights, "model.pkl")
        size_mb = os.path.getsize("model.pkl") / (1024 * 1024)

        mlflow.log_metric("return", float(portfolio_return))
        mlflow.log_metric("risk", float(portfolio_risk))
        mlflow.log_metric("sharpe_ratio", float(sharpe))
        mlflow.log_metric("training_time_seconds", end - start)
        mlflow.log_metric("model_size_mb", size_mb)

        mlflow.log_param("random_seed", i)

        mlflow.set_tags({
            "student_name": "Indra Varma",
            "roll_number": "XXXXX",
            "dataset": "Portfolio"
        })

        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_model = weights

joblib.dump(best_model, "best_model.pkl")
mlflow.log_artifact("best_model.pkl")
