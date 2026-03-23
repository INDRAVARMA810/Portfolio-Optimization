# Name: Indra Varma | Roll No: XXXXX

import pandas as pd
import numpy as np
import joblib
from datetime import datetime

print("Roll No: 727823TUAM016")
print("Timestamp:", datetime.now())

returns = pd.read_csv("processed_data.csv")
weights = joblib.load("model.pkl")

mean_returns = returns.mean()
cov_matrix = returns.cov()

ret = np.dot(weights, mean_returns)
risk = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))

print("Return:", ret)
print("Risk:", risk)
