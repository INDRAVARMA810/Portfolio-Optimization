# Name: Indra Varma | Roll No: XXXXX

import pandas as pd
import numpy as np
import joblib
from datetime import datetime

print("Roll No: 727823TUAM016")
print("Timestamp:", datetime.now())

returns = pd.read_csv("processed_data.csv")

weights = np.random.random(len(returns.columns))
weights /= np.sum(weights)

joblib.dump(weights, "model.pkl")

print("Training Done")
