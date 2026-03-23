# Name: Indra Varma | Roll No: XXXXX

import pandas as pd
from datetime import datetime

print("Roll No: 727823TUAM016")
print("Timestamp:", datetime.now())

df = pd.read_csv("data.csv")
returns = df.pct_change().dropna()
returns.to_csv("processed_data.csv")

print("Data Prep Done")
