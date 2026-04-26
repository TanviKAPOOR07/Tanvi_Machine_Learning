import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

np.random.seed(42)

normal_data = np.random.normal(loc=50, scale=5, size=100)

anomalies = np.array([100, 110, 120, 130])

data = np.concatenate([normal_data, anomalies])

df = pd.DataFrame(data, columns=["TransactionAmount"])

model = IsolationForest(contamination=0.05, random_state=42)
df["Anomaly"] = model.fit_predict(df)

df["Anomaly"] = df["Anomaly"].map({1: "Normal", -1: "Anomaly"})

print("Anomaly Detection System")
print("------------------------")

print("\nSample Data:")
print(df.head(10))

print("\nDetected Anomalies:")
print(df[df["Anomaly"] == "Anomaly"])