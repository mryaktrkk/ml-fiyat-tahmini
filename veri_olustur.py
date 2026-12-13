import os
import pandas as pd
from sklearn.datasets import fetch_california_housing

os.makedirs("data", exist_ok=True)
data = fetch_california_housing(as_frame=True)
df = data.frame
df["price"] = (df["MedHouseVal"] * 100000).round(2)
df = df.drop(columns=["MedHouseVal"])
df.to_csv("data/dataset.csv", index=False)
print("Veri seti olusturuldu! Boyut:", df.shape)
