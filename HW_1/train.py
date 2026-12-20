import pickle
from pathlib import Path

import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

folder = Path(__file__).parent
url = "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv"
df = pd.read_csv(url)
df = df.drop_duplicates(subset=df.columns.difference(["selling_price"])).copy()
for col in ["mileage", "engine", "max_power"]:
    df[col] = pd.to_numeric(df[col].str.replace("[^0-9.]", "", regex=True), errors="coerce")

features = ["year", "km_driven", "mileage", "engine", "max_power", "seats"]
X = df[features].fillna(df[features].median()).astype({"engine": int, "seats": int})
scaler = StandardScaler().set_output(transform="pandas")
model = ElasticNet(alpha=0.5).fit(scaler.fit_transform(X), df["selling_price"])

with open(folder / "model.pickle", "wb") as file:
    pickle.dump({"model": model, "scaler": scaler, "feature_names": features}, file)

df[["year", "selling_price"]].to_csv(folder / "eda.csv", index=False)
X.head(5).to_csv(folder / "example.csv", index=False)
