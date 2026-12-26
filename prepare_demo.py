"""Synthetic demo only. From the repo root run python prepare_demo.py, then
python -m uvicorn api.main:app and python -m streamlit run app.py in separate terminals.
Install dependencies with python -m pip install -r REQ.txt
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline

root = Path(__file__).resolve().parent
csv = root / "internB_delivery_delays_processed.csv"
model = root / "models" / "best_model.pkl"
if csv.exists() or model.exists():
    raise SystemExit("Use a clean checkout to avoid mixing demo and original files.")

rng = np.random.default_rng(42)
categories = {
    "customer_city": ["Mysuru", "Bengaluru"],
    "product_category": ["Books", "Games"],
    "courier_partner": ["Local", "Express"],
    "warehouse_zone": list("ABCDE"),
    "payment_mode": ["Card", "Cash"]
}
data = pd.DataFrame({k: rng.choice(v, 500) for k, v in categories.items()})
data["product_weight_kg"] = rng.uniform(0, 10, 500)
data["discount_pct"] = rng.uniform(0, 50, 500)
data["promised_delivery_days"] = rng.integers(1, 7, 500)
days = 1 + data.product_weight_kg / 4 + (data.courier_partner == "Local") + rng.normal(size=500)
target = (days > data.promised_delivery_days).astype(int)
encoder = make_column_transformer(
    (OneHotEncoder(handle_unknown="ignore"), list(categories)), remainder="passthrough")
pipeline = make_pipeline(encoder, RandomForestClassifier(n_estimators=50, random_state=42))
pipeline.fit(data, target)
model.parent.mkdir(exist_ok=True)
with model.open("xb") as stream:
    joblib.dump(pipeline, stream)
data.to_csv(csv, index=False, mode="x")
print("Synthetic demo only. Keep generated artifacts local.")
