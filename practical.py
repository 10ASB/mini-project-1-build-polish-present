"""Run after prepare_demo.py. Independent synthetic benchmark. Requires pandas numpy scikit-learn."""
import pandas as pd
import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

data = pd.read_csv('internB_delivery_delays_processed.csv')
# Regenerate illustrative labels independently of the API training run.
rng = np.random.default_rng(17)
days = 1 + data.product_weight_kg/4 + (data.courier_partner=='Local') + rng.normal(size=len(data))
y = (days > data.promised_delivery_days).astype(int)
cats = ['warehouse_zone','courier_partner','payment_mode','customer_city','product_category']
a,b,c,d = train_test_split(data[cats+['product_weight_kg','discount_pct','promised_delivery_days']],
                           y,random_state=42,stratify=y)
candidates = []
for clf in [DummyClassifier(strategy='prior'),LogisticRegression(max_iter=1000),
            RandomForestClassifier(random_state=42)]:
    model = make_pipeline(make_column_transformer((OneHotEncoder(handle_unknown='ignore'),cats),
                                                  remainder='passthrough'),clf)
    score = cross_val_score(model,a,c,scoring='f1',cv=5).mean()
    print(type(clf).__name__,'CV F1',score)
    candidates.append((score,model))
best = max(candidates,key=lambda item:item[0])[1].fit(a,c)
p = best.predict(b)
print('Synthetic holdout',confusion_matrix(d,p),classification_report(d,p,zero_division=0))
assert len(p)==len(d)
