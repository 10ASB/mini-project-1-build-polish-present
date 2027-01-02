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
# Compare error rates using each zone's actual positive and negative counts.
audit = pd.DataFrame({'zone': b.warehouse_zone, 'actual': d, 'predicted': p})
totals = np.zeros((2, 2), dtype=int)
for zone, rows in audit.groupby('zone', dropna=False):
    matrix = confusion_matrix(rows.actual, rows.predicted, labels=[0, 1])
    totals += matrix
    tn, fp, fn, tp = matrix.ravel()
    recall = f'{tp/(tp+fn):.1%}' if tp+fn else 'undefined'
    false_alarm = f'{fp/(tn+fp):.1%}' if tn+fp else 'undefined'
    print(f'Zone {zone} (n={len(rows)}): recall {recall}, false alarm rate {false_alarm}')
np.testing.assert_array_equal(totals, confusion_matrix(d, p, labels=[0, 1]))
