import pandas as pd
import numpy as np
import pickle
import os

DATA_PATH=os.path.join(os.path.dirname(__file__),'..','data','creditcard.csv')
MODEL_PATH=os.path.join(os.path.dirname(__file__),'models','adaboost_model.pkl')
SCALER_PATH=os.path.join(os.path.dirname(__file__), 'models', 'scaler.pkl')

df=pd.read_csv(DATA_PATH)

df_small = df.sample(frac=0.05, random_state=42)

X=df_small.drop('Class',axis=1)
y=df_small['Class']

num_cols=X.columns.to_list()

from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
preprocessor=ColumnTransformer(
    transformers=[
        ('num',StandardScaler(),num_cols)
    ]
)

scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)
from imblearn.over_sampling import SMOTE
smote=SMOTE(random_state=42)
X_res,y_res=smote.fit_resample(X_scaled,y)

from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X_res,y_res,test_size=0.2,random_state=42,stratify=y_res)

from sklearn.pipeline import Pipeline
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
base_estimator=DecisionTreeClassifier(max_depth=2)
adaboost_model=AdaBoostClassifier(
    estimator=base_estimator,
    n_estimators=50,
    learning_rate=0.5,
    random_state=42,
    algorithm="SAMME"
)

pipeline=Pipeline(steps=[
    ('classifier',adaboost_model)
])

print(" Training AdaBoost model...")
pipeline.fit(X_train, y_train)
y_pred=pipeline.predict(X_test)

from sklearn.metrics import classification_report, accuracy_score, roc_auc_score
acc = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred)
print(f" Accuracy: {acc:.4f}, ROC-AUC: {roc_auc:.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

os.makedirs(os.path.dirname(MODEL_PATH),exist_ok=True)

with open(MODEL_PATH, 'wb') as f:
    pickle.dump(pipeline, f)

with open(SCALER_PATH, 'wb') as f:
    pickle.dump(scaler, f)

print(f"\n Model saved to: {MODEL_PATH}")
print(f"Scaler saved to: {SCALER_PATH}")




