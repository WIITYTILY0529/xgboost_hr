from pathlib import Path as _WorkspacePath
BASEBALL_WORKSPACE_ROOT = _WorkspacePath(__file__).resolve().parents[4]

import pandas as pd
from sklearn.metrics import roc_auc_score
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import shap
import re
from xgboost import plot_importance
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.tree import plot_tree


df = pd.read_csv(str(BASEBALL_WORKSPACE_ROOT / '01_Research/09_XGboost_Hr/data/raw/savant_data-7.csv'))

df['spray_angle'] = round(np.arctan((df['hc_x'] - 125.42)/(198.27-df['hc_y']))*180/np.pi*0.75,1)
df['is_homerun'] = (df['events'] == 'home_run')

df.loc[df['stand'] == 'L', 'spray_angle'] *= -1

def clean_to_float(val):
    try:
        if pd.isna(val): return np.nan
        cleaned = re.sub(r'[^0-9.\-Ee]', '', str(val))
        return float(cleaned)
    except:
        return np.nan

cols_to_clean = ['launch_angle', 'launch_speed', 'hc_x', 'hc_y']
for col in cols_to_clean:
    df[col] = df[col].apply(clean_to_float)


df = df.dropna(subset=['spray_angle', 'launch_angle', 'launch_speed'])

df['spray_bucket'] = np.select(
    [
        (df['spray_angle'] < -15) & (df['spray_angle'] >=-45),
        (df['spray_angle'] >= -15) & (df['spray_angle'] < 15),
        (df['spray_angle'] >= 15) & (df['spray_angle'] <= 45)
    ],
    ['pull', 'straight', 'push'],
    default='other'
)

        
buckets = ['pull', 'straight', 'push']

cols_to_fix = ['launch_angle', 'launch_speed']

df_sub = df[['launch_angle', 'launch_speed']]

df = df.dropna(subset=['launch_angle', 'launch_speed', 'spray_angle'])

df['is_homerun'] = (df['events'] == 'home_run').astype(str)

models = {}
feature_importance = []
test_sets = {}

for bucket in buckets:
    df_bucket = df[df['spray_bucket'] == bucket]
    train_cols = ['launch_angle', 'launch_speed']

    X = df_bucket[train_cols].astype(str) #.to_numpy()
    y = df_bucket['is_homerun'].values

    X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(X, y, test_size=0.25, random_state=32, stratify=y)

    clf = DecisionTreeClassifier(random_state=2)
    clf.fit(X_train_b, y_train_b)

    y_pred = clf.predict(X_test_b)
    clf_score = accuracy_score(y_pred, y_test_b)
    
    plt.figure(figsize=(20,10))

    plot_tree(clf, max_depth=3, feature_names=list(X.columns), class_names=['no_homerun', 'homerun'],
          filled=True, rounded=True, fontsize=10) 
    plt.title(f'{bucket} tree')
    plt.show()

    print("clf_score: ",clf_score)