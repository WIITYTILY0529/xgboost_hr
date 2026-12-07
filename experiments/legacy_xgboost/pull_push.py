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
from pybaseball import statcast

pd.set_option('display.max_columns', None)
df1 = statcast('2025-05-01', '2025-05-01')

# print(df1.head())

df1['spray_angle'] = round(np.arctan((df1['hc_x'] - 125.42)/(198.27-df1['hc_y']))*180/np.pi*0.75,1)
df1['is_homerun'] = (df1['events'] == 'home_run')
df1.loc[df1['stand'] == 'L', 'spray_angle'] *= -1

df1['spray_bucket'] = np.select(
    [
        (df1['spray_angle'] < -15) & (df1['spray_angle'] >=-45),
        (df1['spray_angle'] >= -15) & (df1['spray_angle'] < 15),
        (df1['spray_angle'] >= 15) & (df1['spray_angle'] <= 45)
    ],
    ['left', 'center', 'right'],
    default='other'
)

df = pd.read_csv(str(BASEBALL_WORKSPACE_ROOT / '01_Research/09_XGboost_Hr/data/raw/savant_data-7.csv'))

df['spray_angle'] = round(np.arctan((df['hc_x'] - 125.42)/(198.27-df['hc_y']))*180/np.pi*0.75,1)
df['is_homerun'] = (df['events'] == 'home_run')

df.loc[df['stand'] == 'L', 'spray_angle'] *= -1

df = df.dropna(subset=['spray_angle', 'launch_angle', 'launch_speed'])

df['spray_bucket'] = np.select(
    [
        (df['spray_angle'] < -15) & (df['spray_angle'] >=-45),
        (df['spray_angle'] >= -15) & (df['spray_angle'] < 15),
        (df['spray_angle'] >= 15) & (df['spray_angle'] <= 45)
    ],
    ['pull', 'straight', 'opposite'],
    default='other'
)
        
buckets = ['pull', 'straight', 'opposite']

cols_to_fix = ['launch_angle', 'launch_speed']

df_sub = df[['launch_angle', 'launch_speed']]

df = df.dropna(subset=['launch_angle', 'launch_speed', 'spray_angle'])

df['is_homerun'] = (df['events'] == 'home_run').astype(int)

models = {}
feature_importance = []
test_sets = {}

for bucket in buckets:
    df_bucket = df[df['spray_bucket'] == bucket]
    train_cols = ['launch_angle', 'launch_speed']

    X = df_bucket[train_cols].astype(float).to_numpy()
    y = df_bucket['is_homerun'].values

    X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(X, y, test_size=0.25, random_state=32, stratify=y)

    model = XGBClassifier(n_estimators = 500, learning_rate = 0.1, max_depth = 4, random_state = 32, scale_pos_weight=15.04, eval_metric = 'aucpr')
    model.fit(X_train_b, y_train_b)

    ax = plot_importance(model)
    models[bucket] = model
    test_sets[bucket] = X_test_b

    explainer = shap.Explainer(model.predict_proba, X_train_b)    
    shap_values = explainer(X_test_b)

    if len(shap_values.shape) == 3:
        shap_hr = shap_values.values[:, :, 1]
    else:
        shap_hr = shap_values.values

    mean_abs_shap = np.abs(shap_hr).mean(axis = 0)
    
    print(bucket, mean_abs_shap)

    for feature, value in zip(train_cols, mean_abs_shap):
        feature_importance.append({
            'bucket' : bucket,
            'feature' : feature,
            'mean_abs_shap' : value
        })
    # shap.summary_plot(shap_values[:, :, 1], X_test_b)
    
fi_df = pd.DataFrame(feature_importance)

print(fi_df)

pivot_df = fi_df.pivot(
    index='bucket',
    columns='feature',
    values='mean_abs_shap'
)

pivot_df.plot(
    kind='bar',
    figsize=(8, 5)
)

plt.ylabel('Mean |SHAP value|')
plt.title('Home Run Feature Importance by Spray Bucket')
plt.xticks(rotation=0)
plt.tight_layout()
# plt.show()