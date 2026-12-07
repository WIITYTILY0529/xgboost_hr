from pathlib import Path as _WorkspacePath
BASEBALL_WORKSPACE_ROOT = _WorkspacePath(__file__).resolve().parents[4]

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_score
from sklearn.metrics import f1_score, precision_score, recall_score, make_scorer
from sklearn.metrics import precision_recall_curve

pd.set_option('display.max_columns', None)

# Load data
use_cols = [
    'game_date',
    'home_team',
    'bb_type',
    'hc_x',
    'hc_y',
    'launch_angle',
    'launch_speed',
    'events',
    'des'
]

df = pd.read_csv(
    str(BASEBALL_WORKSPACE_ROOT / '01_Research/09_XGboost_Hr/data/raw/pa_preprocessed.csv'),
    usecols=use_cols
)

df = df[~df['game_date'].between('2020-01-01', '2021-12-31')]
df = df[df['bb_type'].notna()]
df = df[~df['bb_type'].isin(['ground_ball', 'popup'])]
df = df[~df['des'].str.contains('inside', na = False)]

df['spray_angle'] = (
    np.arctan((df['hc_x'] - 125.42) / (198.27 - df['hc_y'])) * 180 / np.pi * 0.75
).round(1)

df['is_homerun'] = (df['events'] == 'home_run').astype(int)


df['spray_bucket'] = np.select(
    [
        (df['spray_angle'] >= -45) & (df['spray_angle'] < -15),
        (df['spray_angle'] >= -15) & (df['spray_angle'] < 15),
        (df['spray_angle'] >= 15) & (df['spray_angle'] <= 45)
    ],
    ['left', 'center', 'right'],
    default='other'
)

df = df.dropna(subset=['spray_angle', 'home_team', 'launch_angle', 'launch_speed'])
df = df[df['spray_bucket'].isin(['left', 'center', 'right'])].reset_index(drop=True)

buckets = ['left', 'center', 'right']
thresholds = np.roound(np.aragne(0.60, 0.82, 0.02), 2)
teams = df['home_team'].unique()

results = []
threshold_perf = []

def custom_f1_scorer(model, X, y):
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= 0.75).astype(int)
    return f1_score(y, preds)

for team in teams:
    df_team = df[df['home_team'] == team]

    if len(df_team) < 200:
        continue

    for bucket in buckets:
        df_tb = df_team[df_team['spray_bucket'] == bucket]

        if len(df_tb) < 100:
            continue

        X = df_tb[['launch_angle', 'launch_speed']]
        y = df_tb['is_homerun'].values

        if y.mean() < 0.01:
            continue

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=32, stratify=y
        )

        model = XGBClassifier(
            n_estimators=600,
            learning_rate=0.03,
            max_depth=5,
            scale_pos_weight = 3,
            eval_metric='aucpr',
            gamma=0.2,
            subsample=0.8,
            tree_method='hist',
            random_state=32,
            min_child_weight = 15,
            n_jobs = -1
        )  
        

        model.fit(X_train, y_train)

        y_proba = model.predict_proba(X_test)[:, 1]

        custom_threshold = 0.75
        y_pred = (y_proba >= custom_threshold).astype(int)
        # y_pred = model.predict(X_test)

        tp_rate = precision_score(y_test, y_pred, zero_division=0)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        r = permutation_importance(
            model,
            X_test,
            y_test,
            n_repeats=20,
            random_state=32,
            scoring=custom_f1_scorer,
            n_jobs=1
        )

        imp = pd.Series(
            r.importances_mean,
            index=X.columns
        )

        total = imp.sum()

        results.append({
            'home_team': team,
            'bucket': bucket,
            'angle_imp': imp['launch_angle'],
            'speed_imp': imp['launch_speed'],
            'total_imp': imp.sum(),
            'tp_rate': tp_rate,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        })

res_df = pd.DataFrame(results)
fig, axes = plt.subplots(3, 1, figsize=(20, 28))

for i, bucket in enumerate(buckets):
    sub_df = res_df[res_df['bucket'] == bucket].sort_values('total_imp', ascending=False)
    sub_df['angle_share'] = sub_df['angle_imp'] / sub_df['total_imp']
    sub_df = sub_df.sort_values('angle_share', ascending=False)

    sns.barplot(data=sub_df, x='home_team', y='angle_share', ax=axes[i], palette='viridis', hue = 'home_team', order=sub_df['home_team'], alpha=0.6)
    axes[i].set_ylabel('Total Importance (ΔAP)', fontsize=12)
    axes[i].tick_params(axis='x', rotation=90)
    
    ax2 = axes[i].twinx()
    
    sns.lineplot(data=sub_df, x='home_team', y='f1_score', ax=ax2, color='darkorange', 
                 marker='s', linewidth=3, label='F1-Score')
    
    sns.lineplot(data=sub_df, x='home_team', y='precision', ax=ax2, color='red', 
                 linestyle='--', alpha=0.6, label='Precision')

    sns.lineplot(data=sub_df, x='home_team', y='recall', ax=ax2, color='blue', 
                 linestyle=':', alpha=0.6, label='Recall')
    
    ax2.set_ylabel('Model Metrics (0~1)', fontsize=12)
    ax2.set_ylim(0, 1.1)
    
    lines, labels = axes[i].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc='upper right')
    
    axes[i].set_title(f'{bucket.upper()} Spray: Importance vs F1-Score (Model Reliability)', fontsize=16)

plt.tight_layout()
plt.show()
