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
import shap
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "data" / "raw" / "pa_preprocessed.csv"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures" / "threshold_sweeps"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

pd.set_option('display.max_columns', None)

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
    DATA_FILE,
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
thresholds = np.round(np.arange(0.60, 0.82, 0.01), 2)
teams = df['home_team'].unique()

records = []
proba_storage = {}

for team in teams:
    df_team = df[df['home_team'] == team]

    for bucket in buckets:
        df_tb = df_team[df_team['spray_bucket'] == bucket]

        if len(df_tb) < 100 : 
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

        proba_storage[(team,bucket)] = (y_test, y_proba, X_test, model)

        for th in thresholds:
            y_pred = (y_proba >= th).astype(int)
            records.append({
                'home_team': team,
                'bucket': bucket,
                'threshold': th,
                'f1': f1_score(y_test, y_pred, zero_division=0)
            })

perf_df = pd.DataFrame(records)
best_thresholds = perf_df.groupby(['bucket', 'threshold'])['f1'].mean().reset_index()
best_thresholds = best_thresholds.loc[best_thresholds.groupby('bucket')['f1'].idxmax()]

final_results = []

for bucket in buckets:
    target_threshold = best_thresholds[best_thresholds['bucket'] == bucket]['threshold'].values[0]

    for (team, bkt), (y_test, y_proba, X_test, model) in proba_storage.items():
        if bkt!= bucket: continue

        y_pred = (y_proba >= target_threshold).astype(int)

        def current_custom_scorer(m, X_inp, y_inp):
            p = m.predict_proba(X_inp)[:,1]
            return f1_score(y_inp, (p >= target_threshold).astype(int), zero_division=0)
        
        r = permutation_importance(
            model, X_test, y_test, n_repeats=20,
            random_state=32, scoring = current_custom_scorer
        )  

        imp = pd.Series(r.importances_mean, index = ['launch_angle', 'launch_speed'])

        final_results.append({
            'home_team': team,
            'bucket': bucket,
            'angle_imp': imp['launch_angle'],
            'speed_imp': imp['launch_speed'],
            'total_imp': imp.sum(),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0)
        })

res_df = pd.DataFrame(final_results)

# for bucket in buckets:
#     fig, ax1 = plt.subplots(figsize = (20,10))
#     sub_df = res_df[res_df['bucket'] == bucket].copy()

#     t_val = best_thresholds.loc[
#     best_thresholds['bucket'] == bucket, 'threshold'
#     ].values[0]

#     sub_df['angle_share'] = sub_df['angle_imp'] / sub_df['total_imp']
#     sub_df['speed_share'] = sub_df['speed_imp'] / sub_df['total_imp']
#     sub_df = sub_df.sort_values('speed_share', ascending=False)
    
#     sns.barplot(data=sub_df, x='home_team', y='speed_share', ax=ax1, 
#                 palette='viridis', hue='home_team', legend=False, alpha=0.6)
#     ax1.set_ylabel('Launch Angle Importance Share', fontsize=14)
#     ax1.tick_params(axis='x', rotation=90)
    
#     ax2 = ax1.twinx()
#     sns.lineplot(data=sub_df, x='home_team', y='f1_score', ax=ax2, color='darkorange', marker='s', linewidth=3, label='F1-Score')
#     sns.lineplot(data=sub_df, x='home_team', y='precision', ax=ax2, color='red', linestyle='--', label='Precision')
#     sns.lineplot(data=sub_df, x='home_team', y='recall', ax=ax2, color='blue', linestyle=':', label='Recall')
    
#     ax2.set_ylim(0, 1.1)
#     ax2.set_ylabel('Model Metrics', fontsize=14)
    
#     plt.title(f'{bucket.upper()} Spray (Best Threshold: {t_val:.2f}): Angle Share vs Reliability', fontsize=18)
#     plt.legend(loc='upper right')
#     plt.tight_layout()
#     plt.savefig(f'sweep/speed_ratio_{bucket}_sweep.png')

for bucket in buckets:
    fig, ax1 = plt.subplots(figsize=(22, 11))
    sub_df = res_df[res_df['bucket'] == bucket].copy()
    
    t_val = best_thresholds.loc[best_thresholds['bucket'] == bucket, 'threshold'].values[0]

    sub_df['angle_share'] = sub_df['angle_imp'] / sub_df['total_imp']
    sub_df['speed_share'] = sub_df['speed_imp'] / sub_df['total_imp']
    sub_df = sub_df.sort_values('speed_share', ascending=False)

    sns.barplot(data=sub_df, x='home_team', y=[1]*len(sub_df), color='lightgray', ax=ax1, label='Launch Angle')
    sns.barplot(data=sub_df, x='home_team', y='speed_share', palette='viridis', hue='home_team', ax=ax1, alpha=0.85, legend=False)

    for i, p in enumerate(ax1.patches[:len(sub_df)]):
        speed_val = sub_df.iloc[i]['speed_share']
        angle_val = sub_df.iloc[i]['angle_share']
        
        ax1.text(p.get_x() + p.get_width()/2., speed_val/2, f'Speed\n{speed_val:.1%}', 
                 ha="center", va="center", color='white', fontweight='bold', fontsize=9)
        ax1.text(p.get_x() + p.get_width()/2., speed_val + (1-speed_val)/2, f'Angle\n{angle_val:.1%}', 
                 ha="center", va="center", color='black', fontweight='bold', fontsize=9)

    ax1.set_ylabel('Importance Share (Bottom: Speed / Top: Angle)', fontsize=14)
    ax1.set_ylim(0, 1.1)
    ax1.tick_params(axis='x', rotation=90)
    
    ax2 = ax1.twinx()
    sns.lineplot(data=sub_df, x='home_team', y='f1_score', ax=ax2, color='darkorange', marker='s', linewidth=3, label='F1-Score')
    sns.lineplot(data=sub_df, x='home_team', y='precision', ax=ax2, color='red', linestyle='--', alpha=0.7, label='Precision')
    
    ax2.set_ylim(0, 1.1)
    ax2.set_ylabel('Model Metrics', fontsize=14)
    
    plt.title(f'{bucket.upper()} Spray (Best Threshold: {t_val:.2f}): Feature Importance Breakdown', fontsize=18)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f'stacked_ratio_{bucket}_sweep.png', dpi=300)
