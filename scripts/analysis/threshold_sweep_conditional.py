import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import f1_score, precision_score, recall_score
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "data" / "raw" / "pa_preprocessed.csv"

# 1. Load and preprocess data
pd.set_option('display.max_columns', None)

use_cols = [
    'game_date', 'home_team', 'bb_type', 'hc_x', 'hc_y',
    'launch_angle', 'launch_speed', 'events', 'des'
]

# Check that the path matches your environment
df = pd.read_csv(
    DATA_FILE,
    usecols=use_cols
)

# Basic filtering: exclude the COVID seasons and keep valid batted balls
df = df[~df['game_date'].between('2020-01-01', '2021-12-31')]
df = df[df['bb_type'].notna()]
df = df[~df['bb_type'].isin(['ground_ball', 'popup'])]
df = df[~df['des'].str.contains('inside', na=False)]

# Spray angle (left field -45 to right field 45 degrees)
df['spray_angle'] = (
    np.arctan((df['hc_x'] - 125.42) / (198.27 - df['hc_y'])) * 180 / np.pi * 0.75
).round(1)

df['is_homerun'] = (df['events'] == 'home_run').astype(int)

# Spray-direction buckets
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

# 2. Conditional permutation importance
def get_conditional_angle_imp(model, X_test, y_test, threshold, n_repeats=20):
    """
    Angle importance with speed controlled: launch angles are shuffled only within 5 mph speed bins
    """
    X_tmp = X_test.copy()
    X_tmp['speed_bin'] = (X_tmp['launch_speed'] // 5) * 5
    
    y_proba = model.predict_proba(X_test)[:, 1]
    baseline_score = f1_score(y_test, (y_proba >= threshold).astype(int), zero_division=0)
    
    diffs = []
    for _ in range(n_repeats):
        X_permuted = X_test.copy()
        for s_bin in X_tmp['speed_bin'].unique():
            idx = X_tmp[X_tmp['speed_bin'] == s_bin].index
            if len(idx) > 0:
                X_permuted.loc[idx, 'launch_angle'] = np.random.permutation(X_test.loc[idx, 'launch_angle'].values)
        
        perm_proba = model.predict_proba(X_permuted)[:, 1]
        perm_score = f1_score(y_test, (perm_proba >= threshold).astype(int), zero_division=0)
        diffs.append(baseline_score - perm_score)
        
    return np.mean(diffs)

# 3. Train models and search for the best threshold
buckets = ['left', 'center', 'right']
thresholds = np.round(np.arange(0.60, 0.82, 0.01), 2)
teams = df['home_team'].unique()

records = []
proba_storage = {}

print("Training models and finding thresholds...")
for team in teams:
    df_team = df[df['home_team'] == team]
    for bucket in buckets:
        df_tb = df_team[df_team['spray_bucket'] == bucket]
        if len(df_tb) < 100: continue # minimum sample size
        
        X = df_tb[['launch_angle', 'launch_speed']]
        y = df_tb['is_homerun'].values
        if y.mean() < 0.01: continue # skip groups with a home run rate below 1%

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=32, stratify=y
        )

        model = XGBClassifier(
            n_estimators=600, learning_rate=0.03, max_depth=5,
            scale_pos_weight=3, eval_metric='aucpr', random_state=32, n_jobs=-1
        )  
        model.fit(X_train, y_train)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        proba_storage[(team, bucket)] = (y_test, y_proba, X_test, model)

        for th in thresholds:
            f1 = f1_score(y_test, (y_proba >= th).astype(int), zero_division=0)
            records.append({'bucket': bucket, 'threshold': th, 'f1': f1})

perf_df = pd.DataFrame(records)
best_thresholds = perf_df.groupby(['bucket', 'threshold'])['f1'].mean().reset_index()
best_thresholds = best_thresholds.loc[best_thresholds.groupby('bucket')['f1'].idxmax()]

final_results = []
print("Calculating conditional importance...")

for bucket in buckets:
    target_threshold = best_thresholds[best_thresholds['bucket'] == bucket]['threshold'].values[0]

    for (team, bkt), (y_test, y_proba, X_test, model) in proba_storage.items():
        if bkt != bucket: continue

        y_pred_base = (y_proba >= target_threshold).astype(int)
        base_f1 = f1_score(y_test, y_pred_base, zero_division=0)

        speed_diffs = []
        for _ in range(10):
            X_p_speed = X_test.copy()
            X_p_speed['launch_speed'] = np.random.permutation(X_p_speed['launch_speed'].values)
            speed_proba = model.predict_proba(X_p_speed)[:, 1]
            p_f1 = f1_score(y_test, (speed_proba >= target_threshold).astype(int), zero_division=0)
            speed_diffs.append(base_f1 - p_f1)
        speed_imp = max(0, np.mean(speed_diffs))

        angle_imp = max(0, get_conditional_angle_imp(model, X_test, y_test, target_threshold))

        total_imp = speed_imp + angle_imp if (speed_imp + angle_imp) > 0 else 1e-6

        final_results.append({
            'home_team': team,
            'bucket': bucket,
            'angle_imp': angle_imp,
            'speed_imp': speed_imp,
            'total_imp': total_imp,
            'f1_score': base_f1,
            'precision': precision_score(y_test, y_pred_base, zero_division=0),
            'recall': recall_score(y_test, y_pred_base, zero_division=0)
        })

res_df = pd.DataFrame(final_results)

for bucket in buckets:
    fig, ax1 = plt.subplots(figsize=(20, 10))
    sub_df = res_df[res_df['bucket'] == bucket].copy()
    t_val = best_thresholds.loc[best_thresholds['bucket'] == bucket, 'threshold'].values[0]

    sub_df['speed_share'] = sub_df['speed_imp'] / sub_df['total_imp']
    sub_df['angle_share'] = sub_df['angle_imp'] / sub_df['total_imp']
    sub_df = sub_df.sort_values('speed_share', ascending=False)

    sns.barplot(data=sub_df, x='home_team', y=[1]*len(sub_df), color='lightgray', ax=ax1, label='Launch Angle')
    sns.barplot(data=sub_df, x='home_team', y='speed_share', palette='viridis', hue='home_team', ax=ax1, alpha=0.8, legend=False)

    for i, p in enumerate(ax1.patches[:len(sub_df)]):
        s_val = sub_df.iloc[i]['speed_share']
        a_val = sub_df.iloc[i]['angle_share']
        ax1.text(p.get_x() + p.get_width()/2., s_val/2, f'Speed\n{s_val:.1%}', 
                 ha="center", va="center", color='white', fontweight='bold', fontsize=9)
        ax1.text(p.get_x() + p.get_width()/2., s_val + (1-s_val)/2, f'Angle\n{a_val:.1%}', 
                 ha="center", va="center", color='black', fontweight='bold', fontsize=9)

    ax1.set_ylabel('Importance Share (Conditional Permutation)', fontsize=14)
    ax1.tick_params(axis='x', rotation=90)
    
    ax2 = ax1.twinx()
    sns.lineplot(data=sub_df, x='home_team', y='f1_score', ax=ax2, color='darkorange', marker='s', linewidth=3, label='F1-Score')
    ax2.set_ylim(0, 1.1)
    
    plt.title(f'{bucket.upper()} Spray (Conditional Importance, Threshold: {t_val:.2f})', fontsize=18)
    plt.tight_layout()
    plt.show()
