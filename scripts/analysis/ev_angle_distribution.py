import pandas as pd
from pybaseball import statcast
import matplotlib.pyplot as plt
from collections import Counter
import seaborn as sns
import numpy as np
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "data" / "raw" / "pa_data.csv"

pd.set_option('display.max_columns', None)

save_dir = PROJECT_ROOT / "outputs" / "figures" / "data_distribution"
os.makedirs(save_dir, exist_ok=True)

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
df = df[~df['des'].str.contains('inside', na = False)]

df = df[df['bb_type'].notna()]
df = df[~df['bb_type'].isin(['ground_ball', 'popup'])]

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

df_hr = df[df['events'] == 'home_run']

print(
    df[
    (df['spray_angle'] >= 15) & 
    (df['spray_angle'] <= 45) &
    (df['launch_angle'] <= 10) &
    (df['home_team'] == 'CIN') &
    (df['events'] == 'home_run')]
    )

# =====================
# launch speed / angle distributions
# =====================
cnt_velo = Counter(df['launch_speed'])
cnt_angle = Counter(df['launch_angle'])

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].bar(cnt_velo.keys(), cnt_velo.values())
axes[0].axvline(df_hr['launch_speed'].min(), color='red')
axes[0].set_title('Launch Speed Distribution')

axes[1].bar(cnt_angle.keys(), cnt_angle.values())
axes[1].axvline(df_hr['launch_angle'].min(), color='red')
axes[1].axvline(df_hr['launch_angle'].max(), color='red')
axes[1].set_title('Launch Angle Distribution')

plt.tight_layout()
plt.savefig(f'{save_dir}/launch_speed_angle_distribution.png', dpi=300)
plt.close()

# =====================
# HR physics summary heatmaps
# =====================
hr_physics_summary = (
    df[df['is_homerun'] == 1]
    .groupby(['home_team', 'spray_bucket'])
    .agg({
        'launch_speed': ['min', 'max'],
        'launch_angle': ['min', 'max']
    })
)

hr_physics_summary.columns = [f'{c}_{s}' for c, s in hr_physics_summary.columns]
hr_physics_summary = hr_physics_summary.reset_index()

physics_metrics = [
    'launch_speed_min',
    'launch_speed_max',
    'launch_angle_min',
    'launch_angle_max'
]

for metric in physics_metrics:
    pivoted = hr_physics_summary.pivot(
        index='home_team',
        columns='spray_bucket',
        values=metric
    )[buckets]

    pivoted.columns = [c.upper() for c in pivoted.columns]
    pivoted_norm = (pivoted - pivoted.min()) / (pivoted.max() - pivoted.min())

    plt.figure(figsize=(10, 12))
    sns.heatmap(
        pivoted_norm,
        annot=pivoted,
        fmt='.1f',
        cmap='RdBu_r',
        cbar_kws={'label': 'Scaled'}
    )
    plt.title(metric)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/heatmap_{metric}.png', dpi=300)
    plt.close()

# =====================
# HR rate summary
# =====================
summary = (
    df
    .groupby(['home_team', 'spray_bucket'])
    .agg(
        total_batted_balls=('is_homerun', 'size'),
        home_runs=('is_homerun', 'sum')
    )
    .reset_index()
    .pivot(index='home_team', columns='spray_bucket')
)

summary.columns = [f'{s}_{b}' for s, b in summary.columns]
summary = summary.fillna(0)

for b in buckets:
    summary[f'hr_rate_{b}'] = (
        summary[f'home_runs_{b}'] /
        summary[f'total_batted_balls_{b}'].replace(0, np.nan) * 100
    ).fillna(0)

rate_df = summary[[f'hr_rate_{b}' for b in buckets]]
rate_df.columns = [b.upper() for b in buckets]

rate_norm = (rate_df - rate_df.min()) / (rate_df.max() - rate_df.min())

plt.figure(figsize=(12, 15))
sns.heatmap(
    rate_norm,
    annot=rate_df,
    fmt='.1f',
    cmap='RdBu_r',
    cbar_kws={'label': 'HR Rate (%)'}
)
plt.title('Home Run Efficiency by Stadium and Spray Direction')
plt.tight_layout()
plt.savefig(f'{save_dir}/hr_rate_heatmap.png', dpi=300)
plt.close()
