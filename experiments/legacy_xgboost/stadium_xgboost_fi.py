import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
from pybaseball import statcast
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

pd.set_option('display.max_columns', None)
df = statcast('2021-08-01', '2024-12-31')

df = df[df['bb_type'].notna()]
df = df[~df['bb_type'].isin(['ground_ball', 'None'])]

hr = len(df[df['events'] == 'home_run'])
den = len(df)

df['spray_angle'] = round(np.arctan((df['hc_x'] - 125.42)/(198.27-df['hc_y']))*180/np.pi*0.75,1)
df['is_homerun'] = (df['events'] == 'home_run')

df = df.dropna(subset=['spray_angle'])

df['spray_bucket'] = np.select(
    [
        (df['spray_angle'] < -15) & (df['spray_angle'] >=-45),
        (df['spray_angle'] >= -15) & (df['spray_angle'] < 15),
        (df['spray_angle'] >= 15) & (df['spray_angle'] <= 45)
    ],
    ['left', 'center', 'right'],
    default='other'
)

buckets = ['left', 'center', 'right']

df = df.dropna(subset=['home_team', 'launch_angle', 'launch_speed', 'spray_angle'])

df['is_homerun'] = (df['events'] == 'home_run').astype(int)
df = df.reset_index(drop=True)

models = {}
feature_importance = []
test_sets = {}

all_team_shap = []
all_team_imp = []

for bucket in buckets:
    df_bucket = df[df['spray_bucket'] == bucket]
    num_cols = ['launch_angle', 'launch_speed']
    cat_cols = ['home_team']

    X_num = df_bucket[num_cols]

    X_cat = pd.get_dummies(
        df_bucket[cat_cols],
        prefix= 'park',
        drop_first= False
    )

    X = pd.concat([X_num, X_cat], axis=1)
    X = X.astype(float)
    y = df_bucket['is_homerun'].values

    X_train_b, X_test_b, y_train_b, y_test_b = train_test_split(X, y, test_size=0.25, random_state=32, stratify=y)

    model = XGBClassifier(
    n_estimators=500,
    learning_rate=0.1,
    max_depth=4,
    random_state=32,
    scale_pos_weight=12.5,
    eval_metric='aucpr',
    tree_method='hist'
    )
    
    model.fit(X_train_b, y_train_b)

    y_pred_proba = model.predict_proba(X_test_b)[:, 1]
    ap = average_precision_score(y_test_b, y_pred_proba)

    print(f'[{bucket.upper()}] Average Precision: {ap:.4f}')

    for team in df_bucket['home_team'].unique():
        team_idx = X_test_b.index[
            df_bucket.loc[X_test_b.index, 'home_team'] == team
        ]

        if len(team_idx) < 10:
            continue
        
        X_team = X_test_b.loc[team_idx]
        y_team = y_test_b[np.isin(X_test_b.index, team_idx)]

        r = permutation_importance(
            model,
            X_team,
            y_team,
            n_repeats=20,
            random_state= 32,
            scoring = 'average_precision',
            n_jobs= 1
        )

        perm_df = pd.DataFrame({
            'feature' : X_team.columns,
            'importance' : r.importances_mean
        })

        perm_df = perm_df[perm_df['feature'].isin(['launch_angle', 'launch_speed'])]

        perm_df = perm_df.set_index('feature').T
        perm_df['home_team'] = team
        perm_df['bucket'] = bucket

        all_team_imp.append(perm_df.reset_index(drop=True))
    
all_team_imp_df = pd.concat(all_team_imp, ignore_index= True)

all_team_imp_df['total'] = (
    all_team_imp_df['launch_angle'] + all_team_imp_df['launch_speed']
)

all_team_imp_df['angle_ratio'] = (
    all_team_imp_df['launch_angle'] / all_team_imp_df['total']
)

all_team_imp_df['speed_ratio'] = (
    all_team_imp_df['launch_speed'] / all_team_imp_df['total']
)

plot_df = all_team_imp_df.melt(
    id_vars=['home_team', 'bucket'],
    value_vars=['angle_ratio', 'speed_ratio'],
    var_name='feature',
    value_name='ratio'
)

order_dict = {}
for bucket in buckets:
    order_dict[bucket] = (
        all_team_imp_df[all_team_imp_df['bucket'] == bucket]
        .sort_values('angle_ratio', ascending=False)['home_team']
        .tolist()
    )

fig, axes = plt.subplots(3, 1, figsize=(15, 18))

for i, bucket in enumerate(buckets):
    sub_df = plot_df[plot_df['bucket'] == bucket]

    sns.barplot(
        data=sub_df,
        x='home_team',
        y='ratio',
        hue='feature',
        order=order_dict[bucket],
        ax=axes[i]
    )

    axes[i].set_ylim(0, 1.1)
    axes[i].set_title(f'{bucket.upper()} spray')
    axes[i].tick_params(axis='x', rotation=90)
    axes[i].set_ylabel('Proportion')

# plt.tight_layout()
plt.show()