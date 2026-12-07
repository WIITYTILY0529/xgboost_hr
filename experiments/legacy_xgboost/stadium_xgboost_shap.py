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
from sklearn.preprocessing import LabelEncoder
import seaborn as sns
from sklearn.inspection import permutation_importance

pd.set_option('display.max_columns', None)
df = statcast('2025-05-01', '2025-05-01')

df = df[df['bb_type'].notna()]
df = df[~df['bb_type'].isin(['ground_ball', 'None'])]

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


# le = LabelEncoder()
# df['home_team_encoded'] = le.fit_transform(df['home_team'])

buckets = ['left', 'center', 'right']

df = df.dropna(subset=['home_team', 'launch_angle', 'launch_speed', 'spray_angle'])

df['is_homerun'] = (df['events'] == 'home_run').astype(int)
df = df.reset_index(drop=True)

models = {}
feature_importance = []
test_sets = {}

all_team_shap = []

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
    scale_pos_weight=15.04,
    eval_metric='aucpr',
    tree_method='hist',
    n_jobs=-1
    )
    
    model.fit(X_train_b, y_train_b)

    ax = plot_importance(model)
    models[bucket] = model
    test_sets[bucket] = X_test_b

    explainer = shap.Explainer(model.predict_proba, X_train_b)    
    shap_values = explainer.shap_values(X_test_b)

    vals = shap_values.values if hasattr(shap_values, "values") else shap_values

    if vals.ndim == 3:
        shap_hr = vals[:, :, 1]
    else:
        shap_hr = vals

    shap_df = pd.DataFrame(
        shap_hr,
        columns=X_test_b.columns,
        index=X_test_b.index
    )

    shap_df['home_team'] = df_bucket.loc[X_test_b.index, 'home_team']
    
    team_shap = (
        shap_df
        .groupby('home_team')[['launch_angle', 'launch_speed']]
        .apply(lambda x: np.abs(x).mean())
    )

    team_shap['bucket'] = bucket
    team_shap['home_team'] = team_shap.index
    all_team_shap.append(team_shap.reset_index(drop=True))

all_team_shap_df = pd.concat(all_team_shap, ignore_index=True)
all_team_shap_df['total'] = all_team_shap_df['launch_angle'] + all_team_shap_df['launch_speed']

# Compute shares (values between 0 and 1)
all_team_shap_df['angle_ratio'] = all_team_shap_df['launch_angle'] / all_team_shap_df['total']
all_team_shap_df['speed_ratio'] = all_team_shap_df['launch_speed'] / all_team_shap_df['total']

# Melt for plotting
plot_ratio_df = all_team_shap_df.melt(
    id_vars=['home_team', 'bucket'],
    value_vars=['angle_ratio', 'speed_ratio'],
    var_name='feature',
    value_name='ratio'
)

# 2. Plot by direction (bucket)

buckets = ['left', 'center', 'right']
# Order home_team by angle_ratio within each bucket
order_dict = {}
for bucket in buckets:
    order = (
        all_team_shap_df[all_team_shap_df['bucket'] == bucket]
        .sort_values('angle_ratio', ascending=False)
        ['home_team']
        .tolist()
    )
    order_dict[bucket] = order

fig, axes = plt.subplots(3, 1, figsize=(15, 18))

for i, bucket in enumerate(buckets):
    sub_df = plot_ratio_df[plot_ratio_df['bucket'] == bucket]

    sns.barplot(
        data=sub_df,
        x='home_team',
        y='ratio',
        hue='feature',
        order=order_dict[bucket],
        ax=axes[i],
        palette={'angle_ratio': '#3498db', 'speed_ratio': '#e74c3c'}
    )

    axes[i].set_title(f'Relative Importance in {bucket.upper()} Spray (Total = 1.0)', fontsize=15)
    axes[i].set_ylim(0, 1.2)
    axes[i].axhline(0.5, color='gray', linestyle='--', alpha=0.5)
    axes[i].legend(title='Feature Ratio', loc='upper right')
    axes[i].set_ylabel('Proportion')
    axes[i].tick_params(axis='x', rotation=90)

plt.show()