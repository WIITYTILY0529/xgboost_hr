"""
MLB Home Run Prediction: League-Wide Analysis
==============================================

Analyzes home run probability at league level for three spray directions:
- Left field
- Center field  
- Right field

Uses XGBoost to model the relationship between launch angle, launch speed,
and home run probability.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import precision_score, f1_score, recall_score, roc_auc_score
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import matplotlib.gridspec as gridspec
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "data" / "raw" / "pa_preprocessed_2.csv"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures" / "xgboost"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

warnings.filterwarnings('ignore')

# Style settings
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 16,
})

COLORS = {
    'left': '#e74c3c',      # Red
    'center': '#3498db',    # Blue  
    'right': '#2ecc71',     # Green
    'accent': '#f39c12',
}

pd.set_option('display.max_columns', None)

# =============================================================================
# DATA LOADING AND PREPROCESSING
# =============================================================================
print("="*70)
print("MLB HOME RUN PREDICTION: LEAGUE-WIDE ANALYSIS")
print("="*70)

use_cols = [
    'game_date', 'home_team', 'bb_type', 'hc_x', 'hc_y',
    'launch_angle', 'launch_speed', 'events', 'des'
]

df = pd.read_csv(
    DATA_FILE,
    usecols=use_cols
)

# Data filtering
df = df[~df['game_date'].between('2020-01-01', '2021-12-31')]
df = df[df['bb_type'].notna()]
df = df[~df['bb_type'].isin(['ground_ball', 'popup'])]
df = df[~df['des'].str.contains('inside', na=False)]

# Calculate spray angle
df['spray_angle'] = (
    np.arctan((df['hc_x'] - 125.42) / (198.27 - df['hc_y'])) * 180 / np.pi * 0.75
).round(1)

df['is_homerun'] = (df['events'] == 'home_run').astype(int)

# Spray direction classification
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

# Filter extreme launch angles
df['is_ground_zone'] = (df['launch_angle'] < 0).astype(int)
df['is_popup_zone'] = (df['launch_angle'] > 50).astype(int)

ground_count = df['is_ground_zone'].sum()
popup_count = df['is_popup_zone'].sum()

df = df[(df['is_ground_zone'] == 0) & (df['is_popup_zone'] == 0)].copy()
df = df.reset_index(drop=True)

print(f"\n📊 Dataset Summary:")
print(f"   Total samples: {len(df):,}")
print(f"   Home runs: {df['is_homerun'].sum():,}")
print(f"   HR rate: {df['is_homerun'].mean():.2%}")
print(f"   Launch angle range: {df['launch_angle'].min():.1f}° to {df['launch_angle'].max():.1f}°")
print(f"   Filtered out: {ground_count:,} ground balls, {popup_count:,} popups")

# Distribution by spray direction
print(f"\n📍 Spray Direction Distribution:")
for bucket in ['left', 'center', 'right']:
    subset = df[df['spray_bucket'] == bucket]
    print(f"   {bucket.capitalize():>6}: {len(subset):>6,} samples ({subset['is_homerun'].mean():.2%} HR rate)")

# =============================================================================
# TRAIN LEAGUE MODELS
# =============================================================================
print("\n" + "="*70)
print("TRAINING LEAGUE-WIDE MODELS")
print("="*70)

buckets = ['left', 'center', 'right']
league_models = {}

for bucket in buckets:
    print(f"\n🎯 Training {bucket.upper()} field model...")
    
    df_bucket = df[df['spray_bucket'] == bucket]
    
    X = df_bucket[['launch_angle', 'launch_speed']]
    y = df_bucket['is_homerun'].values
    
    # Calculate optimal scale_pos_weight
    neg_count = np.sum(y == 0)
    pos_count = np.sum(y == 1)
    scale_weight = neg_count / pos_count if pos_count > 0 else 1
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    # Train XGBoost
    model = XGBClassifier(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=4,
        scale_pos_weight=scale_weight,
        eval_metric='aucpr',
        subsample=1.0,
        colsample_bytree=1.0,
        tree_method='hist',
        random_state=42,
        min_child_weight=10,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train, verbose=False)
    
    # Predictions
    y_proba = model.predict_proba(X_test)[:, 1]
    
    league_models[bucket] = {
        'model': model,
        'X_train': X_train,
        'y_train': y_train,
        'X_test': X_test,
        'y_test': y_test,
        'y_proba': y_proba,
        'n_samples': len(df_bucket),
        'scale_weight': scale_weight
    }
    
    print(f"   ✅ Model trained")
    print(f"   Samples: {len(df_bucket):,}")
    print(f"   Scale weight: {scale_weight:.2f}")
    print(f"   Test AUC: {roc_auc_score(y_test, y_proba):.3f}")

# =============================================================================
# THRESHOLD OPTIMIZATION
# =============================================================================
print("\n" + "="*70)
print("OPTIMIZING PROBABILITY THRESHOLDS")
print("="*70)

thresholds = np.arange(0.50, 0.85, 0.01)
threshold_results = []

for bucket in buckets:
    info = league_models[bucket]
    y_test = info['y_test']
    y_proba = info['y_proba']
    
    for th in thresholds:
        y_pred = (y_proba >= th).astype(int)
        
        threshold_results.append({
            'bucket': bucket,
            'threshold': th,
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0)
        })

threshold_df = pd.DataFrame(threshold_results)

# Find optimal thresholds
optimal_thresholds = {}
for bucket in buckets:
    bucket_data = threshold_df[threshold_df['bucket'] == bucket]
    best_idx = bucket_data['f1'].idxmax()
    best_row = bucket_data.loc[best_idx]
    
    optimal_thresholds[bucket] = {
        'threshold': best_row['threshold'],
        'f1': best_row['f1'],
        'precision': best_row['precision'],
        'recall': best_row['recall']
    }
    
    print(f"\n{bucket.upper()} field:")
    print(f"   Optimal threshold: {best_row['threshold']:.2f}")
    print(f"   F1-Score: {best_row['f1']:.3f}")
    print(f"   Precision: {best_row['precision']:.3f}")
    print(f"   Recall: {best_row['recall']:.3f}")

# =============================================================================
# TEAM-SPECIFIC MODELS FOR PARK FACTOR ANALYSIS
# =============================================================================
print("\n" + "="*70)
print("TRAINING TEAM-SPECIFIC MODELS FOR PARK ANALYSIS")
print("="*70)

team_models = {}
MIN_SAMPLES = 300  # Minimum samples for stable model

teams = df['home_team'].unique()

for team in teams:
    df_team = df[df['home_team'] == team]
    
    for bucket in buckets:
        df_tb = df_team[df_team['spray_bucket'] == bucket]
        
        if len(df_tb) < MIN_SAMPLES:
            continue
        
        X = df_tb[['launch_angle', 'launch_speed']]
        y = df_tb['is_homerun'].values
        
        if y.sum() < 10:  # Need at least 10 HRs
            continue
        
        # Calculate scale_pos_weight
        neg_count = np.sum(y == 0)
        pos_count = np.sum(y == 1)
        scale_weight = neg_count / pos_count if pos_count > 0 else 1
        
        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        
        # Train model
        model = XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=4,
            scale_pos_weight=scale_weight,
            eval_metric='aucpr',
            subsample=1.0,
            colsample_bytree=1.0,
            tree_method='hist',
            random_state=42,
            min_child_weight=8,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train, verbose=False)
        
        team_models[(team, bucket)] = {
            'model': model,
            'X_train': X_train,
            'y_train': y_train,
            'X_test': X_test,
            'y_test': y_test,
            'n_samples': len(df_tb),
            'hr_rate': y.mean()
        }

print(f"\n✅ Trained {len(team_models)} team-specific models")
print(f"   Teams with sufficient data: {len(set([t for t, b in team_models.keys()]))}")

# =============================================================================
# DUAL IMPORTANCE ANALYSIS: SHAP + PERMUTATION
# =============================================================================
print("\n" + "="*70)
print("CALCULATING FEATURE IMPORTANCE (SHAP + PERMUTATION)")
print("="*70)

from sklearn.inspection import permutation_importance

importance_results = []

for (team, bucket), info in team_models.items():
    model = info['model']
    X_test = info['X_test']
    y_test = info['y_test']
    
    # =========================================
    # Method 1: SHAP Importance
    # =========================================
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
        
        if len(shap_values.shape) == 3:
            shap_matrix = shap_values[:, :, 1]
        else:
            shap_matrix = shap_values
        
        mean_abs_shap = np.abs(shap_matrix).mean(axis=0)
        
        angle_shap = mean_abs_shap[0]
        speed_shap = mean_abs_shap[1]
        total_shap = angle_shap + speed_shap
        
        angle_shap_share = angle_shap / total_shap if total_shap > 0 else 0.5
        
    except Exception as e:
        angle_shap = 0
        speed_shap = 0
        angle_shap_share = 0.5
    
    # =========================================
    # Method 2: Permutation Importance
    # =========================================
    try:
        perm_result = permutation_importance(
            model, X_test, y_test,
            n_repeats=10,
            random_state=42,
            n_jobs=-1,
            scoring='roc_auc'
        )
        
        angle_perm = perm_result.importances_mean[0]
        speed_perm = perm_result.importances_mean[1]
        total_perm = angle_perm + speed_perm
        
        angle_perm_share = angle_perm / total_perm if total_perm > 0 else 0.5
        
    except Exception as e:
        angle_perm = 0
        speed_perm = 0
        angle_perm_share = 0.5
    
    importance_results.append({
        'team': team,
        'bucket': bucket,
        'n_samples': info['n_samples'],
        'hr_rate': info['hr_rate'],
        # SHAP
        'angle_shap': angle_shap,
        'speed_shap': speed_shap,
        'angle_shap_share': angle_shap_share,
        # Permutation
        'angle_perm': angle_perm,
        'speed_perm': speed_perm,
        'angle_perm_share': angle_perm_share,
        # Average
        'angle_avg_share': (angle_shap_share + angle_perm_share) / 2
    })

importance_df = pd.DataFrame(importance_results)

print(f"✅ Importance analysis complete for {len(importance_df)} models")

# Print top parks by angle importance
print("\n🏆 Top 5 Parks by Angle Importance (Average of SHAP + Permutation):")
for bucket in buckets:
    bucket_data = importance_df[importance_df['bucket'] == bucket]
    top5 = bucket_data.nlargest(5, 'angle_avg_share')
    
    print(f"\n{bucket.upper()} Field:")
    for idx, row in top5.iterrows():
        print(f"   {row['team']:>5}: {row['angle_avg_share']:.1%} "
              f"(SHAP: {row['angle_shap_share']:.1%}, Perm: {row['angle_perm_share']:.1%})")

# =============================================================================
# SHAP ANALYSIS (LEAGUE-WIDE)
# =============================================================================
print("\n" + "="*70)
print("CALCULATING SHAP VALUES (LEAGUE-WIDE)")
print("="*70)

shap_results = {}

for bucket in buckets:
    print(f"\n🔍 Analyzing {bucket.upper()} field...")
    
    info = league_models[bucket]
    model = info['model']
    X_test = info['X_test']
    
    # Calculate SHAP values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    # Handle different SHAP output formats
    if len(shap_values.shape) == 3:
        shap_matrix = shap_values[:, :, 1]  # Binary classification
    else:
        shap_matrix = shap_values
    
    # Mean absolute SHAP values
    mean_abs_shap = np.abs(shap_matrix).mean(axis=0)
    
    angle_importance = mean_abs_shap[0]
    speed_importance = mean_abs_shap[1]
    total_importance = angle_importance + speed_importance
    
    shap_results[bucket] = {
        'angle_importance': angle_importance,
        'speed_importance': speed_importance,
        'angle_share': angle_importance / total_importance,
        'speed_share': speed_importance / total_importance,
        'shap_values': shap_matrix
    }
    
    print(f"   Launch Angle importance: {angle_importance:.4f} ({angle_importance/total_importance:.1%})")
    print(f"   Launch Speed importance: {speed_importance:.4f} ({speed_importance/total_importance:.1%})")

# =============================================================================
# COMPREHENSIVE VISUALIZATION
# =============================================================================
print("\n" + "="*70)
print("CREATING VISUALIZATIONS")
print("="*70)

fig = plt.figure(figsize=(20, 16))
gs = gridspec.GridSpec(4, 3, height_ratios=[1, 1.2, 1, 0.8], 
                       hspace=0.3, wspace=0.35)

fig.patch.set_facecolor('white')

# =============================================================================
# ROW 1: Feature Importance by Spray Direction
# =============================================================================
for idx, bucket in enumerate(buckets):
    ax = fig.add_subplot(gs[0, idx])
    
    shap_info = shap_results[bucket]
    
    features = ['Launch\nAngle', 'Launch\nSpeed']
    importances = [shap_info['angle_importance'], shap_info['speed_importance']]
    shares = [shap_info['angle_share'], shap_info['speed_share']]
    
    bars = ax.bar(features, importances, color=[COLORS[bucket], 'lightgray'], 
                   alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # Add percentage labels
    for i, (bar, share) in enumerate(zip(bars, shares)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{share:.0%}',
               ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('Mean |SHAP Value|', fontsize=10, fontweight='bold')
    ax.set_title(f'{bucket.upper()} Field\nFeature Importance', 
                fontsize=11, fontweight='bold', color=COLORS[bucket])
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

# =============================================================================
# ROW 2: Decision Boundaries
# =============================================================================
for idx, bucket in enumerate(buckets):
    ax = fig.add_subplot(gs[1, idx])
    
    info = league_models[bucket]
    model = info['model']
    X_test = info['X_test']
    y_test = info['y_test']
    
    threshold = optimal_thresholds[bucket]['threshold']
    
    # Create grid
    x_min, x_max = X_test['launch_speed'].min() - 3, X_test['launch_speed'].max() + 3
    y_min, y_max = 0, 50
    
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 150), 
                         np.linspace(y_min, y_max, 150))
    
    grid_data = pd.DataFrame({
        'launch_angle': yy.ravel(),
        'launch_speed': xx.ravel()
    })
    
    Z = model.predict_proba(grid_data)[:, 1].reshape(xx.shape)
    
    # Contour plot
    contour = ax.contourf(xx, yy, Z, levels=20, cmap='RdYlGn', alpha=0.7)
    ax.contour(xx, yy, Z, levels=[threshold], colors='black', 
              linewidths=3, linestyles='--')
    
    # Scatter test data
    scatter = ax.scatter(X_test['launch_speed'], X_test['launch_angle'], 
                        c=y_test, cmap='RdYlGn', s=20, alpha=0.5, 
                        edgecolors='black', linewidth=0.3)
    
    # Colorbar
    if idx == 2:
        cbar = plt.colorbar(contour, ax=ax)
        cbar.set_label('HR Probability', fontsize=9)
    
    ax.set_xlabel('Launch Speed (mph)', fontsize=10, fontweight='bold')
    ax.set_ylabel('Launch Angle (°)', fontsize=10, fontweight='bold')
    ax.set_title(f'{bucket.upper()} Field Decision Boundary\n(n={info["n_samples"]:,}, threshold={threshold:.2f})', 
                fontsize=11, fontweight='bold', color=COLORS[bucket])
    ax.grid(alpha=0.3, linestyle=':')
    ax.set_ylim(y_min, y_max)

# =============================================================================
# ROW 3: Threshold Optimization Curves
# =============================================================================
for idx, bucket in enumerate(buckets):
    ax = fig.add_subplot(gs[2, idx])
    
    bucket_data = threshold_df[threshold_df['bucket'] == bucket]
    
    ax.plot(bucket_data['threshold'], bucket_data['f1'], 
           marker='o', linewidth=2.5, markersize=5, label='F1-Score', 
           color=COLORS[bucket])
    ax.plot(bucket_data['threshold'], bucket_data['precision'], 
           marker='s', linewidth=2, markersize=4, label='Precision', 
           color='red', alpha=0.7, linestyle='--')
    ax.plot(bucket_data['threshold'], bucket_data['recall'], 
           marker='^', linewidth=2, markersize=4, label='Recall', 
           color='blue', alpha=0.7, linestyle='--')
    
    # Mark optimal
    opt_th = optimal_thresholds[bucket]['threshold']
    opt_f1 = optimal_thresholds[bucket]['f1']
    
    ax.axvline(opt_th, color='black', linestyle=':', linewidth=2, alpha=0.5)
    ax.scatter([opt_th], [opt_f1], s=200, color='gold', 
              edgecolor='red', linewidth=2, zorder=5, marker='*')
    
    ax.set_xlabel('Probability Threshold', fontsize=10, fontweight='bold')
    ax.set_ylabel('Score', fontsize=10, fontweight='bold')
    ax.set_title(f'{bucket.upper()} - Threshold Optimization', 
                fontsize=11, fontweight='bold')
    ax.set_ylim(0, 1.05)
    ax.legend(loc='lower left', fontsize=8)
    ax.grid(alpha=0.3, linestyle='--')

# =============================================================================
# ROW 4: Summary Statistics
# =============================================================================
ax_summary = fig.add_subplot(gs[3, :])
ax_summary.axis('off')

# Calculate overall statistics
summary_text = f"""
"""

ax_summary.text(0.02, 0.95, summary_text, transform=ax_summary.transAxes,
               fontsize=9, verticalalignment='top', family='monospace',
               bbox=dict(boxstyle='round,pad=1', facecolor='#f0f8ff', 
                        edgecolor='#4682b4', linewidth=2))

# =============================================================================
# Main Title
# =============================================================================
fig.suptitle('MLB Home Run Prediction: League-Wide Analysis by Spray Direction',
            fontsize=18, fontweight='bold', y=0.98)

plt.ㄴ('hr_prediction_league_wide.png', dpi=300, bbox_inches='tight',
           facecolor='white', edgecolor='none')

print("\n✅ Visualization saved: hr_prediction_league_wide.png")

# =============================================================================
# ADDITIONAL ANALYSIS: Data Distribution
# =============================================================================
print("\n" + "="*70)
print("CREATING DATA DISTRIBUTION VISUALIZATION")
print("="*70)

fig2, axes = plt.subplots(2, 3, figsize=(18, 10))
fig2.patch.set_facecolor('white')

for idx, bucket in enumerate(buckets):
    df_bucket = df[df['spray_bucket'] == bucket]
    
    # Histogram: Launch Angle
    ax1 = axes[0, idx]
    hr_data = df_bucket[df_bucket['is_homerun'] == 1]['launch_angle']
    non_hr_data = df_bucket[df_bucket['is_homerun'] == 0]['launch_angle']
    
    ax1.hist(non_hr_data, bins=30, alpha=0.5, label='Non-HR', 
            color='gray', edgecolor='black')
    ax1.hist(hr_data, bins=30, alpha=0.7, label='HR', 
            color=COLORS[bucket], edgecolor='black')
    
    ax1.set_xlabel('Launch Angle (°)', fontweight='bold')
    ax1.set_ylabel('Frequency', fontweight='bold')
    ax1.set_title(f'{bucket.upper()} - Launch Angle Distribution', 
                 fontweight='bold', color=COLORS[bucket])
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # Histogram: Launch Speed
    ax2 = axes[1, idx]
    hr_data = df_bucket[df_bucket['is_homerun'] == 1]['launch_speed']
    non_hr_data = df_bucket[df_bucket['is_homerun'] == 0]['launch_speed']
    
    ax2.hist(non_hr_data, bins=30, alpha=0.5, label='Non-HR', 
            color='gray', edgecolor='black')
    ax2.hist(hr_data, bins=30, alpha=0.7, label='HR', 
            color=COLORS[bucket], edgecolor='black')
    
    ax2.set_xlabel('Launch Speed (mph)', fontweight='bold')
    ax2.set_ylabel('Frequency', fontweight='bold')
    ax2.set_title(f'{bucket.upper()} - Launch Speed Distribution', 
                 fontweight='bold', color=COLORS[bucket])
    ax2.legend()
    ax2.grid(alpha=0.3)

fig2.suptitle('Launch Characteristics Distribution: HR vs Non-HR',
             fontsize=16, fontweight='bold', y=0.995)

plt.tight_layout()
plt.savefig(FIGURES_DIR / 'hr_data_distribution.png', dpi=300, bbox_inches='tight')

print("✅ Distribution visualization saved: hr_data_distribution.png")

# =============================================================================
# TOP 5 PARKS BY ANGLE IMPORTANCE
# =============================================================================
print("\n" + "="*70)
print("CREATING TOP 5 PARKS VISUALIZATION")
print("="*70)

fig3, axes = plt.subplots(3, 2, figsize=(16, 14))
fig3.patch.set_facecolor('white')

for idx, bucket in enumerate(buckets):
    bucket_data = importance_df[importance_df['bucket'] == bucket].copy()
    
    # Sort by average angle importance
    bucket_data = bucket_data.sort_values('angle_avg_share', ascending=False).head(5)
    
    teams_list = bucket_data['team'].tolist()
    
    # ==========================================
    # Left plot: SHAP Importance
    # ==========================================
    ax_shap = axes[idx, 0]
    
    angle_shap_vals = bucket_data['angle_shap_share'].values
    speed_shap_vals = 1 - bucket_data['angle_shap_share'].values
    
    x_pos = np.arange(len(teams_list))
    width = 0.7
    
    bars1 = ax_shap.barh(x_pos, angle_shap_vals, width,
                         label='Launch Angle', color=COLORS[bucket], 
                         alpha=0.8, edgecolor='black', linewidth=1.5)
    bars2 = ax_shap.barh(x_pos, speed_shap_vals, width, left=angle_shap_vals,
                         label='Launch Speed', color='lightgray', 
                         alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # Add percentage labels
    for i, (angle_val, speed_val) in enumerate(zip(angle_shap_vals, speed_shap_vals)):
        # Angle percentage
        ax_shap.text(angle_val/2, i, f'{angle_val:.0%}', 
                    ha='center', va='center', fontsize=10, fontweight='bold', color='white')
        # Speed percentage
        ax_shap.text(angle_val + speed_val/2, i, f'{speed_val:.0%}',
                    ha='center', va='center', fontsize=10, fontweight='bold', color='black')
    
    ax_shap.set_yticks(x_pos)
    ax_shap.set_yticklabels(teams_list, fontsize=11, fontweight='bold')
    ax_shap.set_xlabel('Feature Importance Share', fontsize=11, fontweight='bold')
    ax_shap.set_title(f'{bucket.upper()} - SHAP Importance\n(Top 5 by Angle)', 
                     fontsize=12, fontweight='bold', color=COLORS[bucket])
    ax_shap.set_xlim(0, 1.0)
    ax_shap.legend(loc='lower right', fontsize=9)
    ax_shap.grid(axis='x', alpha=0.3, linestyle='--')
    ax_shap.invert_yaxis()
    
    # ==========================================
    # Right plot: Permutation Importance
    # ==========================================
    ax_perm = axes[idx, 1]
    
    angle_perm_vals = bucket_data['angle_perm_share'].values
    speed_perm_vals = 1 - bucket_data['angle_perm_share'].values
    
    bars1 = ax_perm.barh(x_pos, angle_perm_vals, width,
                         label='Launch Angle', color=COLORS[bucket], 
                         alpha=0.8, edgecolor='black', linewidth=1.5)
    bars2 = ax_perm.barh(x_pos, speed_perm_vals, width, left=angle_perm_vals,
                         label='Launch Speed', color='lightgray', 
                         alpha=0.8, edgecolor='black', linewidth=1.5)
    
    # Add percentage labels
    for i, (angle_val, speed_val) in enumerate(zip(angle_perm_vals, speed_perm_vals)):
        # Angle percentage
        ax_perm.text(angle_val/2, i, f'{angle_val:.0%}', 
                    ha='center', va='center', fontsize=10, fontweight='bold', color='white')
        # Speed percentage
        ax_perm.text(angle_val + speed_val/2, i, f'{speed_val:.0%}',
                    ha='center', va='center', fontsize=10, fontweight='bold', color='black')
    
    ax_perm.set_yticks(x_pos)
    ax_perm.set_yticklabels(teams_list, fontsize=11, fontweight='bold')
    ax_perm.set_xlabel('Feature Importance Share', fontsize=11, fontweight='bold')
    ax_perm.set_title(f'{bucket.upper()} - Permutation Importance\n(Top 5 by Angle)', 
                     fontsize=12, fontweight='bold', color=COLORS[bucket])
    ax_perm.set_xlim(0, 1.0)
    ax_perm.legend(loc='lower right', fontsize=9)
    ax_perm.grid(axis='x', alpha=0.3, linestyle='--')
    ax_perm.invert_yaxis()

fig3.suptitle('Top 5 Parks by Launch Angle Importance: SHAP vs Permutation',
             fontsize=16, fontweight='bold', y=0.995)

plt.tight_layout()
plt.savefig(FIGURES_DIR / 'hr_top5_parks_angle_importance.png', dpi=300, bbox_inches='tight')

print("✅ Top 5 parks visualization saved: hr_top5_parks_angle_importance.png")

# =============================================================================
# COMPARISON PLOT: SHAP vs Permutation
# =============================================================================
print("\n" + "="*70)
print("CREATING SHAP VS PERMUTATION COMPARISON")
print("="*70)

fig4, axes = plt.subplots(1, 3, figsize=(18, 6))
fig4.patch.set_facecolor('white')

for idx, bucket in enumerate(buckets):
    ax = axes[idx]
    
    bucket_data = importance_df[importance_df['bucket'] == bucket]
    
    # Scatter plot: SHAP vs Permutation
    scatter = ax.scatter(bucket_data['angle_shap_share'], 
                        bucket_data['angle_perm_share'],
                        c=bucket_data['hr_rate'], 
                        cmap='YlOrRd',
                        s=100, alpha=0.7, edgecolors='black', linewidth=1)
    
    # Add team labels for top 5
    top5 = bucket_data.nlargest(5, 'angle_avg_share')
    for _, row in top5.iterrows():
        ax.annotate(row['team'], 
                   (row['angle_shap_share'], row['angle_perm_share']),
                   fontsize=9, fontweight='bold',
                   xytext=(5, 5), textcoords='offset points',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
    
    # Diagonal line (perfect agreement)
    ax.plot([0, 1], [0, 1], 'k--', linewidth=2, alpha=0.5, label='Perfect Agreement')
    
    ax.set_xlabel('SHAP Angle Importance', fontsize=11, fontweight='bold')
    ax.set_ylabel('Permutation Angle Importance', fontsize=11, fontweight='bold')
    ax.set_title(f'{bucket.upper()} Field\nSHAP vs Permutation', 
                fontsize=12, fontweight='bold', color=COLORS[bucket])
    ax.set_xlim(0.3, 0.9)
    ax.set_ylim(0.3, 0.9)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_aspect('equal')
    
    # Colorbar
    if idx == 2:
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('HR Rate', fontsize=10)

fig4.suptitle('SHAP vs Permutation Importance Comparison (Angle Feature)\nTop 5 Parks Labeled',
             fontsize=14, fontweight='bold', y=1.02)

plt.tight_layout()
plt.savefig(FIGURES_DIR / 'hr_shap_vs_permutation_comparison.png', dpi=300, bbox_inches='tight')

print("✅ Comparison visualization saved: hr_shap_vs_permutation_comparison.png")

plt.show()

# =============================================================================
# FINAL SUMMARY
# =============================================================================
print("\n" + "="*70)
print("ANALYSIS COMPLETE")
print("="*70)

print("\n📋 Key Findings:")
print("\n1. FEATURE IMPORTANCE:")
for bucket in buckets:
    shap_info = shap_results[bucket]
    print(f"   {bucket.capitalize():>6} field: Angle {shap_info['angle_share']:.0%}, Speed {shap_info['speed_share']:.0%}")

print("\n2. OPTIMAL THRESHOLDS:")
for bucket in buckets:
    opt = optimal_thresholds[bucket]
    print(f"   {bucket.capitalize():>6} field: {opt['threshold']:.2f} (F1={opt['f1']:.3f})")

print("\n3. MODEL PERFORMANCE:")
for bucket in buckets:
    opt = optimal_thresholds[bucket]
    print(f"   {bucket.capitalize():>6} field: Precision={opt['precision']:.3f}, Recall={opt['recall']:.3f}")

print("\n📁 Output Files:")
print("   - hr_prediction_league_wide.png (main league analysis)")
print("   - hr_data_distribution.png (data distributions)")
print("   - hr_top5_parks_angle_importance.png (top 5 parks by angle)")
print("   - hr_shap_vs_permutation_comparison.png (method comparison)")

print("\n🏆 Top Parks by Angle Importance:")
for bucket in buckets:
    bucket_data = importance_df[importance_df['bucket'] == bucket]
    top3 = bucket_data.nlargest(3, 'angle_avg_share')
    print(f"\n{bucket.upper()} Field:")
    for idx, row in top3.iterrows():
        print(f"   {idx+1}. {row['team']:>5}: {row['angle_avg_share']:.1%} "
              f"(SHAP: {row['angle_shap_share']:.1%}, Perm: {row['angle_perm_share']:.1%})")

print("\n" + "="*70)
