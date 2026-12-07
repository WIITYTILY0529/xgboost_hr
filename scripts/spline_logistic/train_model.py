"""
Park Analysis with sklearn SplineTransformer (Pickle-Friendly)
================================================================

Uses sklearn instead of patsy for spline basis - fully pickle compatible
"""
from pathlib import Path as _ModelPath
_MODEL_PROJECT_ROOT = _ModelPath(__file__).resolve().parents[2]


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
import joblib
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer
import seaborn as sns
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "data" / "raw" / "pa_preprocessed_2.csv"
MODEL_DIR = PROJECT_ROOT / str(_MODEL_PROJECT_ROOT / 'outputs/models') / "spline_logistic"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures" / "spline_logistic"
TABLES_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

warnings.filterwarnings('ignore')
np.random.seed(42)

# ==========================================================
# 1. LOAD & PREPROCESS
# ==========================================================

use_cols = [
    'game_date', 'home_team', 'bb_type', 'hc_x', 'hc_y',
    'launch_angle', 'launch_speed', 'events', 'des'
]

df = pd.read_csv(
    DATA_FILE,
    usecols=use_cols
)

df = df[~df['game_date'].between('2020-01-01', '2021-12-31')]
df = df[df['bb_type'].notna() & ~df['bb_type'].isin(['ground_ball', 'popup'])]
df = df[~df['des'].str.contains('inside', na=False)]

df['spray_angle'] = (
    np.arctan((df['hc_x'] - 125.42) / (198.27 - df['hc_y']))
    * 180 / np.pi * 0.75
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

df = df.dropna(subset=[
    'spray_angle', 'home_team',
    'launch_angle', 'launch_speed'
])

df = df[df['spray_bucket'].isin(['left', 'center', 'right'])]
df = df[(df['launch_angle'] >= 0) & (df['launch_angle'] <= 50)]

df['park_dir'] = df['home_team'] + "_" + df['spray_bucket']

min_n = 300
valid_groups = df['park_dir'].value_counts()
valid_groups = valid_groups[valid_groups >= min_n].index
df = df[df['park_dir'].isin(valid_groups)].reset_index(drop=True)

print(f"Final samples: {len(df):,}")
print(f"Number of park-direction combinations: {df['park_dir'].nunique()}")


print("\nCreating spline transformers...")

# SplineTransformer is pickle-compatible!
angle_spline = SplineTransformer(
    n_knots=4,
    degree=3,
    include_bias=False,
    knots='quantile'  # Places knots at quantiles
)

speed_spline = SplineTransformer(
    n_knots=4,
    degree=3,
    include_bias=False,
    knots='quantile'
)

# Fit and transform
angle_basis = angle_spline.fit_transform(df[['launch_angle']])
speed_basis = speed_spline.fit_transform(df[['launch_speed']])

print(f"Angle basis shape: {angle_basis.shape}")
print(f"Speed basis shape: {speed_basis.shape}")

# ==========================================================
# 3. CREATE PARK DUMMIES
# ==========================================================

park_dummies_df = pd.get_dummies(df['park_dir'], drop_first=True)
park_dummies = np.ascontiguousarray(park_dummies_df.values)

print(f"Park dummies shape: {park_dummies.shape}")

# ==========================================================
# 4. CREATE INTERACTIONS
# ==========================================================

print("Creating interaction terms...")

angle_basis = np.ascontiguousarray(angle_basis)
speed_basis = np.ascontiguousarray(speed_basis)

angle_inter = np.einsum(
    'na,np->nap',
    angle_basis,
    park_dummies
).reshape(len(df), -1)

speed_inter = np.einsum(
    'na,np->nap',
    speed_basis,
    park_dummies
).reshape(len(df), -1)

print(f"Angle interaction shape: {angle_inter.shape}")
print(f"Speed interaction shape: {speed_inter.shape}")

# ==========================================================
# 5. ASSEMBLE DESIGN MATRIX
# ==========================================================

print("\nAssembling design matrix...")

X_sparse = sparse.hstack([
    sparse.csr_matrix(angle_basis),
    sparse.csr_matrix(speed_basis),
    sparse.csr_matrix(park_dummies),
    sparse.csr_matrix(angle_inter),
    sparse.csr_matrix(speed_inter)
]).tocsr()

y = df['is_homerun'].values

print(f"Design matrix shape: {X_sparse.shape}")
print(f"Sparsity: {1 - X_sparse.nnz / (X_sparse.shape[0] * X_sparse.shape[1]):.2%}")

# ==========================================================
# 6. FIT MODEL
# ==========================================================

print("\nFitting logistic regression...")

model = LogisticRegression(
    penalty='l2',
    C=10000,
    solver='saga',
    max_iter=300,
    n_jobs=-1,
    tol=1e-4,
    class_weight='balanced',
    verbose=1
)

model.fit(X_sparse, y)

print(f"\nModel converged in {model.n_iter_} iterations")
print(f"Training accuracy: {model.score(X_sparse, y):.4f}")

# ==========================================================
# 7. SAVE MODEL (Now pickle works!)
# ==========================================================

save_dict = {
    "model": model,
    "angle_spline": angle_spline,  # SplineTransformer is pickle-compatible!
    "speed_spline": speed_spline,  # SplineTransformer is pickle-compatible!
    "park_dummy_cols": park_dummies_df.columns.tolist()
}

joblib.dump(save_dict, MODEL_DIR / "hr_spline_logit_sklearn.pkl")
print("\n✅ Model successfully saved to 'hr_spline_logit_sklearn.pkl'")

# ==========================================================
# 8. PREDICTION HELPER
# ==========================================================

def get_design_matrix(temp_df, saved_dict):

    # Transform using fitted splines
    a_b = saved_dict["angle_spline"].transform(temp_df[['launch_angle']])
    s_b = saved_dict["speed_spline"].transform(temp_df[['launch_speed']])
    
    # Park dummies
    p_d = pd.get_dummies(temp_df['park_dir']).reindex(
        columns=saved_dict["park_dummy_cols"],
        fill_value=0
    ).astype(float).values
    
    # Ensure contiguity
    a_b = np.ascontiguousarray(a_b)
    s_b = np.ascontiguousarray(s_b)
    p_d = np.ascontiguousarray(p_d)
    
    # Interactions
    a_i = np.einsum('na,np->nap', a_b, p_d).reshape(len(temp_df), -1)
    s_i = np.einsum('na,np->nap', s_b, p_d).reshape(len(temp_df), -1)
    
    return sparse.hstack([
        sparse.csr_matrix(a_b),
        sparse.csr_matrix(s_b),
        sparse.csr_matrix(p_d),
        sparse.csr_matrix(a_i),
        sparse.csr_matrix(s_i)
    ]).tocsr()

# ==========================================================
# 9. SENSITIVITY ANALYSIS
# ==========================================================

def compute_sensitivity_surface(
    saved_dict,
    park_list=None,
    angle_grid=None,
    speed_grid=None,
    delta=0.5
):
    """
    Compute angle/speed sensitivity surface for each park
    """
    model = saved_dict["model"]
    
    if angle_grid is None:
        angle_grid = np.linspace(
            df['launch_angle'].quantile(0.05),
            df['launch_angle'].quantile(0.95),
            40
        )
    
    if speed_grid is None:
        speed_grid = np.linspace(
            df['launch_speed'].quantile(0.05),
            df['launch_speed'].quantile(0.95),
            40
        )
    
    if park_list is None:
        parks = df['park_dir'].unique()
    else:
        parks = park_list
    
    print(f"\nComputing sensitivity surfaces for {len(parks)} parks...")
    results = []
    
    for i, park in enumerate(parks, 1):
        if i % 10 == 0:
            print(f"  Progress: {i}/{len(parks)}")
        
        # Create grid
        A, S = np.meshgrid(angle_grid, speed_grid, indexing='ij')
        grid_df = pd.DataFrame({
            'park_dir': park,
            'launch_angle': A.ravel(),
            'launch_speed': S.ravel()
        })
        
        # Base probability
        X_base = get_design_matrix(grid_df, saved_dict)
        p_base = model.predict_proba(X_base)[:, 1]
        
        # Angle + delta
        grid_a = grid_df.copy()
        grid_a['launch_angle'] += delta
        X_a = get_design_matrix(grid_a, saved_dict)
        p_a = model.predict_proba(X_a)[:, 1]
        
        # Speed + delta
        grid_s = grid_df.copy()
        grid_s['launch_speed'] += delta
        X_s = get_design_matrix(grid_s, saved_dict)
        p_s = model.predict_proba(X_s)[:, 1] 

        #predict_proba returns array([
#                              [0.82, 0.18],
#                              [0.35, 0.65],
#                              [0.07, 0.93]
#                             ])
#                       i.e. rows of [p(y = 0), p(y = 1)].
        
        # Compute sensitivity
        sens_angle = (p_a - p_base) / delta
        sens_speed = (p_s - p_base) / delta
        
        park_df = pd.DataFrame({
            'park_dir': park,
            'launch_angle': grid_df['launch_angle'],
            'launch_speed': grid_df['launch_speed'],
            'angle_sensitivity': sens_angle,
            'velo_sensitivity': sens_speed,
            'probability': p_base
        })
        
        results.append(park_df)
    
    print("✅ Sensitivity computation complete!")
    return pd.concat(results, ignore_index=True)

# ==========================================================
# 10. VISUALIZATION
# ==========================================================

def plot_park_sensitivity(surface_df, park_name):
    """Plot probability surface and sensitivity maps"""
    data = surface_df[surface_df['park_dir'] == park_name]
    
    if len(data) == 0:
        print(f"❌ No data found for {park_name}")
        return
    
    prob_pivot = data.pivot(
    index='launch_angle',
    columns='launch_speed',
    values='probability'
    )    
    angle_pivot = data.pivot(index = 'launch_angle', columns = 'launch_speed', values = 'angle_sensitivity')
    velo_pivot = data.pivot(index ='launch_angle', columns ='launch_speed', values ='velo_sensitivity')
    
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    fig.suptitle(f"Analysis Surface: {park_name}", 
                fontsize=16, fontweight='bold', y=1.02)
    
    sns.heatmap(prob_pivot, ax=axes[0], cmap='YlOrRd', 
               cbar_kws={'label': 'HR Probability'})
    axes[0].set_title("HR Probability Map", fontweight='bold')
    
    sns.heatmap(angle_pivot, ax=axes[1], cmap='RdPu', 
               cbar_kws={'label': 'ΔProb per 1°'})
    axes[1].set_title("Angle Sensitivity (∂P/∂θ)", fontweight='bold')
    
    sns.heatmap(velo_pivot, ax=axes[2], cmap='YlGnBu', 
               cbar_kws={'label': 'ΔProb per 1mph'})
    axes[2].set_title("Velocity Sensitivity (∂P/∂v)", fontweight='bold')
    
    for ax in axes:
        ax.invert_yaxis()
        ax.set_xlabel("Exit Velocity (mph)", fontweight='bold')
        ax.set_ylabel("Launch Angle (°)", fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f'sensitivity_{park_name.replace(" ", "_")}.png', 
               dpi=300, bbox_inches='tight')
    plt.show()

# ==========================================================
# 11. EXECUTION
# ==========================================================

print("\n" + "="*70)
print("EXECUTING SENSITIVITY ANALYSIS")
print("="*70)

# Compute surfaces
surface_results = compute_sensitivity_surface(save_dict)

# Save results
surface_results.to_csv(TABLES_DIR / 'sensitivity_surfaces.csv', index=False)
print("\n✅ Sensitivity surfaces saved to 'sensitivity_surfaces.csv'")

# Visualize first park
first_park = surface_results['park_dir'].unique()[0]
print(f"\nVisualizing: {first_park}")
plot_park_sensitivity(surface_results, first_park)

print("\n" + "="*70)
print("✅ ANALYSIS COMPLETE!")
print("="*70)
print("\nModel and results saved:")
print("  - hr_spline_logit_sklearn.pkl (model + spline transformers)")
print("  - sensitivity_surfaces.csv (full sensitivity data)")
print("  - sensitivity_*.png (visualization)")
