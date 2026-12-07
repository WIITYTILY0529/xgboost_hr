from pathlib import Path as _ModelPath
_MODEL_PROJECT_ROOT = _ModelPath(__file__).resolve().parents[2]

# ==========================================================
# Park Angle Sensitivity + Mean Ranking
# EV: 95~105 mph  /  LA: 18~40 deg
# ==========================================================

import joblib
import pandas as pd
import numpy as np
from scipy import sparse
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_FILE = PROJECT_ROOT / str(_MODEL_PROJECT_ROOT / 'outputs/models') / "spline_logistic" / "hr_spline_logit_sklearn.pkl"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures" / "spline_logistic"
TABLES_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family':'monospace',
    'axes.facecolor':'#0d0d12',
    'figure.facecolor':'#0d0d12',
    'text.color':'#ddd8cc',
    'axes.labelcolor':'#ddd8cc',
    'xtick.color':'#888',
    'ytick.color':'#888',
})

# ----------------------------------------------------------
# RANGE
# ----------------------------------------------------------

SPEED_MIN, SPEED_MAX = 95,105
ANGLE_MIN, ANGLE_MAX = 18,40
GRID_SIZE = 40
DELTA = 0.5

# ----------------------------------------------------------
# LOAD MODEL
# ----------------------------------------------------------

saved_dict = joblib.load(MODEL_FILE)
model = saved_dict["model"]
ALL_PARKS = saved_dict["park_dummy_cols"]

# ----------------------------------------------------------
# DESIGN MATRIX
# ----------------------------------------------------------

def get_design_matrix(temp_df):

    a_b = saved_dict["angle_spline"].transform(temp_df[['launch_angle']])
    s_b = saved_dict["speed_spline"].transform(temp_df[['launch_speed']])

    p_d = (pd.get_dummies(temp_df['park_dir'])
             .reindex(columns=saved_dict["park_dummy_cols"], fill_value=0)
             .astype(float).values)

    a_b = np.ascontiguousarray(a_b)
    s_b = np.ascontiguousarray(s_b)
    p_d = np.ascontiguousarray(p_d)

    a_i = np.einsum('na,np->nap', a_b, p_d).reshape(len(temp_df), -1)
    s_i = np.einsum('na,np->nap', s_b, p_d).reshape(len(temp_df), -1)

    return sparse.hstack([
        sparse.csr_matrix(a_b),
        sparse.csr_matrix(s_b),
        sparse.csr_matrix(p_d),
        sparse.csr_matrix(a_i),
        sparse.csr_matrix(s_i)
    ]).tocsr()

# ----------------------------------------------------------
# SENSITIVITY
# ----------------------------------------------------------

def compute_sensitivity(park):

    angle_grid = np.linspace(ANGLE_MIN, ANGLE_MAX, GRID_SIZE)
    speed_grid = np.linspace(SPEED_MIN, SPEED_MAX, GRID_SIZE)

    A,S = np.meshgrid(angle_grid, speed_grid, indexing='ij')

    base_df = pd.DataFrame({
        'park_dir':park,
        'launch_angle':A.ravel(),
        'launch_speed':S.ravel()
    })

    pert_df = base_df.copy()
    pert_df['launch_angle'] += DELTA

    p_base = model.predict_proba(get_design_matrix(base_df))[:,1]
    p_pert = model.predict_proba(get_design_matrix(pert_df))[:,1]

    sens = (p_pert - p_base) / DELTA

    return angle_grid, speed_grid, sens.reshape(GRID_SIZE,GRID_SIZE)

# ----------------------------------------------------------
# CALC ALL PARKS
# ----------------------------------------------------------

sens_maps = {}
stats = []

for pk in ALL_PARKS:

    ag, sg, s = compute_sensitivity(pk)

    sens_maps[pk] = s

    stats.append({
        "park":pk,
        "mean_sens":s.mean()
    })

stats_df = pd.DataFrame(stats).sort_values("mean_sens",ascending=False)

# ----------------------------------------------------------
# PLOT
# ----------------------------------------------------------

TOP_N = 9
top_parks = stats_df["park"].head(TOP_N)

fig = plt.figure(figsize=(20,12))

# sensitivity color scale
all_vals = np.concatenate([sens_maps[p].ravel() for p in top_parks])
norm = TwoSlopeNorm(vmin=all_vals.min(), vcenter=0, vmax=all_vals.max())
# ----------------------------------------------------------
# HEATMAP FIGURE
# ----------------------------------------------------------

fig = plt.figure(figsize=(20,12))

all_vals = np.concatenate([sens_maps[p].ravel() for p in top_parks])
norm = TwoSlopeNorm(vmin=all_vals.min(), vcenter=0, vmax=all_vals.max())

for i,pk in enumerate(top_parks):

    ax = fig.add_subplot(3,3,i+1)

    im = ax.pcolormesh(
        sg,
        ag,
        sens_maps[pk],
        cmap='RdBu_r',
        norm=norm,
        shading='auto'
    )

    ax.set_title(pk)
    ax.set_xlabel("Exit Velocity")
    ax.set_ylabel("Launch Angle")

cbar = fig.colorbar(im, ax=fig.axes, shrink=0.7)
cbar.set_label("∂P / ∂Angle")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "park_angle_sensitivity_maps.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="#0d0d12"
)

plt.close()


# ----------------------------------------------------------
# RANKING FIGURE
# ----------------------------------------------------------

fig2 = plt.figure(figsize=(8,10))

plt.barh(
    stats_df["park"].head(20)[::-1],
    stats_df["mean_sens"].head(20)[::-1],
)

plt.axvline(0,color="gray")
plt.xlabel("Mean ∂P/∂Angle")
plt.title("Park Angle Sensitivity Ranking")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "park_angle_sensitivity_ranking.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="#0d0d12"
)

plt.close()


# ----------------------------------------------------------
# Save CSV
# ----------------------------------------------------------

stats_df.to_csv(
    TABLES_DIR / "park_angle_sensitivity_stats.csv",
    index=False
)
