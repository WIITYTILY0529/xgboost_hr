from pathlib import Path as _ModelPath
_MODEL_PROJECT_ROOT = _ModelPath(__file__).resolve().parents[2]

# ==========================================================
# Bin-level Angle Sensitivity Winner Map
# - Exit Velocity: 95 ~ 105 mph
# - Launch Angle:  18 ~ 40 deg
# - For each bin, show which park/direction has the largest dP/d(theta)
# ==========================================================

import joblib
import pandas as pd
import numpy as np
from scipy import sparse
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.cm import ScalarMappable
import matplotlib.ticker as ticker
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_FILE = PROJECT_ROOT / str(_MODEL_PROJECT_ROOT / 'outputs/models') / "spline_logistic" / "hr_spline_logit_sklearn.pkl"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures" / "spline_logistic"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ── Style ───────────────────────────────────────────────
plt.rcParams.update({
    'font.family':         'monospace',
    'axes.facecolor':      '#0d0d12',
    'figure.facecolor':    '#0d0d12',
    'text.color':          '#ddd8cc',
    'axes.labelcolor':     '#ddd8cc',
    'xtick.color':         '#888',
    'ytick.color':         '#888',
    'axes.edgecolor':      '#252530',
    'axes.spines.top':     False,
    'axes.spines.right':   False,
})

# ── Parks to compare (edit as needed) ───────────────────
PARKS = [
    "TB_left",
    "BOS_left",
    "NYY_left",
    "LAD_left",
    "HOU_left",
]

# Color palette per park
PARK_COLORS = [
    "#ff6b35",   # TB_left   - orange
    "#00d4aa",   # BOS_left  - mint
    "#f5d300",   # NYY_left  - gold
    "#c77dff",   # LAD_left  - purple
    "#4cc9f0",   # HOU_left  - sky blue
]

# ── Ranges ──────────────────────────────────────────────
SPEED_MIN,  SPEED_MAX  = 95,  105
ANGLE_MIN,  ANGLE_MAX  = 18,   40
GRID_SIZE              = 40       # grid resolution (higher = finer)
DELTA                  = 0.5      # angle perturbation for the sensitivity calculation

# ── Load models ─────────────────────────────────────────
saved_dict = joblib.load(MODEL_FILE)
model      = saved_dict["model"]


# ── Design matrix ───────────────────────────────────────
def get_design_matrix(temp_df, saved_dict):
    a_b = saved_dict["angle_spline"].transform(temp_df[['launch_angle']])
    s_b = saved_dict["speed_spline"].transform(temp_df[['launch_speed']])
    p_d = pd.get_dummies(temp_df['park_dir']).reindex(
        columns=saved_dict["park_dummy_cols"], fill_value=0
    ).astype(float).values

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


# ── Sensitivity calculation ─────────────────────────────
def compute_sensitivity(park_name):
    angle_grid = np.linspace(ANGLE_MIN, ANGLE_MAX, GRID_SIZE)
    speed_grid = np.linspace(SPEED_MIN, SPEED_MAX, GRID_SIZE)
    A, S = np.meshgrid(angle_grid, speed_grid, indexing='ij')

    base_df = pd.DataFrame({
        'park_dir':     park_name,
        'launch_angle': A.ravel(),
        'launch_speed': S.ravel(),
    })
    pert_df        = base_df.copy()
    pert_df['launch_angle'] += DELTA

    p_base = model.predict_proba(get_design_matrix(base_df, saved_dict))[:, 1]
    p_pert = model.predict_proba(get_design_matrix(pert_df, saved_dict))[:, 1]
    sens   = (p_pert - p_base) / DELTA

    return (
        angle_grid,
        speed_grid,
        sens.reshape(GRID_SIZE, GRID_SIZE),   # shape: (angle, speed)
        p_base.reshape(GRID_SIZE, GRID_SIZE),
    )


# ── Collect sensitivity for all parks ───────────────────
print("Computing sensitivities...")
results = {}
for pk in PARKS:
    angle_grid, speed_grid, sens_mat, prob_mat = compute_sensitivity(pk)
    results[pk] = {"sens": sens_mat, "prob": prob_mat}

angle_grid = np.linspace(ANGLE_MIN, ANGLE_MAX, GRID_SIZE)
speed_grid = np.linspace(SPEED_MIN, SPEED_MAX, GRID_SIZE)

# ── Winner / max-sensitivity matrices ───────────────────
all_sens = np.stack([results[pk]["sens"] for pk in PARKS], axis=0)  # (n_parks, angle, speed)
winner_idx   = np.argmax(all_sens, axis=0)          # index of the park with the highest sensitivity in each bin
max_sens_val = np.max(all_sens, axis=0)             # highest sensitivity in each bin

# ── Figure layout: 2 rows
#   Row 0: one sensitivity panel per park (n_parks panels)
#   Row 1: Winner Map (left)  |  Max Sensitivity Heatmap (center)  |  Margin (best minus second best)
# ──────────────────────────────────────────────────────────

n_parks = len(PARKS)

# Color setup
park_cmap   = ListedColormap(PARK_COLORS[:n_parks])
park_bounds = np.arange(-0.5, n_parks + 0.5, 1)
park_norm   = BoundaryNorm(park_bounds, park_cmap.N)

sens_absmax = np.abs(all_sens).max()

fig = plt.figure(figsize=(6 * n_parks, 18), constrained_layout=False)
fig.patch.set_facecolor('#0d0d12')
fig.suptitle(
    f"Angle Sensitivity Winner  |  EV {SPEED_MIN}–{SPEED_MAX} mph  ·  LA {ANGLE_MIN}–{ANGLE_MAX}°",
    fontsize=20, fontweight='bold', color='#ddd8cc', y=0.98
)

# ── Subplot grid: Row 0 = each park, Row 1 = 3 panels ───
gs_top = fig.add_gridspec(1, n_parks,
                           left=0.04, right=0.98,
                           top=0.90,  bottom=0.52,
                           wspace=0.30)

gs_bot = fig.add_gridspec(1, 3,
                           left=0.04, right=0.98,
                           top=0.46,  bottom=0.07,
                           wspace=0.28)

# ── Shared style function ───────────────────────────────
def _style(ax, title, xlabel=True):
    ax.set_title(title, color='#ddd8cc', fontsize=12, fontweight='bold', pad=7)
    if xlabel:
        ax.set_xlabel("Exit Velocity (mph)", fontsize=9, color='#aaa')
    ax.set_ylabel("Launch Angle (°)", fontsize=9, color='#aaa')
    ax.tick_params(labelsize=8, colors='#888')

def _cb(mappable, ax, label='', fmt='%.3f'):
    cb = fig.colorbar(mappable, ax=ax, fraction=0.045, pad=0.03)
    cb.ax.set_ylabel(label, color='#aaa', fontsize=9)
    cb.ax.yaxis.set_major_formatter(ticker.FormatStrFormatter(fmt))
    plt.setp(cb.ax.yaxis.get_ticklabels(), color='#aaa', fontsize=8)

ZERO_KW = dict(levels=[0], colors=['white'], linewidths=[1.5], linestyles=['--'])

# ── Row 0: sensitivity per park ─────────────────────────
from matplotlib.colors import TwoSlopeNorm
s_norm = TwoSlopeNorm(vmin=-sens_absmax, vcenter=0, vmax=sens_absmax)

for i, pk in enumerate(PARKS):
    ax = fig.add_subplot(gs_top[i])
    im = ax.pcolormesh(speed_grid, angle_grid,
                       results[pk]["sens"],
                       cmap='RdBu_r', norm=s_norm, shading='auto')
    ax.contour(speed_grid, angle_grid, results[pk]["sens"], **ZERO_KW)
    _cb(im, ax, "∂P/∂θ")
    _style(ax, f"{pk}\n∂P/∂Angle", xlabel=(i == 0))
    ax.set_facecolor('#0d0d12')

# ── Row 1-0: Winner Map ──────────────────────────────────
ax_win = fig.add_subplot(gs_bot[0])
im_win = ax_win.pcolormesh(speed_grid, angle_grid, winner_idx,
                            cmap=park_cmap, norm=park_norm, shading='auto')
_style(ax_win, "Winner  (highest ∂P/∂θ per bin)")
ax_win.set_facecolor('#0d0d12')

# Park-name annotations on the Winner Map (if the grid is large enough)
# Cells may be too small for values at their centers, so a legend is used instead
legend_patches = [
    mpatches.Patch(color=PARK_COLORS[i], label=PARKS[i])
    for i in range(n_parks)
]
ax_win.legend(handles=legend_patches,
              loc='lower right', fontsize=8.5,
              frameon=True, framealpha=0.30,
              labelcolor='#ddd8cc')

# ── Row 1-1: Max Sensitivity Value ──────────────────────
ax_max = fig.add_subplot(gs_bot[1])
im_max = ax_max.pcolormesh(speed_grid, angle_grid, max_sens_val,
                            cmap='plasma', shading='auto')
ax_max.contour(speed_grid, angle_grid, max_sens_val,
               levels=6, colors=['white'], linewidths=[0.5], alpha=0.4)
_cb(im_max, ax_max, "max ∂P/∂θ")
_style(ax_max, "Max Sensitivity Value")
ax_max.set_facecolor('#0d0d12')

# ── Row 1-2: Margin (best minus second-best sensitivity) ─
sorted_sens  = np.sort(all_sens, axis=0)          # ascending sort
margin_map   = sorted_sens[-1] - sorted_sens[-2]  # top1 - top2

ax_mar = fig.add_subplot(gs_bot[2])
im_mar = ax_mar.pcolormesh(speed_grid, angle_grid, margin_map,
                            cmap='YlGn', shading='auto')
ax_mar.contour(speed_grid, angle_grid, margin_map,
               levels=5, colors=['white'], linewidths=[0.5], alpha=0.4)
_cb(im_mar, ax_mar, "Δ(top1−top2)")
_style(ax_mar, "Winner Margin  (top1 − top2)")
ax_mar.set_facecolor('#0d0d12')

# ── Text summary of mean sensitivity per park ───────────
mean_sens_by_park = {pk: results[pk]["sens"].mean() for pk in PARKS}
peak_sens_by_park = {pk: results[pk]["sens"].max()  for pk in PARKS}

summary_lines = ["  Park           Mean ∂P/∂θ    Peak ∂P/∂θ"]
summary_lines.append("  " + "─" * 42)
for pk in PARKS:
    summary_lines.append(
        f"  {pk:<16}  {mean_sens_by_park[pk]:+.5f}    {peak_sens_by_park[pk]:+.5f}"
    )

fig.text(0.04, 0.03,
         "\n".join(summary_lines),
         fontsize=9, color='#aaa', fontfamily='monospace',
         va='bottom', ha='left')

out_name = f"sensitivity_winner_EV{SPEED_MIN}-{SPEED_MAX}_LA{ANGLE_MIN}-{ANGLE_MAX}.png"
plt.savefig(FIGURES_DIR / out_name, dpi=150, bbox_inches='tight', facecolor='#0d0d12')
print(f"Saved → {out_name}")
plt.show()
