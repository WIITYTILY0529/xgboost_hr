from pathlib import Path as _ModelPath
_MODEL_PROJECT_ROOT = _ModelPath(__file__).resolve().parents[2]

# ==========================================================
# 6-Panel Comparison
# Row 1:  P1 | P2 | ΔP
# Row 2:  Sens1 | Sens2 | Sensitivity Advantage (8-color)
# ==========================================================

import joblib
import pandas as pd
import numpy as np
from scipy import sparse
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, ListedColormap
from matplotlib.patches import Patch
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_FILE = PROJECT_ROOT / str(_MODEL_PROJECT_ROOT / 'outputs/models') / "spline_logistic" / "hr_spline_logit_sklearn.pkl"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures" / "comparison"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'monospace',
    'axes.facecolor': '#0d0d12',
    'figure.facecolor': '#0d0d12',
    'text.color': '#ddd8cc',
    'axes.labelcolor': '#ddd8cc',
    'xtick.color': '#888',
    'ytick.color': '#888',
    'axes.edgecolor': '#252530',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

C1 = '#ff6b35'
C2 = '#00d4aa'

# ----------------------------------------------------------
# 8-color classification
#   (sign_p1, sign_p2, who_is_larger) combinations -> 8 classes
#
#   [+/+] p1 > p2  : p1 more favorable  -> deep orange
#   [+/+] p2 > p1  : p2 more favorable  -> light orange
#   [+/-]           : p1 clearly favorable  -> gold
#   [-/+]           : p2 clearly favorable  -> cyan
#   [-/-] p1 > p2  : p1 less unfavorable  -> light navy (less unfavorable = relatively favorable)
#   [-/-] p2 > p1  : p2 less unfavorable  -> deep navy
#   boundary/0      : gray
# ----------------------------------------------------------
# class number -> color (0-indexed, 7 classes + gray)
CLASS_COLORS = [
    "#555566",   # 0: boundary/other (gray)
    "#ff3300",   # 1: [+/+] p1 > p2  (p1 more favorable, deep orange)
    "#ffaa88",   # 2: [+/+] p2 > p1  (p2 more favorable, light orange)
    "#ffd700",   # 3: [+/-]           (p1 clearly favorable, gold)
    "#00ffe0",   # 4: [-/+]           (p2 clearly favorable, cyan)
    "#4488cc",   # 5: [-/-] p1 less unfavorable (light blue)
    "#112244",   # 6: [-/-] p2 less unfavorable (deep navy)
]

saved_dict = joblib.load(MODEL_FILE)
model = saved_dict["model"]


# ----------------------------------------------------------
# DESIGN MATRIX
# ----------------------------------------------------------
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


# ----------------------------------------------------------
# SURFACE
# ----------------------------------------------------------
def compute_surface(saved_dict, park_name,
                    angle_range=(0, 50),
                    speed_range=(75, 120),
                    grid_size=60,
                    delta=0.5):

    angle_grid = np.round(np.linspace(*angle_range, grid_size), 1)
    speed_grid = np.round(np.linspace(*speed_range, grid_size), 1)

    A, S = np.meshgrid(angle_grid, speed_grid, indexing='ij')
    grid_df = pd.DataFrame({
        'park_dir':     park_name,
        'launch_angle': A.ravel(),
        'launch_speed': S.ravel(),
    })

    p_base = model.predict_proba(get_design_matrix(grid_df, saved_dict))[:, 1]

    grid_a = grid_df.copy()
    grid_a['launch_angle'] += delta
    p_a = model.predict_proba(get_design_matrix(grid_a, saved_dict))[:, 1]

    return pd.DataFrame({
        'launch_angle':      grid_df['launch_angle'],
        'launch_speed':      grid_df['launch_speed'],
        'probability':       p_base,
        'angle_sensitivity': (p_a - p_base) / delta,
    })


# ----------------------------------------------------------
# 8-COLOR CLASSIFICATION
# ----------------------------------------------------------
def make_class_map(s1, s2):
    eps = 1e-9
    class_map = np.zeros(s1.shape, dtype=int)

    pp = (s1 > eps) & (s2 > eps)
    pn = (s1 > eps) & (s2 < -eps)
    np_ = (s1 < -eps) & (s2 > eps)
    nn = (s1 < -eps) & (s2 < -eps)

    class_map[pp & (s1 >= s2)] = 1
    class_map[pp & (s1 <  s2)] = 2
    class_map[pn]               = 3
    class_map[np_]              = 4
    class_map[nn & (s1 >= s2)] = 5   # s1 is less negative = p1 less unfavorable
    class_map[nn & (s1 <  s2)] = 6   # s2 is less negative = p2 less unfavorable

    return class_map


# ----------------------------------------------------------
# PLOT
# ----------------------------------------------------------
def plot_comparison(surface1, surface2, park1, park2):

    piv_prob1 = surface1.pivot(index='launch_angle', columns='launch_speed', values='probability')
    piv_prob2 = surface2.pivot(index='launch_angle', columns='launch_speed', values='probability')
    piv_sens1 = surface1.pivot(index='launch_angle', columns='launch_speed', values='angle_sensitivity')
    piv_sens2 = surface2.pivot(index='launch_angle', columns='launch_speed', values='angle_sensitivity')

    ang = piv_prob1.index.values
    vel = piv_prob1.columns.values

    prob_diff = piv_prob1.values - piv_prob2.values
    prob_norm = TwoSlopeNorm(vmin=-np.abs(prob_diff).max(),
                             vcenter=0,
                             vmax=np.abs(prob_diff).max())

    sens_absmax = max(np.abs(piv_sens1.values).max(),
                      np.abs(piv_sens2.values).max())
    sens_norm = TwoSlopeNorm(vmin=-sens_absmax, vcenter=0, vmax=sens_absmax)

    class_map = make_class_map(piv_sens1.values, piv_sens2.values)
    cmap_class = ListedColormap(CLASS_COLORS)

    # ── Figure
    fig, axes = plt.subplots(2, 3, figsize=(24, 14))
    fig.suptitle(f"{park1}  vs  {park2}",
                 fontsize=18, fontweight='bold', color='#ddd8cc')

    def _cb(im, ax, label=''):
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.ax.set_ylabel(label, color='#aaa', fontsize=9)
        plt.setp(cb.ax.yaxis.get_ticklabels(), color='#aaa', fontsize=8)

    def _style(ax, title):
        ax.set_title(title, color='#ddd8cc', fontsize=12, fontweight='bold', pad=8)
        ax.set_xlabel("Exit Velocity (mph)", fontsize=9, color='#aaa')
        ax.set_ylabel("Launch Angle (°)",    fontsize=9, color='#aaa')
        ax.tick_params(labelsize=8)

    PROB_CONTOUR_KW = dict(levels=[0.5], colors=['white'], linewidths=[2])
    ZERO_LINE_KW    = dict(levels=[0],   colors=['white'], linewidths=[2])

    # Row 1: probabilities
    im = axes[0,0].pcolormesh(vel, ang, piv_prob1.values,
                               cmap='YlOrRd', vmin=0, vmax=1, shading='auto')
    axes[0,0].contour(vel, ang, piv_prob1.values, **PROB_CONTOUR_KW)
    _cb(im, axes[0,0], "P(HR)")
    _style(axes[0,0], f"{park1}  —  P(HR)")

    im = axes[0,1].pcolormesh(vel, ang, piv_prob2.values,
                               cmap='YlOrRd', vmin=0, vmax=1, shading='auto')
    axes[0,1].contour(vel, ang, piv_prob2.values, **PROB_CONTOUR_KW)
    _cb(im, axes[0,1], "P(HR)")
    _style(axes[0,1], f"{park2}  —  P(HR)")

    im = axes[0,2].pcolormesh(vel, ang, prob_diff,
                               cmap='RdYlGn', norm=prob_norm, shading='auto')
    axes[0,2].contour(vel, ang, prob_diff, **ZERO_LINE_KW)
    _cb(im, axes[0,2], f"ΔP  ({park1}−{park2})")
    _style(axes[0,2], "Δ P(HR)")

    # Row 2: Sensitivity
    im = axes[1,0].pcolormesh(vel, ang, piv_sens1.values,
                               cmap='RdBu_r', norm=sens_norm, shading='auto')
    axes[1,0].contour(vel, ang, piv_sens1.values, **ZERO_LINE_KW)
    _cb(im, axes[1,0], "∂P/∂θ")
    _style(axes[1,0], f"{park1}  —  ∂P/∂Angle")

    im = axes[1,1].pcolormesh(vel, ang, piv_sens2.values,
                               cmap='RdBu_r', norm=sens_norm, shading='auto')
    axes[1,1].contour(vel, ang, piv_sens2.values, **ZERO_LINE_KW)
    _cb(im, axes[1,1], "∂P/∂θ")
    _style(axes[1,1], f"{park2}  —  ∂P/∂Angle")

    # 8-color map
    im = axes[1,2].pcolormesh(vel, ang, class_map,
                               cmap=cmap_class, vmin=0, vmax=6, shading='auto')
    _style(axes[1,2], "Sensitivity Advantage  (8-Color)")

    legend_elements = [
        Patch(facecolor=CLASS_COLORS[1], label=f'[+/+]  {park1} > {park2}'),
        Patch(facecolor=CLASS_COLORS[2], label=f'[+/+]  {park2} > {park1}'),
        Patch(facecolor=CLASS_COLORS[3], label=f'[+/-]  {park1} > {park2}'),
        Patch(facecolor=CLASS_COLORS[4], label=f'[-/+]  {park1} < {park2}'),
        Patch(facecolor=CLASS_COLORS[5], label=f'[-/-]  {park1} < {park2}'),
        Patch(facecolor=CLASS_COLORS[6], label=f'[-/-]  {park1} > {park2}'),
        Patch(facecolor=CLASS_COLORS[0], label='border / etc'),
    ]
    axes[1,2].legend(handles=legend_elements,
                     loc='upper right',
                     frameon=True,
                     framealpha=0.25,
                     fontsize=8.5,
                     labelcolor='#ddd8cc')

    plt.tight_layout()
    return fig

park1 = "TB_left"
park2 = "BOS_left"

surface1 = compute_surface(saved_dict, park1)
surface2 = compute_surface(saved_dict, park2)

fig = plot_comparison(surface1, surface2, park1, park2)
plt.savefig(FIGURES_DIR / f'logi_comp_{park1}&{park2}.png', dpi=150,
            bbox_inches='tight', facecolor='#0d0d12')
plt.show()
