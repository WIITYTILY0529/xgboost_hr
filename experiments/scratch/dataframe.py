from pathlib import Path as _WorkspacePath
BASEBALL_WORKSPACE_ROOT = _WorkspacePath(__file__).resolve().parents[4]

import pandas as pd
import matplotlib.pyplot as plt
from pybaseball import statcast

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
# df = statcast('2015-01-01', '2025-12-31')
# df = df[df['bb_type'].notna()]
# df = df[~df['bb_type'].isin(['ground_ball', 'popup'])]
# df = df[~df['des'].str.contains('inside', na = False)]

# remove_condition = (
#     ((df['home_team'] == 'TOR') & df['game_date'].between('2020-01-01', '2021-12-31')) |
#     ((df['home_team'] == 'TB')  & df['game_date'].between('2025-01-01', '2025-12-31')) |
#     ((df['home_team'] == 'ATH') & df['game_date'].between('2025-01-01', '2025-12-31'))
# )

# df = df[~remove_condition]

# df.to_csv('pa_preprocessed_2.csv', index=False)
df = pd.read_csv(str(BASEBALL_WORKSPACE_ROOT / '01_Research/09_XGboost_Hr/data/raw/pa_preprocessed_2.csv'), usecols=use_cols)

print(df[df['home_team'] == 'ATH'])