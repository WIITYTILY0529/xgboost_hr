import pandas as pd

from park_hr_effect import prepare_batted_balls


def test_shared_preprocessing_assigns_target_and_direction():
    raw = pd.DataFrame({
        "game_date": ["2024-06-01"], "home_team": ["TB"],
        "bb_type": ["fly_ball"], "hc_x": [125.42], "hc_y": [180.0],
        "launch_angle": [25.0], "launch_speed": [100.0],
        "events": ["home_run"], "des": ["hit into play"],
    })
    result = prepare_batted_balls(raw)
    assert result.iloc[0]["spray_bucket"] == "center"
    assert result.iloc[0]["is_homerun"] == 1
