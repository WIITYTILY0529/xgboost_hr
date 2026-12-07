"""Common data preparation used by both model families."""

import numpy as np
import pandas as pd


def prepare_batted_balls(df: pd.DataFrame) -> pd.DataFrame:
    """Create spray direction and home-run target using the shared filters."""
    required = {
        "game_date", "home_team", "bb_type", "hc_x", "hc_y",
        "launch_angle", "launch_speed", "events", "des",
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    result = df.copy()
    result["game_date"] = pd.to_datetime(result["game_date"])
    result = result[~result["game_date"].between("2020-01-01", "2021-12-31")]
    result = result[result["bb_type"].notna() & ~result["bb_type"].isin(["ground_ball", "popup"])]
    result = result[~result["des"].str.contains("inside", case=False, na=False)]
    result["spray_angle"] = np.round(
        np.arctan((result["hc_x"] - 125.42) / (198.27 - result["hc_y"]))
        * 180 / np.pi * 0.75,
        1,
    )
    result["is_homerun"] = (result["events"] == "home_run").astype(int)
    angle = result["spray_angle"]
    result["spray_bucket"] = np.select(
        [angle.between(-45, -15, inclusive="left"),
         angle.between(-15, 15, inclusive="left"),
         angle.between(15, 45, inclusive="both")],
        ["left", "center", "right"],
        default="other",
    )
    result = result.dropna(subset=["home_team", "launch_angle", "launch_speed", "spray_angle"])
    return result[result["spray_bucket"].isin(["left", "center", "right"])].reset_index(drop=True)
