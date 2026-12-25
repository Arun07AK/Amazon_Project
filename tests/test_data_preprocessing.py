import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data_preprocessing import MissingValueHandler


def test_missing_values_are_really_filled():
    """pandas 3 ignores df[col].fillna(..., inplace=True), so gaps used to stay."""
    df = pd.DataFrame({
        "agent_rating": [4.0, np.nan, 5.0, 4.0],
        "weather": ["Fog", np.nan, "Fog", "Sunny"],
    })

    filled = MissingValueHandler(df).impute()

    assert filled["agent_rating"].tolist() == [4.0, 4.0, 5.0, 4.0]
    assert filled["weather"].tolist() == ["Fog", "Fog", "Fog", "Sunny"]
