from pathlib import Path

import numpy as np

DATA_FILE = Path(__file__).parents[2] / "data" / "samples.csv"


def load_samples():
    """Return the inputs X (30 x 4) and the targets y (30) from data/samples.csv."""
    table = np.loadtxt(DATA_FILE, delimiter=",", skiprows=1)  # skip the header row
    return table[:, :4], table[:, 4]
