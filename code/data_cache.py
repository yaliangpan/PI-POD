"""Load the short-duration numerical dataset."""
import numpy as np
from paths import CACHE_DIR

OUT = CACHE_DIR / "dataset.npz"


def load():
    """Return numeric and Unicode arrays without pickle deserialization."""
    with np.load(OUT, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}
