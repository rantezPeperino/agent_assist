from __future__ import annotations

import numpy as np


def ensure_mono_shape(pcm: np.ndarray) -> np.ndarray:
    if pcm.ndim == 2 and pcm.shape[1] == 1:
        return pcm.reshape(-1)
    return pcm


def peak_level(pcm: np.ndarray) -> float:
    if pcm.size == 0:
        return 0.0
    return float(np.max(np.abs(pcm)))