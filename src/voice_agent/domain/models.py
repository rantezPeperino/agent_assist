from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class AudioPacket:
    pcm: np.ndarray
    sample_rate: int
    channels: int
    sample_format: str = "float32"

    @property
    def duration_ms(self) -> int:
        frames = int(self.pcm.shape[0])
        return int((frames / self.sample_rate) * 1000)