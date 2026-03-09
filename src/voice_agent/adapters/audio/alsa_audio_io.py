from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import sounddevice as sd

from voice_agent.domain.models import AudioPacket
from voice_agent.domain.ports import AudioIO
from voice_agent.adapters.audio.audio_utils import ensure_mono_shape


@dataclass(frozen=True)
class AlsaAudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    input_device: Optional[int] = None
    output_device: Optional[int] = None


class AlsaAudioIO(AudioIO):
    def __init__(self, cfg: AlsaAudioConfig) -> None:
        self._cfg = cfg

    def list_devices(self) -> str:
        return str(sd.query_devices())

    def capture(self, seconds: float) -> AudioPacket:
        if seconds <= 0:
            raise ValueError("seconds debe ser mayor a 0")

        frames = int(self._cfg.sample_rate * seconds)

        pcm = sd.rec(
            frames=frames,
            samplerate=self._cfg.sample_rate,
            channels=self._cfg.channels,
            dtype="float32",
            device=self._cfg.input_device,
            blocking=True,
        )

        pcm = np.asarray(pcm, dtype=np.float32)

        if self._cfg.channels == 1:
            pcm = ensure_mono_shape(pcm)

        return AudioPacket(
            pcm=pcm,
            sample_rate=self._cfg.sample_rate,
            channels=self._cfg.channels,
        )

    def play(self, audio: AudioPacket) -> None:
        pcm = audio.pcm

        if audio.channels == 1 and pcm.ndim == 1:
            data = pcm
        elif pcm.ndim == 2:
            data = pcm
        else:
            raise ValueError(f"Forma PCM inesperada: {pcm.shape}")

        sd.play(
            data,
            samplerate=audio.sample_rate,
            device=self._cfg.output_device,
            blocking=True,
        )
        sd.stop()