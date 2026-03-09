from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, List

import numpy as np

from voice_agent.domain.models import AudioPacket
from voice_agent.domain.ports import AudioIO


@dataclass(frozen=True)
class DummyAudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    mode: str = "sine"  # "sine" | "silence"
    sine_freq_hz: float = 440.0
    amplitude: float = 0.2
    seed: int = 123


class DummyAudioIO(AudioIO):
    """
    AudioIO de prueba (sin hardware):
    - capture(): genera AudioPacket determinístico (sine o silence)
    - play(): no reproduce; guarda el último AudioPacket para validarlo en tests
    """
    def __init__(self, cfg: Optional[DummyAudioConfig] = None) -> None:
        self._cfg = cfg or DummyAudioConfig()
        self._played: List[AudioPacket] = []

    def capture(self, seconds: float) -> AudioPacket:
        frames = int(self._cfg.sample_rate * seconds)
        if frames <= 0:
            frames = 1

        if self._cfg.mode == "silence":
            pcm = np.zeros((frames,), dtype=np.float32)

        elif self._cfg.mode == "sine":
            t = np.arange(frames, dtype=np.float32) / float(self._cfg.sample_rate)
            pcm = (self._cfg.amplitude * np.sin(2.0 * np.pi * self._cfg.sine_freq_hz * t)).astype(np.float32)

        elif self._cfg.mode == "noise":
            rng = np.random.default_rng(self._cfg.seed)
            pcm = (self._cfg.amplitude * rng.standard_normal(frames)).astype(np.float32)

        else:
            raise ValueError(f"Modo DummyAudioIO no soportado: {self._cfg.mode}")

        if self._cfg.channels == 1:
            return AudioPacket(pcm=pcm, sample_rate=self._cfg.sample_rate, channels=1)

        # Multicanal simple: duplicar señal por canal
        pcm_mc = np.repeat(pcm.reshape(-1, 1), repeats=self._cfg.channels, axis=1).astype(np.float32)
        return AudioPacket(pcm=pcm_mc, sample_rate=self._cfg.sample_rate, channels=self._cfg.channels)

    def play(self, audio: AudioPacket) -> None:
        self._played.append(audio)

    def last_played(self) -> Optional[AudioPacket]:
        return self._played[-1] if self._played else None

    def played_count(self) -> int:
        return len(self._played)

    def clear_played(self) -> None:
        self._played.clear()