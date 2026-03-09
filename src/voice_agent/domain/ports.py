from __future__ import annotations

from typing import Protocol
from voice_agent.domain.models import AudioPacket


class AudioIO(Protocol):
    def capture(self, seconds: float) -> AudioPacket:
        raise NotImplementedError

    def play(self, audio: AudioPacket) -> None:
        raise NotImplementedError

    def list_devices(self) -> str:
        raise NotImplementedError