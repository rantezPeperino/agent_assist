from __future__ import annotations

import numpy as np

from voice_agent.adapters.audio.dummy_audio_io import DummyAudioConfig, DummyAudioIO
from voice_agent.domain.models import AudioPacket


def test_capture_returns_audiopacket_mono_sine() -> None:
    cfg = DummyAudioConfig(sample_rate=16000, channels=1, mode="sine", sine_freq_hz=440.0, amplitude=0.2)
    audio_io = DummyAudioIO(cfg)

    audio = audio_io.capture(seconds=1.0)

    assert isinstance(audio, AudioPacket)
    assert audio.sample_rate == 16000
    assert audio.channels == 1
    assert audio.pcm.dtype == np.float32

    # Mono: vector 1D
    assert audio.pcm.ndim == 1
    assert audio.pcm.shape[0] == 16000

    # Amplitud razonable (no exacta, pero dentro de límites)
    peak = float(np.max(np.abs(audio.pcm)))
    assert 0.0 < peak <= 0.25

    # Duración aproximada
    assert 950 <= audio.duration_ms <= 1050


def test_capture_returns_audiopacket_multichannel() -> None:
    cfg = DummyAudioConfig(sample_rate=8000, channels=2, mode="sine", sine_freq_hz=1000.0, amplitude=0.1)
    audio_io = DummyAudioIO(cfg)

    audio = audio_io.capture(seconds=0.5)

    assert audio.sample_rate == 8000
    assert audio.channels == 2
    assert audio.pcm.dtype == np.float32

    # Multicanal: matriz (frames, channels)
    assert audio.pcm.ndim == 2
    assert audio.pcm.shape == (4000, 2)

    # Canales idénticos (porque duplicamos la señal)
    assert np.allclose(audio.pcm[:, 0], audio.pcm[:, 1], atol=1e-6)

    assert 450 <= audio.duration_ms <= 550


def test_capture_silence_is_all_zeros() -> None:
    cfg = DummyAudioConfig(sample_rate=16000, channels=1, mode="silence")
    audio_io = DummyAudioIO(cfg)

    audio = audio_io.capture(seconds=0.25)

    assert audio.pcm.ndim == 1
    assert audio.pcm.shape[0] == 4000
    assert float(np.max(np.abs(audio.pcm))) == 0.0


def test_play_records_audio_packet_for_assertions() -> None:
    cfg = DummyAudioConfig(sample_rate=16000, channels=1, mode="sine")
    audio_io = DummyAudioIO(cfg)

    audio = audio_io.capture(seconds=0.1)
    assert audio_io.played_count() == 0
    assert audio_io.last_played() is None

    audio_io.play(audio)

    assert audio_io.played_count() == 1
    last = audio_io.last_played()
    assert last is not None
    assert last.sample_rate == audio.sample_rate
    assert last.channels == audio.channels
    assert last.pcm.shape == audio.pcm.shape


def test_clear_played_resets_state() -> None:
    audio_io = DummyAudioIO(DummyAudioConfig())
    audio = audio_io.capture(seconds=0.1)

    audio_io.play(audio)
    audio_io.play(audio)

    assert audio_io.played_count() == 2
    audio_io.clear_played()
    assert audio_io.played_count() == 0
    assert audio_io.last_played() is None