from __future__ import annotations

import argparse
from pathlib import Path

import soundfile as sf

from voice_agent.adapters.audio.alsa_audio_io import AlsaAudioConfig, AlsaAudioIO
from voice_agent.adapters.audio.audio_utils import peak_level


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 1 - Audio I/O real device")
    parser.add_argument("--list-devices", action="store_true", help="Lista dispositivos de audio")
    parser.add_argument("--seconds", type=float, default=3.0, help="Segundos a grabar")
    parser.add_argument("--sr", type=int, default=16000, help="Sample rate")
    parser.add_argument("--channels", type=int, default=1, help="Canales")
    parser.add_argument("--in-dev", type=int, default=None, help="Indice device input")
    parser.add_argument("--out-dev", type=int, default=None, help="Indice device output")
    parser.add_argument("--wav", type=str, default="out.wav", help="Ruta de salida WAV")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    cfg = AlsaAudioConfig(
        sample_rate=args.sr,
        channels=args.channels,
        input_device=args.in_dev,
        output_device=args.out_dev,
    )
    audio_io = AlsaAudioIO(cfg)

    if args.list_devices:
        print(audio_io.list_devices())
        return 0

    print("[1/4] Grabando...")
    audio = audio_io.capture(seconds=args.seconds)

    print(f"[2/4] Grabación OK | duration_ms={audio.duration_ms} | peak={peak_level(audio.pcm):.4f}")

    wav_path = Path(args.wav)
    sf.write(str(wav_path), audio.pcm, audio.sample_rate, subtype="PCM_16")
    print(f"[3/4] WAV guardado en: {wav_path.resolve()}")

    print("[4/4] Reproduciendo...")
    audio_io.play(audio)

    print("[done]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())