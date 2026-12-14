"""
Self-Recording & Dataset Preparation CLI Utility for HelpWord.

Allows consenting speakers to record real 1-second samples of:
- 'BACHAAO' (keyword utterances across speakers, volumes, and distances)
- 'BACKGROUND' (ordinary non-emergency conversation)
- 'NOISE' (room/ambient noise)

Also supports downloading the public Google mini_speech_commands dataset
for general speech BACKGROUND samples and building the processed splits.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from config.settings import AUDIO_CONFIG, DATASET_CONFIG, PATHS, ensure_project_directories
from src.audio_capture import record_clip
from src.dataset_loader import build_processed_dataset, download_mini_speech_commands
from src.preprocessing import compute_rms


def record_interactive(
    label: str,
    speaker: str,
    count: int,
    duration_sec: float,
    device_index: int | None,
) -> int:
    """Record `count` labeled clips from the microphone into dataset/raw/<label>/."""
    upper_label = label.upper()
    if upper_label not in DATASET_CONFIG.raw_folder_map:
        raise ValueError(
            f"Unsupported label '{label}'. Choose from {list(DATASET_CONFIG.raw_folder_map.keys())}"
        )

    out_dir = PATHS.raw_dir / DATASET_CONFIG.raw_folder_map[upper_label]
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_speaker = "".join(ch for ch in speaker if ch.isalnum() or ch in ("-", "_")) or "spk01"

    saved = 0
    print(f"\nRecording {count} sample(s) for class '{upper_label}' (speaker='{safe_speaker}')")
    for idx in range(1, count + 1):
        input(f"\n[{idx}/{count}] Press ENTER, wait for 'RECORDING...', then speak '{upper_label}'...")
        print("  3...", end=" ", flush=True)
        time.sleep(0.35)
        print("2...", end=" ", flush=True)
        time.sleep(0.35)
        print("1... RECORDING NOW!", flush=True)

        ts = int(time.time())
        wav_path = out_dir / f"{safe_speaker}_{ts}_{idx:03d}.wav"
        wave = record_clip(
            duration_sec=duration_sec,
            sample_rate=AUDIO_CONFIG.sample_rate,
            device_index=device_index,
            output_path=wav_path,
        )
        rms = compute_rms(wave)
        print(f"  Saved: {wav_path.name} (RMS={rms:.5f})")
        saved += 1
    return saved


def record_ambient_noise(count: int, duration_sec: float, device_index: int | None) -> int:
    """Record ambient room noise clips without interactive prompts."""
    out_dir = PATHS.raw_dir / DATASET_CONFIG.raw_folder_map["NOISE"]
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for idx in range(1, count + 1):
        ts = int(time.time() * 1000) % 1000000
        wav_path = out_dir / f"room_{ts}_{idx:03d}.wav"
        wave = record_clip(
            duration_sec=duration_sec,
            sample_rate=AUDIO_CONFIG.sample_rate,
            device_index=device_index,
            output_path=wav_path,
        )
        print(f"Recorded ambient noise {idx}/{count}: {wav_path.name} (RMS={compute_rms(wave):.6f})")
        saved += 1
        time.sleep(0.1)
    return saved


def main() -> None:
    ensure_project_directories()
    parser = argparse.ArgumentParser(description="HelpWord Dataset Recorder & Builder")
    sub = parser.add_subparsers(dest="command", required=True)

    rec_p = sub.add_parser("record", help="Interactively record labeled voice samples")
    rec_p.add_argument("--label", required=True, choices=["BACHAAO", "BACKGROUND", "NOISE"])
    rec_p.add_argument("--speaker", default="spk01")
    rec_p.add_argument("--count", type=int, default=10)
    rec_p.add_argument("--duration", type=float, default=AUDIO_CONFIG.clip_duration_sec)
    rec_p.add_argument("--device", type=int, default=None)

    amb_p = sub.add_parser("record-noise", help="Record ambient room noise clips automatically")
    amb_p.add_argument("--count", type=int, default=15)
    amb_p.add_argument("--duration", type=float, default=AUDIO_CONFIG.clip_duration_sec)
    amb_p.add_argument("--device", type=int, default=None)

    dl_p = sub.add_parser("download-public", help="Download mini_speech_commands for BACKGROUND")
    dl_p.add_argument("--max-clips", type=int, default=240)

    sub.add_parser("build", help="Validate, deduplicate, split, and process raw dataset")

    args = parser.parse_args()
    if args.command == "record":
        record_interactive(args.label, args.speaker, args.count, args.duration, args.device)
    elif args.command == "record-noise":
        record_ambient_noise(args.count, args.duration, args.device)
    elif args.command == "download-public":
        res = download_mini_speech_commands(max_background_clips=args.max_clips)
        print(json.dumps(res, indent=2))
    elif args.command == "build":
        summary = build_processed_dataset()
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
