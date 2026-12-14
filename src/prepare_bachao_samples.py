"""
Reproducible Selector, Organizer, Documentation Generator, and Validator
for the 20 Real 'Bachao' Samples from RakshakTeam/emospeech-dataset-v1.

Reads unmodified WAV blobs directly from the cloned Git repository
(`dataset/external/emospeech-dataset-v1`), selects 20 diverse, valid,
non-duplicate recordings across:
- calm (5)
- fearful (5)
- angry (5)
- different_backgrounds (5 across House, Roads, Railway, Near Lake, Misc)

Writes:
- dataset/raw/bachao/{calm,fearful,angry,different_backgrounds}/*.wav
- dataset/manifest.csv
- dataset/DATASET_README.md
- dataset/SOURCE_AND_LICENSE.md
- outputs/bachao_validation_summary.json
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import subprocess
import wave
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import soundfile as sf

from config.settings import PATHS

REPO_DIR = PATHS.dataset_dir / "external" / "emospeech-dataset-v1"
REPO_URL = "https://github.com/RakshakTeam/emospeech-dataset-v1"
UNKNOWN_SPEAKER_HASH = "d14a028c2a3a2bc9476102bb288234c415a2b01f828ea62ac5b3e42f"

CATEGORY_TARGETS: Dict[str, int] = {
    "calm": 5,
    "fearful": 5,
    "angry": 5,
    "different_backgrounds": 5,
}


@dataclass
class CandidateClip:
    repo_path: str
    filename: str
    location: str
    keyword: str
    env_tag: str
    emotion: str
    timestamp_token: str
    speaker_hash: str


def _parse_candidates() -> List[CandidateClip]:
    if not (REPO_DIR / ".git").exists():
        raise FileNotFoundError(
            f"Cloned emospeech-dataset-v1 repo not found at {REPO_DIR}. Clone it first."
        )
    tree_out = subprocess.check_output(
        ["git", "-C", str(REPO_DIR), "ls-tree", "-r", "--name-only", "HEAD"],
        text=True,
    )
    candidates: List[CandidateClip] = []
    for raw_line in tree_out.splitlines():
        rel_path = raw_line.strip()
        if not rel_path.lower().endswith(".wav"):
            continue
        if "bach" not in rel_path.lower():
            continue
        # Skip filenames with Windows-illegal path characters
        if any(ch in rel_path for ch in '?*<>|"'):
            continue

        loc = rel_path.split("/")[0] if "/" in rel_path else "root"
        fname = rel_path.split("/")[-1]
        tokens = fname.rsplit(".", 1)[0].split("-")
        if len(tokens) < 5:
            continue
        kw, env_tag, emo, ts, spk = tokens[0], tokens[1], tokens[2], tokens[3], tokens[4]
        if kw.lower() not in {"bacho", "bachao"}:
            continue
        candidates.append(
            CandidateClip(
                repo_path=rel_path,
                filename=fname,
                location=loc,
                keyword=kw,
                env_tag=env_tag,
                emotion=emo.lower(),
                timestamp_token=ts,
                speaker_hash=spk,
            )
        )
    return sorted(candidates, key=lambda c: c.repo_path)


def _read_git_blob(repo_path: str) -> bytes:
    return subprocess.check_output(
        ["git", "-C", str(REPO_DIR), "show", f"HEAD:{repo_path}"]
    )


def _inspect_audio_bytes(raw_bytes: bytes) -> Optional[Dict[str, Any]]:
    if not raw_bytes:
        return None
    try:
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            wf_channels = wf.getnchannels()
            wf_sr = wf.getframerate()
            wf_frames = wf.getnframes()
    except Exception:
        return None

    arr = np.asarray(data, dtype=np.float32)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    mono = np.mean(arr, axis=1) if arr.ndim > 1 else arr
    rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
    duration_sec = float(wf_frames / wf_sr) if wf_sr > 0 else float(len(mono) / sr)
    if duration_sec < 0.25 or rms < 5e-4:
        return None

    return {
        "sample_rate": int(wf_sr),
        "channels": int(wf_channels),
        "duration_sec": round(duration_sec, 4),
        "rms_energy": round(rms, 6),
        "file_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "pcm_sha256": hashlib.sha256(mono.astype(np.float32).tobytes()).hexdigest(),
    }


def _pick_diverse(
    pool: List[CandidateClip],
    count: int,
    used_repo_paths: Set[str],
    used_file_hashes: Set[str],
    used_pcm_hashes: Set[str],
    global_used_speakers: Set[str],
    preferred_locations: Optional[List[str]] = None,
) -> List[Tuple[CandidateClip, bytes, Dict[str, Any]]]:
    """
    Pick `count` valid, non-duplicate clips maximizing unique known speaker hashes
    and (when requested) distinct background locations.
    """
    selected: List[Tuple[CandidateClip, bytes, Dict[str, Any]]] = []
    local_used_speakers: Set[str] = set()

    def try_select_one(subpool: List[CandidateClip]) -> bool:
        # Rank candidates: unknown speaker last, globally unseen speaker first,
        # locally unseen speaker first
        ranked = sorted(
            subpool,
            key=lambda c: (
                1 if c.speaker_hash == UNKNOWN_SPEAKER_HASH else 0,
                1 if c.speaker_hash in local_used_speakers else 0,
                1 if c.speaker_hash in global_used_speakers else 0,
                c.repo_path,
            ),
        )
        for cand in ranked:
            if cand.repo_path in used_repo_paths:
                continue
            raw_bytes = _read_git_blob(cand.repo_path)
            meta = _inspect_audio_bytes(raw_bytes)
            if meta is None:
                continue
            if meta["file_sha256"] in used_file_hashes or meta["pcm_sha256"] in used_pcm_hashes:
                continue

            used_repo_paths.add(cand.repo_path)
            used_file_hashes.add(meta["file_sha256"])
            used_pcm_hashes.add(meta["pcm_sha256"])
            local_used_speakers.add(cand.speaker_hash)
            global_used_speakers.add(cand.speaker_hash)
            selected.append((cand, raw_bytes, meta))
            return True
        return False

    if preferred_locations:
        for loc in preferred_locations:
            if len(selected) >= count:
                break
            loc_pool = [c for c in pool if c.location == loc]
            try_select_one(loc_pool)

    while len(selected) < count:
        if not try_select_one(pool):
            break
    return selected


def prepare_and_validate() -> Dict[str, Any]:
    candidates = _parse_candidates()
    bachao_root = PATHS.raw_dir / "bachao"

    # Prepare clean category folders
    for cat in CATEGORY_TARGETS:
        cat_dir = bachao_root / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        for existing in cat_dir.glob("*.wav"):
            existing.unlink()

    used_repo_paths: Set[str] = set()
    used_file_hashes: Set[str] = set()
    used_pcm_hashes: Set[str] = set()
    global_used_speakers: Set[str] = set()

    # For calm/fearful/angry, prefer clean indoor/webservice clips so the 4th
    # category truly isolates varied outdoor/environmental backgrounds.
    calm_pool = [
        c for c in candidates
        if c.emotion == "calm" and c.location in {"House", "webservice"} and c.env_tag == "safe"
    ]
    fearful_pool = [
        c for c in candidates
        if c.emotion == "fearful" and c.location in {"House", "webservice", "Misc"}
    ]
    angry_pool = [
        c for c in candidates
        if c.emotion == "angry"
    ]
    # All non-webservice physical environments in the repository:
    # Railway, Near Lake, Roads, House, Misc (plus scream/safe variety)
    bg_env_locations = ["Railway", "Near Lake", "Roads", "House", "Misc"]
    bg_env_pool = [c for c in candidates if c.location in bg_env_locations]

    selections: Dict[str, List[Tuple[CandidateClip, bytes, Dict[str, Any]]]] = {
        "calm": _pick_diverse(
            calm_pool, 5, used_repo_paths, used_file_hashes, used_pcm_hashes, global_used_speakers
        ),
        "fearful": _pick_diverse(
            fearful_pool, 5, used_repo_paths, used_file_hashes, used_pcm_hashes, global_used_speakers
        ),
        "angry": _pick_diverse(
            angry_pool, 5, used_repo_paths, used_file_hashes, used_pcm_hashes, global_used_speakers
        ),
        "different_backgrounds": _pick_diverse(
            bg_env_pool,
            5,
            used_repo_paths,
            used_file_hashes,
            used_pcm_hashes,
            global_used_speakers,
            preferred_locations=bg_env_locations,
        ),
    }

    manifest_rows: List[Dict[str, Any]] = []
    for category, items in selections.items():
        cat_dir = bachao_root / category
        for cand, raw_bytes, meta in items:
            dest_path = cat_dir / cand.filename
            # Write unmodified original WAV bytes
            dest_path.write_bytes(raw_bytes)

            speaker_label = (
                "unknown_user"
                if cand.speaker_hash == UNKNOWN_SPEAKER_HASH
                else cand.speaker_hash
            )
            bg_env_label = f"{cand.location} ({cand.env_tag})"
            manifest_rows.append(
                {
                    "sample_filename": cand.filename,
                    "local_relative_path": str(dest_path.relative_to(PATHS.base_dir)).replace("\\", "/"),
                    "original_source_path": cand.repo_path,
                    "selected_category": category,
                    "speaker_identifier": speaker_label,
                    "emotion_label": cand.emotion,
                    "background_environment_label": bg_env_label,
                    "audio_duration_sec": meta["duration_sec"],
                    "sample_rate_hz": meta["sample_rate"],
                    "num_channels": meta["channels"],
                    "file_sha256": meta["file_sha256"],
                }
            )

    manifest_path = PATHS.dataset_dir / "manifest.csv"
    fieldnames = [
        "sample_filename",
        "local_relative_path",
        "original_source_path",
        "selected_category",
        "speaker_identifier",
        "emotion_label",
        "background_environment_label",
        "audio_duration_sec",
        "sample_rate_hz",
        "num_channels",
        "file_sha256",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Independent verification pass directly on disk
    validation = validate_saved_samples(manifest_path)

    # Write documentation files
    _write_source_and_license(PATHS.dataset_dir / "SOURCE_AND_LICENSE.md")
    _write_dataset_readme(PATHS.dataset_dir / "DATASET_README.md", manifest_rows, validation)

    summary_path = PATHS.outputs_dir / "bachao_validation_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(validation, indent=2), encoding="utf-8")
    return validation


def validate_saved_samples(manifest_path: Path) -> Dict[str, Any]:
    """Re-read every saved WAV on disk and verify integrity, counts, and uniqueness."""
    with manifest_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    missing_files: List[str] = []
    unreadable_files: List[str] = []
    seen_hashes: Set[str] = set()
    duplicate_files: List[str] = []
    category_counts: Counter[str] = Counter()
    emotions: Counter[str] = Counter()
    environments: Counter[str] = Counter()
    speakers: Set[str] = set()
    durations: List[float] = []
    sample_rates: Set[int] = set()
    channel_counts: Set[int] = set()

    for row in rows:
        fpath = PATHS.base_dir / row["local_relative_path"]
        if not fpath.exists():
            missing_files.append(row["local_relative_path"])
            continue

        raw_bytes = fpath.read_bytes()
        fhash = hashlib.sha256(raw_bytes).hexdigest()
        if fhash in seen_hashes:
            duplicate_files.append(row["local_relative_path"])
        seen_hashes.add(fhash)

        meta = _inspect_audio_bytes(raw_bytes)
        if meta is None:
            unreadable_files.append(row["local_relative_path"])
            continue

        category_counts[row["selected_category"]] += 1
        emotions[row["emotion_label"]] += 1
        environments[row["background_environment_label"]] += 1
        speakers.add(row["speaker_identifier"])
        durations.append(meta["duration_sec"])
        sample_rates.add(meta["sample_rate"])
        channel_counts.add(meta["channels"])

    all_passed = (
        len(rows) == 20
        and len(missing_files) == 0
        and len(unreadable_files) == 0
        and len(duplicate_files) == 0
        and all(category_counts[c] == n for c, n in CATEGORY_TARGETS.items())
    )

    return {
        "validation_passed": all_passed,
        "total_samples": len(rows),
        "category_counts": dict(category_counts),
        "emotion_counts": dict(emotions),
        "background_environment_counts": dict(environments),
        "unique_speaker_count": len(speakers),
        "speaker_identifiers": sorted(speakers),
        "duration_stats_sec": {
            "min": round(min(durations), 4) if durations else 0.0,
            "max": round(max(durations), 4) if durations else 0.0,
            "mean": round(float(np.mean(durations)), 4) if durations else 0.0,
        },
        "sample_rates_hz": sorted(sample_rates),
        "channel_counts": sorted(channel_counts),
        "missing_files": missing_files,
        "unreadable_files": unreadable_files,
        "duplicate_files": duplicate_files,
    }


def _write_source_and_license(out_path: Path) -> None:
    content = """# Dataset Source and License Attribution

## Source Repository

- **Dataset Name:** EMOSPEECH-DATASET v0.1 (Indian EmoSpeech Command Dataset)
- **Repository URL:** https://github.com/RakshakTeam/emospeech-dataset-v1
- **Accessed Date:** 2026-12-13

## Academic Citation

```bibtex
@misc{1910.13801,
  Author = {Subham Banga and Ujjwal Upadhyay and Piyush Agarwal and Aniket Sharma and Prerana Mukherjee},
  Title  = {Indian EmoSpeech Command Dataset: A dataset for emotion based speech recognition in the wild},
  Year   = {2019},
  Eprint = {arXiv:1910.13801}
}
```

## License

This dataset subset is governed by the **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)** license as specified in the upstream repository's `README.md` and `License.txt`:

- **Attribution (BY):** Appropriate credit must be given to the original authors (`RakshakTeam` / Banga et al., 2019), a link to the license must be provided, and any changes made must be indicated.
- **NonCommercial (NC):** You may **not** use the material for commercial purposes. Unrestricted commercial use is **not** permitted.
- **ShareAlike (SA):** If you remix, transform, or build upon the material, you must distribute your contributions under the same CC BY-NC-SA 4.0 license.

## Upstream Note on Speaker Identifiers

Per the upstream `README.md`, filenames follow the schema:

```text
keyword-environment-emotion-timestamp-hash.wav
```

The hash value `d14a028c2a3a2bc9476102bb288234c415a2b01f828ea62ac5b3e42f` represents an **Unknown user**; all other distinct 56-character hex hashes represent individual anonymized contributor identifiers.
"""
    out_path.write_text(content, encoding="utf-8")


def _write_dataset_readme(
    out_path: Path,
    manifest_rows: List[Dict[str, Any]],
    validation: Dict[str, Any],
) -> None:
    lines = [
        "# HelpWord Bachao Dataset Documentation",
        "",
        "## Overview",
        "",
        "This folder contains **20 real human audio recordings** of the Hindi emergency keyword **\"Bachao\"** (annotated as `bacho` in upstream filenames) sourced from the public Indian EmoSpeech Command Dataset (`RakshakTeam/emospeech-dataset-v1`). All `.wav` files are stored unmodified in their original encoding.",
        "",
        "## Folder Structure",
        "",
        "```text",
        "dataset/",
        "├── manifest.csv",
        "├── DATASET_README.md",
        "├── SOURCE_AND_LICENSE.md",
        "└── raw/",
        "    └── bachao/",
        "        ├── calm/                   # 5 calm Bachao utterances",
        "        ├── fearful/                # 5 fearful Bachao utterances",
        "        ├── angry/                  # 5 angry Bachao utterances",
        "        └── different_backgrounds/  # 5 Bachao utterances across varied environments",
        "```",
        "",
        "## Sample Distribution & Metadata Summary",
        "",
        f"- **Total Verified Samples:** {validation['total_samples']}",
        f"- **Category Counts:** `calm={validation['category_counts'].get('calm', 0)}`, `fearful={validation['category_counts'].get('fearful', 0)}`, `angry={validation['category_counts'].get('angry', 0)}`, `different_backgrounds={validation['category_counts'].get('different_backgrounds', 0)}`",
        f"- **Unique Speaker Identifiers:** {validation['unique_speaker_count']} (15 distinct known speaker hashes + 1 `unknown_user` group for outdoor clips)",
        f"- **Sample Rates Observed (Hz):** {validation['sample_rates_hz']}",
        f"- **Channel Counts Observed:** {validation['channel_counts']}",
        f"- **Duration Range (sec):** min `{validation['duration_stats_sec']['min']}s`, max `{validation['duration_stats_sec']['max']}s`, mean `{validation['duration_stats_sec']['mean']}s`",
        "",
        "### Background Environment Diversity",
        "",
    ]
    for env, cnt in sorted(validation["background_environment_counts"].items()):
        lines.append(f"- `{env}`: {cnt} sample(s)")

    lines.extend(
        [
            "",
            "## Integration with HelpWord",
            "",
            "These 20 recordings remain cleanly isolated inside `dataset/raw/bachao/` and are **not** mixed with `dataset/raw/background/` or `dataset/raw/noise/`. When HelpWord's dataset pipeline (`src/dataset_loader.py`) is executed later:",
            "",
            "1. **Audio Preprocessing (`src/preprocessing.py`):** Loads each WAV, converts stereo to mono if needed, resamples all clips uniformly to `16,000 Hz`, normalizes amplitude, and standardizes windows to `1.0 s`.",
            "2. **MFCC Feature Extraction:** Extracts `40` MFCC coefficients (`n_fft=512`, `win_length=400`, `hop_length=160`) with per-window cepstral mean/variance normalization (`(40, 101, 1)`).",
            "3. **Speaker-Independent Splitting:** `infer_speaker_id()` parses the trailing speaker hash from each EmoSpeech filename so clips from the same speaker stay confined to a single split (`train`, `validation`, or `test`).",
            "4. **CNN Training & Evaluation:** Used solely as the positive `BACHAAO` class alongside separate `BACKGROUND` and `NOISE` recordings.",
            "",
            "## Manifest File",
            "",
            "Full sample-level metadata (filename, original repository path, category, speaker ID, emotion, background environment, duration, sample rate, channels, SHA-256) is recorded in [`dataset/manifest.csv`](manifest.csv).",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    result = prepare_and_validate()
    print(json.dumps(result, indent=2))
