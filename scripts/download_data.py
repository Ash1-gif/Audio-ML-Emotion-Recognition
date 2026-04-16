"""
scripts/download_data.py — Download and verify RAVDESS and CREMA-D datasets.

Usage:
    python scripts/download_data.py --dataset all
    python scripts/download_data.py --dataset ravdess
    python scripts/download_data.py --dataset cremad
"""

import argparse
import hashlib
import logging
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger(__name__)

RAW_DIR = Path("data/raw")

# ─────────────── RAVDESS ───────────────
# 24 audio-only ZIP files (one per actor) hosted on Zenodo.
RAVDESS_BASE = "https://zenodo.org/record/1188976/files"
RAVDESS_ACTORS = [f"Audio_Speech_Actors_{i:02d}-{i:02d}.zip" for i in range(1, 25)]
# For simplicity we grab the consolidated speech-only archive when available:
RAVDESS_URL = "https://zenodo.org/record/1188976/files/Audio_Speech_Actors_01-24.zip"

# ─────────────── CREMA-D ───────────────
# Single ZIP of all audio files (~2 GB) from the GitHub release.
CREMAD_URL = (
    "https://github.com/CheyneyComputerScience/CREMA-D/archive/refs/heads/master.zip"
)


# ─────────────── Helpers ───────────────

def _progress_hook(block_count, block_size, total_size):
    downloaded = block_count * block_size
    if total_size > 0:
        pct = min(100.0, 100.0 * downloaded / total_size)
        bar = "█" * int(pct / 2) + "░" * (50 - int(pct / 2))
        print(f"\r  [{bar}] {pct:5.1f}%  ({downloaded/1e6:.1f}/{total_size/1e6:.1f} MB)", end="")
    else:
        print(f"\r  Downloaded {downloaded/1e6:.1f} MB", end="")


def _download(url: str, dest: Path) -> Path:
    filename = dest / url.split("/")[-1].split("?")[0]
    if filename.exists():
        logger.info(f"Already downloaded: {filename.name}")
        return filename
    logger.info(f"Downloading {url} → {filename}")
    urllib.request.urlretrieve(url, filename, reporthook=_progress_hook)
    print()  # newline after progress bar
    logger.info(f"Saved {filename.stat().st_size / 1e6:.1f} MB")
    return filename


def _extract(zip_path: Path, dest: Path) -> None:
    logger.info(f"Extracting {zip_path.name} → {dest}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest)
    zip_path.unlink()
    logger.info("Extraction complete, ZIP removed")


def _count_wavs(directory: Path) -> int:
    return len(list(directory.rglob("*.wav")))


# ─────────────── Dataset downloaders ───────────────

def download_ravdess(raw_dir: Path = RAW_DIR) -> None:
    """
    Download RAVDESS Audio Speech dataset from Zenodo.

    If the consolidated ZIP is unavailable, falls back to actor-by-actor download.
    """
    out_dir = raw_dir / "RAVDESS"
    if out_dir.exists() and _count_wavs(out_dir) > 0:
        logger.info(f"RAVDESS already present ({_count_wavs(out_dir)} WAV files)")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = raw_dir / "_tmp"
    tmp.mkdir(exist_ok=True)

    try:
        zip_path = _download(RAVDESS_URL, tmp)
        _extract(zip_path, out_dir)
    except Exception as e:
        logger.warning(f"Consolidated ZIP failed ({e}), trying per-actor ZIPs...")
        for actor_zip in RAVDESS_ACTORS:
            url = f"{RAVDESS_BASE}/{actor_zip}"
            try:
                zip_path = _download(url, tmp)
                _extract(zip_path, out_dir)
            except Exception as ae:
                logger.error(f"Failed to download {actor_zip}: {ae}")

    shutil.rmtree(tmp, ignore_errors=True)
    n = _count_wavs(out_dir)
    if n > 0:
        logger.info(f"RAVDESS ready: {n} WAV files in {out_dir}")
    else:
        logger.error(
            "RAVDESS download failed. Please download manually from:\n"
            "  https://zenodo.org/record/1188976\n"
            f"  and extract to {out_dir}"
        )


def download_cremad(raw_dir: Path = RAW_DIR) -> None:
    """
    Download CREMA-D from GitHub.

    NOTE: The GitHub archive includes all source files (~2 GB).
    Only the AudioWAV/ directory is retained.
    """
    out_dir = raw_dir / "CREMA-D"
    if out_dir.exists() and _count_wavs(out_dir) > 0:
        logger.info(f"CREMA-D already present ({_count_wavs(out_dir)} WAV files)")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = raw_dir / "_tmp_cremad"
    tmp.mkdir(exist_ok=True)

    try:
        zip_path = _download(CREMAD_URL, tmp)
        logger.info("Extracting AudioWAV directory only (this may take a moment)...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            audio_members = [
                m for m in zf.namelist()
                if "AudioWAV" in m and m.endswith(".wav")
            ]
            logger.info(f"  Found {len(audio_members)} WAV files in archive")
            for member in audio_members:
                # Flatten to out_dir/ (drop the leading path components)
                filename = Path(member).name
                source = zf.open(member)
                dest = out_dir / filename
                with open(dest, "wb") as f:
                    shutil.copyfileobj(source, f)
        zip_path.unlink()
    except Exception as e:
        logger.error(
            f"CREMA-D download failed: {e}\n"
            "Please download manually from:\n"
            "  https://github.com/CheyneyComputerScience/CREMA-D\n"
            f"  Place AudioWAV/*.wav files in {out_dir}"
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    n = _count_wavs(out_dir)
    if n > 0:
        logger.info(f"CREMA-D ready: {n} WAV files in {out_dir}")


def verify_datasets(raw_dir: Path = RAW_DIR) -> None:
    """Print a quick summary of what's available."""
    print("\n" + "=" * 50)
    print("Dataset Verification")
    print("=" * 50)
    for name in ("RAVDESS", "CREMA-D"):
        d = raw_dir / name
        n = _count_wavs(d) if d.exists() else 0
        status = "✓" if n > 0 else "✗"
        print(f"  {status}  {name:<12}  {n:>5} WAV files  →  {d}")
    print("=" * 50 + "\n")


# ─────────────── CLI ───────────────

def main():
    parser = argparse.ArgumentParser(description="Download emotion recognition datasets")
    parser.add_argument(
        "--dataset",
        choices=["ravdess", "cremad", "all"],
        default="all",
        help="Which dataset to download (default: all)",
    )
    parser.add_argument(
        "--raw-dir",
        default="data/raw",
        help="Root directory for raw data (default: data/raw)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only check what is already downloaded, do not download anything",
    )
    args = parser.parse_args()
    raw_dir = Path(args.raw_dir)

    if args.verify_only:
        verify_datasets(raw_dir)
        return

    if args.dataset in ("ravdess", "all"):
        download_ravdess(raw_dir)

    if args.dataset in ("cremad", "all"):
        download_cremad(raw_dir)

    verify_datasets(raw_dir)


if __name__ == "__main__":
    main()