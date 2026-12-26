#!/usr/bin/env python3
"""Download and SHA-256-verify the three Chart2data paper checkpoints from GitHub Release v1.0.0."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import sys
import urllib.request

DEFAULT_REPO = "shenzoutian/c2d"
DEFAULT_TAG = "v1.0.0"

ASSETS: tuple[tuple[str, str], ...] = (
    ("iseg_pure_vision_cumep18.pt", "06398307201500d89336cde96d292e2e8aa07c52cafcd3655566cca6237bfd7a"),
    ("host_vlm_2b_v2_lora.pt", "86bad7e0df41f728b2aee95bc022e4c4cc18ea7dd08bf5dd4d4d78a22dd17f7a"),
    ("yolo12_unique_multimat.pt", "7a92fbc6571ef025575db6613b78b968c7e340f98a044341bb8581cd11f2605f"),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_one(url: str, dest: Path, expected_sha256: str) -> None:
    if dest.is_file():
        actual = sha256_file(dest)
        if actual == expected_sha256:
            print(f"[ok] {dest.name} already verified ({actual[:12]}...)")
            return
        print(f"[warn] {dest.name} digest mismatch; re-downloading...")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[download] {url} -> {dest}")
    with urllib.request.urlopen(url) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    actual = sha256_file(tmp)
    if actual != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}")
    tmp.replace(dest)
    print(f"[verified] {dest.name} ({actual[:12]}...)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Download Chart2data paper weights from GitHub Release.")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="GitHub owner/repo (default: shenzoutian/c2d)")
    ap.add_argument("--tag", default=DEFAULT_TAG, help="Release tag (default: v1.0.0)")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "weights")
    args = ap.parse_args()

    for filename, digest in ASSETS:
        url = f"https://github.com/{args.repo}/releases/download/{args.tag}/{filename}"
        download_one(url, args.out_dir / filename, digest)
    print("\nAll three paper weights verified successfully.")
    print("Next step: merge the 7-task LoRA adapter onto Qwen/Qwen3-VL-2B-Instruct:")
    print(f"  python scripts/merge_host_vlm_lora.py --lora {args.out_dir / 'host_vlm_2b_v2_lora.pt'} --out {args.out_dir / 'host_vlm_2b_v2_merged'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
