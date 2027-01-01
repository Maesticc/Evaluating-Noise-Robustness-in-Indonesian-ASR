"""Record and verify the sha256 of the final results, so accidental changes are caught.

`write` hashes every file under the protected folders plus the baseline and E1 checkpoints and saves the list to
output/PROTECTED_SHA256.txt. `verify` recomputes the hashes and exits non-zero when a file changed, is
missing, or was added to a protected folder.

Usage:
    python -m src.check_protected write
    python -m src.check_protected verify
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

from src.utils import PROJECT_ROOT

PROTECTED_DIRS = ("output/predictions", "output/results/test", "output/plots/test", "output/kaggle",
                  "output/whisper_large_v3")  # archived Whisper Large-v3 run
PROTECTED_FILES = ("output/models/custom_cnn_bilstm_ctc/best.pt",
                   "output/models/custom_cnn_bilstm_ctc_aug/best.pt")  # E1, used by the app
MANIFEST = "output/PROTECTED_SHA256.txt"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """Hex sha256 of a file, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def protected_files(root: Path = PROJECT_ROOT) -> list[str]:
    """Sorted relative paths (forward slashes) of every protected file that exists."""
    paths = set()
    for d in PROTECTED_DIRS:
        base = root / d
        if base.is_dir():
            paths.update(p.relative_to(root).as_posix() for p in base.rglob("*") if p.is_file())
    paths.update(f for f in PROTECTED_FILES if (root / f).is_file())
    return sorted(paths)


def compute_hashes(root: Path = PROJECT_ROOT) -> dict[str, str]:
    return {rel: sha256_file(root / rel) for rel in protected_files(root)}


def write_manifest(root: Path = PROJECT_ROOT) -> Path:
    """Write `<sha256>  <relative path>` lines for every protected file."""
    hashes = compute_hashes(root)
    out = root / MANIFEST
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{h}  {rel}\n" for rel, h in hashes.items()), encoding="utf-8")
    return out


def read_manifest(path: Path) -> dict[str, str]:
    hashes = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, rel = line.split("  ", 1)
            hashes[rel] = h
    return hashes


def verify(root: Path = PROJECT_ROOT) -> list[str]:
    """Problems found (empty when every protected file is unchanged)."""
    path = root / MANIFEST
    if not path.exists():
        return [f"{MANIFEST} not found: run `python -m src.check_protected write` first"]
    expected = read_manifest(path)
    problems = []
    for rel, h in expected.items():
        p = root / rel
        if not p.is_file():
            problems.append(f"MISSING  {rel}")
        elif sha256_file(p) != h:
            problems.append(f"CHANGED  {rel}")
    problems += [f"ADDED    {rel}" for rel in protected_files(root) if rel not in expected]
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["write", "verify"])
    args = parser.parse_args()
    if args.command == "write":
        out = write_manifest()
        print(f"Wrote {len(read_manifest(out))} hashes to {MANIFEST}")
        return
    problems = verify()
    if problems:
        print("Protected files changed:\n" + "\n".join(problems))
        sys.exit(1)
    print(f"OK: {len(read_manifest(PROJECT_ROOT / MANIFEST))} protected files unchanged")


if __name__ == "__main__":
    main()
