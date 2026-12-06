"""Download and extract UCI HAR and SisFall datasets into ./datasets/.

Both datasets are stored locally inside ./datasets/ (gitignored).
- UCI HAR: Official UCI ML Repository archive referenced in labwork-3 notebook.
- SisFall: Public GitHub release mirror (BIng2325/SisFall). If unavailable,
  the script exits cleanly so the system can fall back to the biomechanical
  3-phase fall detector without fabricating ML fall metrics.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT_DIR / "datasets"

UCI_HAR_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/"
    "UCI%20HAR%20Dataset.zip"
)
SISFALL_RELEASES_API = "https://api.github.com/repos/BIng2325/SisFall/releases"


def download_file(url: str, dest: Path, timeout: int = 60) -> None:
    """Download a URL to dest with streaming progress output."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Guardian-Fall-Detection-Downloader/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        total = resp.headers.get("Content-Length")
        total_bytes = int(total) if total and total.isdigit() else 0
        downloaded = 0
        chunk_size = 1024 * 256
        tmp_path = dest.with_suffix(dest.suffix + ".part")
        with open(tmp_path, "wb") as fh:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                fh.write(chunk)
                downloaded += len(chunk)
                if total_bytes > 0:
                    pct = downloaded / total_bytes * 100.0
                    print(
                        f"\r  Downloading {dest.name}: "
                        f"{downloaded / 1e6:.1f}/{total_bytes / 1e6:.1f} MB ({pct:.1f}%)",
                        end="",
                        flush=True,
                    )
                else:
                    print(
                        f"\r  Downloading {dest.name}: {downloaded / 1e6:.1f} MB",
                        end="",
                        flush=True,
                    )
        print()
        tmp_path.replace(dest)


def setup_uci_har() -> bool:
    """Download and extract UCI HAR Dataset if not already present."""
    target_dir = DATASETS_DIR / "UCI HAR Dataset"
    if (target_dir / "train" / "Inertial Signals" / "total_acc_x_train.txt").exists():
        print(f"[UCI HAR] Already present at {target_dir}")
        return True

    zip_path = DATASETS_DIR / "UCI_HAR_Dataset.zip"
    if not zip_path.exists():
        print(f"[UCI HAR] Fetching from {UCI_HAR_URL}")
        download_file(UCI_HAR_URL, zip_path, timeout=120)

    print(f"[UCI HAR] Extracting {zip_path.name} -> {DATASETS_DIR}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATASETS_DIR)

    ok = (target_dir / "train" / "Inertial Signals" / "total_acc_x_train.txt").exists()
    print(f"[UCI HAR] Ready: {ok}")
    return ok


def find_sisfall_zip_url() -> str | None:
    """Query GitHub releases API for SisFall zip download URL."""
    req = urllib.request.Request(
        SISFALL_RELEASES_API,
        headers={
            "User-Agent": "Guardian-Fall-Detection-Downloader/1.0",
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        releases = json.loads(resp.read().decode("utf-8"))

    for release in releases:
        for asset in release.get("assets", []):
            name = asset.get("name", "").lower()
            if name.endswith(".zip"):
                return asset.get("browser_download_url")
    return None


def setup_sisfall() -> bool:
    """Download and extract raw SisFall Dataset if reachable."""
    sisfall_dir = DATASETS_DIR / "SisFall"
    existing_txt = list(sisfall_dir.rglob("*.txt")) if sisfall_dir.exists() else []
    if len(existing_txt) > 100:
        print(f"[SisFall] Already present at {sisfall_dir} ({len(existing_txt)} .txt files)")
        return True

    zip_path = DATASETS_DIR / "SisFall.zip"
    if not zip_path.exists():
        try:
            url = find_sisfall_zip_url()
            if not url:
                print("[SisFall] WARNING: No .zip asset found in BIng2325/SisFall releases.")
                return False
            print(f"[SisFall] Fetching from {url}")
            download_file(url, zip_path, timeout=180)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            print(f"[SisFall] WARNING: Could not download SisFall dataset ({exc}).")
            print("[SisFall] Proceeding without SisFall; biomechanical fall detector remains active.")
            return False

    print(f"[SisFall] Extracting {zip_path.name} -> {sisfall_dir}")
    sisfall_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(sisfall_dir)

    # Unpack nested zip archives if the release wraps SisFall_dataset.zip
    for nested_zip in list(sisfall_dir.glob("*.zip")):
        print(f"[SisFall] Extracting nested archive {nested_zip.name}...")
        with zipfile.ZipFile(nested_zip, "r") as nzf:
            nzf.extractall(sisfall_dir)

    txt_files = list(sisfall_dir.rglob("*.txt"))
    print(f"[SisFall] Extracted {len(txt_files)} .txt files")

    for readme in sisfall_dir.rglob("Readme.txt"):
        print("\n--- SisFall Readme.txt ---")
        print(readme.read_text(encoding="utf-8", errors="replace")[:2500])
        print("--- End SisFall Readme.txt ---\n")
        break

    return len(txt_files) > 100


def main() -> int:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    uci_ok = setup_uci_har()
    if not uci_ok:
        print("[ERROR] UCI HAR Dataset setup failed.", file=sys.stderr)
        return 1

    setup_sisfall()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
