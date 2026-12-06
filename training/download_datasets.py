"""Download and extract UCI HAR and SisFall directly into training/*/dataset/."""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

TRAINING_DIR = Path(__file__).resolve().parent
UCI_DATASET_DIR = TRAINING_DIR / "1_activity_recognition" / "dataset"
SISFALL_DATASET_DIR = TRAINING_DIR / "2_fall_detection" / "dataset"

UCI_HAR_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/"
    "UCI%20HAR%20Dataset.zip"
)
SISFALL_RELEASES_API = "https://api.github.com/repos/BIng2325/SisFall/releases"


def download_file(url: str, dest: Path, timeout: int = 60) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url, headers={"User-Agent": "Guardian-Fall-Detection-Downloader/1.0"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        tmp_path = dest.with_suffix(dest.suffix + ".part")
        with open(tmp_path, "wb") as fh:
            while chunk := resp.read(1024 * 256):
                fh.write(chunk)
        tmp_path.replace(dest)


def setup_uci_har() -> bool:
    target = UCI_DATASET_DIR / "UCI HAR Dataset"
    if (target / "train" / "Inertial Signals" / "total_acc_x_train.txt").exists():
        print(f"[UCI HAR] Already present at {target}")
        return True

    zip_path = UCI_DATASET_DIR / "UCI_HAR_Dataset.zip"
    print(f"[UCI HAR] Downloading from {UCI_HAR_URL}")
    download_file(UCI_HAR_URL, zip_path, timeout=120)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(UCI_DATASET_DIR)
    zip_path.unlink(missing_ok=True)
    return (target / "train" / "Inertial Signals" / "total_acc_x_train.txt").exists()


def setup_sisfall() -> bool:
    existing = list(SISFALL_DATASET_DIR.rglob("*.txt")) if SISFALL_DATASET_DIR.exists() else []
    if len(existing) > 100:
        print(f"[SisFall] Already present at {SISFALL_DATASET_DIR} ({len(existing)} .txt files)")
        return True

    try:
        req = urllib.request.Request(
            SISFALL_RELEASES_API,
            headers={
                "User-Agent": "Guardian-Fall-Detection-Downloader/1.0",
                "Accept": "application/vnd.github+json",
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            releases = json.loads(resp.read().decode("utf-8"))
        url = next(
            (
                a.get("browser_download_url")
                for r in releases
                for a in r.get("assets", [])
                if a.get("name", "").lower().endswith(".zip")
            ),
            None,
        )
        if not url:
            print("[SisFall] No .zip asset found in GitHub releases.")
            return False

        zip_path = SISFALL_DATASET_DIR / "SisFall.zip"
        print(f"[SisFall] Downloading from {url}")
        download_file(url, zip_path, timeout=180)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(SISFALL_DATASET_DIR)
        zip_path.unlink(missing_ok=True)
        for nested in list(SISFALL_DATASET_DIR.glob("*.zip")):
            with zipfile.ZipFile(nested, "r") as nzf:
                nzf.extractall(SISFALL_DATASET_DIR)
            nested.unlink(missing_ok=True)
        return len(list(SISFALL_DATASET_DIR.rglob("*.txt"))) > 100
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        print(f"[SisFall] Download failed: {exc}")
        return False


def main() -> int:
    if not setup_uci_har():
        print("[ERROR] UCI HAR setup failed.", file=sys.stderr)
        return 1
    setup_sisfall()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
