"""One-shot Google Colab bootstrap script for Radio AI.

What it does:
  1. Mounts Google Drive at /content/drive
  2. Clones (or updates) your GitHub repository into /content/radio_ai
  3. Copies all checkpoints (*.pt), history files (*.json), and optional kaggle.json
     from /content/drive/MyDrive/dataset into the right subfolders
  4. Keeps src/ and colab/ aligned so imports (from src.dataset / src.model) work
     out of the box, and also mirrors download/manifest scripts into scripts/

Usage inside a Google Colab cell:
    !python setup_colab.py --repo-url <your-repo-url>

Optional flags:
    --drive-folder  Path inside MyDrive (default: dataset)
    --workdir       Target workspace folder in Colab (default: /content/radio_ai)
    --branch        Git branch to clone/pull (default: main)
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def mount_google_drive() -> Path:
    drive_root = Path("/content/drive")
    my_drive = drive_root / "MyDrive"
    if my_drive.exists():
        print(f"[OK] Google Drive already mounted at {drive_root}")
        return my_drive

    try:
        from google.colab import drive  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "This script must be run inside Google Colab (google.colab not found)."
        ) from exc

    print("Mounting Google Drive...")
    drive.mount(str(drive_root))
    if not my_drive.exists():
        raise RuntimeError(f"Drive mount completed but {my_drive} was not found.")
    print(f"[OK] Mounted {my_drive}")
    return my_drive


def sync_github_repo(repo_url: str, workdir: Path, branch: str) -> None:
    if not repo_url:
        raise ValueError(
            "Missing GitHub repository URL. Pass --repo-url <url> or set RADIO_AI_REPO_URL."
        )

    git_dir = workdir / ".git"
    if git_dir.exists():
        print(f"Updating existing repository in {workdir} (branch: {branch})...")
        subprocess.run(["git", "-C", str(workdir), "fetch", "origin", branch], check=True)
        subprocess.run(["git", "-C", str(workdir), "checkout", branch], check=True)
        subprocess.run(["git", "-C", str(workdir), "pull", "origin", branch], check=True)
        print("[OK] Repository updated.")
        return

    workdir.parent.mkdir(parents=True, exist_ok=True)
    if workdir.exists() and any(workdir.iterdir()):
        # Clone into a temporary folder and copy needed code folders without wiping data/
        with tempfile.TemporaryDirectory() as tmp:
            tmp_repo = Path(tmp) / "repo"
            print(f"Cloning {repo_url} (branch: {branch}) into temporary folder...")
            subprocess.run(
                ["git", "clone", "--depth", "1", "--branch", branch, repo_url, str(tmp_repo)],
                check=True,
            )
            for item in ("colab", "src", "scripts", "requirements.txt", "README.md"):
                src = tmp_repo / item
                if not src.exists():
                    continue
                dst = workdir / item
                if src.is_dir():
                    shutil.copytree(src, dst, dirs_exist_ok=True)
                else:
                    shutil.copy2(src, dst)
        print(f"[OK] Synced repo code into {workdir}")
    else:
        print(f"Cloning {repo_url} (branch: {branch}) -> {workdir}")
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", branch, repo_url, str(workdir)],
            check=True,
        )
        print(f"[OK] Cloned repo into {workdir}")


def organize_workspace(workdir: Path) -> None:
    """Create standard folder layout and ensure scripts are easy to call."""
    for sub in ("models", "outputs", "scripts", "data/external", "data/cleaned"):
        (workdir / sub).mkdir(parents=True, exist_ok=True)

    colab_dir = workdir / "colab"
    scripts_dir = workdir / "scripts"
    for name in ("colab_download_all.py", "build_multilabel_manifest.py"):
        src = colab_dir / name
        if src.exists():
            shutil.copy2(src, scripts_dir / name)

    src_init = workdir / "src" / "__init__.py"
    if (workdir / "src").exists() and not src_init.exists():
        src_init.touch()

    print("[OK] Organized workspace folders (models/, outputs/, scripts/, data/, src/, colab/).")


def copy_drive_dataset_contents(drive_dataset_dir: Path, workdir: Path) -> dict[str, int]:
    counts = {"checkpoints": 0, "json": 0, "kaggle": 0, "other": 0}

    if not drive_dataset_dir.exists():
        print(f"[WARN] Drive folder not found: {drive_dataset_dir}")
        return counts

    models_dir = workdir / "models"
    outputs_dir = workdir / "outputs"
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nCopying files from {drive_dataset_dir} ...")
    for item in sorted(drive_dataset_dir.iterdir()):
        if not item.is_file():
            continue

        if item.suffix.lower() == ".pt":
            dst = models_dir / item.name
            shutil.copy2(item, dst)
            counts["checkpoints"] += 1
            print(f"  models/{item.name} ({item.stat().st_size / 1e6:.1f} MB)")

        elif item.name.lower() == "kaggle.json":
            kaggle_dir = Path.home() / ".kaggle"
            kaggle_dir.mkdir(parents=True, exist_ok=True)
            dst = kaggle_dir / "kaggle.json"
            shutil.copy2(item, dst)
            os.chmod(dst, 0o600)
            counts["kaggle"] += 1
            print("  ~/.kaggle/kaggle.json (chmod 600)")

        elif item.suffix.lower() == ".json":
            dst = outputs_dir / item.name
            shutil.copy2(item, dst)
            counts["json"] += 1
            print(f"  outputs/{item.name}")

        elif item.suffix.lower() == ".csv":
            dst = workdir / "data" / item.name
            shutil.copy2(item, dst)
            counts["other"] += 1
            print(f"  data/{item.name}")

        else:
            print(f"  [skip] {item.name}")

    return counts


def print_summary(workdir: Path, drive_dataset_dir: Path, counts: dict[str, int]) -> None:
    print("\n================ COLAB SETUP COMPLETE ================")
    print(f"Workspace     : {workdir}")
    print(f"Drive backup  : {drive_dataset_dir}")
    print(
        f"Copied        : {counts['checkpoints']} checkpoint(s), "
        f"{counts['json']} json file(s), "
        f"{counts['kaggle']} kaggle.json, "
        f"{counts['other']} csv file(s)"
    )

    print("\nNext steps in Colab:")
    print(f"  %cd {workdir}")
    print("  !python colab/colab_download_all.py --out-dir data/external --delete-shards")
    print(
        "  !python colab/build_multilabel_manifest.py "
        "--nih-meta data/external/nih_full/nih_metadata_verified.csv "
        "--out-dir data/multilabel_v3"
    )
    print(
        "  !python -m colab.train_multilabel_colab "
        "--manifest data/multilabel_v3/multilabel_manifest.csv "
        "--classes data/multilabel_v3/classes.json "
        "--init-from models/best_model_multilabel_v2.pt "
        "--save-path models/best_model_multilabel_v3.pt "
        "--history-path outputs/multilabel_v3_history.json "
        f"--backup-dir {drive_dataset_dir} "
        "--img-size 320 --batch-size 128 --lr 3e-4 --num-workers 2 "
        "--epochs 20 --freeze-epochs 2 --max-pos-weight 3.0 "
        "--clahe --border-crop 0.05"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mount Drive, clone Radio AI repo, and organize checkpoints & Colab scripts."
    )
    parser.add_argument(
        "--repo-url",
        type=str,
        default=os.environ.get("RADIO_AI_REPO_URL", ""),
        help="GitHub repository URL to clone/update.",
    )
    parser.add_argument(
        "--drive-folder",
        type=str,
        default="dataset",
        help="Folder name/path inside /content/drive/MyDrive containing checkpoints.",
    )
    parser.add_argument(
        "--workdir",
        type=str,
        default="/content/radio_ai",
        help="Target workspace directory inside Colab.",
    )
    parser.add_argument(
        "--branch",
        type=str,
        default="main",
        help="Git branch to clone/pull.",
    )
    args = parser.parse_args()

    workdir = Path(args.workdir)
    my_drive = mount_google_drive()
    drive_dataset_dir = my_drive / args.drive_folder

    sync_github_repo(args.repo_url, workdir, args.branch)
    organize_workspace(workdir)
    counts = copy_drive_dataset_contents(drive_dataset_dir, workdir)
    print_summary(workdir, drive_dataset_dir, counts)


if __name__ == "__main__":
    main()
