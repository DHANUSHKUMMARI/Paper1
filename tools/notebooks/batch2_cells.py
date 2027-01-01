"""Shared Kaggle/Colab-safe Cell 1 for Batch 2 notebooks (47, 48, 49)."""

from __future__ import annotations

C01_BATCH2 = r"""# Cell 1: clone review/remaining-r17 and install (Kaggle-safe + Colab Drive mount)
import os, subprocess, sys
from pathlib import Path

DRY = os.environ.get('EVIGROUND_DRY_RUN') == '1'
BRANCH = 'review/remaining-r17'
REPO_URL = 'github.com/DHANUSHKUMMARI/Paper1.git'
ON_KAGGLE = Path('/kaggle/working').is_dir()

if DRY:
    REPO = str(Path('.').resolve())
    print('DRY RUN: using local repo', REPO)
elif ON_KAGGLE:
    from kaggle_secrets import UserSecretsClient
    _sec = UserSecretsClient()
    _gh = _sec.get_secret('GITHUB_TOKEN')
    try:
        os.environ['HF_TOKEN'] = _sec.get_secret('HF_TOKEN')
    except Exception:
        pass
    REPO = '/kaggle/working/Paper1'
    if not Path(REPO).is_dir():
        _url = f'https://{_gh}@{REPO_URL}' if _gh else f'https://{REPO_URL}'
        subprocess.run(['git', 'clone', '--depth', '50', '-b', BRANCH, _url, REPO], check=True)
    else:
        subprocess.run(['git', '-C', REPO, 'fetch', 'origin', BRANCH], check=True)
        subprocess.run(['git', '-C', REPO, 'checkout', BRANCH], check=True)
        subprocess.run(['git', '-C', REPO, 'pull', '--ff-only', 'origin', BRANCH], check=True)
    subprocess.run(
        [sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '-e', REPO], check=True
    )
    sys.path.insert(0, str(Path(REPO) / 'src'))
    _sha = subprocess.check_output(
        ['git', '-C', REPO, 'rev-parse', '--short', 'HEAD'], text=True
    ).strip()
    print(f'Kaggle ready: {BRANCH} @ {_sha}')
else:
    from google.colab import drive, userdata
    drive.mount('/content/drive')
    _gh = userdata.get('GITHUB_TOKEN')
    REPO = '/content/Paper1'
    if not Path(REPO).is_dir():
        _url = f'https://{_gh}@{REPO_URL}' if _gh else f'https://{REPO_URL}'
        subprocess.run(['git', 'clone', '--depth', '50', '-b', BRANCH, _url, REPO], check=True)
    else:
        subprocess.run(['git', '-C', REPO, 'pull', '--ff-only', 'origin', BRANCH], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-e', REPO], check=True)
    sys.path.insert(0, str(Path(REPO) / 'src'))
    print(f'Colab ready: {BRANCH}')
"""
