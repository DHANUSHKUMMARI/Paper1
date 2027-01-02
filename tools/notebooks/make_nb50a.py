"""Generator for ``notebooks/50a_stage_shards_to_kaggle.ipynb``: Kaggle CPU utility
to stream the packed training shards from Google Drive (`MyDrive/Paper 1/cache/shards/`)
into private Kaggle Datasets (`paper1-shards-index`, `paper1-shards-coco`,
`paper1-shards-diffseg30k`, `paper1-shards-genimage`, `paper1-shards-sidset`) without
exceeding Kaggle's ~20 GB `/kaggle/working/` limit.

Change notebook 50a only here, then run ``python tools/notebooks/make_nb50a.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from batch2_cells import C01_BATCH2 as C01  # noqa: E402
from nbgen import METADATA, code, main, md  # noqa: E402

TARGET = "notebooks/50a_stage_shards_to_kaggle.ipynb"
META = {**METADATA, "colab": {"provenance": []}}

C00 = r"""# 50a · Stage packed shards from Google Drive → private Kaggle Datasets (CPU)

**Runtime:** **Kaggle CPU** (`0.0` GPU quota, `Internet = On`).

**Required Secrets (Add-ons → Secrets, toggled ON):**
- `GDRIVE_TOKEN` (OAuth/token with Drive read scope)
- `KAGGLE_API_TOKEN` (or `KAGGLE_USERNAME` + `KAGGLE_KEY` for `kaggle datasets create`)

**What it does safely:**
Downloads one shard folder at a time from `MyDrive/Paper 1/cache/shards/` into a temporary staging directory, uploads it as a **private** Kaggle Dataset (`<username>/paper1-shards-<name>`), and immediately deletes the temporary files so disk stays well under Kaggle's limit."""

C02 = r"""# Cell 2: settings & credentials check (never prints secret values)
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

DRY = os.environ.get('EVIGROUND_DRY_RUN') == '1'
SHARDS_FOLDER_ID = '18KhblDMe8Mbcc8zgJKZDkufwxnD7MggE'
SOURCE_FOLDERS = {
    'coco': '1MdVEpjincl1qlpVKkJdmZzS4bzcX47VW',
    'diffseg30k': '1w8VCqkfNHrF7l2hkrTvzQIFC4HZs1yog',
    'genimage': '16pRFDLZKiuDG3WJS2aDxiqKQXXQM01Ao',
    'sidset': '1zbnaIJsYeDs4WIxRS9qJnd06ZaKno9I-',
}
INDEX_FILES = {
    '_DONE.json': '1TpTDisto7-DvxhEhR2G7XApE1lcNrU-O',
    'index.parquet': '1BR2kM6O3gQNslUD5BtnCpu3KQ9ORF5xJ',
}

if not DRY:
    from kaggle_secrets import UserSecretsClient
    _sec = UserSecretsClient()
    GDRIVE_TOKEN = _sec.get_secret('GDRIVE_TOKEN')
    os.environ['KAGGLE_API_TOKEN'] = _sec.get_secret('KAGGLE_API_TOKEN')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'kaggle'], check=True)
    print('secrets loaded; kaggle CLI ready')
else:
    print('DRY RUN: 50a utility verified')"""

C03 = r"""# Cell 3: stream each shard group from Drive -> private Kaggle Dataset (cleans up after each)
if not DRY:
    from eviground.eval import batch2
    from googleapiclient.http import MediaIoBaseDownload

    whoami = json.loads(subprocess.check_output(['kaggle', 'config', 'view'], text=True)) if False else None
    user_slug = os.environ.get('KAGGLE_USERNAME', 'dhanush781')
    service = batch2._gdrive_service(GDRIVE_TOKEN)

    def _upload_ds(stage_dir: Path, slug_suffix: str, title: str):
        ds_id = f'{user_slug}/paper1-shards-{slug_suffix}'
        meta = {'title': title, 'id': ds_id, 'licenses': [{'name': 'other'}]}
        (stage_dir / 'dataset-metadata.json').write_text(json.dumps(meta, indent=2))
        chk = subprocess.run(['kaggle', 'datasets', 'status', ds_id], capture_output=True, text=True)
        if chk.returncode == 0:
            print(f'already exists on Kaggle: {ds_id} (skipping)')
            return
        subprocess.run(['kaggle', 'datasets', 'create', '-p', str(stage_dir), '-r', 'tar'], check=True)
        print(f'created private Kaggle dataset: {ds_id}')

    # 1. Index dataset (_DONE.json + index.parquet)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        batch2.pull_drive_files(INDEX_FILES, p, GDRIVE_TOKEN)
        _upload_ds(p, 'index', 'Paper1 Shards Index')

    # 2. One dataset per source folder (coco, diffseg30k, genimage, sidset)
    for src_name, folder_id in SOURCE_FOLDERS.items():
        with tempfile.TemporaryDirectory() as td:
            sub = Path(td) / src_name
            sub.mkdir(parents=True, exist_ok=True)
            page_token = None
            while True:
                resp = service.files().list(
                    q=f"'{folder_id}' in parents and trashed = false",
                    fields='nextPageToken, files(id, name)',
                    pageSize=100, pageToken=page_token,
                ).execute()
                for item in resp.get('files', []):
                    req = service.files().get_media(fileId=str(item['id']))
                    with open(sub / item['name'], 'wb') as fh:
                        dlr = MediaIoBaseDownload(fh, req)
                        done = False
                        while not done:
                            _, done = dlr.next_chunk()
                page_token = resp.get('nextPageToken')
                if not page_token:
                    break
            _upload_ds(Path(td), src_name, f'Paper1 Shards {src_name}')"""

CELLS = [
    md("c00", C00),
    code("c01", C01),
    code("c02", C02),
    code("c03", C03),
]

if __name__ == "__main__":
    raise SystemExit(main(TARGET, CELLS, metadata=META))
