import os
import zipfile
import requests
from tqdm import tqdm

DATASETS = ["scifact", "nfcorpus"]
BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"
DATA_DIR = "data"

os.makedirs(DATA_DIR, exist_ok=True)

for name in DATASETS:
    zip_path = os.path.join(DATA_DIR, f"{name}.zip")
    extract_dir = os.path.join(DATA_DIR, name)

    if os.path.exists(extract_dir):
        print(f"[SKIP] {name} already exists.")
        continue

    url = BASE_URL.format(name)
    print(f"[DOWNLOADING] {url}")
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()

    total = int(resp.headers.get("content-length", 0))
    with open(zip_path, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
            bar.update(len(chunk))

    print(f"[EXTRACTING] {name}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)

    os.remove(zip_path)
    print(f"[DONE] {name} ready at {extract_dir}")