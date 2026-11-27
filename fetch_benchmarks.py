"""Download only HR references from Huang et al.'s public SelfExSR benchmark tree."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

BASE = "https://raw.githubusercontent.com/jbhuang0604/SelfExSR/master/data"


def fetch(item):
    dataset, idx = item
    name = f"img_{idx:03}_SRF_2_HR.png"
    dest = Path(".cache") / dataset / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not dest.exists():
        with urlopen(f"{BASE}/{dataset}/image_SRF_2/{name}", timeout=45) as response:
            data = response.read()
        if not data.startswith(b"\x89PNG"):
            raise ValueError(f"Invalid PNG for {dest}")
        dest.write_bytes(data)
    print(dest, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, [(s, i+1) for s, n in [("Set5", 5), ("Set14", 14)] for i in range(n)]))

