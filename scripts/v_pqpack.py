import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import v_contract as C
from v_pqtier import FILES, FORMAT, KIND, digest

SRC = os.path.join(C.ROOT, "data", "work", "pq", "index")
OUT = os.path.join(C.BUILD, "kaggle_assets_v3_index")
META = {"title": "casmi-pq-index", "id": "namangoyal04/casmi-pq-index", "licenses": [{"name": "other"}]}


def main():
    out = os.path.realpath(OUT)
    if not out.startswith(os.path.realpath(C.BUILD) + os.sep):
        print("refused")
        return 2
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    for name in FILES:
        shutil.copyfile(os.path.join(SRC, name), os.path.join(out, name))
    with ThreadPoolExecutor(4) as pool:
        sums = list(pool.map(lambda n: digest(os.path.join(out, n)), FILES))
    src_sums = {}
    with ThreadPoolExecutor(4) as pool:
        for n, h in zip(FILES, pool.map(lambda n: digest(os.path.join(SRC, n)), FILES)):
            src_sums[n] = h
    if any(src_sums[n] != h for n, h in zip(FILES, sums)):
        raise RuntimeError("copy differs from source")
    import numpy as np
    rows = int(np.load(os.path.join(out, "mass.npy"), mmap_mode="r").shape[0])
    manifest = {"kind": KIND, "format": FORMAT, "rows": rows, "created": datetime.now(timezone.utc).isoformat(),
                "note": "PubChem compounds sorted by monoisotopic mass (public domain data); see v_pqtier.py for the layout",
                "files": {n: {"bytes": os.path.getsize(os.path.join(out, n)), "sha256": h} for n, h in zip(FILES, sums)}}
    C.save_json(os.path.join(out, "manifest.json"), manifest)
    with open(os.path.join(out, "dataset-metadata.json"), "w") as fh:
        json.dump(META, fh)
    total = sum(f["bytes"] for f in manifest["files"].values())
    print(f"packed {len(FILES)} files rows {rows} to {out} ({total / 1e9:.2f} GB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
