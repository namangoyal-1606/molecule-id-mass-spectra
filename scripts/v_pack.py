import argparse
import hashlib
import os
import shutil
import sys
from datetime import datetime, timezone

import v_contract as C

RUNTIME = ["v_contract.py", "v_chem.py", "v_spec.py", "v_coconut.py", "v_library.py", "v_rank.py", "v_pipeline.py", "v_net.py",
           "v_netinfer.py", "v_pqtier.py", "v_fragterm.py", "w_frag.py", "w_formula.py", "fx_feat.py", "v_nb_submit.py"]
NET_RUNTIME = ("v_net.py", "v_netinfer.py", "v_pqtier.py", "v_fragterm.py", "w_frag.py", "w_formula.py", "fx_feat.py")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse_args(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["v0", "auto"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run")
    ap.add_argument("--members")
    ap.add_argument("--options")
    ap.add_argument("--run_dirs")
    ap.add_argument("--pool", default=C.COCONUT_POOL)
    ap.add_argument("--fpcheck", default=C.FPCHECK)
    ap.add_argument("--lookup")
    ap.add_argument("--no_tier", action="store_true")
    ap.add_argument("--combiner", default=C.COMBINER_JSON)
    args = ap.parse_args(argv)
    if args.variant == "auto" and not args.run:
        ap.error("--variant auto requires --run")
    return args


def main(argv):
    args = parse_args(argv)
    out = os.path.realpath(args.out)
    if not out.startswith(os.path.realpath(C.BUILD) + os.sep):
        print(f"refused: {args.out} is not inside the build folder")
        return 2
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    for name in RUNTIME:
        src = os.path.join(C.SCRIPTS, name)
        if args.variant == "v0" and name in NET_RUNTIME and not os.path.exists(src):
            print(f"note: {name} is missing, not needed for v0")
            continue
        shutil.copyfile(src, os.path.join(out, name))
    shutil.copyfile(args.pool, os.path.join(out, "coconut_pool.parquet"))
    shutil.copyfile(args.fpcheck, os.path.join(out, "fpcheck.json"))
    lookup = args.lookup or (C.LOOKUP_JSON if os.path.exists(C.LOOKUP_JSON) else None)
    if lookup:
        shutil.copyfile(lookup, os.path.join(out, "lookup.json"))
    else:
        C.save_json(os.path.join(out, "lookup.json"), dict(C.LOOKUP_DEFAULT))
    if args.variant == "auto":
        os.makedirs(os.path.join(out, "net"))
        if args.members:
            roots = dict(item.split("=", 1) for item in (args.run_dirs or "").split(",") if item)
            names = [m for m in args.members.split(",") if m]
            for i, member in enumerate(names):
                folder = os.path.join(out, "net", f"m{i}")
                os.makedirs(folder)
                for name in ("weights.npz", "config.json"):
                    shutil.copyfile(os.path.join(roots.get(member, os.path.join(C.RUNS, member)), name), os.path.join(folder, name))
            C.save_json(os.path.join(out, "net", "members.json"), {"members": [f"m{i}" for i in range(len(names))], "runs": names})
        else:
            for name in ("weights.npz", "config.json"):
                shutil.copyfile(os.path.join(C.RUNS, args.run, name), os.path.join(out, "net", name))
        if args.options:
            options = C.load_json(args.options, {})
            if args.no_tier:
                options["pubchem_tier"] = False
            C.save_json(os.path.join(out, "options.json"), options)
        shutil.copyfile(args.combiner, os.path.join(out, "combiner.json"))
    files = {}
    for root, dirs, names in os.walk(out):
        dirs.sort()
        for name in sorted(names):
            path = os.path.join(root, name)
            files[os.path.relpath(path, out)] = {"bytes": os.path.getsize(path), "sha256": digest(path)}
    manifest = {"variant": args.variant, "run": args.run, "created": datetime.now(timezone.utc).isoformat(), "files": files}
    C.save_json(os.path.join(out, "manifest.json"), manifest)
    total = sum(f["bytes"] for f in files.values())
    print(f"packed {len(files)} files to {args.out} ({total / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
