import collections
import csv
import json
import os
import pickle
import resource
import subprocess
import sys
import time
import traceback

T0 = time.time()
INPUT = os.environ.get("CASMI_KAGGLE_INPUT", "/kaggle/input")
WORK = os.environ.get("CASMI_KAGGLE_WORKING", "/kaggle/working")
VARIANT = os.environ.get("CASMI_VARIANT") or globals().get("CASMI_VARIANT") or "v0"
WORKERS = int(os.environ.get("CASMI_WORKERS") or os.cpu_count() or 1)
LOW, HIGH = (os.environ.get("CASMI_LIB_GROUPS") or "0-20").split("-")
GROUPS = list(range(int(LOW), int(HIGH) + 1))
MAXMOL = int(os.environ.get("CASMI_MAX_MOLECULES") or 0)
DEADLINE = T0 + 7.5 * 3600


def stage(name):
    print(f"[{time.time() - T0:.1f}] {name}", flush=True)


def find_dir(pred):
    for root, dirs, files in os.walk(INPUT, followlinks=True):
        dirs.sort()
        if pred(set(files)):
            return root
    return None


def import_rdkit(wheels):
    try:
        import rdkit
    except ImportError:
        if wheels is None:
            raise RuntimeError("no rdkit wheel dataset attached")
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--find-links", wheels, "rdkit"], check=True)
        import rdkit
    print(f"rdkit {rdkit.__version__}", flush=True)


def main():
    stage("discover inputs")
    comp = find_dir(lambda files: "test.parquet" in files)
    assets = find_dir(lambda files: "v_pipeline.py" in files and "coconut_pool.parquet" in files)
    wheels = find_dir(lambda files: any(f.startswith("rdkit") and f.endswith(".whl") for f in files))
    if comp is None or assets is None:
        raise RuntimeError(f"inputs not found under {INPUT}: competition={comp} assets={assets}")
    stage("rdkit")
    import_rdkit(wheels)
    sys.path.insert(0, assets)
    import numpy as np
    import v_chem
    import v_coconut
    import v_contract
    import v_library
    import v_pipeline
    import v_rank

    seconds = {}
    stage("library")
    start = time.time()
    cached = os.environ.get("CASMI_LIBRARY_PKL")
    if cached and os.path.exists(cached):
        with open(cached, "rb") as fh:
            lib = pickle.load(fh)
    else:
        lib = v_library.build_library(os.path.join(comp, "train.parquet"), GROUPS, log=lambda *a: print(*a, flush=True))
    saved = os.environ.get("CASMI_SAVE_LIBRARY_PKL")
    if saved:
        with open(saved, "wb") as fh:
            pickle.dump(lib, fh, protocol=4)
    seconds["library"] = time.time() - start
    stage("fingerprints")
    start = time.time()
    v_library.attach_fps(lib)
    seconds["fps"] = time.time() - start
    stage("pool")
    start = time.time()
    options = v_contract.load_json(os.path.join(assets, "options.json"), {}) or {}
    pool_path = os.path.join(assets, "coconut_pool.parquet")
    seconds["pool"] = time.time() - start

    stage("fpcheck")
    check = v_contract.load_json(os.path.join(assets, "fpcheck.json"))
    fp_ok = all(sorted(v_chem.fp(s).GetOnBits()) == sorted(bits) for s, bits in zip(check["smiles"], check["onbits"]))
    fp_ok = fp_ok and os.environ.get("CASMI_FORCE_FPCHECK_FAIL") != "1"
    print("FPCHECK ok" if fp_ok else "FPCHECK FAILED", flush=True)

    lookup = v_contract.load_json(os.path.join(assets, "lookup.json"), dict(v_contract.LOOKUP_DEFAULT))
    net, comb = None, None
    if VARIANT == "auto":
        comb = v_contract.load_json(os.path.join(assets, "combiner.json"))
        net_dir = os.path.join(assets, "net")
        try:
            import v_netinfer
            if not (comb and comb.get("variant") in ("v1", "v2") and fp_ok and v_netinfer.weights_present(net_dir)):
                raise RuntimeError("network not usable")
            net = v_netinfer.load_scorer(net_dir)
        except Exception:
            traceback.print_exc(file=sys.stdout)
            net, comb = None, None

    use_options = net is not None and bool(options)
    if use_options and options.get("gate"):
        lookup = dict(options["gate"])
    start = time.time()
    pool = v_coconut.load_pool(pool_path, library_pool=use_options and bool(options.get("library_pool")))
    seconds["pool"] += time.time() - start

    tier = None
    if use_options and options.get("pubchem_tier"):
        stage("pubchem tier")
        start = time.time()
        try:
            import v_pqtier
            params = dict(options.get("pubchem") or {})
            budget = float(params.get("budget_seconds", v_pqtier.DEFAULTS["budget_seconds"]))
            tier = v_pqtier.open_tier(INPUT, params, pool["k14"], T0 + budget, log=lambda m: print(m, flush=True))
        except Exception:
            traceback.print_exc(file=sys.stdout)
            tier = None
        seconds["tier_open"] = time.time() - start

    stage("parse test")
    queries = v_pipeline.parse_test(os.path.join(comp, "test.parquet"))
    if MAXMOL:
        queries = queries[:MAXMOL]
    masses = [v_pipeline.query_routes(q["spectra"])[0] for q in queries]
    masses = [m for m in masses if m is not None]
    median_M = float(np.median(masses)) if masses else 400.0

    stage("ranking")
    start = time.time()
    ctx = v_pipeline.make_ctx(lib, pool, lookup, net, comb, True, median_M, tier)
    results = v_pipeline.run(queries, ctx, WORKERS, DEADLINE)
    seconds["ranking"] = time.time() - start

    stage("write submission")
    os.makedirs(WORK, exist_ok=True)
    path = os.path.join(WORK, "submission.csv")
    v_rank.write_submission([(r["molecule_id"], r["smiles"]) for r in results], path)
    errs = v_rank.validate_submission(path, [q["molecule_id"] for q in queries])
    per_mol = [r["info"]["seconds"] for r in results]
    summary = {
        "n": len(results),
        "variant": VARIANT,
        "fp_ok": fp_ok,
        "variant_used": dict(collections.Counter(r["info"]["variant_used"] for r in results)),
        "lookups": sum(r["info"]["lookups"] > 0 for r in results),
        "errors": sum(r["info"]["error"] is not None for r in results),
        "tier_active": tier is not None,
        "tier_molecules": sum(bool(r["info"].get("tier")) and "error" not in r["info"]["tier"] for r in results),
        "tier_errors": sum(bool(r["info"].get("tier")) and "error" in r["info"]["tier"] for r in results),
        "frag_applied": sum((r["info"].get("tier") or {}).get("frag") == "ok" for r in results),
        "frag_skipped": sum((r["info"].get("tier") or {}).get("frag") == "skip" for r in results),
        "frag_errors": sum((r["info"].get("tier") or {}).get("frag") == "error" for r in results),
        "tier_in_top25": sum((r["info"].get("tier") or {}).get("in_top25", 0) for r in results),
        "mean_seconds": round(float(np.mean(per_mol)), 4) if per_mol else 0.0,
        "max_seconds": round(float(np.max(per_mol)), 4) if per_mol else 0.0,
        "total_seconds": round(time.time() - T0, 1),
        "stage_seconds": {k: round(v, 1) for k, v in seconds.items()},
        "maxrss_mb_self": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "maxrss_mb_children": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 1),
    }
    print("SUMMARY " + json.dumps(summary, sort_keys=True))
    if errs:
        print("SUBMISSION ERRORS", errs[:10], flush=True)
    else:
        print("submission valid", flush=True)


def emergency():
    import pyarrow.parquet as pq

    comp = find_dir(lambda files: "test.parquet" in files)
    if comp is None:
        raise RuntimeError(f"no test.parquet under {INPUT}")
    ids = pq.read_table(os.path.join(comp, "test.parquet"), columns=["molecule_id"]).column("molecule_id").to_pylist()
    ids = list(dict.fromkeys(ids))
    filler = ";".join("C" * i for i in range(1, 26))
    os.makedirs(WORK, exist_ok=True)
    with open(os.path.join(WORK, "submission.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["molecule_id", "smiles"])
        writer.writerows([i, filler] for i in ids)
    print("EMERGENCY SUBMISSION WRITTEN", flush=True)


try:
    main()
except Exception:
    print("PIPELINE FAILED", flush=True)
    traceback.print_exc(file=sys.stdout)
    try:
        emergency()
    except Exception as error:
        print(f"emergency submission not written: {error!r}", flush=True)
