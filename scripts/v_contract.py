import json
import os

ROOT = os.environ.get("CASMI_ROOT", os.path.expanduser("~/projects/molecule-id-mass-spectra"))
BUILD = os.environ.get("CASMI_BUILD", os.path.join(ROOT, "data", "work", "build"))
SCRIPTS = os.path.join(ROOT, "scripts")
TRAIN_PARQUET = os.path.join(ROOT, "casmi", "train.parquet")
TEST_PARQUET = os.path.join(ROOT, "casmi", "test.parquet")
COCONUT_CSV = os.path.join(ROOT, "data", "coconut", "coconut-10-2024.csv")
V2 = os.path.join(ROOT, "data", "work", "v2")
SCREEN_CACHE = os.path.join(V2, "screen_cache.pkl")
T55_RECS = os.path.join(V2, "t55_recs.pkl")
T47_LIB = os.path.join(V2, "t47_lib.pkl")
FIXTURES = os.path.join(BUILD, "fixtures")
LOCKS = os.path.join(BUILD, "locks")
RAM_LOCK = os.path.join(LOCKS, "ram.lock")
GPU_LOCK = os.path.join(LOCKS, "gpu.lock")
NETDIR = os.path.join(BUILD, "net")
RUNS = os.path.join(BUILD, "runs")
EVAL = os.path.join(BUILD, "eval")
TMP = os.path.join(BUILD, "tmp")
DRYRUN = os.path.join(BUILD, "dryrun")
COCONUT_POOL = os.path.join(BUILD, "coconut_pool.parquet")
COCONUT_BITS = os.path.join(BUILD, "coconut_bits.npy")
FPCHECK = os.path.join(BUILD, "fpcheck.json")
EVALQ = os.path.join(BUILD, "evalq.pkl")
EXCLUSION = os.path.join(BUILD, "exclusion.npz")
LOOKUP_JSON = os.path.join(EVAL, "lookup.json")
COMBINER_JSON = os.path.join(EVAL, "combiner.json")

PROTON = 1.007276
ELECTRON = 0.000549
NH3 = 17.02655
FORMATE = 46.005479
_NA, _K, _NH4, _H2O, _CL = 22.989218, 38.963158, 18.033825, 18.010565, 34.968853
SHIFT = {
    "[M+H]+": PROTON, "[M-H]-": -PROTON, "[M+Na]+": _NA, "[M+K]+": _K, "[M+NH4]+": _NH4,
    "[M+CH2O2-H]-": FORMATE - PROTON, "[M+Cl]-": _CL + ELECTRON,
    "[M-H2O+H]+": PROTON - _H2O, "[M-2H2O+H]+": PROTON - 2 * _H2O, "[M-H2O-H]-": -PROTON - _H2O,
    "[2M+H]+": PROTON, "[2M+Na]+": _NA, "[2M-H]-": -PROTON, "[2M+NH4]+": _NH4,
}
NA_SHIFT = SHIFT["[M+Na]+"]
POS_SHIFT = {"[M+H]+": 0.0, "[M+NH4]+": NH3}
NEG_SHIFT = {"[M-H]-": 0.0, "[M+CH2O2-H]-": FORMATE}
NA_ADDUCT = "[M+Na]+"
ROUTES = ("pos", "neg", "na")


def n_of(adduct):
    return 2 if adduct.startswith("[2M") else 1


MIN_INT = 0.01
PREC_CUT = 1.5
MIN_PEAKS = 3
MERGE_GAP = 0.01
TOL = 0.02
WINDOW = 30.0
WINDOW_OFF_TOL = 0.01
MODS = ["H2", "CH2", "O", "CH4", "NH", "N", "H2O", "CO", "C2H4", "CH2O", "CO2", "C2H2O", "C3H6", "C2H4O", "C4H8", "C3H4O", "O2", "SO3",
        "HPO3", "C2H2", "CH2O2", "C5H8O4", "C6H10O4", "C6H10O5", "C6H8O6"]
PPM = 10.0
OFFSET_DA = 0.00065
K_KEEP = 30
K_NAP = 10
NAP_SLOPE = 9.0
NAP_MID = 0.6
N_OUT = 25
PAD_N = 60
LOOKUP_TOL_DA = 0.01
LOOKUP_DEFAULT = {"tau": 0.8, "nmax": 1}
TAUT_MAX_HEAVY = 150
TAUT_MAX_TAUTOMERS = 200
FILLER = ["C" * i for i in range(1, 31)]

NBITS = 2048
NBYTES = 256
MORGAN_RADIUS = 2

NET_ADDUCTS = ["[M+H]+", "[M+NH4]+", "[M+Na]+", "[M+K]+", "[M-H2O+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-"]
NEG_CODES = (5, 6, 7)
NPEAK = 64
BIN_PER_DA = 10.0
FRAG_BINS = 12000
LOSS_BINS = 5000
OFF_POS_FRAG = 0
OFF_POS_LOSS = 12000
OFF_NEG_FRAG = 17000
OFF_NEG_LOSS = 29000
OFF_EXTRA = 34000
N_EXTRA = 13
D_IN = 34013
DUMP = 34013
D_X = 34014
N_CE = 4
OFF_CE = 34009
CE_EDGES = (30.0, 50.0)
MAX_SPEC_PER_MOL = 16
TRAIN_DRAW = 8
NNEG_STORE = 127
GRP_COCONUT_ONLY = 0
GRP_E = 1
GRP_N = 2
NET_CFG_DEFAULT = {"d_in": D_IN, "h1": 384, "h2": 384, "emb": 256, "mol_h": 512, "nbits": NBITS, "dropout": 0.2, "score": "emb",
                   "nce": 1.0, "bce": 0.5, "nneg": 31, "batch": 256, "e_share": 0.5, "frac": 1.0, "minutes": 40.0, "seed": 0,
                   "lr": 0.001, "wd": 0.0001, "ce": 1}
KILL_MARGIN = 3.0


def ensure_dirs():
    for d in (BUILD, FIXTURES, LOCKS, NETDIR, RUNS, EVAL, TMP, DRYRUN):
        os.makedirs(d, exist_ok=True)
    for f in (RAM_LOCK, GPU_LOCK):
        if not os.path.exists(f):
            open(f, "a").close()


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as fh:
        return json.load(fh)


def save_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True)
    os.replace(tmp, path)


if __name__ == "__main__":
    ensure_dirs()
    assert D_IN == OFF_EXTRA + N_EXTRA
    assert OFF_NEG_LOSS + LOSS_BINS == OFF_EXTRA
    assert OFF_NEG_FRAG == OFF_POS_LOSS + LOSS_BINS
    assert OFF_CE == OFF_EXTRA + 1 + len(NET_ADDUCTS)
    assert N_EXTRA == 1 + len(NET_ADDUCTS) + N_CE
    assert all(a in SHIFT for a in NET_ADDUCTS)
    print("v_contract ok")
