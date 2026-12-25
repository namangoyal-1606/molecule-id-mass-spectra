import multiprocessing as mp
import pickle

import numpy as np
import pyarrow.parquet as pq
import torch

from v_chem import bits_packed, exact_mass, taut_k14, unpack_bits
from v_contract import EXCLUSION, NBITS, SCREEN_CACHE, TRAIN_PARQUET, ensure_dirs

WORKERS = 10
CHUNKSIZE = 2000
QUERY_CHUNK = 128
LIBRARY_CHUNK = 20000
HIT_TANIMOTO = 0.9
TAUT_MASS_TOL = 1e-4
EXAMPLES_GROUP = 20


def query_structures(cache, pool):
    truth_bits = np.stack(pool.map(bits_packed, [d["smiles"] for d in cache]))
    return np.unique(np.concatenate([truth_bits] + [d["bits"] for d in cache]), axis=0)


def train_molecules():
    first_smiles, group20 = {}, set()
    parquet = pq.ParquetFile(TRAIN_PARQUET)
    for group in range(parquet.num_row_groups):
        table = parquet.read_row_group(group, columns=["inchikey14", "normalized_smiles"])
        keys = table.column("inchikey14").to_pylist()
        for key, smiles in zip(keys, table.column("normalized_smiles").to_pylist()):
            first_smiles.setdefault(key, smiles)
        if group == EXAMPLES_GROUP:
            group20 = set(keys)
    return first_smiles, group20


def bits_and_mass(smiles):
    return bits_packed(smiles), exact_mass(smiles)


def near_any(values, sorted_targets, tol):
    right = np.clip(np.searchsorted(sorted_targets, values), 0, len(sorted_targets) - 1)
    left = np.clip(right - 1, 0, len(sorted_targets) - 1)
    distance = np.minimum(np.abs(values - sorted_targets[right]), np.abs(values - sorted_targets[left]))
    return distance <= tol


def similar_to_query(library_packed, queries_packed):
    device = torch.device("cuda")
    library = torch.empty((len(library_packed), NBITS), dtype=torch.float16, device=device)
    for start in range(0, len(library_packed), LIBRARY_CHUNK):
        block = unpack_bits(library_packed[start:start + LIBRARY_CHUNK])
        library[start:start + len(block)] = torch.from_numpy(block).to(device)
    library_sizes = library.sum(1, dtype=torch.float32)
    hit = torch.zeros(len(library_packed), dtype=torch.bool, device=device)
    for start in range(0, len(queries_packed), QUERY_CHUNK):
        queries = torch.from_numpy(unpack_bits(queries_packed[start:start + QUERY_CHUNK])).to(device, torch.float16)
        inter = (queries @ library.T).float()
        query_sizes = queries.sum(1, dtype=torch.float32)
        tanimoto = inter / (query_sizes[:, None] + library_sizes[None] - inter).clamp(min=1)
        hit |= (tanimoto >= HIT_TANIMOTO).any(0)
    return hit.cpu().numpy()


def main():
    ensure_dirs()
    with open(SCREEN_CACHE, "rb") as fh:
        cache = pickle.load(fh)["cache"]
    first_smiles, group20 = train_molecules()
    keys = list(first_smiles)
    truths = {d["ik"] for d in cache}
    with mp.get_context("fork").Pool(WORKERS) as pool:
        queries = query_structures(cache, pool)
        results = pool.map(bits_and_mass, [first_smiles[k] for k in keys], chunksize=CHUNKSIZE)
        library_bits = np.stack([r[0] for r in results])
        masses = np.array([r[1] for r in results])
        truth_masses = np.sort(pool.map(exact_mass, [d["smiles"] for d in cache]))
        truth_tautomers = set(pool.map(taut_k14, [d["smiles"] for d in cache])) - {None}
        candidates = [k for k, near in zip(keys, near_any(masses, truth_masses, TAUT_MASS_TOL)) if near and k not in truths]
        candidate_tautomers = pool.map(taut_k14, [first_smiles[k] for k in candidates])
    taut = {k for k, t in zip(candidates, candidate_tautomers) if t in truth_tautomers}
    similar = {k for k, h in zip(keys, similar_to_query(library_bits, queries)) if h}
    ban = truths | group20 | taut
    excl = similar | ban
    np.savez(EXCLUSION, excl_k14=np.array(sorted(excl), dtype="<U14"), ban_k14=np.array(sorted(ban), dtype="<U14"))
    print(f"excl {len(excl)} ban {len(ban)} taut {len(taut)} train_molecules {len(keys)} query_structures {len(queries)}")


if __name__ == "__main__":
    main()
