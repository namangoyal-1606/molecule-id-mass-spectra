# Molecule identification from mass spectra

Given the tandem mass spectra (MS/MS) of an unknown molecule, this pipeline returns up to 25 ranked candidate structures. It was built for the Kaggle competition *Enveda CASMI 2026: Molecule ID from Mass Spectra*, which scores the ranking with MRR@25 (the mean of 1 / rank of the true structure).

**AI assistance:** this project was built with substantial help from an AI coding assistant (Claude), which wrote most of the code and experiment logs. I set the goals and constraints and made the project decisions.

## How it works

1. **Match spectra.** Each query is compared with a library of 2,539,608 reference spectra covering 275,810 molecules, to find molecules with similar spectra ("templates").
2. **List candidates.** Structures with the right mass come from COCONUT (natural products), plus a second tier from PubChem read through a 7.6 GB memory-mapped index.
3. **Rank.** Candidates are scored by similarity to the templates, an ensemble of neural networks (PyTorch), a popularity prior, and how well their fragments explain the observed peaks.
4. **Fall back safely.** If the index or the networks cannot be used, the pipeline returns the ranking of an earlier, simpler version.

## Results

Hidden test (Kaggle public score, MRR@25):

| version | main change | score |
|---|---|---|
| v0 | template similarity only | 0.231 |
| v1 | neural network added | 0.269 |
| v2 | network ensemble and popularity prior | 0.264 |
| v3 | PubChem candidate tier | 0.275 |
| v4 | fragment-explanation term | **0.300** |

Offline validation, with the true molecule and its near copies removed from the library:

| test | molecules | before | after |
|---|---|---|---|
| Adding the PubChem tier (v2 to v3), MRR@25 | 573 | 0.325 | **0.440** |
| Using positive and negative spectra together, MRR@25 | 123 | 0.558 / 0.568 (either alone) | **0.647** |

### Limits

- The noise on the hidden-test score is about 0.016, so small steps between versions are not meaningful.
- Offline gains were much larger than hidden-test gains, so the offline sets do not represent the hidden test well.
- The PubChem tier was fitted on the same 573 molecules using cross-validation. It gains only where the true structure is missing from COCONUT.

## Code

All code is in `scripts/`.

| files | purpose |
|---|---|
| `v_pipeline.py`, `v_nb_submit.py` | end-to-end run and Kaggle entry point |
| `v_spec.py`, `v_library.py`, `v_chem.py`, `v_coconut.py` | spectra, reference library, chemistry helpers, COCONUT candidates |
| `v_rank.py`, `v_pqtier.py`, `v_fragterm.py` | ranking, PubChem tier, fragment term |
| `v_net.py`, `v_netdata.py`, `v_train.py`, `v_netinfer.py` | neural network: model, data, training, inference |
| `pq_index.py`, `v_pqpack.py`, `v_pack.py` | PubChem index and packaging |
| `v_combine.py`, `v_optprep.py`, `v_optfit.py`, `pq_eval.py`, `pq3_eval.py` | fitting and evaluation |

Paths are set in `scripts/v_contract.py`; override the root folder with `CASMI_ROOT`. Install the packages in `requirements.txt`.

This is the final pipeline, not the full experiment history (more than 55 logged experiments), so some intermediate files must be rebuilt before the evaluation scripts will run. No competition data, trained weights or PubChem index are included.

## Licence and data

Code: MIT. Candidate structures come from COCONUT 2.0 (CC BY 4.0) and PubChem; neither is redistributed here.
