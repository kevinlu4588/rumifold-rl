# RumiFold-RL

Protein structure prediction as program writing. A frozen [RumiFold](https://github.com/kevinlu4588/RumiFold) folder
(Qwen3-8B + ESM-C 6B, `rumifold-95k`) folds the protein; a **writer** (a rank-128 LoRA on the same Qwen3-8B plus a
residue-indexed reader of the fold) reads that fold and writes a short Python program. The program runs in a sandbox
with no network, torch or learned helpers, only `numpy` and a small geometry kit (`n2c_kit`), and returns the C-alpha trace.

This repo contains inference and evaluation code for two writers. Weights are on Hugging Face at
[`RumiFold/rumifold-rl`](https://huggingface.co/RumiFold/rumifold-rl).

| Writer | HF file | Program format |
|---|---|---|
| **G3B c2f** (best) | `g3b-c2f/writer.pt` | coarse-to-fine: absolute C-alpha anchors every few residues (`COARSE`) plus fine N→C bend/twist ops (`OPS`), joined by `n2c_kit.coarse_fine` |
| **v12** | `v12/writer.pt` | motif/angle program (`H`/`E` segments and per-residue angles), decoded with execution feedback |

## Results

Greedy decoding, scored on the C-alpha trace. A program that does not run scores 0. The fold model's own score is
the ceiling, since the writer transcribes its fold.

**FoldBench monomer** (334 targets):

| | targets | valid | TM | lDDT |
|---|---|---|---|---|
| G3B c2f, L < 625 | 324 | 324 | **0.795** | 0.711 |
| G3B c2f, all | 334 | 333 | 0.792 | 0.707 |
| v12, L ≤ 600 | 322 | 286 | 0.496 | 0.503 |
| RumiFold fold (ceiling), L ≤ 600 | 322 | — | 0.816 | 0.754 |

**Other benchmarks** (TM, L ≤ 600):

| | CAMEO 2022 | CASP16 | Recension FoldingBench (30) |
|---|---|---|---|
| G3B c2f | 0.745 | 0.522 | 0.803 |
| v12 | 0.482 | 0.287 | 0.671 |
| RumiFold fold (ceiling) | 0.769 | 0.548 | — |

## Install

```bash
pip install -r requirements.txt
pip install git+https://github.com/kevinlu4588/RumiFold.git    # or put a RumiFold checkout on PYTHONPATH
```

A single 80 GB GPU is enough. Qwen3-8B, the `rumifold-95k` folder and the writer download automatically on first use.

## Predict one protein

```bash
# ESM-C 6B features, using the RumiFold repo
python RumiFold/scripts/make_esmc_features.py --sequence MKT... --out feats.safetensors

python scripts/predict.py --writer c2f --features feats.safetensors --sequence MKT... --out pred.pdb
python scripts/predict.py --writer v12 --features feats.safetensors --sequence MKT... --out pred.pdb
```

`--program-out prog.py` saves the program, which you can rerun without the model.
`--ckpt` takes a local writer checkpoint. `RUMIFOLD_BASE` (or `--base`) points at a local copy of the folder.

## Benchmarks

```bash
# one shard of a benchmark; run RANK = 0..WORLD-1 on separate GPUs and concatenate the JSONs
python scripts/bench_eval_c2f.py g3b-c2f/writer.pt foldbench_monomer out_r0.json 0 8
python scripts/bench_eval_v12.py v12/writer.pt foldbench_monomer out_r0.json 0 8
```

Benchmark locations are set in `src/bench_paths.py` (`RFRL_BENCH_DIR`, `RFRL_ESMC_CACHE`). Each benchmark is a JSONL with
`{"id", "sequence", "npz_path"}` per protein, where the npz holds the true C-alpha trace under `"ca"`, plus a safetensors file
of ESM-C features keyed by id. `BENCH_MIN_LEN`/`BENCH_MAX_LEN` filter by length, and `SAVE_DIR` writes each program and its
C-alpha PDB. Each record holds the writer's TM, lDDT and RMSD against the truth (`gen_*`), its agreement with the fold it
read (`tm_vs_rf`), and the fold's own scores (`nat_*`).

Decoding is batched in bf16, so per-protein scores can change slightly with batch composition (about ±0.01 TM on single
proteins; benchmark means agree to about 0.005).

## Per-protein results

`results/` holds the per-protein scores behind the tables above, one JSON list per writer and benchmark.

| File | Targets |
|---|---|
| `foldbench_monomer_g3b_c2f.json` | all 334 |
| `foldbench_monomer_v12.json` | the 322 targets with L ≤ 600 |
| `recension_foldingbench30_{g3b_c2f,v12}.json` | Recension's 30-protein FoldingBench |

## Layout

```
scripts/predict.py           one protein → program → C-alpha PDB
scripts/bench_eval_c2f.py    G3B c2f benchmark shard
scripts/bench_eval_v12.py    v12 benchmark shard (execution-feedback decoding)
src/                         reader/writer agent, decoders, sandbox, n2c_kit geometry kit, metrics (v12 versions)
src/c2f/                     c2f versions of rf_readers, rf_train_n2c and n2c_kit; these shadow src/ for the c2f writer
```

The two writers were trained and evaluated against slightly different versions of the reader and of `n2c_kit`. Both
versions are kept so each writer is reproduced exactly as it was evaluated.
