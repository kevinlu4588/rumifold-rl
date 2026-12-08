"""Benchmark locations. Each benchmark is a JSONL (one protein per line: {"id", "sequence", "npz_path"}, where the npz
holds the true C-alpha trace under key "ca", NaN for unresolved residues) plus a safetensors file of ESM-C 6B
final-layer features keyed by id.

Set RFRL_BENCH_DIR (JSONLs) and RFRL_ESMC_CACHE (feature files), or edit the table below."""
import os

BENCH_DIR = os.environ.get("RFRL_BENCH_DIR", "benchmarks")
ESMC_CACHE = os.environ.get("RFRL_ESMC_CACHE", "esmc_cache")

_FILES = {
    "foldbench_monomer": "foldbench/monomer_eval.jsonl",
    "cameo2022": "cameo/cameo2022.jsonl",
    "casp16": "casp16/casp16_T_filtered.jsonl",
    "fresh_test": "clean_splits/fresh_test.jsonl",
    "unseen_final_200": "clean_splits/unseen_final_200.jsonl",
    "unseen_rumifold_200": "clean_splits/unseen_rumifold_200.jsonl",
    "dev_val": "clean_splits/dev_val.jsonl",
    "recension_fb30": "recension_foldingbench/foldingbench_30.jsonl",
}
BENCHES = {k: (os.path.join(BENCH_DIR, v), os.path.join(ESMC_CACHE, f"{k}.safetensors")) for k, v in _FILES.items()}
