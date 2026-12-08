"""Strict Teacher-Free Standalone Deployment Contract for 3D Protein Folding.

Deployment rules enforced in a clean isolated subprocess:
  - Input to Qwen3-8B: the ACTUAL amino-acid residue sequence (plus MSA depth/diversity summary
    in the seq+MSA track; NO MSA in the seq-only track).
  - Output from Qwen3-8B: executable Python implementing `predict_fold(sequence, msa=None) -> (L, 3)`
    float32 C-alpha coordinates in Angstroms.
  - Allowed: numpy, scipy, math, standard library, and documented zero-weight numerical `fold_kit` primitives.
  - Forbidden: teacher, ESMFold2, torch/ML models, network access (socket blocked), target caches, structure lookup.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

PROJ = Path(__file__).resolve().parent.parent
SRC_DIR = PROJ / "src"
EXTRA_PATHS = []   # searched after SRC_DIR inside the sandbox (c2f: SRC_DIR=src/c2f, EXTRA_PATHS=[src])

STANDALONE_SYSTEM_PROMPT = """You are an expert computational biophysicist and Python programmer.
Given a protein's amino-acid sequence (and optionally an MSA), write a clean, self-contained Python function:
    def predict_fold(sequence: str, msa=None) -> np.ndarray
that returns the predicted 3D C-alpha coordinates as a float32 NumPy array of shape `(len(sequence), 3)` in Angstroms.

ALLOWED LIBRARIES: `numpy as np`, `scipy`, `math`, and the pure-numerical `fold_kit` library (already imported):
  - `fold_kit.distance_prior(L)` -> `(L, L)` polymer distance prior (Angstroms)
  - `fold_kit.ss_propensity(sequence)` -> `(L, 3)` float32 array (`[:,0]=helix, [:,1]=sheet, [:,2]=coil`)
  - `fold_kit.msa_weights(msa, id_thresh=0.8, max_seqs=800)` -> `(msa_sub, weights)`
  - `fold_kit.apc_mi(msa, pseudocount=0.5, id_thresh=0.8, max_seqs=800)` -> `(L, L)` APC-corrected Mutual Information matrix
  - `fold_kit.gauss_dca(msa, lam=0.5, id_thresh=0.8, max_seqs=500)` -> `(L, L)` Woodbury-accelerated GaussDCA coupling matrix
  - `fold_kit.denoise_contacts(S, diag_w=0.25, anti_w=0.25)` -> `(L, L)` 2D beta-sheet/helix pattern denoiser
  - `fold_kit.geodesic_complete(D_sparse, D_prior=None, scale=0.90)` -> `(L, L)` triangle-inequality shortest-path completion
  - `fold_kit.mds(D)` -> `(L, 3)` classical MDS coordinates
  - `fold_kit.refine_distances(D, W, init_coords=None, steps=200, lr=0.15)` -> `(L, 3)` analytical-gradient Adam 3D folding
  - `fold_kit.multistart_fold(D, W, n_starts=3, steps=220)` -> `(L, 3)` multi-start 3D distance-geometry folding
  - `fold_kit.fold_from_waypoints(waypoints, L, H=(), E=(), msa=None, steps=80, lr=0.12)` -> `(L, 3)` spline + bond/SS/MSA folding from coarse 3D waypoints
  - `fold_kit.fold_from_coarse_dmat(upper_rows, L, H=(), E=(), msa=None, n_starts=2, steps=160)` -> `(L, 3)` upsample + multistart folding from SE(3)-invariant coarse distance matrix

RULES:
- You may call `fold_kit` primitives, implement your own NumPy/SciPy biophysical algorithms (e.g. hydrophobic-core burial, amphipathic helix/strand periodicity, beta-register pairing, sequence-specific contact/distance restraints, torsion/local-geometry rules), and encode sequence-specific structural predictions directly in your code.
- Handle `msa is None` or shallow MSA (`len(msa) < 8`) gracefully without crashing.
- Never use `torch`, network calls, file I/O, or external models.
- Output ONLY a single ```python ... ``` code block defining `predict_fold(sequence, msa=None)`."""


def build_standalone_user_prompt(sequence: str, msa: np.ndarray | None = None, track: str = "seq_only") -> str:
    L = len(sequence)
    if track == "seq_msa" and msa is not None:
        n_msa = int(msa.shape[0])
        gap_frac = float((msa == 20).mean()) if n_msa > 0 else 0.0
        msa_line = f"MSA available: depth={n_msa} sequences, mean_gap_frac={gap_frac:.2f}."
        mode_hint = "Use both the amino-acid sequence and the provided `msa` array (`shape=(N, L)`, ints 0..20 with 20=gap)."
    else:
        msa_line = "MSA available: None (strict sequence-only mode; `msa=None` will be passed at runtime)."
        mode_hint = "Predict the 3D fold from the amino-acid sequence alone using sequence-specific biophysical reasoning and/or predicted structural restraints."

    return (
        f"Protein length: L={L}\n"
        f"{msa_line}\n"
        f"Amino-acid sequence:\n{sequence}\n\n"
        f"{mode_hint}\n"
        f"Write `predict_fold(sequence, msa=None) -> np.ndarray` returning `(L, 3)` float32 C-alpha coordinates. "
        f"Output ONLY ```python ... ```."
    )


def format_standalone_prompt(tok, sequence: str, msa: np.ndarray | None = None, track: str = "seq_only") -> str:
    msgs = [
        {"role": "system", "content": STANDALONE_SYSTEM_PROMPT},
        {"role": "user", "content": build_standalone_user_prompt(sequence, msa=msa, track=track)},
    ]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


_ISOLATED_RUNNER = r"""
import sys, os, math, socket, numpy as np
# Strictly block all network access inside the sandbox
def _blocked(*a, **kw):
    raise RuntimeError("Network access is forbidden in standalone sandbox")
socket.socket = _blocked
socket.create_connection = _blocked
# Strictly block torch / transformers / learned folding helpers
sys.modules["torch"] = None
sys.modules["transformers"] = None

sys.path[:0] = %r
import fold_kit, n2c_kit

with open(%r) as f:
    code = f.read()

seq = %r
msa_path = %r
msa = np.load(msa_path) if msa_path else None

ns = {"np": np, "math": math, "fold_kit": fold_kit, "n2c_kit": n2c_kit}
exec(code, ns)
fn = ns["predict_fold"]
import inspect
sig = inspect.signature(fn)
if len(sig.parameters) >= 2:
    coords = fn(seq, msa)
else:
    coords = fn(seq)
coords = np.asarray(coords, dtype=np.float32)
np.save(%r, coords)
"""


def run_standalone_fold(
    code: str,
    sequence: str,
    msa: np.ndarray | None = None,
    timeout_sec: float = 20.0,
) -> dict:
    """Execute `predict_fold(sequence, msa=None)` in a clean, network-free, torch-free subprocess."""
    t0 = time.time()
    if not code or "def predict_fold" not in code:
        return {"status": "error", "coords": None, "error": "missing predict_fold", "exec_sec": 0.0}
    with tempfile.TemporaryDirectory(prefix="standalone_fold_") as td:
        tdp = Path(td)
        cpath = tdp / "script.py"
        opath = tdp / "coords.npy"
        rpath = tdp / "run.py"
        mpath = ""
        if msa is not None:
            mp = tdp / "msa.npy"
            np.save(mp, msa)
            mpath = str(mp)
        cpath.write_text(code)
        rpath.write_text(_ISOLATED_RUNNER % ([str(SRC_DIR)] + [str(p) for p in EXTRA_PATHS], str(cpath), sequence, mpath, str(opath)))
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONNOUSERSITE": "1",
        }
        try:
            p = subprocess.run([sys.executable, str(rpath)], capture_output=True, text=True, timeout=timeout_sec, env=env)
            dt = time.time() - t0
            if p.returncode != 0 or not opath.exists():
                return {"status": "error", "coords": None, "error": (p.stderr or p.stdout)[-260:], "exec_sec": round(dt, 3)}
            coords = np.load(opath)
            if coords.shape != (len(sequence), 3) or not np.all(np.isfinite(coords)):
                return {"status": "error", "coords": None, "error": f"invalid shape/nan {coords.shape}", "exec_sec": round(dt, 3)}
            if float(np.std(coords)) < 1e-4:
                return {"status": "error", "coords": None, "error": "degenerate constant coords", "exec_sec": round(dt, 3)}
            return {"status": "ok", "coords": coords, "error": "", "exec_sec": round(dt, 3)}
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "coords": None, "error": f"timeout>{timeout_sec}s", "exec_sec": round(time.time() - t0, 3)}
        except Exception as e:
            return {"status": "error", "coords": None, "error": str(e)[:200], "exec_sec": round(time.time() - t0, 3)}


def bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    a = np.asarray(vals, dtype=np.float64)
    if len(a) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    means = a[idx].mean(axis=1)
    return round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)


def summarize_per_protein_results(rows: list[dict]) -> dict:
    """Aggregate metrics + breakdowns by MSA depth and protein length."""
    tms = [r["tm_score"] for r in rows]
    lddts = [r["lddt"] for r in rows]
    valids = [r["valid"] for r in rows]
    exec_secs = [r["exec_sec"] for r in rows]
    tm_lo, tm_hi = bootstrap_ci(tms)

    def _agg(sub):
        if not sub:
            return {"n": 0, "valid": 0.0, "tm": 0.0, "lddt": 0.0}
        return {
            "n": len(sub),
            "valid": round(float(np.mean([x["valid"] for x in sub])), 4),
            "tm": round(float(np.mean([x["tm_score"] for x in sub])), 4),
            "lddt": round(float(np.mean([x["lddt"] for x in sub])), 4),
        }

    return {
        "n": len(rows),
        "valid": round(float(np.mean(valids)), 4),
        "tm_mean": round(float(np.mean(tms)), 4),
        "tm_ci95": [tm_lo, tm_hi],
        "tm_median": round(float(np.median(tms)), 4),
        "tm_max": round(float(np.max(tms)), 4),
        "lddt_mean": round(float(np.mean(lddts)), 4),
        "pct_ge_03": round(float(np.mean([x >= 0.3 for x in tms])), 4),
        "pct_ge_05": round(float(np.mean([x >= 0.5 for x in tms])), 4),
        "mean_exec_sec": round(float(np.mean(exec_secs)), 3),
        "by_msa_depth": {
            "lt16": _agg([r for r in rows if r["msa_depth"] < 16]),
            "16_128": _agg([r for r in rows if 16 <= r["msa_depth"] <= 128]),
            "gt128": _agg([r for r in rows if r["msa_depth"] > 128]),
        },
        "by_length": {
            "lt100": _agg([r for r in rows if r["length"] < 100]),
            "100_200": _agg([r for r in rows if 100 <= r["length"] <= 200]),
            "gt200": _agg([r for r in rows if r["length"] > 200]),
        },
    }
