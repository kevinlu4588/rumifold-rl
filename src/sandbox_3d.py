"""Sandboxed 3D Folding Runner, Non-Leaking Teacher Diagnostics, and Concise Prompts for neu-2."""

from __future__ import annotations

import sys
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from fold_kit import eval_3d_fold


def extract_python_code(text: str) -> str:
    """Extract Python code cleanly even if a closing markdown fence was truncated."""
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m[-1].strip()
    # Handle unclosed opening fence
    m2 = re.search(r"```(?:python)?\s*\n(.*)", text, flags=re.DOTALL | re.IGNORECASE)
    if m2:
        return m2.group(1).strip()
    return text.strip()


def summarize_protein(rec: dict[str, Any], msa: np.ndarray) -> str:
    N, L = msa.shape
    gap_frac = float((msa == 20).mean())
    col_gaps = (msa == 20).mean(axis=0)
    high_gap_cols = int((col_gaps > 0.5).sum())
    sub = msa[: min(N, 200)]
    if len(sub) > 1:
        sim = (sub[:, None, :] == sub[None, :, :]).mean(axis=-1)
        mean_id = float((sim.sum() - len(sub)) / (len(sub) * (len(sub) - 1)))
        meff_est = float(np.sum(1.0 / np.maximum(1.0, (sim >= 0.8).sum(axis=-1))) * (N / len(sub)))
    else:
        mean_id, meff_est = 1.0, 1.0

    seq = rec["sequence"]
    hydro = sum(1 for a in seq if a in "AILMFWV") / L
    charged = sum(1 for a in seq if a in "DEKR") / L
    cys, pro, gly = seq.count("C"), seq.count("P"), seq.count("G")

    return (
        f"Protein: {rec['id']} | Length L={L} | MSA shape=({N}, {L}) (0..19=ACDEFGHIKLMNPQRSTVWY, 20=gap)\n"
        f"Gap fraction={gap_frac:.3f} | High-gap cols(>50%)={high_gap_cols}/{L} | "
        f"Mean seq ID={mean_id:.3f} | Est. Meff@80%={meff_est:.0f}\n"
        f"Composition: hydrophobic={hydro:.2f}, charged={charged:.2f}, Cys={cys}, Pro={pro}, Gly={gly}\n"
        f"Sequence: {seq[:100]}{'...' if L > 100 else ''}"
    )


_RUNNER_3D = r'''
import sys
sys.path.insert(0, "{src_dir}")
import numpy as np
{torch_import}
import fold_kit

npz_path = sys.argv[1]
out_path = sys.argv[2]
seq = sys.argv[3]
data = np.load(npz_path)
msa = data["msa"]

# --- BEGIN ACTOR CODE ---
{actor_code}
# --- END ACTOR CODE ---

if "predict_fold" not in globals():
    raise RuntimeError("Script must define predict_fold(sequence: str, msa: np.ndarray) -> np.ndarray of shape (L, 3)")
coords = predict_fold(seq, msa)
coords = np.asarray(coords, dtype=np.float32)
np.save(out_path, coords)
'''


def run_fold_script(
    actor_code: str,
    sequence: str,
    npz_path: str,
    src_dir: str = str(Path(__file__).resolve().parent),
    python_bin: str = sys.executable,
    timeout_sec: float = 12.0,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        sf = Path(td) / "run_fold.py"
        out_npy = Path(td) / "coords.npy"
        ti = "import torch\ntorch.set_num_threads(1)" if "torch" in actor_code else ""
        sf.write_text(_RUNNER_3D.format(src_dir=src_dir, torch_import=ti, actor_code=actor_code))
        try:
            proc = subprocess.run(
                [python_bin, str(sf), npz_path, str(out_npy), sequence],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            )
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "error": f"Timed out after {timeout_sec}s", "stdout": "", "coords": None}

        if proc.returncode != 0:
            return {
                "status": "runtime_error",
                "error": (proc.stderr or proc.stdout)[-700:],
                "stdout": proc.stdout[-500:],
                "coords": None,
            }
        if not out_npy.exists():
            return {"status": "no_output", "error": "No coords saved", "stdout": proc.stdout[-500:], "coords": None}

        coords = np.load(out_npy)
        L = len(sequence)
        if coords.shape != (L, 3) or not np.all(np.isfinite(coords)):
            return {
                "status": "bad_shape",
                "error": f"Expected finite ({L}, 3), got shape={coords.shape}, finite={bool(np.all(np.isfinite(coords)))}",
                "stdout": proc.stdout[-500:],
                "coords": None,
            }
        return {"status": "ok", "error": "", "stdout": proc.stdout[-500:], "coords": coords}


def compute_3d_teacher_diagnostics(
    coords: np.ndarray | None,
    run_res: dict[str, Any],
    true_ca: np.ndarray,
) -> tuple[str, dict[str, float]]:
    """Aggregate, non-leaking 3D structural error dossier for the Teacher."""
    if run_res["status"] != "ok" or coords is None:
        m = {"valid": 0.0, "tm_score": 0.0, "lddt": 0.0, "bond_rmse": 99.0, "clash_frac": 1.0}
        return f"Execution FAILED ({run_res['status']}): {run_res['error'][:350]}", m

    m = eval_3d_fold(coords, true_ca)
    L = true_ca.shape[0]
    rg_pred = float(np.sqrt(np.mean(np.sum((coords - coords.mean(axis=0)) ** 2, axis=-1))))
    rg_true = float(np.sqrt(np.mean(np.sum((true_ca - true_ca.mean(axis=0)) ** 2, axis=-1))))

    # Compare predicted vs native pairwise distance correlation at short (3-11), med (12-23), long (>=24)
    dp = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    dt = np.linalg.norm(true_ca[:, None, :] - true_ca[None, :, :], axis=-1)

    def corr_band(lo: int, hi: int) -> float:
        i, j = np.triu_indices(L, k=lo)
        mask = (j - i) <= hi
        if mask.sum() < 10:
            return 0.0
        a, b = dp[i[mask], j[mask]], dt[i[mask], j[mask]]
        if np.std(a) < 1e-6 or np.std(b) < 1e-6:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    c_sr = corr_band(3, 11)
    c_mr = corr_band(12, 23)
    c_lr = corr_band(24, L)

    diag = (
        f"Execution SUCCEEDED.\n"
        f"3D Metrics: TM-score={m['tm_score']:.3f} | lDDT-CA={m['lddt']:.3f} | "
        f"CA-CA bond RMSE={m['bond_rmse']:.2f}A (ideal 0.0) | Clash frac={m['clash_frac']*100:.2f}%\n"
        f"Radius of gyration: predicted={rg_pred:.1f}A vs native={rg_true:.1f}A "
        f"({'over-collapsed' if rg_pred < rg_true * 0.85 else 'over-extended' if rg_pred > rg_true * 1.15 else 'good compactness'})\n"
        f"Distance-map correlation by separation: Short(3-11)={c_sr:.2f}, Medium(12-23)={c_mr:.2f}, Long(>=24)={c_lr:.2f}"
    )
    return diag, m


ACTOR_3D_SYSTEM = (
    "You are an expert computational structural biologist and Python programmer. "
    "Write a CONCISE (<60 lines), FAST (<12s on CPU), fully vectorized Python script defining:\n"
    "  `def predict_fold(sequence: str, msa: np.ndarray) -> np.ndarray:`\n"
    "Inputs:\n"
    "  - `sequence`: amino acid string of length `L`\n"
    "  - `msa`: `np.ndarray` of shape `(N, L)`, dtype `uint8`, values `0..19` = `ACDEFGHIKLMNPQRSTVWY`, `20` = gap `-`\n"
    "Output:\n"
    "  - `coords`: `np.ndarray` of shape `(L, 3)`, dtype `float32` (3D C-alpha coordinates in Angstroms).\n"
    "Pre-imported library `fold_kit` is ALREADY available:\n"
    "  - `fold_kit.mds(D)` where `D` is `(L, L)` float32 -> `(L, 3)` float32\n"
    "  - `fold_kit.refine_distances(D, W=None, steps=120)` where `D, W` are `(L, L)` float32 -> `(L, 3)` float32\n"
    "  - `fold_kit.nerf_backbone(phi, psi, omega=None)` where `phi, psi` are `(L,)` torch tensors -> `(L, 3)` torch tensor\n"
    "  - `fold_kit.energy_terms(coords_tensor, sequence)` -> dict with `bond`, `clash`, `hydrophobic_burial`\n"
    "CRITICAL RULES:\n"
    "1. You MUST extract real co-evolutionary signal from `msa` (e.g., vectorized one-hot `np.eye(21)[msa[:800], :, :20]`, "
    "sequence reweighting, covariance / shrinkage inverse covariance / GaussDCA or APC-MI, continuous contact-to-distance calibration, "
    "and/or biophysical torsion/hydrophobic potentials). A sequence-only polymer prior without MSA co-evolution will score ZERO.\n"
    "2. Use vectorized NumPy/SciPy/PyTorch only — NO nested Python `for` loops over `N` (MSA rows) and NO untrained `nn.Module` classes.\n"
    "3. Ensure `D` and `W` have exact shape `(L, L)` and returned `coords` has exact shape `(L, 3)`.\n"
    "4. Output ONLY a single ```python ... ``` code block."
)

ACTOR_3D_V2_SYSTEM = (
    "You are an expert computational structural biologist and algorithm designer. "
    "Write a CONCISE (<65 lines), FAST (<15s on CPU), creative, per-protein Python folding script defining:\n"
    "  `def predict_fold(sequence: str, msa: np.ndarray) -> np.ndarray:`\n"
    "Inputs:\n"
    "  - `sequence`: amino acid string of length `L`\n"
    "  - `msa`: `np.ndarray` of shape `(N, L)`, dtype `uint8`, values `0..19` = `ACDEFGHIKLMNPQRSTVWY`, `20` = gap `-`\n"
    "Output:\n"
    "  - `coords`: `np.ndarray` of shape `(L, 3)`, dtype `float32` (3D C-alpha coordinates in Angstroms).\n"
    "Pre-imported library `fold_kit` provides composable Sequence+MSA biophysical primitives (zero neural weights):\n"
    "  Co-evolution:\n"
    "    - `fold_kit.gauss_dca(msa, lam=0.5, id_thresh=0.8, max_seqs=800)` -> `(L, L)` float32 Gaussian DCA + APC\n"
    "    - `fold_kit.apc_mi(msa, pseudocount=0.5, id_thresh=0.8, max_seqs=800)` -> `(L, L)` float32 reweighted APC-MI\n"
    "    - `fold_kit.msa_weights(msa, id_thresh=0.8, max_seqs=800)` -> `(msa_sub, weights)`\n"
    "  Secondary structure & priors:\n"
    "    - `fold_kit.ss_propensity(sequence, window=5)` -> `(L, 3)` float32 `[Helix, Strand, Coil]` probs\n"
    "    - `fold_kit.distance_prior(L, ss_probs=None, alpha=0.55)` -> `(L, L)` float32 Flory + local helix/strand prior\n"
    "  3D Reconstruction & Differentiable Optimization:\n"
    "    - `fold_kit.mds(D)` -> `(L, 3)` float32 Classical MDS\n"
    "    - `fold_kit.refine_distances(D, W=None, steps=150, lr=0.15)` -> `(L, 3)` float32 weighted stress + bond + clash\n"
    "    - `fold_kit.multistart_fold(D, W=None, sequence=None, n_starts=3, steps=180, lr=0.20, hydro_weight=0.03)` -> `(L, 3)` float32\n"
    "    - `fold_kit.nerf_backbone(phi, psi, omega=None)` -> `(L, 3)` torch tensor\n"
    "    - `fold_kit.energy_terms(coords_tensor, sequence)` -> dict(`bond`, `clash`, `hydrophobic_burial`)\n"
    "ALGORITHMIC DESIGN IDEAS (tailor to this protein's length, Meff, and composition!):\n"
    "  - Adapt `gauss_dca` shrinkage `lam` to MSA depth `Meff` and blend with `apc_mi` for shallow MSAs.\n"
    "  - Denoise the `(L, L)` co-evolution map with 2D diagonal/anti-diagonal filters (beta-sheet pairing & helix-packing bands) "
    "to suppress isolated false-positive peaks.\n"
    "  - Map strong co-evolution z-scores (separate thresholds/curves for medium-range 6<=|i-j|<24 and long-range |i-j|>=24) "
    "to continuous target distances (5.5..10.5 A) with high confidence weights `W`, while keeping weaker background weights on the prior.\n"
    "  - Incorporate `ss_propensity` local distances (|i-j|=2,3,4), hydrophobic core attraction, or disulfide (Cys-Cys) restraints.\n"
    "  - Ensure `D` and `W` have exact shape `(L, L)` and returned `coords` has exact shape `(L, 3)`. Output ONLY ```python ... ```."
)

ACTOR_3D_V3_SYSTEM = (
    "You are an expert computational structural biologist and 3D folding algorithm designer. "
    "Write a CONCISE (<60 lines), FAST (<10s on CPU), per-protein Python folding script defining:\n"
    "  `def predict_fold(sequence: str, msa: np.ndarray) -> np.ndarray:` -> `(L, 3)` float32 C-alpha coords (Angstroms).\n"
    "Pre-imported library `fold_kit` (100% Sequence+MSA only, zero neural weights):\n"
    "  - `fold_kit.gauss_dca(msa, lam=0.5, id_thresh=0.8, max_seqs=600)` -> `(L, L)` Gaussian DCA + APC\n"
    "  - `fold_kit.apc_mi(msa, pseudocount=0.5, id_thresh=0.8, max_seqs=600)` -> `(L, L)` reweighted APC-MI\n"
    "  - `fold_kit.denoise_contacts(S, diag_w=0.25, anti_w=0.25)` -> `(L, L)` 2D beta-sheet/helix denoiser\n"
    "  - `fold_kit.ss_propensity(sequence, window=5)` -> `(L, 3)` `[Helix, Strand, Coil]` probabilities\n"
    "  - `fold_kit.distance_prior(L, ss_probs=None, alpha=0.55)` -> `(L, L)` Flory + local helix/strand prior\n"
    "  - `fold_kit.geodesic_complete(D_sparse, D_prior=None, scale=0.90)` -> `(L, L)` triangle-inequality geodesic completion\n"
    "  - `fold_kit.refine_distances(D, W=None, steps=150, lr=0.25)` -> `(L, 3)` (NOTE: BOTH `D` and `W` must be `(L, L)`!)\n"
    "  - `fold_kit.multistart_fold(D, W=None, sequence=None, n_starts=3, steps=120, lr=0.25, hydro_weight=0.03)` -> `(L, 3)`\n"
    "Baseline geodesic pipeline (TM ~ 0.275) — IMPROVE AND TAILOR THIS TO EACH PROTEIN'S `L`, `Meff`, AND COMPOSITION:\n"
    "```python\n"
    "def predict_fold(sequence: str, msa: np.ndarray) -> np.ndarray:\n"
    "    L = len(sequence)\n"
    "    S = fold_kit.gauss_dca(msa, lam=0.5, max_seqs=600)\n"
    "    S = fold_kit.denoise_contacts(S, diag_w=0.2, anti_w=0.2)\n"
    "    ss = fold_kit.ss_propensity(sequence)\n"
    "    D_prior = fold_kit.distance_prior(L, ss_probs=ss, alpha=0.55)\n"
    "    G = np.full((L, L), np.inf, dtype=np.float32)\n"
    "    for k in (1, 2, 3, 4):\n"
    "        if L > k:\n"
    "            ii = np.arange(L - k)\n"
    "            G[ii, ii + k] = G[ii + k, ii] = D_prior[ii, ii + k]\n"
    "    mask = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :]) >= 6\n"
    "    z = (S - float(S[mask].mean())) / (float(S[mask].std()) + 1e-6)\n"
    "    strong = (z > 2.2) & mask\n"
    "    c_dist = np.clip(10.5 - 1.0 * z, 5.8, 8.8).astype(np.float32)\n"
    "    G[strong] = np.minimum(G[strong], c_dist[strong])\n"
    "    D_est = fold_kit.geodesic_complete(G, D_prior, scale=0.90)\n"
    "    D_est[strong] = c_dist[strong]\n"
    "    W = np.full((L, L), 0.15, dtype=np.float32)\n"
    "    for k, wk in ((1, 3.0), (2, 1.0), (3, 0.5)):\n"
    "        if L > k:\n"
    "            ii = np.arange(L - k); W[ii, ii + k] = W[ii + k, ii] = wk\n"
    "    W[strong] = np.clip(z[strong] * 1.5, 1.5, 8.0)\n"
    "    return fold_kit.refine_distances(D_est, W, steps=150, lr=0.25)\n"
    "```\n"
    "Do NOT just copy the baseline verbatim — customize and improve it (e.g., adapt `lam` to `Meff`, blend `apc_mi` for shallow MSAs, "
    "tune `diag_w/anti_w` for sheet/helix patterns, separate medium-range `6<=|i-j|<24` vs long-range `|i-j|>=24` thresholds & weights, "
    "tune `scale`, `W_bg`, `alpha`, disulfide Cys-Cys pairs, `multistart_fold`, or 2-pass iterative refinement) to push **TM-score > 0.30+**!\n"
    "Output ONLY a single ```python ... ``` code block."
)

TEACHER_3D_SYSTEM = (
    "You are a senior structural biology mentor with access to folding-engine 3D diagnostics. "
    "Given a student's Python folding script and aggregate 3D diagnostics (TM-score, lDDT, Rg, distance correlations), "
    "write a concise (3-4 sentence) biophysical and algorithmic critique explaining WHY the fold underperformed and "
    "WHAT specific mathematical change to make next (e.g., sequence reweighting, GaussDCA inverse covariance + APC, "
    "calibrating continuous distances + Flory polymer background prior, tuning contact-to-distance weights, "
    "secondary-structure local distances, or hydrophobic burial). "
    "NEVER leak raw coordinates or specific residue-pair indices."
)
