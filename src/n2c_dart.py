"""DART-style noise-injected corrective targets for N-to-C program SFT.

Idea (Laskey et al. 2017, "DART: Noise Injection for Robust Imitation Learning"): build each training program by
rolling out a NOISY writer whose intended angle at every residue is the CORRECTIVE angle, i.e. the angle that puts
the next residue where the teacher structure says it should be, given where the (already drifted) built chain
actually is. The emitted token is that corrective angle plus model-level noise, quantised, and the chain is built
from the emitted tokens exactly as the executor would build it.

Plain cross-entropy on these programs teaches E[next angle | noisy prefix] = corrective angle: the model learns to
steer back after its own errors instead of copying teacher angles open-loop (which drifts).

CPU diagnostic on dev_val with model-level errors (bend 1.9 deg / twist 4.9 deg MAE):
  open loop TM 0.45 | corrective, window 4: 0.53 | window 12: 0.88 | whole prefix: 0.99
"""
from __future__ import annotations
import math
import numpy as np

import n2c_kit
from n2c_compiler import _q, _wrap_deg, emit_python_code


def _kabsch(P: np.ndarray, Q: np.ndarray):
    """R, t such that R @ p + t maps P onto Q (least squares)."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, qc - R @ pc


def _angles_to(p0, p1, p2, p):
    e1, e2, e3 = n2c_kit._local_frame(p0, p1, p2)
    d = p - p2
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    th = math.degrees(math.acos(float(np.clip(-np.dot(d, e1), -1.0, 1.0))))
    ph = math.degrees(math.atan2(float(np.dot(d, e3)), float(np.dot(d, e2))))
    return th, ph


def compile_dart_program(ca: np.ndarray, rng: np.random.Generator, angle_q: float = 1.0, window: int = 12,
                         sigma_bend: float = 2.4, sigma_twist: float = 6.1) -> dict:
    """Residue-step program from a noisy corrective rollout toward teacher trace `ca` [L, 3]."""
    ic = n2c_kit.extract_internal_coords(ca)
    L = ic["L"]
    bend1 = _q(ic["bend1"], angle_q)
    ch = n2c_kit.N2CChain(3.80, 3.80, bend1)
    seed = np.asarray(ch._pts[:3], dtype=np.float64)
    R, t = _kabsch(np.asarray(ca[:3], dtype=np.float64), seed)
    T = np.asarray(ca, dtype=np.float64) @ R.T + t  # teacher in the builder's frame
    ops = []
    for i in range(3, L):
        P = np.asarray(ch._pts, dtype=np.float64)
        lo = max(0, i - window) if window > 0 else 0
        if i - lo >= 3:
            R, t = _kabsch(T[lo:i], P[lo:i])
            target = R @ T[i] + t
        else:
            target = T[i]
        th, ph = _angles_to(P[i - 3], P[i - 2], P[i - 1], target)
        th = float(np.clip(_q(th + rng.normal(0.0, sigma_bend), angle_q), 30.0, 175.0))
        ph = _wrap_deg(_q(ph + rng.normal(0.0, sigma_twist), angle_q))
        ch._place_one(th, ph, 3.80)
        ops.append(("S", i + 1, th, ph, 3.80))
    return {"L": L, "b01": 3.80, "b12": 3.80, "bend1": bend1, "ops": ops}


def build_dart_target(ca: np.ndarray, seed: int, angle_q: float = 1.0, window: int = 12,
                      sigma_bend: float = 2.4, sigma_twist: float = 6.1, noise_scale_max: float = 1.5,
                      use_addressing: bool = True) -> str:
    """Target text in the same compact OPS format as build_target_code. Noise scale is drawn per protein from
    U(0, noise_scale_max) so the model sees both clean and heavily drifted prefixes."""
    rng = np.random.default_rng(seed)
    s = float(rng.uniform(0.0, noise_scale_max))
    prog = compile_dart_program(ca, rng, angle_q=angle_q, window=window,
                                sigma_bend=sigma_bend * s, sigma_twist=sigma_twist * s)
    code = emit_python_code(prog, style="compact", angle_q=angle_q, use_addressing=use_addressing)
    return "```python\n" + code + "```"


# ----------------------------------------------------------------------------------------------------------------
# Execution feedback (EF): every K built residues the executor inserts " @ x y z ...;" into OPS: positions of
# residues `lags` back, in the local frame of the last built residue (Angstrom). Only lags reaching residue >= 3
# are used, so the values depend only on emitted step angles (not on the seed bend), which keeps training and
# inference identical. n2c_kit.run_ops skips '@' segments, so programs stay executable.
# ----------------------------------------------------------------------------------------------------------------
EF_EVERY = 10
EF_LAGS = (4, 8, 12, 24)
# EF v2 adds a fold look-ahead block " ^ ...": the fold CA trace (what the writer reads) Kabsch-aligned onto the built
# chain over residues 3..n-1 (whole prefix, seed excluded so the seed bend doesn't matter), then the aligned fold
# positions of residues n-1+k (k in EF2_AHEAD; k=0 = tip deviation) relative to the tip, in the tip's local frame.
# This exposes accumulated global drift so the policy can steer back toward the fold. Set by the trainers/evals.
EF_VERSION = 1
EF2_AHEAD = (0, 3, 6, 10)
import os as _os
EF2_ABLATE = _os.environ.get("EF2_ABLATE", "")


def fold_ca(fold) -> np.ndarray:
    c = fold.translation.float().cpu().numpy().astype(np.float64)
    return c[0] if c.ndim == 3 else c


def feedback_text(P: np.ndarray, lags=EF_LAGS, F: np.ndarray | None = None) -> str:
    n = len(P)
    e1, e2, e3 = n2c_kit._local_frame(P[n - 3], P[n - 2], P[n - 1])
    vals = []
    for lag in lags:
        j = n - 1 - lag
        if j < 3:
            continue
        v = P[j] - P[n - 1]
        vals += [float(np.dot(v, e1)), float(np.dot(v, e2)), float(np.dot(v, e3))]
    txt = " @" + "".join(f" {x:.1f}" for x in vals)
    if EF_VERSION >= 2 and F is not None and min(n, len(F)) >= 6:
        P = np.asarray(P, dtype=np.float64); F = np.asarray(F, dtype=np.float64)
        m = min(n, len(F))                      # a greedy decode can overshoot the sequence length
        R, t = _kabsch(F[3:m], P[3:m])
        ah = []
        for k in EF2_AHEAD:
            j = n - 1 + k
            if j >= len(F):
                break
            v = R @ F[j] + t - P[n - 1]
            ah += [float(np.dot(v, e1)), float(np.dot(v, e2)), float(np.dot(v, e3))]
        if EF2_ABLATE == "zero":            # diagnostic: does the policy use the look-ahead?
            ah = [0.0] * len(ah)
        txt += " ^" + "".join(f" {x:.0f}" for x in ah)          # 1 A resolution is enough to steer; fewer tokens
    return txt + ";"


def needs_feedback(n_built: int, every: int = EF_EVERY) -> bool:
    return n_built >= 8 and n_built % every == 0


def build_dart_ef_pieces(ca: np.ndarray, seed: int, angle_q: float = 1.0, window: int = 12,
                         sigma_bend: float = 2.4, sigma_twist: float = 6.1, noise_scale_max: float = 1.5,
                         every: int = EF_EVERY) -> list[tuple[str, bool]]:
    """DART program split into (text, is_feedback) pieces. Feedback pieces are inputs only (masked from the loss);
    code pieces are split right after each ';' that triggers feedback, matching how the generator injects it."""
    rng = np.random.default_rng(seed)
    s = float(rng.uniform(0.0, noise_scale_max))
    prog = compile_dart_program(ca, rng, angle_q=angle_q, window=window, sigma_bend=sigma_bend * s, sigma_twist=sigma_twist * s)
    fmt = (lambda x: f"{x:.0f}") if angle_q >= 1.0 else (lambda x: f"{x:.1f}")
    ch = n2c_kit.N2CChain(3.80, 3.80, 110.0)  # seed bend irrelevant for the feedback values (see above)
    pieces, cur = [], "```python\nimport n2c_kit\n\ndef predict_fold(sequence: str, msa=None):\n    OPS = \""
    ops = prog["ops"]
    for k, (_, pos, b, t, _l) in enumerate(ops):
        cur += f" A/{pos} {fmt(b)} {fmt(t)}"
        ch._place_one(float(b), float(t), 3.80)
        if k < len(ops) - 1:
            cur += ";"
            if needs_feedback(len(ch._pts), every):
                pieces.append((cur, False)); cur = ""
                pieces.append((feedback_text(np.asarray(ch._pts, dtype=np.float64), F=ca), True))
    cur += (f"\"\n    return n2c_kit.seed({prog['b01']:.2f}, {prog['b12']:.2f}, {fmt(prog['bend1'])})"
            f".run_ops(OPS).coords(len(sequence))\n```")
    pieces.append((cur, False))
    return pieces
