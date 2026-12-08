"""Composable Differentiable 3D Folding Toolkit (fold_kit) for Protein Coding Actors.

Actor scripts can freely import any of these primitives, modify them, or bypass them:
  - mds(D): Classical MDS from (L, L) continuous distance matrix -> (L, 3) coords
  - refine_distances(D, W, steps=150): Weighted PyTorch distance + bond + steric refinement
  - nerf_backbone(phi, psi, omega): Differentiable NeRF kinematic chain (torsions -> 3D CA coords)
  - energy_terms(coords, seq): Differentiable bond, clash, and hydrophobic burial energy primitives
  - compute_tm_score(pred_ca, true_ca): Iterative Kabsch TM-score (both chiralities)
  - compute_lddt(pred_ca, true_ca): Superposition-free lDDT-CA (0.5/1/2/4 A thresholds)
  - eval_3d_fold(pred_ca, true_ca): Full 3D geometry + TM-score + lDDT report
"""

from __future__ import annotations

import numpy as np


def _np_refine_one(
    init_X: np.ndarray,
    D_sym: np.ndarray,
    W_sym: np.ndarray,
    steps: int = 120,
    lr: float = 0.25,
    hydro: np.ndarray | None = None,
    hydro_weight: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Pure-NumPy vectorized analytical-gradient Adam for weighted distance + bond + clash + hydrophobic energy."""
    L = D_sym.shape[0]
    X = init_X.astype(np.float32, copy=True)
    # Pairwise weights scaled by 1 / (1 + (D/12)^2)
    scale = (W_sym / (1.0 + (D_sym / 12.0) ** 2)).astype(np.float32)
    np.fill_diagonal(scale, 0.0)
    w_sum = float(scale.sum()) * 0.5 + 1e-6  # upper-tri sum
    scale_norm = (scale / w_sum).astype(np.float32)

    # Clash mask: |i - j| >= 3
    idx = np.arange(L)
    clash_mask = (np.abs(idx[:, None] - idx[None, :]) >= 3).astype(np.float32)
    n_clash_pairs = max(float(clash_mask.sum()) * 0.5, 1.0)

    m = np.zeros_like(X)
    v = np.zeros_like(X)
    b1, b2, eps = 0.9, 0.999, 1e-8
    last_loss = 0.0

    for t in range(1, steps + 1):
        diff = X[:, None, :] - X[None, :, :]  # (L, L, 3)
        dist2 = (diff * diff).sum(axis=-1) + 1e-6
        dist = np.sqrt(dist2)  # (L, L)
        inv_dist = 1.0 / dist

        # 1. Weighted distance stress: sum_{i<j} scale_norm[i,j] * (dist - D)^2
        # d/dX_i = sum_j 2 * scale_norm[i,j] * (dist - D) * (X_i - X_j) / dist
        err = dist - D_sym
        coeff = 2.0 * scale_norm * err * inv_dist

        # 2. Steric clash: 10.0 * mean_{i<j, |i-j|>=3} relu(3.6 - dist)^2
        clash_viol = np.maximum(3.6 - dist, 0.0) * clash_mask
        coeff = coeff - (20.0 / n_clash_pairs) * clash_viol * inv_dist

        grad = np.einsum("ij,ijk->ik", coeff, diff)

        # 3. Bond length (3.8A): 5.0 * mean((d1 - 3.8)^2)
        b_diff = X[1:] - X[:-1]  # (L-1, 3)
        b_dist = np.sqrt((b_diff * b_diff).sum(axis=-1) + 1e-6)
        b_coeff = (10.0 / max(L - 1, 1)) * (b_dist - 3.8) / b_dist
        b_grad = b_diff * b_coeff[:, None]
        grad[1:] += b_grad
        grad[:-1] -= b_grad

        # 4. Optional hydrophobic burial: hydro_weight * mean(hydro * rg_i / rg_mean)
        if hydro is not None and hydro_weight > 0.0:
            com = X.mean(axis=0, keepdims=True)
            rel = X - com
            rg_i = np.sqrt((rel * rel).sum(axis=-1) + 1e-6)
            rg_mean = float(rg_i.mean()) + 1e-6
            h_coeff = (hydro_weight / (L * rg_mean)) * hydro / rg_i
            grad += rel * h_coeff[:, None]

        # Adam update
        m = b1 * m + (1.0 - b1) * grad
        v = b2 * v + (1.0 - b2) * (grad * grad)
        m_hat = m / (1.0 - b1 ** t)
        v_hat = v / (1.0 - b2 ** t)
        X -= lr * m_hat / (np.sqrt(v_hat) + eps)

        if t == steps:
            l_dist = 0.5 * float((scale_norm * err * err).sum())
            l_clash = 5.0 * float((clash_viol * clash_viol).sum()) / n_clash_pairs
            l_bond = 5.0 * float(((b_dist - 3.8) ** 2).mean())
            last_loss = l_dist + l_clash + l_bond

    return X.astype(np.float32), last_loss


# ---------------------------------------------------------------------------
# 1. Classical MDS + Weighted Differentiable Distance Refinement
# ---------------------------------------------------------------------------

def mds(D: np.ndarray) -> np.ndarray:
    """Classical MDS: symmetric (L, L) distance matrix -> (L, 3) float32 coordinates."""
    D = 0.5 * (D + D.T)
    D = np.maximum(D, 0.0)
    D2 = D.astype(np.float64) ** 2
    B = -0.5 * (D2 - D2.mean(axis=1, keepdims=True) - D2.mean(axis=0, keepdims=True) + D2.mean())
    eigvals, eigvecs = np.linalg.eigh(B)
    idx = np.argsort(eigvals)[::-1][:3]
    vals = np.maximum(eigvals[idx], 1e-6)
    return (eigvecs[:, idx] * np.sqrt(vals)[None, :]).astype(np.float32)


def refine_distances(
    D_target: np.ndarray,
    W: np.ndarray | None = None,
    steps: int = 150,
    lr: float = 0.25,
    device: str = "cpu",
    init_coords: np.ndarray | None = None,
) -> np.ndarray:
    """Initialize with init_coords (or MDS) and refine with weighted distance stress + CA-CA bond + steric clash loss."""
    L = D_target.shape[0]
    D_sym = (0.5 * (D_target + D_target.T)).astype(np.float32)
    W_sym = np.ones((L, L), dtype=np.float32) if W is None else np.maximum(0.5 * (W + W.T), 0.0).astype(np.float32)
    X0 = np.asarray(init_coords, dtype=np.float32) if (init_coords is not None and np.asarray(init_coords).shape == (L, 3)) else mds(D_sym)
    X, _ = _np_refine_one(X0, D_sym, W_sym, steps=steps, lr=lr)
    return X


# ---------------------------------------------------------------------------
# 2. Differentiable NeRF Backbone Kinematic Chain (Torsions -> 3D CA Coords)
# ---------------------------------------------------------------------------

def _nerf_place(a, b, c, bond_len: float, bond_ang: float, dihedral):
    """Place atom D given atoms A, B, C, bond length |CD|, angle BCD (rad), and dihedral ABCD (rad)."""
    import torch
    bc = c - b
    bc = bc / (torch.norm(bc) + 1e-8)
    ab = b - a
    n = torch.cross(ab, bc, dim=0)
    n = n / (torch.norm(n) + 1e-8)
    m = torch.cross(n, bc, dim=0)
    d2_0 = torch.tensor(-bond_len * np.cos(bond_ang), dtype=dihedral.dtype, device=dihedral.device)
    s_ang = float(bond_len * np.sin(bond_ang))
    return c + d2_0 * bc + (s_ang * torch.cos(dihedral)) * m + (s_ang * torch.sin(dihedral)) * n


def nerf_backbone(
    phi,
    psi,
    omega=None,
):
    """Differentiable backbone builder from (L,) phi/psi/omega angles in radians -> (L, 3) CA coords.

    Standard idealized peptide bond geometry (N-CA=1.458A, CA-C=1.525A, C-N=1.329A).
    """
    import torch
    L = phi.shape[0]
    dev = phi.device
    if omega is None:
        omega = torch.full((L,), float(np.pi), dtype=phi.dtype, device=dev)

    # Ideal bond lengths (A) and angles (rad)
    b_nca, b_cac, b_cn = 1.458, 1.525, 1.329
    a_ncac = np.deg2rad(111.2)
    a_cacn = np.deg2rad(116.2)
    a_cnca = np.deg2rad(121.7)

    # Seed residue 0 (N, CA, C)
    N0 = torch.tensor([0.0, 0.0, 0.0], dtype=phi.dtype, device=dev)
    CA0 = torch.tensor([b_nca, 0.0, 0.0], dtype=phi.dtype, device=dev)
    C0 = torch.tensor(
        [b_nca - b_cac * np.cos(a_ncac), b_cac * np.sin(a_ncac), 0.0],
        dtype=phi.dtype, device=dev,
    )

    cas = [CA0]
    prev_n, prev_ca, prev_c = N0, CA0, C0
    for i in range(1, L):
        ni = _nerf_place(prev_n, prev_ca, prev_c, b_cn, a_cacn, psi[i - 1])
        cai = _nerf_place(prev_ca, prev_c, ni, b_nca, a_cnca, omega[i - 1])
        ci = _nerf_place(prev_c, ni, cai, b_cac, a_ncac, phi[i])
        cas.append(cai)
        prev_n, prev_ca, prev_c = ni, cai, ci

    return torch.stack(cas, dim=0)


# ---------------------------------------------------------------------------
# 3. Differentiable Biophysical Energy Primitives
# ---------------------------------------------------------------------------

_KD_HYDRO = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}


def energy_terms(coords, sequence: str):
    """Return differentiable bond, steric clash, and hydrophobic burial energy terms."""
    import torch
    L = coords.shape[0]
    dev = coords.device
    seq_i = torch.arange(L - 1, device=dev)
    d1 = torch.norm(coords[seq_i + 1] - coords[seq_i], dim=-1)
    e_bond = ((d1 - 3.8) ** 2).mean()

    diff = coords[:, None, :] - coords[None, :, :]
    dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-6)
    tri3 = torch.triu(torch.ones((L, L), dtype=torch.bool, device=dev), diagonal=3)
    e_clash = (torch.relu(3.8 - dist[tri3]) ** 2).mean()

    # Hydrophobic burial: hydrophobic residues prefer to be closer to the center of mass
    hydro = torch.tensor([_KD_HYDRO.get(a, 0.0) / 4.5 for a in sequence], dtype=coords.dtype, device=dev)
    com = coords.mean(dim=0, keepdim=True)
    rg_i = torch.norm(coords - com, dim=-1)
    rg_norm = rg_i / (rg_i.mean() + 1e-6)
    e_hydro = (hydro * rg_norm).mean()

    return {"bond": e_bond, "clash": e_clash, "hydrophobic_burial": e_hydro}


# ---------------------------------------------------------------------------
# 4. Ground-Truth 3D Structure Evaluation (TM-score + lDDT-CA + Geometry)
# ---------------------------------------------------------------------------

def _kabsch_align(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    Pc = P - P.mean(axis=0, keepdims=True)
    Qc = Q - Q.mean(axis=0, keepdims=True)
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return Pc @ R.T + Q.mean(axis=0, keepdims=True)


def compute_tm_score(pred_ca: np.ndarray, true_ca: np.ndarray, allow_mirror: bool = True) -> float:
    L = true_ca.shape[0]
    d0 = max(0.5, 1.24 * ((max(L, 16) - 15.0) ** (1.0 / 3.0)) - 1.8)

    def _one(P: np.ndarray) -> float:
        P_aln = _kabsch_align(P, true_ca)
        best = 0.0
        for _ in range(4):
            dists = np.linalg.norm(P_aln - true_ca, axis=-1)
            w = 1.0 / (1.0 + (dists / d0) ** 2)
            best = max(best, float(w.mean()))
            w2 = w[:, None]
            ws = w2.sum() + 1e-8
            Pm = (P * w2).sum(axis=0, keepdims=True) / ws
            Qm = (true_ca * w2).sum(axis=0, keepdims=True) / ws
            U, _, Vt = np.linalg.svd(((P - Pm) * w2).T @ (true_ca - Qm))
            d = np.sign(np.linalg.det(Vt.T @ U.T))
            R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
            P_aln = (P - Pm) @ R.T + Qm
        return best

    tm = _one(pred_ca)
    if allow_mirror:
        Pm = pred_ca.copy()
        Pm[:, 0] *= -1.0
        tm = max(tm, _one(Pm))
    return float(tm)


def compute_lddt(pred_ca: np.ndarray, true_ca: np.ndarray, cutoff: float = 15.0) -> float:
    """Superposition-free lDDT-CA across standard (0.5, 1.0, 2.0, 4.0) A thresholds."""
    dp = np.linalg.norm(pred_ca[:, None, :] - pred_ca[None, :, :], axis=-1)
    dt = np.linalg.norm(true_ca[:, None, :] - true_ca[None, :, :], axis=-1)
    mask = (dt < cutoff) & (dt > 1e-4)
    if not mask.any():
        return 0.0
    err = np.abs(dp[mask] - dt[mask])
    return float(0.25 * sum((err < th).mean() for th in (0.5, 1.0, 2.0, 4.0)))


def eval_3d_fold(pred_ca: np.ndarray, true_ca: np.ndarray) -> dict[str, float]:
    L = true_ca.shape[0]
    P = np.asarray(pred_ca, dtype=np.float32)
    if P.shape != (L, 3) or not np.all(np.isfinite(P)):
        return {"valid": 0.0, "tm_score": 0.0, "lddt": 0.0, "bond_rmse": 99.0, "clash_frac": 1.0}
    d1 = np.linalg.norm(P[1:] - P[:-1], axis=-1)
    bond_rmse = float(np.sqrt(np.mean((d1 - 3.8) ** 2)))
    dp = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
    i3, j3 = np.triu_indices(L, k=3)
    clash_frac = float((dp[i3, j3] < 3.0).mean()) if len(i3) > 0 else 0.0
    return {
        "valid": 1.0,
        "tm_score": round(compute_tm_score(P, true_ca, allow_mirror=True), 4),
        "lddt": round(compute_lddt(P, true_ca), 4),
        "bond_rmse": round(bond_rmse, 3),
        "clash_frac": round(clash_frac, 4),
    }


# ---------------------------------------------------------------------------
# 5. Sequence + MSA Biophysical & Co-evolution Primitives (Zero Neural Weights)
# ---------------------------------------------------------------------------

def msa_weights(
    msa: np.ndarray,
    id_thresh: float = 0.8,
    max_seqs: int = 800,
) -> tuple[np.ndarray, np.ndarray]:
    """Subsample (if needed) and compute Meff sequence-identity reweighting -> (msa_sub, weights)."""
    N, L = msa.shape
    if N > max_seqs:
        idx = np.linspace(0, N - 1, max_seqs, dtype=int)
        msa = msa[idx]
        N = max_seqs
    if N <= 1:
        return msa, np.ones((N,), dtype=np.float32)
    # Vectorized Hamming identity via float32 one-hot dot product
    oh = np.zeros((N, L, 21), dtype=np.float32)
    oh[np.arange(N)[:, None], np.arange(L)[None, :], np.clip(msa, 0, 20)] = 1.0
    flat = oh.reshape(N, L * 21)
    sim = (flat @ flat.T) / float(L)
    neigh = (sim >= id_thresh).sum(axis=1).astype(np.float32)
    w = 1.0 / np.maximum(neigh, 1.0)
    return msa, w


def _apply_apc(S: np.ndarray) -> np.ndarray:
    S = 0.5 * (S + S.T)
    np.fill_diagonal(S, 0.0)
    row = S.mean(axis=1, keepdims=True)
    col = S.mean(axis=0, keepdims=True)
    apc = S - (row * col) / (S.mean() + 1e-8)
    np.fill_diagonal(apc, 0.0)
    return apc.astype(np.float32)


def apc_mi(
    msa: np.ndarray,
    pseudocount: float = 0.5,
    id_thresh: float = 0.8,
    max_seqs: int = 800,
) -> np.ndarray:
    """Reweighted Mutual Information with Average Product Correction -> (L, L) float32."""
    msa_sub, w = msa_weights(msa, id_thresh=id_thresh, max_seqs=max_seqs)
    N, L = msa_sub.shape
    if N < 3:
        return np.zeros((L, L), dtype=np.float32)
    meff = float(w.sum()) + 1e-6
    oh = np.zeros((N, L, 21), dtype=np.float32)
    oh[np.arange(N)[:, None], np.arange(L)[None, :], np.clip(msa_sub, 0, 20)] = 1.0
    # Weighted single and pair frequencies
    fi = np.einsum("n,nla->la", w, oh)
    fi = (fi + pseudocount / 21.0) / (meff + pseudocount)
    oh_w = (oh * w[:, None, None]).reshape(N, L * 21)
    oh_f = oh.reshape(N, L * 21)
    fij = (oh_w.T @ oh_f).reshape(L, 21, L, 21)
    fij = (fij + pseudocount / (21.0 * 21.0)) / (meff + pseudocount)
    prod = fi[:, :, None, None] * fi[None, None, :, :]
    mi = (fij * np.log(np.maximum(fij / np.maximum(prod, 1e-12), 1e-12))).sum(axis=(1, 3))
    return _apply_apc(mi)


def gauss_dca(
    msa: np.ndarray,
    lam: float = 0.5,
    id_thresh: float = 0.8,
    max_seqs: int = 500,
) -> np.ndarray:
    """Exact Gaussian Direct Coupling Analysis via Woodbury identity (O(N^3) instead of O((20L)^3)) -> (L, L)."""
    msa_sub, w = msa_weights(msa, id_thresh=id_thresh, max_seqs=max_seqs)
    N, L = msa_sub.shape
    if N < 5:
        return np.zeros((L, L), dtype=np.float32)
    meff = float(w.sum()) + 1e-6
    oh = np.zeros((N, L, 21), dtype=np.float32)
    oh[np.arange(N)[:, None], np.arange(L)[None, :], np.clip(msa_sub, 0, 20)] = 1.0
    X = oh[:, :, :20].reshape(N, L * 20)
    wn = (w / meff).astype(np.float32)
    mu = (wn[:, None] * X).sum(axis=0, keepdims=True)
    Xc = X - mu
    c = max(float(lam) / 21.0, 1e-4)
    scale = np.sqrt(max(1.0 - float(lam), 1e-6) * wn)[:, None]
    U = (Xc * scale).astype(np.float32)  # (N, 20L), cov = c*I + U^T U

    p = L * 20
    if N < p:
        # Exact Woodbury: (c*I + U^T U)^-1 = (1/c)I - (1/c^2) U^T (I_N + (1/c) U U^T)^-1 U
        G = (U @ U.T) / c
        G[np.arange(N), np.arange(N)] += 1.0
        M_inv_U = np.linalg.solve(G, U)  # (N, 20L)
        prec = -(U.T @ M_inv_U) / (c * c)
        prec[np.arange(p), np.arange(p)] += 1.0 / c
    else:
        cov = (U.T @ U)
        cov[np.arange(p), np.arange(p)] += c
        prec = np.linalg.inv(cov)

    P = prec.reshape(L, 20, L, 20)
    F = np.sqrt((P * P).sum(axis=(1, 3)))
    return _apply_apc(F)


# Chou-Fasman / Levitt secondary structure propensities (H=helix, E=strand, C=coil)
_SS_H = {
    "E": 1.51, "M": 1.45, "A": 1.42, "L": 1.21, "K": 1.16, "F": 1.13, "Q": 1.11,
    "W": 1.08, "I": 1.08, "V": 1.06, "D": 1.01, "H": 1.00, "R": 0.98, "T": 0.83,
    "S": 0.77, "C": 0.70, "Y": 0.69, "N": 0.67, "P": 0.57, "G": 0.57,
}
_SS_E = {
    "V": 1.70, "I": 1.60, "Y": 1.47, "F": 1.38, "W": 1.37, "L": 1.30, "T": 1.19,
    "C": 1.19, "Q": 1.10, "M": 1.05, "R": 0.93, "N": 0.89, "H": 0.87, "A": 0.83,
    "S": 0.75, "G": 0.75, "K": 0.74, "P": 0.55, "D": 0.54, "E": 0.37,
}
_SS_C = {
    "G": 1.56, "P": 1.52, "N": 1.56, "D": 1.46, "S": 1.43, "C": 1.19, "Y": 1.14,
    "K": 1.01, "Q": 0.98, "T": 0.96, "W": 0.96, "R": 0.95, "H": 0.95, "E": 0.74,
    "A": 0.66, "M": 0.60, "F": 0.60, "L": 0.59, "V": 0.50, "I": 0.47,
}


def ss_propensity(sequence: str, window: int = 5) -> np.ndarray:
    """Smoothed secondary structure probabilities (L, 3) for [Helix, Strand, Coil]."""
    L = len(sequence)
    raw = np.zeros((L, 3), dtype=np.float32)
    for i, aa in enumerate(sequence):
        raw[i, 0] = _SS_H.get(aa, 1.0)
        raw[i, 1] = _SS_E.get(aa, 1.0)
        raw[i, 2] = _SS_C.get(aa, 1.0)
    # Moving average smoothing
    pad = window // 2
    padded = np.pad(raw, ((pad, pad), (0, 0)), mode="edge")
    sm = np.zeros_like(raw)
    for k in range(window):
        sm += padded[k : k + L]
    sm /= float(window)
    # Softmax-like temperature sharpening
    ex = np.exp(2.0 * (sm - sm.max(axis=1, keepdims=True)))
    return (ex / (ex.sum(axis=1, keepdims=True) + 1e-8)).astype(np.float32)


def distance_prior(
    L: int,
    ss_probs: np.ndarray | None = None,
    alpha: float = 0.55,
) -> np.ndarray:
    """Polymer + local secondary-structure (helix/strand) CA distance prior -> (L, L) float32."""
    idx = np.arange(L)
    sep = np.abs(idx[:, None] - idx[None, :]).astype(np.float32)
    D = 3.8 * (sep ** alpha)
    if ss_probs is not None and ss_probs.shape == (L, 3):
        pH = ss_probs[:, 0]
        pE = ss_probs[:, 1]
        for k, (dh, de, dc) in [
            (2, (5.45, 6.70, 5.90)),
            (3, (5.10, 9.85, 7.20)),
            (4, (6.20, 12.8, 8.80)),
        ]:
            if L > k:
                i = np.arange(L - k)
                ph = 0.5 * (pH[i] + pH[i + k])
                pe = 0.5 * (pE[i] + pE[i + k])
                pc = np.clip(1.0 - ph - pe, 0.0, 1.0)
                dk = ph * dh + pe * de + pc * dc
                D[i, i + k] = D[i + k, i] = dk
    np.fill_diagonal(D, 0.0)
    return D.astype(np.float32)


def multistart_fold(
    D_target: np.ndarray,
    W: np.ndarray | None = None,
    sequence: str | None = None,
    n_starts: int = 3,
    steps: int = 120,
    lr: float = 0.25,
    hydro_weight: float = 0.03,
    device: str = "cpu",
) -> np.ndarray:
    """Multi-start MDS + fast vectorized analytical-gradient stress/bond/clash/hydrophobic refinement."""
    L = D_target.shape[0]
    D_sym = (0.5 * (D_target + D_target.T)).astype(np.float32)
    W_sym = np.ones((L, L), dtype=np.float32) if W is None else np.maximum(0.5 * (W + W.T), 0.0).astype(np.float32)
    base_coords = mds(D_sym)
    hydro = (
        np.array([_KD_HYDRO.get(a, 0.0) / 4.5 for a in sequence], dtype=np.float32)
        if sequence is not None and len(sequence) == L
        else None
    )

    best_loss = float("inf")
    best_X = base_coords
    rng = np.random.default_rng(42)

    for s in range(max(1, n_starts)):
        init = base_coords if s == 0 else base_coords + rng.normal(0.0, 1.5, size=base_coords.shape).astype(np.float32)
        X, val = _np_refine_one(init, D_sym, W_sym, steps=steps, lr=lr, hydro=hydro, hydro_weight=hydro_weight)
        if val < best_loss:
            best_loss = val
            best_X = X

    return best_X


def fold_diagnostics(coords: np.ndarray, dca_scores: np.ndarray, sequence: str) -> dict[str, float]:
    """Unsupervised biophysical diagnostics of a predicted fold (for self-refinement & Teacher)."""
    L = len(sequence)
    P = np.asarray(coords, dtype=np.float32)
    d1 = np.linalg.norm(P[1:] - P[:-1], axis=-1)
    bond_rmse = float(np.sqrt(np.mean((d1 - 3.8) ** 2)))
    dp = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
    i3, j3 = np.triu_indices(L, k=3)
    clash_frac = float((dp[i3, j3] < 3.0).mean()) if len(i3) > 0 else 0.0
    rg = float(np.sqrt(np.mean(np.sum((P - P.mean(axis=0, keepdims=True)) ** 2, axis=-1))))
    rg_flory = 2.2 * (L ** 0.38)
    # Top L/2 long-range DCA contact satisfaction (< 8.5 A)
    mask = np.triu(np.ones((L, L), dtype=bool), k=6)
    lr_i, lr_j = np.where(mask)
    if len(lr_i) > 0:
        scores_lr = dca_scores[lr_i, lr_j]
        k = max(1, L // 2)
        top_idx = np.argsort(scores_lr)[::-1][:k]
        sat = float((dp[lr_i[top_idx], lr_j[top_idx]] < 8.5).mean())
    else:
        sat = 0.0
    return {
        "bond_rmse": round(bond_rmse, 3),
        "clash_frac": round(clash_frac, 4),
        "rg": round(rg, 2),
        "rg_ratio": round(rg / max(rg_flory, 1e-3), 3),
        "dca_topL2_sat": round(sat, 3),
    }


def denoise_contacts(S: np.ndarray, diag_w: float = 0.25, anti_w: float = 0.25) -> np.ndarray:
    """2D structural pattern denoiser amplifying parallel (diag) & antiparallel (anti-diag) beta-sheet/helix bands."""
    L = S.shape[0]
    S = (0.5 * (S + S.T)).astype(np.float32)
    P = np.pad(S, 1, mode="constant", constant_values=0.0)
    # Parallel diagonal neighbors (i-1,j-1) and (i+1,j+1)
    d_par = 0.5 * (P[:-2, :-2] + P[2:, 2:])
    # Antiparallel diagonal neighbors (i-1,j+1) and (i+1,j-1)
    d_anti = 0.5 * (P[:-2, 2:] + P[2:, :-2])
    out = S + diag_w * d_par + anti_w * d_anti
    out = 0.5 * (out + out.T)
    np.fill_diagonal(out, 0.0)
    return out.astype(np.float32)


def geodesic_complete(
    D_sparse: np.ndarray,
    D_prior: np.ndarray | None = None,
    scale: float = 0.90,
) -> np.ndarray:
    """Enforce global triangle-inequality consistency via shortest-path geodesic completion (Isomap/EVfold).

    D_sparse: (L, L) matrix with finite distances on backbone + strong contacts and np.inf elsewhere.
    Returns metric-consistent (L, L) float32 distance matrix ready for mds() / refine_distances().
    """
    from scipy.sparse.csgraph import shortest_path

    G = np.minimum(D_sparse, D_sparse.T).astype(np.float32)
    np.fill_diagonal(G, 0.0)
    D_geo = shortest_path(G, directed=False).astype(np.float32)
    # Replace any disconnected inf with prior or fallback
    if D_prior is not None:
        D_geo = np.where(np.isfinite(D_geo), np.minimum(D_prior, D_geo * scale), D_prior)
    else:
        max_fin = float(D_geo[np.isfinite(D_geo)].max()) if np.isfinite(D_geo).any() else 40.0
        D_geo = np.where(np.isfinite(D_geo), D_geo * scale, max_fin)
    D_geo = 0.5 * (D_geo + D_geo.T)
    np.fill_diagonal(D_geo, 0.0)
    return D_geo.astype(np.float32)


def parse_restraints(text: str, L: int) -> tuple[np.ndarray, np.ndarray]:
    """Parse pure-text SE(3)-invariant pairwise distance restraints (`i-j:d;...` inside `<restraints>...</restraints>`)
    into symmetric `(D_t, mask_t)` where `D_t` is float32 distances (np.inf where missing) and `mask_t` is bool.
    """
    import re

    D_t = np.full((L, L), np.inf, dtype=np.float32)
    mask = np.zeros((L, L), dtype=bool)
    np.fill_diagonal(D_t, 0.0)
    if not text:
        return D_t, mask
    m = re.search(r"<restraints>(.*?)</restraints>", text, flags=re.S)
    body = m.group(1) if m else text
    for i_s, j_s, d_s in re.findall(r"(\d+)-(\d+):(\d+(?:\.\d+)?)", body):
        i, j, d = int(i_s), int(j_s), float(d_s)
        if 0 <= i < L and 0 <= j < L and i != j and 1.5 <= d <= 120.0:
            D_t[i, j] = D_t[j, i] = d
            mask[i, j] = mask[j, i] = True
    return D_t, mask


def _apply_ss_and_msa(
    D: np.ndarray,
    W: np.ndarray,
    L: int,
    H: list[tuple[int, int]] | tuple = (),
    E: list[tuple[int, int]] | tuple = (),
    msa: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply secondary-structure local restraints and z-score GaussDCA MSA restraints (pure numerical)."""
    for s, e in H:
        for i in range(max(0, int(s)), min(L - 3, int(e) - 1)):
            D[i, i + 2] = D[i + 2, i] = 5.45
            D[i, i + 3] = D[i + 3, i] = 5.15
            W[i, i + 2] = W[i + 2, i] = W[i, i + 3] = W[i + 3, i] = 2.5
    for s, e in E:
        for i in range(max(0, int(s)), min(L - 3, int(e) - 1)):
            D[i, i + 2] = D[i + 2, i] = 6.65
            D[i, i + 3] = D[i + 3, i] = 9.75
            W[i, i + 2] = W[i + 2, i] = W[i, i + 3] = W[i + 3, i] = 2.5
    if msa is not None and len(msa) >= 8:
        max_s = min(len(msa), 1800) if len(msa) >= 32 else 600
        lam_v = 0.6 if len(msa) >= 32 else 0.5
        z_th = 2.3 if len(msa) >= 32 else 2.2
        S = denoise_contacts(gauss_dca(msa, lam=lam_v, max_seqs=max_s), diag_w=0.25, anti_w=0.2)
        mask = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :]) >= 6
        if mask.any():
            z = (S - float(S[mask].mean())) / (float(S[mask].std()) + 1e-6)
            st = (z > z_th) & mask
            if st.any():
                D[st] = np.clip(10.5 - 1.0 * z[st], 5.8, 8.8)
                W[st] = np.clip(z[st] * 1.5, 1.5, 8.0)
    return D, W


def fold_from_waypoints(
    waypoints,
    L: int,
    H: list[tuple[int, int]] | tuple = (),
    E: list[tuple[int, int]] | tuple = (),
    msa: np.ndarray | None = None,
    steps: int = 80,
    lr: float = 0.12,
    glob_blend: float = 0.0,
) -> np.ndarray:
    """Reconstruct (L, 3) C-alpha backbone from coarse 3D waypoints via CubicSpline + bond/clash/SS refinement."""
    from scipy.interpolate import CubicSpline

    wp = np.asarray(waypoints, dtype=np.float64)
    if wp.ndim != 2 or wp.shape[1] != 3 or len(wp) < 2:
        D = (0.52 * distance_prior(L)).astype(np.float32)
        return multistart_fold(D, np.ones((L, L), np.float32), n_starts=2, steps=140)
    pts = np.linspace(0.0, float(L - 1), len(wp))
    coords = CubicSpline(pts, wp, axis=0)(np.arange(L, dtype=np.float64)).astype(np.float32)
    D = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1).astype(np.float32)
    if glob_blend > 0.0:
        Dp = (0.50 * distance_prior(L)).astype(np.float32)
        D = ((1.0 - glob_blend) * D + glob_blend * Dp).astype(np.float32)
    idx = np.arange(L - 1)
    D[idx, idx + 1] = D[idx + 1, idx] = 3.8
    W = np.full((L, L), 1.0, dtype=np.float32)
    W[idx, idx + 1] = W[idx + 1, idx] = 6.0
    D, W = _apply_ss_and_msa(D, W, L, H=H, E=E, msa=msa)
    if glob_blend > 0.0 or (msa is not None and len(msa) >= 32):
        return multistart_fold(D, W, n_starts=3, steps=150).astype(np.float32)
    return refine_distances(D, W, init_coords=coords, steps=steps, lr=lr).astype(np.float32)


def fold_from_coarse_dmat(
    upper_rows,
    L: int,
    H: list[tuple[int, int]] | tuple = (),
    E: list[tuple[int, int]] | tuple = (),
    msa: np.ndarray | None = None,
    n_starts: int = 2,
    steps: int = 160,
) -> np.ndarray:
    """Reconstruct (L, 3) C-alpha backbone from an SE(3)-invariant coarse upper-triangular distance matrix."""
    from scipy.ndimage import zoom

    M = len(upper_rows) + 1
    if M < 3:
        D = (0.52 * distance_prior(L)).astype(np.float32)
        return multistart_fold(D, np.ones((L, L), np.float32), n_starts=2, steps=140)
    Ds = np.zeros((M, M), dtype=np.float32)
    for i, row in enumerate(upper_rows):
        arr = np.asarray(row, dtype=np.float32).ravel()
        k = min(len(arr), M - i - 1)
        if k > 0:
            Ds[i, i + 1 : i + 1 + k] = arr[:k]
            Ds[i + 1 : i + 1 + k, i] = arr[:k]
    D = zoom(Ds, float(L) / float(M), order=1).astype(np.float32)
    if D.shape[0] != L:
        D = D[:L, :L]
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    idx = np.arange(L - 1)
    D[idx, idx + 1] = D[idx + 1, idx] = 3.8
    W = np.full((L, L), 1.0, dtype=np.float32)
    W[idx, idx + 1] = W[idx + 1, idx] = 5.0
    D, W = _apply_ss_and_msa(D, W, L, H=H, E=E, msa=msa)
    return multistart_fold(D, W, n_starts=n_starts, steps=steps).astype(np.float32)
