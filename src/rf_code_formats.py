"""Compact executable Python code representations for 3D C-alpha protein structures.

All emitted programs run cleanly inside `standalone_contract.run_standalone_fold`
(pure numpy / scipy / math / fold_kit; zero neural weights, zero file I/O).
"""
from __future__ import annotations
import numpy as np


def canonicalize_ca(ca: np.ndarray) -> np.ndarray:
    """Center and orient C-alpha coordinates into a deterministic canonical PCA frame."""
    c = np.asarray(ca, dtype=np.float64)
    c = c - c.mean(axis=0, keepdims=True)
    # SVD for right-handed canonical orientation
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    rot = vt.T
    if np.linalg.det(rot) < 0:
        rot[:, 2] *= -1.0
    x = c @ rot
    # Deterministic sign convention: N-terminus to C-terminus positive on PC1, first-half positive on PC2
    if x[-1, 0] < x[0, 0]:
        x[:, 0] *= -1.0
        x[:, 1] *= -1.0
    mid = len(x) // 2
    if x[:mid, 1].mean() < 0:
        x[:, 1] *= -1.0
        x[:, 2] *= -1.0
    return x


def _ss_from_ca(ca: np.ndarray) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Quick geometry-based H/E segments from C-alpha (i, i+3) and (i, i+4) distances."""
    L = len(ca)
    if L < 8:
        return [], []
    d3 = np.linalg.norm(ca[3:] - ca[:-3], axis=-1)
    d4 = np.linalg.norm(ca[4:] - ca[:-4], axis=-1)
    is_h = np.zeros(L, dtype=bool)
    is_e = np.zeros(L, dtype=bool)
    for i in range(L - 4):
        if 4.7 <= d3[i] <= 5.7 and 5.6 <= d4[i] <= 6.8:
            is_h[i:i + 4] = True
        elif d3[i] >= 8.5 and d4[i] >= 10.5:
            is_e[i:i + 4] = True
    def _runs(mask, min_len=4):
        out, s = [], None
        for i, v in enumerate(mask):
            if v and s is None:
                s = i
            elif not v and s is not None:
                if i - s >= min_len:
                    out.append((s, i - 1))
                s = None
        if s is not None and L - s >= min_len:
            out.append((s, L - 1))
        return out
    return _runs(is_h, 4), _runs(is_e & ~is_h, 3)


def make_wp_foldkit_code(ca: np.ndarray, stride: int = 8, quant: float = 0.5, steps: int = 80) -> str:
    """Standard fold_kit.fold_from_waypoints code (matches raw-sequence Qwen baseline format)."""
    L = len(ca)
    x = canonicalize_ca(ca)
    n_wp = max(4, int(round(L / stride)) + 1)
    idx = np.round(np.linspace(0, L - 1, n_wp)).astype(int)
    wp = np.round(x[idx] / quant) * quant
    H, E = _ss_from_ca(x)
    wp_str = ",".join(f"[{p[0]:.1f},{p[1]:.1f},{p[2]:.1f}]" for p in wp)
    return (
        "import numpy as np\n"
        "import fold_kit\n\n"
        "def predict_fold(sequence: str, msa=None) -> np.ndarray:\n"
        "    L = len(sequence)\n"
        f"    wp = [{wp_str}]\n"
        f"    H = {H}\n"
        f"    E = {E}\n"
        f"    return fold_kit.fold_from_waypoints(wp, L, H=H, E=E, msa=msa, steps={steps})\n"
    )


def make_wp_spline_code(ca: np.ndarray, stride: int = 4, quant: float = 0.5, bond_iters: int = 12) -> str:
    """Compact quantized canonical waypoints + CubicSpline + fast 3.8A bond projection (no distance-matrix blurring)."""
    L = len(ca)
    x = canonicalize_ca(ca)
    n_wp = max(4, int(round(L / stride)) + 1)
    idx = np.round(np.linspace(0, L - 1, n_wp)).astype(int)
    q = np.round(x[idx] / quant).astype(int)
    # Compact flat integer list (very token-efficient!)
    wp_str = ",".join(f"[{p[0]},{p[1]},{p[2]}]" for p in q)
    return (
        "import numpy as np\n"
        "from scipy.interpolate import CubicSpline\n\n"
        "def predict_fold(sequence: str, msa=None) -> np.ndarray:\n"
        "    L = len(sequence)\n"
        f"    wp = np.array([{wp_str}], dtype=np.float64) * {quant}\n"
        "    pts = np.linspace(0.0, L - 1, len(wp))\n"
        "    c = CubicSpline(pts, wp, axis=0)(np.arange(L, dtype=np.float64))\n"
        f"    for _ in range({bond_iters}):\n"
        "        d = c[1:] - c[:-1]\n"
        "        n = np.linalg.norm(d, axis=-1, keepdims=True) + 1e-8\n"
        "        corr = 0.25 * (n - 3.8) / n * d\n"
        "        c[:-1] += corr; c[1:] -= corr\n"
        "    return (c - c.mean(0, keepdims=True)).astype(np.float32)\n"
    )


def make_dct_code(ca: np.ndarray, k_modes: int = 48, quant: float = 0.5, bond_iters: int = 12) -> str:
    """Global-to-local spectral DCT-II 3D backbone representation (scipy.fft.idct)."""
    from scipy.fft import dct
    L = len(ca)
    x = canonicalize_ca(ca)
    k = min(k_modes, L)
    coeffs = dct(x, axis=0, norm="ortho")[:k]
    q = np.round(coeffs / quant).astype(int)
    c_str = ",".join(f"[{p[0]},{p[1]},{p[2]}]" for p in q)
    return (
        "import numpy as np\n"
        "from scipy.fft import idct\n\n"
        "def predict_fold(sequence: str, msa=None) -> np.ndarray:\n"
        "    L = len(sequence)\n"
        f"    q = np.array([{c_str}], dtype=np.float64) * {quant}\n"
        "    pad = np.zeros((L, 3), dtype=np.float64)\n"
        "    m = min(len(q), L)\n"
        "    pad[:m] = q[:m]\n"
        "    c = idct(pad, axis=0, norm=\"ortho\")\n"
        f"    for _ in range({bond_iters}):\n"
        "        d = c[1:] - c[:-1]\n"
        "        n = np.linalg.norm(d, axis=-1, keepdims=True) + 1e-8\n"
        "        corr = 0.25 * (n - 3.8) / n * d\n"
        "        c[:-1] += corr; c[1:] -= corr\n"
        "    return (c - c.mean(0, keepdims=True)).astype(np.float32)\n"
    )


def make_blocks_code(ca: np.ndarray, block_size: int = 16, stride: int = 2, quant: float = 0.5, bond_iters: int = 12) -> str:
    """Independently addressable residue blocks: each block has its own anchor + local stride-k deltas.
    An error in one block cannot derail subsequent blocks!
    """
    L = len(ca)
    x = canonicalize_ca(ca)
    blocks = []
    for s in range(0, L, block_size):
        e = min(L, s + block_size)
        sub_idx = list(range(s, e, stride))
        if sub_idx[-1] != e - 1:
            sub_idx.append(e - 1)
        pts = x[sub_idx]
        anchor = np.round(pts[0] / quant).astype(int)
        deltas = np.round((pts[1:] - pts[0]) / quant).astype(int)
        blocks.append((s, e, sub_idx, anchor.tolist(), deltas.tolist()))
    lines = [
        "import numpy as np",
        "from scipy.interpolate import CubicSpline",
        "",
        "def predict_fold(sequence: str, msa=None) -> np.ndarray:",
        "    L = len(sequence)",
        "    idx_all, pts_all = [], []",
        f"    blocks = {[(b[2], b[3], b[4]) for b in blocks]}",
        "    for idxs, anc, dels in blocks:",
        f"        a = np.array(anc, dtype=np.float64) * {quant}",
        "        pts_all.append(a); idx_all.append(idxs[0])",
        "        for ii, dl in zip(idxs[1:], dels):",
        f"            pts_all.append(a + np.array(dl, dtype=np.float64) * {quant}); idx_all.append(ii)",
        "    idx_u, ui = np.unique(idx_all, return_index=True)",
        "    pts_u = np.array(pts_all, dtype=np.float64)[ui]",
        "    c = CubicSpline(idx_u, pts_u, axis=0)(np.arange(L, dtype=np.float64))",
        f"    for _ in range({bond_iters}):",
        "        d = c[1:] - c[:-1]",
        "        n = np.linalg.norm(d, axis=-1, keepdims=True) + 1e-8",
        "        corr = 0.25 * (n - 3.8) / n * d",
        "        c[:-1] += corr; c[1:] -= corr",
        "    return (c - c.mean(0, keepdims=True)).astype(np.float32)",
    ]
    return "\n".join(lines) + "\n"


def make_addressed_wp_code(ca: np.ndarray, stride: int = 4, quant: float = 0.5, bond_iters: int = 12) -> str:
    """Residue-addressed waypoint code using RumiFold native A/<1-based pos> keys.
    Enables exact inline residue-state injection right before each [x,y,z] coordinate!
    """
    L = len(ca)
    x = canonicalize_ca(ca)
    idx = list(range(0, L, stride))
    if idx[-1] != L - 1:
        idx.append(L - 1)
    q = np.round(x[idx] / quant).astype(int)
    entries = ",".join(f"\"A/{i+1}\":[{p[0]},{p[1]},{p[2]}]" for i, p in zip(idx, q))
    return (
        "import numpy as np\n"
        "from scipy.interpolate import CubicSpline\n\n"
        "def predict_fold(sequence: str, msa=None) -> np.ndarray:\n"
        "    L = len(sequence)\n"
        f"    pts = {{{entries}}}\n"
        "    idx = np.array([int(k.split(\"/\")[1]) - 1 for k in pts], dtype=np.float64)\n"
        f"    wp = np.array(list(pts.values()), dtype=np.float64) * {quant}\n"
        "    c = CubicSpline(idx, wp, axis=0)(np.arange(L, dtype=np.float64))\n"
        f"    for _ in range({bond_iters}):\n"
        "        d = c[1:] - c[:-1]\n"
        "        n = np.linalg.norm(d, axis=-1, keepdims=True) + 1e-8\n"
        "        corr = 0.25 * (n - 3.8) / n * d\n"
        "        c[:-1] += corr; c[1:] -= corr\n"
        "    return (c - c.mean(0, keepdims=True)).astype(np.float32)\n"
    )


def kabsch_align(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Rigidly align src (L,3) onto ref (L,3) using Kabsch (no reflection), returning coords in ref frame."""
    a = np.asarray(src, dtype=np.float64)
    b = np.asarray(ref, dtype=np.float64)
    ac = a - a.mean(0, keepdims=True)
    bc = b - b.mean(0, keepdims=True)
    H = ac.T @ bc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return (ac @ R.T + b.mean(0, keepdims=True)).astype(np.float32)


def make_addressed_wp_raw_code(ca: np.ndarray, stride: int = 2, quant: float = 0.5, bond_iters: int = 0) -> str:
    """Residue-addressed waypoint code WITHOUT PCA canonicalization (keeps RumiFold native internal frame!)."""
    L = len(ca)
    x = np.asarray(ca, dtype=np.float64)
    x = x - x.mean(0, keepdims=True)
    idx = list(range(0, L, stride))
    if idx[-1] != L - 1:
        idx.append(L - 1)
    q = np.round(x[idx] / quant).astype(int)
    entries = ",".join(f"\"A/{i+1}\":[{p[0]},{p[1]},{p[2]}]" for i, p in zip(idx, q))
    body = (
        "import numpy as np\n"
        "from scipy.interpolate import CubicSpline\n\n"
        "def predict_fold(sequence: str, msa=None) -> np.ndarray:\n"
        "    L = len(sequence)\n"
        f"    pts = {{{entries}}}\n"
        "    idx = np.array([int(k.split(\"/\")[1]) - 1 for k in pts], dtype=np.float64)\n"
        f"    wp = np.array(list(pts.values()), dtype=np.float64) * {quant}\n"
        "    c = CubicSpline(idx, wp, axis=0)(np.arange(L, dtype=np.float64))\n"
    )
    if bond_iters > 0:
        body += (
            f"    for _ in range({bond_iters}):\n"
            "        d = c[1:] - c[:-1]\n"
            "        n = np.linalg.norm(d, axis=-1, keepdims=True) + 1e-8\n"
            "        corr = 0.25 * (n - 3.8) / n * d\n"
            "        c[:-1] += corr; c[1:] -= corr\n"
        )
    body += "    return (c - c.mean(0, keepdims=True)).astype(np.float32)\n"
    return body


def make_compact_addr_code(ca: np.ndarray, stride: int = 2, quant: float = 0.5) -> str:
    """Ultra-compact residue-addressed executable Python code (~10-11 toks/point).
    Every A/<1-based pos> cleanly triggers RumiFold AddressParser (find & closed).
    """
    L = len(ca)
    x = np.asarray(ca, dtype=np.float64)
    x = x - x.mean(0, keepdims=True)
    idx = list(range(0, L, stride))
    if idx[-1] != L - 1:
        idx.append(L - 1)
    q = np.round(x[idx] / quant).astype(int)
    rows = "; ".join(f"A/{i+1} {p[0]} {p[1]} {p[2]}" for i, p in zip(idx, q))
    return (
        "import numpy as np\n"
        "from scipy.interpolate import CubicSpline\n\n"
        "def predict_fold(sequence: str, msa=None) -> np.ndarray:\n"
        "    L = len(sequence)\n"
        f"    S = \" {rows}\"\n"
        "    idx, wp = [], []\n"
        "    for r in S.strip().split(\";\"):\n"
        "        p = r.split()\n"
        "        idx.append(int(p[0][2:]) - 1)\n"
        "        wp.append([float(p[1]), float(p[2]), float(p[3])])\n"
        f"    c = CubicSpline(idx, np.array(wp, dtype=np.float64) * {quant}, axis=0)(np.arange(L, dtype=np.float64))\n"
        "    return (c - c.mean(0, keepdims=True)).astype(np.float32)\n"
    )


def make_compact_akima_code(ca: np.ndarray, stride: int = 2, quant: float = 1.0) -> str:
    """Creative Teacher v3 winning format: compact residue-addressed waypoints + spike repair + Akima1DInterpolator."""
    L = len(ca)
    x = np.asarray(ca, dtype=np.float64)
    x = x - x.mean(0, keepdims=True)
    idx = list(range(0, L, stride))
    if idx[-1] != L - 1:
        idx.append(L - 1)
    q = np.round(x[idx] / quant).astype(int)
    rows = "; ".join(f"A/{i+1} {p[0]} {p[1]} {p[2]}" for i, p in zip(idx, q))
    return (
        "import numpy as np\n"
        "from scipy.interpolate import Akima1DInterpolator\n\n"
        "def predict_fold(sequence: str, msa=None) -> np.ndarray:\n"
        "    L = len(sequence)\n"
        f"    S = \" {rows}\"\n"
        "    idx, wp = [], []\n"
        "    for r in S.strip().split(\";\"):\n"
        "        p = r.split()\n"
        "        idx.append(int(p[0][2:]) - 1)\n"
        "        wp.append([float(p[1]), float(p[2]), float(p[3])])\n"
        "    idx = np.array(idx, dtype=np.float64)\n"
        f"    wp = np.array(wp, dtype=np.float64) * {quant}\n"
        "    idx, ui = np.unique(idx, return_index=True)\n"
        "    wp = wp[ui]\n"
        "    if len(wp) >= 5:\n"
        "        keep = np.ones(len(wp), dtype=bool)\n"
        "        for i in range(1, len(wp) - 1):\n"
        "            dp = np.linalg.norm(wp[i] - wp[i - 1]); dn = np.linalg.norm(wp[i + 1] - wp[i])\n"
        "            ds = np.linalg.norm(wp[i + 1] - wp[i - 1]); ms = max(4.8 * (idx[i] - idx[i - 1]), 9.0)\n"
        "            if dp > ms and dn > ms and ds < 0.7 * (dp + dn): keep[i] = False\n"
        "        if keep.sum() >= 4: idx, wp = idx[keep], wp[keep]\n"
        "    c = Akima1DInterpolator(idx, wp, axis=0)(np.arange(L, dtype=np.float64))\n"
        "    return (c - c.mean(0, keepdims=True)).astype(np.float32)\n"
    )
