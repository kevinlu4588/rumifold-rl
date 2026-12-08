"""Minimal, exact, right-handed N-to-C C-alpha backbone construction toolkit.

Conventions (documented & verified to < 1e-5 A round-trip RMSD):
  - Indexing: 0-based internally (r[0], r[1], ..., r[L-1]); optional residue address tags
    " A/k" are 1-based (k = i + 1) and exist solely to let the autoregressive writer read
    inline residue-indexed RumiFold states before emitting parameters. They are ignored
    (no coordinate resets!) at execution time.
  - Canonical 3-atom seed preserving exact local triangle geometry (b01, b12, bend1):
      r[0] = (0, 0, 0)
      r[1] = (b01, 0, 0)
      r[2] = (b01 - b12 * cos(bend1), b12 * sin(bend1), 0)
    where bend1 = interior angle <(r[0], r[1], r[2]) in degrees, (0, 180).
  - Right-handed local orthonormal frame at r[i-1] defined by (r[i-3], r[i-2], r[i-1]):
      e1 = (r[i-1] - r[i-2]) / ||r[i-1] - r[i-2]||        (incoming bond unit vector)
      v0 = r[i-2] - r[i-3]
      e3 = (v0 x e1) / ||v0 x e1||                        (right-handed plane normal)
      e2 = e3 x e1                                        (in-plane perpendicular)
  - Placing r[i] given interior bend angle theta_i in (0, 180) deg, signed virtual torsion
    phi_i in (-180, 180] deg, and virtual C-alpha bond length b_i (default 3.80 A):
      d_hat = -cos(theta) * e1 + sin(theta) * cos(phi) * e2 + sin(theta) * sin(phi) * e3
      r[i]  = r[i-1] + b_i * d_hat
  - Exact algebraic inverse:
      b_i     = ||r[i] - r[i-1]||
      d_hat   = (r[i] - r[i-1]) / b_i
      theta_i = degrees(arccos(clip(-dot(d_hat, e1), -1, 1)))
      phi_i   = degrees(atan2(dot(d_hat, e3), dot(d_hat, e2)))
  - Handedness check:
      Right-handed alpha-helix: bend ~ 91.5 deg, twist ~ +50.0 deg
      Beta-strand:              bend ~ 121.0 deg, twist ~ -165.0 deg (or +175 deg)
"""
from __future__ import annotations
import os
import math
import numpy as np


def _local_frame(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    e1 = p2 - p1
    n1 = float(np.linalg.norm(e1))
    e1 = e1 / n1 if n1 > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    v0 = p1 - p0
    e3 = np.cross(v0, e1)
    n3 = float(np.linalg.norm(e3))
    if n3 > 1e-12:
        e3 = e3 / n3
    else:
        # Collinear fallback: pick arbitrary unit vector orthogonal to e1
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(e1[2]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        e3 = np.cross(ref, e1)
        e3 = e3 / float(np.linalg.norm(e3))
    e2 = np.cross(e3, e1)
    return e1, e2, e3


def extract_internal_coords(ca: np.ndarray) -> dict:
    """Exact inverse: (L, 3) C-alpha coords -> canonical seed + arrays of (bend, twist, length)."""
    X = np.asarray(ca, dtype=np.float64)
    L = X.shape[0]
    assert L >= 3, f"Need L >= 3, got {L}"
    v01 = X[1] - X[0]
    v12 = X[2] - X[1]
    b01 = float(np.linalg.norm(v01))
    b12 = float(np.linalg.norm(v12))
    # Interior angle <(r0, r1, r2) = angle between (r0 - r1) and (r2 - r1)
    u10 = -v01 / max(b01, 1e-12)
    u12 = v12 / max(b12, 1e-12)
    bend1 = math.degrees(math.acos(float(np.clip(np.dot(u10, u12), -1.0, 1.0))))

    bends = np.zeros(L - 3, dtype=np.float64)
    twists = np.zeros(L - 3, dtype=np.float64)
    lengths = np.zeros(L - 3, dtype=np.float64)
    for i in range(3, L):
        e1, e2, e3 = _local_frame(X[i - 3], X[i - 2], X[i - 1])
        dv = X[i] - X[i - 1]
        bi = float(np.linalg.norm(dv))
        d_hat = dv / max(bi, 1e-12)
        th = math.degrees(math.acos(float(np.clip(-np.dot(d_hat, e1), -1.0, 1.0))))
        ph = math.degrees(math.atan2(float(np.dot(d_hat, e3)), float(np.dot(d_hat, e2))))
        bends[i - 3] = th
        twists[i - 3] = ph
        lengths[i - 3] = bi
    return {
        "L": L, "b01": b01, "b12": b12, "bend1": bend1,
        "bends": bends, "twists": twists, "lengths": lengths,
    }


class N2CChain:
    """Composable N-to-C C-alpha backbone builder starting from canonical 3-atom seed."""

    def __init__(self, b01: float = 3.80, b12: float = 3.80, bend1: float = 110.0):
        th = math.radians(float(bend1))
        r0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        r1 = np.array([float(b01), 0.0, 0.0], dtype=np.float64)
        r2 = np.array([float(b01) - float(b12) * math.cos(th), float(b12) * math.sin(th), 0.0], dtype=np.float64)
        self._pts: list[np.ndarray] = [r0, r1, r2]

    def __len__(self) -> int:
        return len(self._pts)

    def _place_one(self, bend: float, twist: float, length: float = 3.80) -> None:
        e1, e2, e3 = _local_frame(self._pts[-3], self._pts[-2], self._pts[-1])
        th = math.radians(float(bend))
        ph = math.radians(float(twist))
        d_hat = -math.cos(th) * e1 + math.sin(th) * (math.cos(ph) * e2 + math.sin(ph) * e3)
        self._pts.append(self._pts[-1] + float(length) * d_hat)

    def step(self, *args, bend: float = None, twist: float = None, length: float = 3.80) -> "N2CChain":
        """Place one residue. Accepts either step(bend, twist[, length]) or step(tag, bend, twist[, length])."""
        if args and isinstance(args[0], str):
            args = args[1:]
        if len(args) >= 2:
            bend, twist = float(args[0]), float(args[1])
            if len(args) >= 3:
                length = float(args[2])
        self._place_one(float(bend), float(twist), float(length))
        return self

    def helix(self, *args, n: int = None, bend: float = 91.5, twist: float = 50.0, length: float = 3.80) -> "N2CChain":
        """Extend chain with n right-handed helical steps. Accepts optional leading address tags."""
        while args and isinstance(args[0], str):
            args = args[1:]
        if len(args) >= 1: n = int(args[0])
        if len(args) >= 2: bend = float(args[1])
        if len(args) >= 3: twist = float(args[2])
        if len(args) >= 4: length = float(args[3])
        for _ in range(max(0, int(n))):
            self._place_one(bend, twist, length)
        return self

    def strand(self, *args, n: int = None, bend: float = 121.0, twist: float = -165.0, length: float = 3.80) -> "N2CChain":
        """Extend chain with n extended beta-strand steps. Accepts optional leading address tags."""
        while args and isinstance(args[0], str):
            args = args[1:]
        if len(args) >= 1: n = int(args[0])
        if len(args) >= 2: bend = float(args[1])
        if len(args) >= 3: twist = float(args[2])
        if len(args) >= 4: length = float(args[3])
        for _ in range(max(0, int(n))):
            self._place_one(bend, twist, length)
        return self

    def run_ops(self, ops_str: str) -> "N2CChain":
        """Execute a compact semicolon-separated op stream of S (step), H (helix), E (strand)."""
        def _parse_floats(tokens, skip_first_addr=True):
            vals = []
            skipped = 0
            for p in tokens:
                if p.startswith("A/"):
                    if skip_first_addr and skipped == 0:
                        skipped += 1
                        continue
                    # If model wrote a second A/<num> right before twist (e.g. A/24 A/91 50), recover 91
                    if not skip_first_addr:
                        continue
                    p = p[2:]
                try:
                    vals.append(float(p))
                except ValueError:
                    continue
            return vals

        for tok in ops_str.split(";"):
            parts = tok.strip().split()
            if not parts:
                continue
            head = parts[0]
            if head in ("H", "E"):
                nums = _parse_floats(parts[1:], skip_first_addr=False)
                if not nums:
                    continue
                n = int(round(nums[0]))
                bend = nums[1] if len(nums) > 1 else (91.5 if head == "H" else 121.0)
                twist = nums[2] if len(nums) > 2 else (50.0 if head == "H" else -165.0)
                length = nums[3] if (len(nums) > 3 and 2.8 <= nums[3] <= 4.5) else 3.80
                if head == "H":
                    self.helix(n, bend, twist, length)
                else:
                    self.strand(n, bend, twist, length)
            else:
                nums = _parse_floats(parts, skip_first_addr=True)
                if len(nums) >= 3 and 1.0 <= nums[0] <= 60.0 and 60.0 <= nums[1] <= 180.0:
                    n_rep, bend, twist = int(round(nums[0])), nums[1], nums[2]
                    for _ in range(max(1, min(n_rep, 80))):
                        self._place_one(bend, twist, 3.80)
                elif len(nums) >= 2:
                    bend, twist = nums[0], nums[1]
                    length = nums[2] if (len(nums) >= 3 and 2.8 <= nums[2] <= 4.5) else 3.80
                    self._place_one(bend, twist, length)
        return self

    def refine_contacts(self, contacts, max_iter: int = 45, w_reg: float = 0.5) -> "N2CChain":
        """Optimize ONLY internal (bend, twist) angles via L-BFGS-B to satisfy long-range C-alpha contacts.
        Preserves exact bond lengths (3.80 A); ZERO Cartesian waypoints, ZERO coordinate resets!
        Accepts either a semicolon string ("A/10 A/65 7.5; A/14 A/61 6.0") or list of (i, j, d) tuples.
        """
        from scipy.optimize import minimize
        L = len(self._pts)
        if L < 6 or not contacts:
            return self
        pairs_list, dists_list = [], []
        if isinstance(contacts, str):
            for seg in contacts.split(";"):
                ps = seg.strip().split()
                if len(ps) < 3:
                    continue
                try:
                    i = int(ps[0][2:]) - 1 if ps[0].startswith("A/") else int(ps[0]) - 1
                    j = int(ps[1][2:]) - 1 if ps[1].startswith("A/") else int(ps[1]) - 1
                    d = float(ps[2])
                    if 0 <= i < L and 0 <= j < L and abs(i - j) >= 4 and 3.0 <= d <= 40.0:
                        pairs_list.append((i, j))
                        dists_list.append(d)
                except ValueError:
                    continue
        else:
            for item in contacts:
                if len(item) >= 3:
                    i, j, d = int(item[0]), int(item[1]), float(item[2])
                    if 0 <= i < L and 0 <= j < L and abs(i - j) >= 4 and 3.0 <= d <= 40.0:
                        pairs_list.append((i, j))
                        dists_list.append(d)
        if len(pairs_list) < 3:
            return self

        ic = extract_internal_coords(self.coords())
        b0 = ic["bends"].copy()
        t0 = ic["twists"].copy()
        lens = ic["lengths"].copy()
        M = len(b0)
        pairs = np.asarray(pairs_list, dtype=np.int64)
        d_tgt = np.asarray(dists_list, dtype=np.float64)

        def _obj(x):
            val, grad, _ = _nerf_loss_and_grad(
                x[:M], x[M:], lens, ic["b01"], ic["b12"], ic["bend1"],
                pairs, d_tgt, b0, t0, w_reg=w_reg,
            )
            return val, grad

        x0 = np.concatenate([b0, t0]).astype(np.float64)
        bounds = [(55.0, 170.0)] * M + [(None, None)] * M
        res = minimize(_obj, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": int(max_iter)})
        _, _, new_pts = _nerf_loss_and_grad(
            res.x[:M], res.x[M:], lens, ic["b01"], ic["b12"], ic["bend1"],
            pairs, d_tgt, b0, t0, w_reg=w_reg,
        )
        self._pts = [new_pts[k].copy() for k in range(L)]
        return self

    def coords(self, target_L: int = None) -> np.ndarray:
        arr = np.asarray(self._pts, dtype=np.float32)
        if target_L is not None:
            if len(arr) > target_L:
                arr = arr[:target_L]
            elif len(arr) < target_L:
                # Pad cleanly with gentle 3.80 A continuation only if short
                while len(self._pts) < target_L:
                    self._place_one(115.0, -160.0, 3.80)
                arr = np.asarray(self._pts[:target_L], dtype=np.float32)
        return arr


def seed(b01: float = 3.80, b12: float = 3.80, bend1: float = 110.0) -> N2CChain:
    return N2CChain(b01=b01, b12=b12, bend1=bend1)


def _nerf_loss_and_grad(
    bends: np.ndarray,
    twists: np.ndarray,
    lengths: np.ndarray,
    b01: float,
    b12: float,
    bend1: float,
    pairs: np.ndarray,
    d_tgt: np.ndarray,
    bends0: np.ndarray,
    twists0: np.ndarray,
    w_reg: float = 0.5,
):
    """Exact differentiable NeRF forward + analytical reverse-mode gradient in pure NumPy."""
    M = len(bends)
    L = M + 3
    pts = np.zeros((L, 3), dtype=np.float64)
    pts[1] = [b01, 0.0, 0.0]
    th1 = math.radians(bend1)
    pts[2] = [b01 - b12 * math.cos(th1), b12 * math.sin(th1), 0.0]

    v0s = np.zeros((M, 3), dtype=np.float64)
    e1s = np.zeros((M, 3), dtype=np.float64)
    e2s = np.zeros((M, 3), dtype=np.float64)
    e3s = np.zeros((M, 3), dtype=np.float64)
    n1s = np.zeros(M, dtype=np.float64)
    n3s = np.zeros(M, dtype=np.float64)

    deg2rad = math.pi / 180.0
    ths = bends * deg2rad
    phs = twists * deg2rad
    cth, sth = np.cos(ths), np.sin(ths)
    cph, sph = np.cos(phs), np.sin(phs)

    for k in range(M):
        p0, p1, p2 = pts[k], pts[k + 1], pts[k + 2]
        u1 = p2 - p1
        n1 = float(np.linalg.norm(u1)) + 1e-12
        e1 = u1 / n1
        v0 = p1 - p0
        c3 = np.cross(v0, e1)
        n3 = float(np.linalg.norm(c3)) + 1e-12
        e3 = c3 / n3
        e2 = np.cross(e3, e1)
        v0s[k], e1s[k], e2s[k], e3s[k] = v0, e1, e2, e3
        n1s[k], n3s[k] = n1, n3
        d_hat = -cth[k] * e1 + sth[k] * (cph[k] * e2 + sph[k] * e3)
        pts[k + 3] = p2 + lengths[k] * d_hat

    ii = pairs[:, 0]
    jj = pairs[:, 1]
    diff = pts[ii] - pts[jj]
    dist = np.sqrt(np.sum(diff * diff, axis=1) + 1e-8)
    err = dist - d_tgt
    loss_d = float(np.mean(err * err))

    g_pts = np.zeros_like(pts)
    fac = (2.0 / max(1, len(pairs))) * (err / dist)[:, None] * diff
    np.add.at(g_pts, ii, fac)
    np.add.at(g_pts, jj, -fac)

    db0 = (bends - bends0) * deg2rad
    dt_raw = (twists - twists0) * deg2rad
    dt0 = np.arctan2(np.sin(dt_raw), np.cos(dt_raw))
    loss_reg = w_reg * float(np.mean(db0 * db0 + dt0 * dt0))

    g_th = np.zeros(M, dtype=np.float64)
    g_ph = np.zeros(M, dtype=np.float64)
    for k in range(M - 1, -1, -1):
        gp = g_pts[k + 3]
        g_pts[k + 2] += gp
        gd = lengths[k] * gp
        e1, e2, e3 = e1s[k], e2s[k], e3s[k]
        g_th[k] = float(np.dot(gd, sth[k] * e1 + cth[k] * (cph[k] * e2 + sph[k] * e3)))
        g_ph[k] = float(np.dot(gd, sth[k] * (-sph[k] * e2 + cph[k] * e3)))

        ge1 = -cth[k] * gd
        ge2 = (sth[k] * cph[k]) * gd
        ge3 = (sth[k] * sph[k]) * gd

        ge3 += np.cross(e1, ge2)
        ge1 += np.cross(ge2, e3)

        gc3 = (ge3 - float(np.dot(ge3, e3)) * e3) / n3s[k]
        gv0 = np.cross(e1, gc3)
        ge1 += np.cross(gc3, v0s[k])

        gu1 = (ge1 - float(np.dot(ge1, e1)) * e1) / n1s[k]
        g_pts[k + 2] += gu1
        g_pts[k + 1] -= gu1
        g_pts[k + 1] += gv0
        g_pts[k] -= gv0

    g_bends = (g_th + w_reg * 2.0 * db0 / max(1, M)) * deg2rad
    g_twists = (g_ph + w_reg * 2.0 * dt0 / max(1, M)) * deg2rad
    return loss_d + loss_reg, np.concatenate([g_bends, g_twists]), pts


# ---- coarse-to-fine (lever #9b): absolute anchors every few residues + fine N->C angles ----------------------------
def _rigid(P: np.ndarray, Q: np.ndarray):
    """R, t with R @ P_i + t ~= Q_i (proper rotation)."""
    pc, qc = P.mean(0), Q.mean(0)
    H = (P - pc).T @ (Q - qc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, qc - R @ pc


def parse_coarse(coarse: str):
    """'A/1 x y z; A/7 x y z; ...' -> (idx0 array, Nx3 array). Malformed items are skipped; duplicates keep the first."""
    idx, pts, seen = [], [], set()
    for part in coarse.split(";"):
        ps = part.strip().split()
        if len(ps) < 4 or not ps[0].startswith("A/"):
            continue
        try:
            k = int(ps[0][2:]) - 1
            xyz = [float(v) for v in ps[1:4]]
        except ValueError:
            continue
        if k >= 0 and k not in seen:
            seen.add(k); idx.append(k); pts.append(xyz)
    o = np.argsort(idx)
    return np.asarray(idx, int)[o], np.asarray(pts, np.float64).reshape(-1, 3)[o]


def coarse_fine(coarse: str, fine: np.ndarray, window: int = None) -> np.ndarray:
    """Snap a fine N->C chain onto absolute coarse anchors. Each anchor k gets a rigid transform fitted on anchors
    k-1..k+1 (fine positions -> anchor positions); residues between two anchors blend the two transforms linearly.
    Errors in the fine angles therefore stay local to their segment instead of rotating the rest of the chain."""
    X = np.asarray(fine, np.float64)
    L = len(X)
    idx, P = parse_coarse(coarse)
    keep = idx < L
    idx, P = idx[keep], P[keep]
    if len(idx) < 3:
        return X.astype(np.float32)
    m = len(idx)
    if window is None:
        import os
        window = int(os.environ.get("N2C_C2F_WINDOW", "1"))
    T = []
    for k in range(m):
        lo, hi = max(0, k - window), min(m, k + window + 1)
        if hi - lo < 3:
            lo, hi = (0, 3) if k == 0 else (m - 3, m)
        T.append(_rigid(X[idx[lo:hi]], P[lo:hi]))
    out = np.empty_like(X)
    for i in range(L):
        if i <= idx[0]:
            R, t = T[0]; out[i] = R @ X[i] + t
        elif i >= idx[-1]:
            R, t = T[-1]; out[i] = R @ X[i] + t
        else:
            k = int(np.searchsorted(idx, i, side="right") - 1)
            w = (i - idx[k]) / max(1, idx[k + 1] - idx[k])
            (R0, t0), (R1, t1) = T[k], T[k + 1]
            out[i] = (1 - w) * (R0 @ X[i] + t0) + w * (R1 @ X[i] + t1)
    return out.astype(np.float32)


def coarse_string(ca: np.ndarray, every: int = 6) -> str:
    """Anchor string for residues 1, 1+every, ..., and L (integer Angstrom, frame of `ca`)."""
    L = len(ca)
    ks = list(range(0, L, every))
    if ks[-1] != L - 1:
        ks.append(L - 1)
    return ";".join(f" A/{k + 1} {ca[k, 0]:.0f} {ca[k, 1]:.0f} {ca[k, 2]:.0f}" for k in ks)
