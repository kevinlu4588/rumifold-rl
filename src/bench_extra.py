"""Recension FoldingBench scoring (same formulas as ~/rumirl-code/src/eval_recension_foldingbench.py):
Score = (TM + lDDT + rmsd_score)/3, rmsd_score = max(0, 1 - RMSD(pred,true)/RMSD(straight_strand,true)), mirror-allowed."""
import numpy as np
import fold_kit


def _kabsch_rmsd(P, Q):
    r = []
    for M in (P, P * np.array([-1.0, 1.0, 1.0], np.float32)):
        A = fold_kit._kabsch_align(M, Q); r.append(float(np.sqrt(np.mean(np.sum((A - Q) ** 2, -1)))))
    return min(r)


def _strand(L):
    return np.stack([np.arange(L, dtype=np.float32) * 3.3, np.zeros(L, np.float32),
                     np.where(np.arange(L) % 2 == 0, 0.9, -0.9).astype(np.float32)], -1)


def fb_score(P, T, tm, lddt):
    P = np.asarray(P, np.float32); T = np.asarray(T, np.float32)
    rs = max(0.0, 1.0 - _kabsch_rmsd(P, T) / max(_kabsch_rmsd(_strand(len(T)), T), 1e-4))
    return rs, (tm + lddt + rs) / 3.0
