"""Closed-loop motif compiler upgrade + verification on all 167 dev_val proteins."""
import os
import json, math, sys, time
from pathlib import Path
import numpy as np
from safetensors.torch import load_file
from transformers import AutoTokenizer

import n2c_kit, fold_kit
from standalone_contract import run_standalone_fold
from n2c_compiler import _q, _wrap_deg, _circ_mean_deg, eval_ops, emit_python_code

PROJ = Path(__file__).resolve().parent.parent
CACHE = Path(os.environ.get("RFRL_ESMC_CACHE", "esmc_cache"))


def compile_closed_loop_motif(
    ca: np.ndarray,
    angle_q: float = 1.0,
    tm_thresh: float = 0.96,
    min_motif_len: int = 4,
) -> dict:
    """Sequential closed-loop motif compiler:
    Detects helix/strand spans; whenever a motif span [s, e) is emitted, subsequent single
    steps are computed IN CLOSED LOOP against the already-constructed prefix so exit-turn
    residues automatically absorb any small helix/strand drift!
    Only accepts a motif span if the full closed-loop trace keeps TM(exec, src) >= tm_thresh.
    """
    ic = n2c_kit.extract_internal_coords(ca)
    L = ic["L"]
    bends, twists = ic["bends"], ic["twists"]
    src_ca = np.asarray(ca, dtype=np.float32)
    b01, b12, bend1 = 3.80, 3.80, _q(ic["bend1"], angle_q)

    # Align source trace onto canonical seed frame once
    X_gt = np.asarray(ca, dtype=np.float64)
    ch0 = n2c_kit.N2CChain(b01, b12, bend1)
    P0 = X_gt[:3] - X_gt[:3].mean(0)
    Q0 = np.asarray(ch0._pts[:3]) - np.asarray(ch0._pts[:3]).mean(0)
    U, _, Vt = np.linalg.svd(P0.T @ Q0)
    R = U @ np.diag([1.0, 1.0, 1.0 if np.linalg.det(Vt.T @ U.T) >= 0 else -1.0]) @ Vt
    X_aln = (X_gt - X_gt[:3].mean(0)) @ R + np.asarray(ch0._pts[:3]).mean(0)

    # Candidate H/E spans from local geometry
    labels = []
    for k in range(L - 3):
        b, t = bends[k], twists[k]
        if 80.0 <= b <= 105.0 and 20.0 <= t <= 82.0:
            labels.append("H")
        elif 105.0 <= b <= 152.0 and abs(t) >= 120.0:
            labels.append("E")
        else:
            labels.append("S")

    spans = []
    i = 0
    while i < len(labels):
        if labels[i] in ("H", "E"):
            j = i
            while j < len(labels) and labels[j] == labels[i]:
                j += 1
            if j - i >= min_motif_len:
                spans.append((labels[i], i, j))
            i = j
        else:
            i += 1

    def build_closed_loop(acc_dict):
        ch = n2c_kit.N2CChain(b01, b12, bend1)
        ops = []
        k = 0
        while k < L - 3:
            if k in acc_dict:
                kind, s, e, bm, tm = acc_dict[k]
                n = e - s
                if kind == "H":
                    ch.helix(n, bm, tm, 3.80)
                else:
                    ch.strand(n, bm, tm, 3.80)
                ops.append((kind, s + 4, e + 3, n, bm, tm, 3.80))
                k = e
            else:
                i_res = k + 3
                e1, e2, e3 = n2c_kit._local_frame(ch._pts[-3], ch._pts[-2], ch._pts[-1])
                dv = X_aln[i_res] - ch._pts[-1]
                bi_raw = float(np.linalg.norm(dv))
                d_hat = dv / max(bi_raw, 1e-12)
                th = math.degrees(math.acos(float(np.clip(-np.dot(d_hat, e1), -1.0, 1.0))))
                ph = math.degrees(math.atan2(float(np.dot(d_hat, e3)), float(np.dot(d_hat, e2))))
                th_q = float(np.clip(_q(th, angle_q), 30.0, 175.0))
                ph_q = _wrap_deg(_q(ph, angle_q))
                ch._place_one(th_q, ph_q, 3.80)
                ops.append(("S", k + 4, th_q, ph_q, 3.80))
                k += 1
        return {"L": L, "b01": b01, "b12": b12, "bend1": bend1, "ops": ops}, ch.coords(L)

    accepted = {}
    # Greedily accept longest spans first, testing full span then trimmed ends!
    spans.sort(key=lambda x: -(x[2] - x[1]))
    cur_prog, _ = build_closed_loop(accepted)
    for kind, s, e in spans:
        cands = [(s, e)]
        if e - s >= min_motif_len + 2:
            cands.append((s + 1, e - 1))
        if e - s >= min_motif_len + 1:
            cands.append((s, e - 1))
        for cs, ce in cands:
            bm = _q(float(np.mean(bends[cs:ce])), angle_q)
            tm = _wrap_deg(_q(_circ_mean_deg(twists[cs:ce]), angle_q))
            trial_acc = dict(accepted)
            trial_acc[cs] = (kind, cs, ce, bm, tm)
            trial_prog, coords = build_closed_loop(trial_acc)
            tm_vs_src = float(fold_kit.compute_tm_score(coords, src_ca, allow_mirror=False))
            if tm_vs_src >= tm_thresh:
                accepted = trial_acc
                cur_prog = trial_prog
                break
    return cur_prog


if __name__ == "__main__":
    dev_rows = [json.loads(l) for l in open(PROJ / "data/clean_splits/dev_val.jsonl")]
    rf_native = load_file(str(CACHE / "dev_val_rf95k_native.safetensors"))
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")

    # Verify standalone_contract.py executes n2c_kit cleanly!
    ca0 = rf_native[dev_rows[0]["id"]].float().numpy().astype(np.float32)
    if ca0.ndim == 3: ca0 = ca0[0]
    p0 = compile_closed_loop_motif(ca0, angle_q=1.0, tm_thresh=0.96)
    c0 = emit_python_code(p0, style="compact", angle_q=1.0)
    sres = run_standalone_fold(c0, dev_rows[0]["sequence"])
    print(f"Standalone sandbox check: status={sres['status']}, shape={sres['coords'].shape if sres['status']=='ok' else sres.get('error')}")

    for tau in [0.98, 0.96, 0.93]:
        r_src, r_gt, r_ld, tok_e, tok_c, covs, n_motifs = [], [], [], [], [], [], []
        by_len = {"<80": [], "80-130": [], "130-200": [], ">=200": []}
        for r in dev_rows:
            pid = r["id"]; ca_gt = np.load(r["npz_path"])["ca"].astype(np.float32)
            ca_rf = rf_native[pid].float().numpy().astype(np.float32)
            if ca_rf.ndim == 3: ca_rf = ca_rf[0]
            L = len(ca_gt)
            pm = compile_closed_loop_motif(ca_rf, angle_q=1.0, tm_thresh=tau)
            cm = eval_ops(pm)
            ts = float(fold_kit.compute_tm_score(cm, ca_rf, allow_mirror=False))
            tg = float(fold_kit.compute_tm_score(cm, ca_gt, allow_mirror=False))
            lg = float(fold_kit.compute_lddt(cm, ca_gt))
            n_in = sum(op[3] for op in pm["ops"] if op[0] in ("H", "E"))
            nm = sum(1 for op in pm["ops"] if op[0] in ("H", "E"))
            te = len(tok.encode(emit_python_code(pm, "explicit", 1.0), add_special_tokens=False))
            tc = len(tok.encode(emit_python_code(pm, "compact", 1.0), add_special_tokens=False))
            r_src.append(ts); r_gt.append(tg); r_ld.append(lg); tok_e.append(te); tok_c.append(tc)
            covs.append(n_in / max(1, L - 3)); n_motifs.append(nm)
            bkt = "<80" if L < 80 else ("80-130" if L < 130 else ("130-200" if L < 200 else ">=200"))
            by_len[bkt].append((ts, tg, lg, te, tc, n_in / max(1, L - 3)))
        print(f"\n[CLOSED-LOOP MOTIF tau={tau:.2f}] rf_src_TM={np.mean(r_src):.4f} | rf->gt_TM={np.mean(r_gt):.4f} (lDDT={np.mean(r_ld):.4f}) | motif_cov={100*np.mean(covs):.1f}% ({np.mean(n_motifs):.1f} motifs/p) | tok_exp={np.mean(tok_e):.0f} | tok_cmp={np.mean(tok_c):.0f}")
        for bkt, arr in by_len.items():
            a = np.asarray(arr)
            print(f"    L {bkt:7s} (n={len(arr):2d}): src_TM={a[:,0].mean():.4f} | gt_TM={a[:,1].mean():.4f} | lDDT={a[:,2].mean():.4f} | tok_exp={a[:,3].mean():.0f} | tok_cmp={a[:,4].mean():.0f} | cov={100*a[:,5].mean():.1f}%")
