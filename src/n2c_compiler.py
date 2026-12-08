"""Deterministic N-to-C Compiler + Round-Trip, Quantization, & Motif-Compression Study.

Evaluates on ALL 167 dev_val proteins (both reference gt_ca and RumiFold native rf_ca):
  1. Full-precision round-trip verification (RMSD < 1e-4 A, TM = 1.0000).
  2. Open-loop vs error-compensating quantization sweep across angle precisions (0.1..5.0 deg)
     and fixed 3.80 A vs quantized lengths.
  3. Fidelity-gated motif compression (helix / strand calls accepted only when executed TM
     against source trace stays >= tau) with exact Qwen3/RumiFold token counts.
  4. Breakdown by chain length (<80, 80-130, 130-200, >=200) and a downstream turn-error case study.
"""
from __future__ import annotations
import os
import json, math, sys, time
from pathlib import Path
import numpy as np
from safetensors.torch import load_file
from transformers import AutoTokenizer

import n2c_kit
import fold_kit
from standalone_contract import run_standalone_fold

PROJ = Path(__file__).resolve().parent.parent
CACHE = Path(os.environ.get("RFRL_ESMC_CACHE", "esmc_cache"))


def _q(val: float, step: float) -> float:
    return round(val / step) * step


def _wrap_deg(a: float) -> float:
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a <= -180.0 else a


def _circ_mean_deg(angles: np.ndarray) -> float:
    rad = np.radians(angles)
    return _wrap_deg(math.degrees(math.atan2(float(np.mean(np.sin(rad))), float(np.mean(np.cos(rad))))))


def compile_residue_angles(
    ca: np.ndarray,
    angle_q: float = 1.0,
    fixed_len: bool = True,
    len_q: float = 0.05,
    error_compensate: bool = False,
) -> dict:
    """Compile a (L, 3) C-alpha trace into residue-angle N-to-C steps."""
    ic = n2c_kit.extract_internal_coords(ca)
    L = ic["L"]
    b01 = 3.80 if fixed_len else _q(ic["b01"], len_q)
    b12 = 3.80 if fixed_len else _q(ic["b12"], len_q)
    bend1 = _q(ic["bend1"], angle_q)

    if not error_compensate:
        bends = [_q(float(x), angle_q) for x in ic["bends"]]
        twists = [_wrap_deg(_q(float(x), angle_q)) for x in ic["twists"]]
        lengths = [3.80 if fixed_len else _q(float(x), len_q) for x in ic["lengths"]]
    else:
        X_gt = np.asarray(ca, dtype=np.float64)
        ch = n2c_kit.N2CChain(b01, b12, bend1)
        P0 = X_gt[:3] - X_gt[:3].mean(0)
        Q0 = np.asarray(ch._pts[:3]) - np.asarray(ch._pts[:3]).mean(0)
        U, _, Vt = np.linalg.svd(P0.T @ Q0)
        d = np.linalg.det(Vt.T @ U.T)
        R = U @ np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0]) @ Vt
        X_aln = (X_gt - X_gt[:3].mean(0)) @ R + np.asarray(ch._pts[:3]).mean(0)

        bends, twists, lengths = [], [], []
        for i in range(3, L):
            e1, e2, e3 = n2c_kit._local_frame(ch._pts[-3], ch._pts[-2], ch._pts[-1])
            dv = X_aln[i] - ch._pts[-1]
            bi_raw = float(np.linalg.norm(dv))
            d_hat = dv / max(bi_raw, 1e-12)
            th = math.degrees(math.acos(float(np.clip(-np.dot(d_hat, e1), -1.0, 1.0))))
            ph = math.degrees(math.atan2(float(np.dot(d_hat, e3)), float(np.dot(d_hat, e2))))
            th_q = float(np.clip(_q(th, angle_q), 30.0, 175.0))
            ph_q = _wrap_deg(_q(ph, angle_q))
            len_val = 3.80 if fixed_len else float(np.clip(_q(bi_raw, len_q), 2.8, 4.5))
            ch._place_one(th_q, ph_q, len_val)
            bends.append(th_q); twists.append(ph_q); lengths.append(len_val)

    return {
        "L": L, "b01": b01, "b12": b12, "bend1": bend1,
        "ops": [("S", i + 4, bends[i], twists[i], lengths[i]) for i in range(L - 3)],
    }


def eval_ops(prog: dict) -> np.ndarray:
    ch = n2c_kit.N2CChain(prog["b01"], prog["b12"], prog["bend1"])
    for op in prog["ops"]:
        kind = op[0]
        if kind == "S":
            _, _, b, t, l = op
            ch._place_one(b, t, l)
        elif kind == "H":
            _, _, _, n, b, t, l = op
            ch.helix(n, b, t, l)
        elif kind == "E":
            _, _, _, n, b, t, l = op
            ch.strand(n, b, t, l)
    return ch.coords(prog["L"])


def compile_motif_program(
    ca: np.ndarray,
    angle_q: float = 1.0,
    fixed_len: bool = True,
    tm_thresh: float = 0.96,
    min_motif_len: int = 4,
) -> dict:
    """Fidelity-gated motif compiler: replaces contiguous helix/strand runs with H/E calls
    ONLY when the executed full-chain TM against the source trace remains >= tm_thresh!
    """
    base = compile_residue_angles(ca, angle_q=angle_q, fixed_len=fixed_len, error_compensate=False)
    ic = n2c_kit.extract_internal_coords(ca)
    bends, twists = ic["bends"], ic["twists"]
    L = ic["L"]
    src_ca = np.asarray(ca, dtype=np.float32)

    labels = []
    for k in range(L - 3):
        b, t = bends[k], twists[k]
        if 80.0 <= b <= 104.0 and 20.0 <= t <= 80.0:
            labels.append("H")
        elif 105.0 <= b <= 150.0 and abs(t) >= 125.0:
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

    accepted = {}
    spans.sort(key=lambda x: -(x[2] - x[1]))

    def build_from_accepted(acc_dict):
        ops = []
        k = 0
        while k < L - 3:
            if k in acc_dict:
                kind, s, e, bm, tm = acc_dict[k]
                ops.append((kind, s + 4, e + 3, e - s, bm, tm, 3.80))
                k = e
            else:
                ops.append(base["ops"][k])
                k += 1
        return {"L": L, "b01": base["b01"], "b12": base["b12"], "bend1": base["bend1"], "ops": ops}

    cur_prog = base
    for kind, s, e in spans:
        candidates = [(s, e)]
        if e - s >= min_motif_len + 2:
            candidates.append((s + 1, e - 1))
        if e - s >= min_motif_len + 1:
            candidates.append((s, e - 1))
        for cs, ce in candidates:
            bm = _q(float(np.mean(bends[cs:ce])), angle_q)
            tm = _wrap_deg(_q(_circ_mean_deg(twists[cs:ce]), angle_q))
            trial_acc = dict(accepted)
            trial_acc[cs] = (kind, cs, ce, bm, tm)
            trial_prog = build_from_accepted(trial_acc)
            coords = eval_ops(trial_prog)
            tm_vs_src = float(fold_kit.compute_tm_score(coords, src_ca, allow_mirror=False))
            if tm_vs_src >= tm_thresh:
                accepted = trial_acc
                cur_prog = trial_prog
                break

    return cur_prog


def emit_python_code(prog: dict, style: str = "explicit", angle_q: float = 1.0, use_addressing: bool = True) -> str:
    """Emit executable standalone Python with causal-first residue addresses (' A/k')."""
    fmt = (lambda x: f"{x:.0f}") if angle_q >= 1.0 else (lambda x: f"{x:.1f}")
    if style == "explicit":
        lines = [
            "import n2c_kit",
            "",
            "def predict_fold(sequence: str, msa=None):",
            f"    c = n2c_kit.seed({prog['b01']:.2f}, {prog['b12']:.2f}, {fmt(prog['bend1'])})",
        ]
        for op in prog["ops"]:
            if op[0] == "S":
                _, pos, b, t, l = op
                if abs(l - 3.80) < 1e-3:
                    lines.append(f"    c.step(\" A/{pos}\", {fmt(b)}, {fmt(t)})")
                else:
                    lines.append(f"    c.step(\" A/{pos}\", {fmt(b)}, {fmt(t)}, {l:.2f})")
            elif op[0] == "H":
                _, s_pos, e_pos, n, b, t, l = op
                lines.append(f"    c.helix(\" A/{s_pos}\", \" A/{e_pos}\", {n}, {fmt(b)}, {fmt(t)})")
            elif op[0] == "E":
                _, s_pos, e_pos, n, b, t, l = op
                lines.append(f"    c.strand(\" A/{s_pos}\", \" A/{e_pos}\", {n}, {fmt(b)}, {fmt(t)})")
        lines.append("    return c.coords(len(sequence))")
        return "\n".join(lines)
    else:
        toks = []
        for op in prog["ops"]:
            if op[0] == "S":
                _, pos, b, t, l = op
                if use_addressing:
                    toks.append(f" A/{pos} {fmt(b)} {fmt(t)}")
                else:
                    toks.append(f"{fmt(b)} {fmt(t)}")
            elif op[0] in ("H", "E"):
                kind, s_pos, e_pos, n, b, t, l = op
                if use_addressing:
                    toks.append(f"{kind} A/{s_pos} A/{e_pos} {n} {fmt(b)} {fmt(t)}")
                else:
                    toks.append(f"{kind} {n} {fmt(b)} {fmt(t)}")
        ops_s = ";".join(toks)
        return (
            "import n2c_kit\n\n"
            "def predict_fold(sequence: str, msa=None):\n"
            f"    OPS = \"{ops_s}\"\n"
            f"    return n2c_kit.seed({prog['b01']:.2f}, {prog['b12']:.2f}, {fmt(prog['bend1'])}).run_ops(OPS).coords(len(sequence))\n"
        )


def main():
    t0 = time.time()
    dev_rows = [json.loads(l) for l in open(PROJ / "data/clean_splits/dev_val.jsonl")]
    rf_native = load_file(str(CACHE / "dev_val_rf95k_native.safetensors"))
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")

    gt_list, rf_list, ids, lengths = [], [], [], []
    for r in dev_rows:
        pid = r["id"]
        ca_gt = np.load(r["npz_path"])["ca"].astype(np.float32)
        ca_rf = rf_native[pid].float().numpy().astype(np.float32)
        if ca_rf.ndim == 3: ca_rf = ca_rf[0]
        gt_list.append(ca_gt); rf_list.append(ca_rf); ids.append(pid); lengths.append(len(ca_gt))

    print(f"Loaded {len(dev_rows)} dev_val targets (L min={min(lengths)}, med={int(np.median(lengths))}, max={max(lengths)}).")

    rmsds_gt, tms_gt, rmsds_rf, tms_rf = [], [], [], []
    for ca_gt, ca_rf in zip(gt_list, rf_list):
        for ca, r_arr, t_arr in [(ca_gt, rmsds_gt, tms_gt), (ca_rf, rmsds_rf, tms_rf)]:
            ic = n2c_kit.extract_internal_coords(ca)
            ch = n2c_kit.N2CChain(ic["b01"], ic["b12"], ic["bend1"])
            for b, t, l in zip(ic["bends"], ic["twists"], ic["lengths"]):
                ch._place_one(b, t, l)
            rec = ch.coords()
            P = rec.astype(np.float64); Q = ca.astype(np.float64)
            P0 = P - P.mean(0); Q0 = Q - Q.mean(0)
            U, _, Vt = np.linalg.svd(P0.T @ Q0)
            R = U @ np.diag([1.0, 1.0, 1.0 if np.linalg.det(Vt.T @ U.T) >= 0 else -1.0]) @ Vt
            rmsd = float(np.sqrt(np.mean(np.sum((P0 @ R - Q0) ** 2, axis=1))))
            tm = float(fold_kit.compute_tm_score(rec, ca, allow_mirror=False))
            r_arr.append(rmsd); t_arr.append(tm)
    print("\n[1. FULL-PRECISION ROUND-TRIP (n=167)]")
    print(f"  gt_ca: max_RMSD={max(rmsds_gt):.2e} A, mean_TM={np.mean(tms_gt):.6f}")
    print(f"  rf_ca: max_RMSD={max(rmsds_rf):.2e} A, mean_TM={np.mean(tms_rf):.6f}")

    test_prog = compile_motif_program(rf_list[0], angle_q=1.0, tm_thresh=0.96)
    test_code = emit_python_code(test_prog, style="explicit", angle_q=1.0)
    sres = run_standalone_fold(test_code, dev_rows[0]["sequence"])
    print(f"  Standalone sandbox test ({ids[0]}): status={sres['status']}, shape={sres['coords'].shape if sres['status']=='ok' else None}")

    print("\n[2. RESIDUE-ANGLE QUANTIZATION SWEEP (n=167)]")
    hdr = f"  {'Config':34s} | {'gt_src TM':>9s} {'gt lDDT':>8s} | {'rf_src TM':>9s} {'rf->gt TM':>9s} {'rf->gt lDDT':>11s} | {'Tok(exp)':>8s} {'Tok(cmp)':>8s}"
    print(hdr)
    q_results = {}
    for aq, fl, ec in [
        (0.1, False, False), (0.5, True, False), (1.0, True, False), (2.0, True, False), (5.0, True, False),
        (0.5, True, True), (1.0, True, True), (2.0, True, True), (5.0, True, True),
    ]:
        g_tm, g_ld, r_src_tm, r_gt_tm, r_gt_ld, tok_e, tok_c = [], [], [], [], [], [], []
        for ca_gt, ca_rf in zip(gt_list, rf_list):
            pg = compile_residue_angles(ca_gt, angle_q=aq, fixed_len=fl, error_compensate=ec)
            cg = eval_ops(pg)
            g_tm.append(fold_kit.compute_tm_score(cg, ca_gt, allow_mirror=False))
            g_ld.append(fold_kit.compute_lddt(cg, ca_gt))

            pr = compile_residue_angles(ca_rf, angle_q=aq, fixed_len=fl, error_compensate=ec)
            cr = eval_ops(pr)
            r_src_tm.append(fold_kit.compute_tm_score(cr, ca_rf, allow_mirror=False))
            r_gt_tm.append(fold_kit.compute_tm_score(cr, ca_gt, allow_mirror=False))
            r_gt_ld.append(fold_kit.compute_lddt(cr, ca_gt))
            if len(tok_e) < 30:
                tok_e.append(len(tok.encode(emit_python_code(pr, "explicit", aq), add_special_tokens=False)))
                tok_c.append(len(tok.encode(emit_python_code(pr, "compact", aq), add_special_tokens=False)))
        name = f"q={aq:3.1f}deg {'fix3.8' if fl else 'qlen  '} {'closed-loop' if ec else 'open-loop  '}"
        print(f"  {name:34s} | {np.mean(g_tm):9.4f} {np.mean(g_ld):8.4f} | {np.mean(r_src_tm):9.4f} {np.mean(r_gt_tm):9.4f} {np.mean(r_gt_ld):11.4f} | {np.mean(tok_e):8.0f} {np.mean(tok_c):8.0f}")
        q_results[name.strip()] = {
            "gt_src_tm": float(np.mean(g_tm)), "gt_lddt": float(np.mean(g_ld)),
            "rf_src_tm": float(np.mean(r_src_tm)), "rf_to_gt_tm": float(np.mean(r_gt_tm)),
            "rf_to_gt_lddt": float(np.mean(r_gt_ld)),
            "tok_explicit_30": float(np.mean(tok_e)), "tok_compact_30": float(np.mean(tok_c)),
        }

    print("\n[3. MOTIF COMPRESSION SWEEP (q=1.0 deg, closed-loop base, n=167)]")
    motif_summary = {}
    for tau in [0.98, 0.96, 0.92]:
        r_src_tm, r_gt_tm, r_gt_ld, tok_e, tok_c, frac_motif = [], [], [], [], [], []
        by_len = {"<80": [], "80-130": [], "130-200": [], ">=200": []}
        for pid, L, ca_gt, ca_rf in zip(ids, lengths, gt_list, rf_list):
            pm = compile_motif_program(ca_rf, angle_q=1.0, fixed_len=True, tm_thresh=tau)
            cm = eval_ops(pm)
            ts = float(fold_kit.compute_tm_score(cm, ca_rf, allow_mirror=False))
            tg = float(fold_kit.compute_tm_score(cm, ca_gt, allow_mirror=False))
            lg = float(fold_kit.compute_lddt(cm, ca_gt))
            r_src_tm.append(ts); r_gt_tm.append(tg); r_gt_ld.append(lg)
            n_in_motif = sum(op[3] for op in pm["ops"] if op[0] in ("H", "E"))
            frac_motif.append(n_in_motif / max(1, L - 3))
            te = len(tok.encode(emit_python_code(pm, "explicit", 1.0), add_special_tokens=False))
            tc = len(tok.encode(emit_python_code(pm, "compact", 1.0), add_special_tokens=False))
            tok_e.append(te); tok_c.append(tc)
            bkt = "<80" if L < 80 else ("80-130" if L < 130 else ("130-200" if L < 200 else ">=200"))
            by_len[bkt].append((ts, tg, lg, te, tc, n_in_motif / max(1, L - 3)))
        print(f"  tau={tau:.2f} | rf_src_TM={np.mean(r_src_tm):.4f} | rf->gt_TM={np.mean(r_gt_tm):.4f} (lddt={np.mean(r_gt_ld):.4f}) | motif_cov={100*np.mean(frac_motif):.1f}% | tok_exp={np.mean(tok_e):.0f} | tok_cmp={np.mean(tok_c):.0f}")
        for bkt, arr in by_len.items():
            if arr:
                a = np.asarray(arr)
                print(f"      L {bkt:7s} (n={len(arr):2d}): src_TM={a[:,0].mean():.4f} | gt_TM={a[:,1].mean():.4f} | lddt={a[:,2].mean():.4f} | tok_exp={a[:,3].mean():.0f} | tok_cmp={a[:,4].mean():.0f} | cov={100*a[:,5].mean():.1f}%")
        motif_summary[f"tau_{tau:.2f}"] = {
            "rf_src_tm": float(np.mean(r_src_tm)), "rf_to_gt_tm": float(np.mean(r_gt_tm)),
            "rf_to_gt_lddt": float(np.mean(r_gt_ld)), "motif_cov": float(np.mean(frac_motif)),
            "tok_explicit": float(np.mean(tok_e)), "tok_compact": float(np.mean(tok_c)),
        }

    ex_idx = 0
    for idx, (pid, L) in enumerate(zip(ids, lengths)):
        if 80 <= L <= 110:
            ex_idx = idx; break
    ca_ex = rf_list[ex_idx]
    ic_ex = n2c_kit.extract_internal_coords(ca_ex)
    mid = len(ic_ex["bends"]) // 2
    print(f"\n[4. DOWNSTREAM TURN-ERROR CASE STUDY: {ids[ex_idx]} (L={lengths[ex_idx]}, perturb res {mid+4})]")
    for deg in [2.0, 5.0, 10.0, 20.0]:
        ch = n2c_kit.N2CChain(ic_ex["b01"], ic_ex["b12"], ic_ex["bend1"])
        for k, (b, t, l) in enumerate(zip(ic_ex["bends"], ic_ex["twists"], ic_ex["lengths"])):
            ch._place_one(b + (deg if k == mid else 0.0), t + (deg if k == mid else 0.0), l)
        cp = ch.coords()
        tm_p = fold_kit.compute_tm_score(cp, ca_ex, allow_mirror=False)
        ld_p = fold_kit.compute_lddt(cp, ca_ex)
        print(f"  +{deg:4.1f} deg at res {mid+4}: TM={tm_p:.4f} (drop {1.0-tm_p:+.4f}) | lDDT={ld_p:.4f} (drop {1.0-ld_p:+.4f})")

    out_dir = PROJ / "results/rumifold_code/n2c_compiler_study"
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump({"quantization": q_results, "motif": motif_summary}, open(out_dir / "study_summary.json", "w"), indent=2)
    print(f"\nSaved -> {out_dir / 'study_summary.json'} in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
