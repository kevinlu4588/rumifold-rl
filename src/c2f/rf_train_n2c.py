"""Train Matched One-Shot N-to-C Protein Construction Writers (Writer A: Angles vs Writer B: Motifs).

Reuses the proven intact frozen RumiFold-95k folder + residue_indexed inline state reader
(state_source="final", adapt_mode="frozen_folder", WriterLoRA rank=64) from c7/c19.
ZERO Cartesian waypoints, ZERO mid-chain coordinate resets, ZERO coordinate-head inputs at inference!

At inference, the emitted Python replays deterministically from its canonical 3-atom seed
inside standalone_contract.py using n2c_kit.
"""
from __future__ import annotations
import argparse, json, math, os, random, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file


from rumifold.model import RumiFold
import fold_kit, n2c_kit
from sandbox_3d import extract_python_code
from standalone_contract import run_standalone_fold
from rf_readers import RumiFoldCodeAgent
from rf_train_pilot import load_esmc_dir_or_file
from n2c_compiler import compile_residue_angles, compile_motif_program, emit_python_code
from n2c_motif_closed_loop import compile_closed_loop_motif

PROJ = Path(__file__).resolve().parents[2]
CACHE = Path(os.environ.get("RFRL_ESMC_CACHE", "esmc_cache"))
END_TOK = "<|im_end|>"

SYS_ANGLES = (
    "You are a protein structural biologist writing a standalone one-shot N-to-C Python program "
    "that constructs a protein's C-alpha backbone using `n2c_kit` (canonical 3-atom seed + sequential "
    "residue virtual bend and signed twist angles in degrees, 3.80 A bond length). "
    "Use ZERO Cartesian waypoints and ZERO coordinate resets. Output ONLY ```python ... ```."
)

SYS_MOTIFS = (
    "You are a protein structural biologist writing a standalone one-shot N-to-C Python program "
    "that constructs a protein's C-alpha backbone using `n2c_kit` (canonical 3-atom seed + composable "
    "helix `H` and strand `E` motif segments mixed with individual turn/cap/loop steps in degrees). "
    "Use ZERO Cartesian waypoints and ZERO coordinate resets. Output ONLY ```python ... ```."
)


SYS_C2F = (
    "You are a protein structural biologist writing a standalone one-shot coarse-to-fine Python program "
    "that constructs a protein's C-alpha backbone using `n2c_kit`. First write `COARSE`: absolute C-alpha anchor "
    "coordinates (integer Angstrom) for every 6th residue and the last residue. Then write `OPS`: the fine N-to-C "
    "chain (canonical 3-atom seed + helix `H` and strand `E` motif segments mixed with individual turn/cap/loop steps "
    "in degrees). `n2c_kit.coarse_fine` snaps the fine chain onto the anchors. Output ONLY ```python ... ```."
)


def make_n2c_messages(seq: str, writer_mode: str) -> list[dict]:
    if writer_mode == "c2f":
        user_p = (
            f"Build the C-alpha backbone for this {len(seq)}-residue protein, coarse anchors first, then the fine chain.\n"
            f"Sequence (L={len(seq)}): {seq}\n"
            "Emit `COARSE` with `A/k x y z` anchors for residues 1, 7, 13, ... and L, then `OPS` mixing helix (`H`) and "
            "strand (`E`) motif spans with individual numeric turn/cap steps from residue 4 to residue L.\n"
            "Output ONLY ```python ... ``` implementing `predict_fold(sequence, msa=None)`."
        )
        return [{"role": "system", "content": SYS_C2F}, {"role": "user", "content": user_p}]
    sys_p = SYS_ANGLES if writer_mode == "angles" else SYS_MOTIFS
    fmt_hint = (
        "Emit `OPS` with sequential numeric residue steps from residue 4 to residue L."
        if writer_mode == "angles"
        else "Emit `OPS` mixing helix (`H`) and strand (`E`) motif spans with individual numeric turn/cap steps from residue 4 to residue L."
    )
    user_p = (
        f"Build the C-alpha backbone for this {len(seq)}-residue protein from N-terminus to C-terminus.\n"
        f"Sequence (L={len(seq)}): {seq}\n"
        f"{fmt_hint}\n"
        "Output ONLY ```python ... ``` implementing `predict_fold(sequence, msa=None)`."
    )
    return [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}]



def build_contacts_str(ca: np.ndarray, n_contacts: int, use_addressing: bool = True) -> str:
    """Select n_contacts well-spread long-range C-alpha contacts (|i-j| >= 12, d <= 14 A), 0.5 A quantized."""
    L = len(ca)
    if L < 16 or n_contacts <= 0:
        return ""
    D = np.linalg.norm(ca[:, None] - ca[None, :], axis=-1)
    ii, jj = np.where((np.arange(L)[:, None] + 12 <= np.arange(L)[None, :]) & (D <= 14.0))
    if len(ii) < n_contacts:
        ii, jj = np.where(np.arange(L)[:, None] + 12 <= np.arange(L)[None, :])
    if len(ii) == 0:
        return ""
    idx = np.linspace(0, len(ii) - 1, min(n_contacts, len(ii))).astype(int)
    parts = []
    for k in idx:
        i, j = int(ii[k]) + 1, int(jj[k]) + 1
        d = round(float(D[ii[k], jj[k]]) * 2.0) / 2.0
        if use_addressing:
            parts.append(f" A/{i} A/{j} {d:.1f}")
        else:
            parts.append(f"{i} {j} {d:.1f}")
    return ";".join(parts)

def build_target_code(ca: np.ndarray, writer_mode: str, angle_q: float = 1.0, tau: float = 0.96, error_compensate: bool = False, use_addressing: bool = True, n_contacts: int = 0) -> str:
    if writer_mode == "angles":
        prog = compile_residue_angles(ca, angle_q=angle_q, fixed_len=True, error_compensate=error_compensate)
    else:
        if error_compensate:
            prog = compile_closed_loop_motif(ca, angle_q=angle_q, tm_thresh=tau, min_motif_len=4)
        else:
            prog = compile_motif_program(ca, angle_q=angle_q, fixed_len=True, tm_thresh=tau, min_motif_len=4)
    code = emit_python_code(prog, style="compact", angle_q=angle_q, use_addressing=use_addressing)
    if n_contacts > 0:
        c_str = build_contacts_str(ca, n_contacts, use_addressing=use_addressing)
        if c_str:
            code = code.replace(
                ".run_ops(OPS).coords(len(sequence))",
                f".run_ops(OPS).refine_contacts(\"{c_str}\").coords(len(sequence))",
            )
    return "```python\n" + code + "```"


def eval_n2c_dev(
    agent: RumiFoldCodeAgent,
    dev_rows: list[dict],
    dev_embs: dict,
    writer_mode: str,
    max_new_tokens: int = 2800,
    n_eval: int = 20,
    do_controls: bool = False,
) -> dict:
    agent.eval()
    dev = agent.rf.lm_head_weight.device
    sub = dev_rows[:n_eval]
    nat_tms, nat_lds, gen_tms, gen_lds, valids, toks_list, motif_covs = [], [], [], [], [], [], []
    t0 = time.time()
    folds_cache = []
    for r in sub:
        pid, seq = r["id"], r["sequence"]
        ca_gt = np.load(r["npz_path"])["ca"].astype(np.float32)
        with torch.no_grad():
            fold = agent.fold_protein(dev_embs[pid].to(dev), grad=False)
        folds_cache.append((pid, seq, ca_gt, fold))
        ca_rf = fold.translation.float().cpu().numpy().astype(np.float32)
        if ca_rf.ndim == 3: ca_rf = ca_rf[0]
        m_nat = fold_kit.eval_3d_fold(ca_rf, ca_gt)
        nat_tms.append(m_nat["tm_score"]); nat_lds.append(m_nat["lddt"])

        msgs = make_n2c_messages(seq, writer_mode)
        raw = agent.generate(msgs, fold=fold, max_new_tokens=max_new_tokens, temperature=0.0)
        toks_list.append(len(agent.rf.tok.encode(raw, add_special_tokens=False)))
        code = extract_python_code(raw) or raw
        # Count motif coverage if H/E ops present
        n_m = 0
        import re as _re
        _m = _re.search(r'OPS\s*=\s*"([^"]*)"', code)
        _ops_str = _m.group(1) if _m else code
        for part in _ops_str.split(";"):
            ps = part.strip().split()
            if ps and ps[0] in ("H", "E"):
                nums = [x for x in ps[1:] if not x.startswith("A/")]
                if nums and nums[0].isdigit():
                    n_m += int(nums[0])
        motif_covs.append(n_m / max(1, len(seq) - 3))

        sres = run_standalone_fold(code, seq, msa=None, timeout_sec=15.0)
        if sres["status"] == "ok":
            m = fold_kit.eval_3d_fold(sres["coords"], ca_gt)
            gen_tms.append(m["tm_score"]); gen_lds.append(m["lddt"]); valids.append(1.0)
        else:
            gen_tms.append(0.0); gen_lds.append(0.0); valids.append(0.0)

    res = {
        "n_eval": len(sub),
        "native_tm": float(np.mean(nat_tms)),
        "native_lddt": float(np.mean(nat_lds)),
        "gen_tm": float(np.mean(gen_tms)),
        "gen_lddt": float(np.mean(gen_lds)),
        "ratio_tm": float(np.mean(gen_tms) / max(1e-6, np.mean(nat_tms))),
        "ratio_lddt": float(np.mean(gen_lds) / max(1e-6, np.mean(nat_lds))),
        "valid": float(np.mean(valids)),
        "mean_toks": float(np.mean(toks_list)),
        "motif_cov": float(np.mean(motif_covs)),
        "sec_per_p": float((time.time() - t0) / max(1, len(sub))),
    }

    if do_controls and len(folds_cache) >= 8:
        # 8-target matched vs swapped control
        sw_tms = []
        for idx in range(8):
            pid, seq, ca_gt, _ = folds_cache[idx]
            _, _, _, fold_sw = folds_cache[(idx + 4) % 8]
            msgs = make_n2c_messages(seq, writer_mode)
            raw = agent.generate(msgs, fold=fold_sw, max_new_tokens=max_new_tokens, temperature=0.0)
            code = extract_python_code(raw) or raw
            sres = run_standalone_fold(code, seq, msa=None, timeout_sec=15.0)
            if sres["status"] == "ok":
                sw_tms.append(fold_kit.eval_3d_fold(sres["coords"], ca_gt)["tm_score"])
            else:
                sw_tms.append(0.0)
        res["match8_tm"] = float(np.mean(gen_tms[:8]))
        res["swap8_tm"] = float(np.mean(sw_tms))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--writer_mode", choices=["angles", "motifs"], required=True)
    ap.add_argument("--target_source", choices=["rf_pred", "gt_ca", "mix50"], default="rf_pred")
    ap.add_argument("--angle_q", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=0.96)
    ap.add_argument("--writer_rank", type=int, default=64)
    ap.add_argument("--reader", choices=["residue_indexed", "kv_cache", "cross_attn"], default="residue_indexed")
    ap.add_argument("--inline_window", type=int, default=1)
    ap.add_argument("--symmetric_window", action="store_true")
    ap.add_argument("--no_addressing", action="store_true")
    ap.add_argument("--n_contacts", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--max_len", type=int, default=220)
    ap.add_argument("--max_new_tokens", type=int, default=2800)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--n_eval", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init_ckpt", default="")
    ap.add_argument("--do_controls", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    out_dir = PROJ / "results/rumifold_code" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    print(f"=== N2C One-Shot Trainer [{args.name}] mode={args.writer_mode} src={args.target_source} tau={args.tau} steps={args.steps} ===", flush=True)
    rf = RumiFold.from_pretrained(os.environ.get("RUMIFOLD_BASE", "rumifold-95k"), device="cuda")
    use_addr = (not args.no_addressing) and (args.reader == "residue_indexed")
    print(f"  Reader={args.reader} | win={args.inline_window} (sym={args.symmetric_window}) | use_addressing={use_addr}", flush=True)
    agent = RumiFoldCodeAgent(rf, reader=args.reader, state_source="final", adapt_mode="frozen_folder", writer_rank=args.writer_rank, inline_window=args.inline_window, symmetric_window=args.symmetric_window)
    if args.init_ckpt:
        agent.load_trainable(args.init_ckpt)
        print(f"Loaded init_ckpt -> {args.init_ckpt}", flush=True)

    train_embs = load_esmc_dir_or_file([str(CACHE / "train_v3")])
    train_rows = [json.loads(l) for l in open(PROJ / "data/clean_splits/train_clean_v3.jsonl")]
    train_rows = [r for r in train_rows if r["id"] in train_embs and 45 <= len(r["sequence"]) <= args.max_len]
    dev_embs = load_file(str(CACHE / "dev_val.safetensors"))
    dev_rows = [json.loads(l) for l in open(PROJ / "data/clean_splits/dev_val.jsonl")]
    print(f"Train pool (45..{args.max_len}aa): {len(train_rows)} | Dev: {len(dev_rows)}", flush=True)

    opt = torch.optim.AdamW(agent.trainable_parameters(), lr=args.lr, weight_decay=0.01)
    tok = rf.tok
    end_id = tok.convert_tokens_to_ids(END_TOK)
    dev = rf.lm_head_weight.device
    rng = random.Random(args.seed)

    def lr_at(step: int) -> float:
        warm = min(50, args.steps // 10)
        if step <= warm:
            return args.lr * (step / max(1, warm))
        prog = (step - warm) / max(1, args.steps - warm)
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    history = []
    best_tm = -1.0
    t0 = time.time()

    for step in range(1, args.steps + 1):
        lr_cur = lr_at(step)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        agent.train()
        opt.zero_grad(set_to_none=True)
        tot_ce, tot_toks = 0.0, 0
        for _ in range(args.grad_accum):
            r = rng.choice(train_rows)
            pid, seq = r["id"], r["sequence"]
            with torch.no_grad():
                fold = agent.fold_protein(train_embs[pid].to(dev), grad=False)
            if args.target_source == "rf_pred":
                ca_src = fold.translation.float().cpu().numpy().astype(np.float32)
                if ca_src.ndim == 3: ca_src = ca_src[0]
            elif args.target_source == "gt_ca":
                ca_src = np.load(r["npz_path"])["ca"].astype(np.float32)
            else:
                if rng.random() < 0.5:
                    ca_src = fold.translation.float().cpu().numpy().astype(np.float32)
                    if ca_src.ndim == 3: ca_src = ca_src[0]
                else:
                    ca_src = np.load(r["npz_path"])["ca"].astype(np.float32)

            target_text = build_target_code(ca_src, args.writer_mode, angle_q=args.angle_q, tau=args.tau, use_addressing=use_addr, n_contacts=args.n_contacts)
            msgs = make_n2c_messages(seq, args.writer_mode)
            prompt = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
            prompt = list(prompt["input_ids"]) if hasattr(prompt, "keys") else list(prompt)
            tgt_ids = tok.encode(target_text, add_special_tokens=False) + [end_id]
            ids = torch.tensor(prompt + tgt_ids, device=dev)

            logits = agent.text_logits(ids, fold=fold)
            pred = logits[len(prompt) - 1 : len(ids) - 1]
            tgt = ids[len(prompt):]
            loss = F.cross_entropy(pred.float(), tgt)
            (loss / args.grad_accum).backward()
            tot_ce += float(loss.detach().item()) / args.grad_accum
            tot_toks += len(tgt_ids)

        torch.nn.utils.clip_grad_norm_(agent.trainable_parameters(), 1.0)
        opt.step()

        if step == 1 or step % 25 == 0:
            print(f"[{args.name}] step={step:4d}/{args.steps} | ce={tot_ce:.4f} | lr={lr_cur:.2e} | mean_toks={tot_toks//args.grad_accum} | {(time.time()-t0)/60:.1f}m", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            ev = eval_n2c_dev(agent, dev_rows, dev_embs, args.writer_mode, max_new_tokens=args.max_new_tokens, n_eval=args.n_eval, do_controls=args.do_controls)
            ev["step"] = step
            ev["train_ce"] = round(tot_ce, 4)
            history.append(ev)
            print(
                f"  >>> N2C EVAL step={step} | nat_TM={ev['native_tm']:.4f} (lDDT={ev['native_lddt']:.4f}) | "
                f"GEN_TM={ev['gen_tm']:.4f} ({100*ev['ratio_tm']:.1f}%) | GEN_lDDT={ev['gen_lddt']:.4f} ({100*ev['ratio_lddt']:.1f}%) | "
                f"val={100*ev['valid']:.1f}% | toks={ev['mean_toks']:.0f} | cov={100*ev['motif_cov']:.1f}% | "
                f"match8={ev.get('match8_tm',0):.4f} swap8={ev.get('swap8_tm',0):.4f} | {ev['sec_per_p']:.1f}s/p",
                flush=True,
            )
            if ev["gen_tm"] > best_tm:
                best_tm = ev["gen_tm"]
                agent.save_trainable(str(out_dir / "best.pt"))
            agent.save_trainable(str(out_dir / f"step_{step}.pt"))
            (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    print(f"=== [{args.name}] DONE! best_dev20_tm={best_tm:.4f} ===", flush=True)


if __name__ == "__main__":
    main()
