"""Matched Pilot & Scaling Trainer for RumiFold-State-Conditioned Code Generation.

Supports:
  - Readers: kv_cache | residue_indexed | cross_attn
  - State sources: h_in | mid_l18 | final | rows | layer_mix
  - Adapt modes: frozen_folder (with WriterLoRA) | joint_lora (with fold_loss anchor)
  - Code formats: wp_s8_foldkit | wp_s4_spline | wp_s3_spline | wp_s2_spline | addr_wp_s4 | addr_wp_s3 | addr_wp_s2 | dct_k48 | blocks_16_s2
  - Target source: gt_ca (native structure) | rf_pred (RumiFold native head)
  - Built-in dev eval: native-head TM, teacher-forced loss, free-gen TM/lDDT/ratio/valid, swapped-state TM, masked-state TM
"""
import os
import argparse, json, math, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file


from rumifold.model import RumiFold
import fold_kit
from sandbox_3d import extract_python_code
from standalone_contract import STANDALONE_SYSTEM_PROMPT, build_standalone_user_prompt, run_standalone_fold, bootstrap_ci
from rf_code_formats import (
    make_wp_foldkit_code, make_wp_spline_code, make_dct_code, make_blocks_code, make_addressed_wp_code
)
from rf_readers import RumiFoldCodeAgent

PROJ = Path(__file__).resolve().parent.parent
CACHE = Path(os.environ.get("RFRL_ESMC_CACHE", "esmc_cache"))
END_TOK = "<|im_end|>"


def format_code(ca: np.ndarray, fmt: str) -> str:
    if fmt == "wp_s8_foldkit": return make_wp_foldkit_code(ca, stride=8, quant=0.5, steps=80)
    if fmt == "wp_s4_spline":  return make_wp_spline_code(ca, stride=4, quant=0.5, bond_iters=12)
    if fmt == "wp_s3_spline":  return make_wp_spline_code(ca, stride=3, quant=0.5, bond_iters=12)
    if fmt == "wp_s2_spline":  return make_wp_spline_code(ca, stride=2, quant=0.5, bond_iters=12)
    if fmt == "addr_wp_s4":    return make_addressed_wp_code(ca, stride=4, quant=0.5, bond_iters=12)
    if fmt == "addr_wp_s3":    return make_addressed_wp_code(ca, stride=3, quant=0.5, bond_iters=12)
    if fmt == "addr_wp_s2":    return make_addressed_wp_code(ca, stride=2, quant=0.5, bond_iters=12)
    if fmt == "dct_k48":       return make_dct_code(ca, k_modes=48, quant=0.5, bond_iters=12)
    if fmt == "dct_k64":       return make_dct_code(ca, k_modes=64, quant=0.5, bond_iters=12)
    if fmt == "blocks_16_s2":  return make_blocks_code(ca, block_size=16, stride=2, quant=0.5, bond_iters=12)
    raise ValueError(f"Unknown code_format: {fmt}")


def make_messages(seq: str, fmt: str):
    extra = ""
    if fmt.startswith("addr_wp"):
        extra = " Use a residue-addressed `pts = {'A/<1-based pos>': [x, y, z], ...}` dictionary with CubicSpline and bond projection."
    elif fmt.startswith("wp_s"):
        extra = " Use quantized canonical 3D waypoints with CubicSpline and bond projection."
    elif fmt.startswith("dct"):
        extra = " Use compact DCT-II spectral 3D coefficients with scipy.fft.idct and bond projection."
    elif fmt.startswith("blocks"):
        extra = " Use independently addressable 16-residue anchor+delta blocks with CubicSpline and bond projection."
    return [
        {"role": "system", "content": STANDALONE_SYSTEM_PROMPT},
        {"role": "user", "content": build_standalone_user_prompt(seq, msa=None, track="seq_only") + extra},
    ]


def _exec_one(args):
    code, seq, ca_gt, timeout_sec = args
    res = run_standalone_fold(code, seq, msa=None, timeout_sec=timeout_sec)
    if res["status"] == "ok":
        m = fold_kit.eval_3d_fold(res["coords"], ca_gt)
    else:
        m = {"valid": 0.0, "tm_score": 0.0, "lddt": 0.0, "bond_rmse": 99.0, "clash_frac": 1.0}
    m["status"] = res["status"]
    m["error"] = res["error"][:140]
    m["exec_sec"] = res["exec_sec"]
    return m


def ca_kabsch_loss(pred_ca: torch.Tensor, gt_ca: torch.Tensor) -> torch.Tensor:
    """Fast differentiable CA distance-matrix + bond anchor loss (SE(3)-invariant, no backbone N/C needed)."""
    p = pred_ca.float()
    g = gt_ca.float().to(p.device)
    dp = torch.cdist(p, p)
    dg = torch.cdist(g, g)
    d_err = F.smooth_l1_loss(dp, dg, beta=2.0) / 10.0
    bp = (p[1:] - p[:-1]).norm(dim=-1)
    bg = (g[1:] - g[:-1]).norm(dim=-1)
    b_err = F.smooth_l1_loss(bp, bg, beta=0.5)
    return d_err + 0.5 * b_err


def load_esmc_dir_or_file(paths: list[str]) -> dict[str, torch.Tensor]:
    out = {}
    for p in paths:
        pp = Path(p)
        if pp.is_dir():
            for f in sorted(pp.glob("*.safetensors")):
                out.update(load_file(str(f)))
        else:
            out.update(load_file(str(pp)))
    return out


def eval_dev(agent: RumiFoldCodeAgent, dev_rows, dev_embs, fmt: str, max_new_tokens: int, n_eval: int = 40, do_controls: bool = True):
    agent.eval()
    sub = sorted(dev_rows[:n_eval], key=lambda r: len(r["sequence"]))
    tok = agent.rf.tok
    end_id = tok.convert_tokens_to_ids(END_TOK)
    dev = agent.rf.lm_head_weight.device

    folds = {}
    native_tms, native_lddts, tf_losses = [], [], []
    ca_gts = {}

    with torch.inference_mode():
        for r in sub:
            pid = r["id"]
            ca_gt = np.load(r["npz_path"])["ca"].astype(np.float32)
            ca_gts[pid] = ca_gt
            fold = agent.fold_protein(dev_embs[pid].to(dev), grad=False)
            folds[pid] = fold
            ca_nat = fold.translation.float().cpu().numpy().astype(np.float32)
            mn = fold_kit.eval_3d_fold(ca_nat, ca_gt)
            native_tms.append(mn["tm_score"])
            native_lddts.append(mn["lddt"])

            # Teacher-forced CE loss
            msgs = make_messages(r["sequence"], fmt)
            prompt = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
            prompt = list(prompt["input_ids"]) if hasattr(prompt, "keys") else list(prompt)
            ans = "```python\n" + format_code(ca_gt, fmt) + "```"
            tgt = tok.encode(ans, add_special_tokens=False) + [end_id]
            ids = torch.tensor(prompt + tgt, device=dev)
            logits = agent.text_logits(ids, fold=fold)
            loss = F.cross_entropy(logits[len(prompt) - 1:len(ids) - 1], ids[len(prompt):])
            tf_losses.append(float(loss.item()))

    # Free generation: matched
    t0 = time.time()
    codes, tok_lens = [], []
    for r in sub:
        msgs = make_messages(r["sequence"], fmt)
        raw = agent.generate(msgs, fold=folds[r["id"]], max_new_tokens=max_new_tokens, temperature=0.0)
        code = extract_python_code(raw) or raw
        codes.append(code)
        tok_lens.append(len(tok.encode(raw, add_special_tokens=False)))
    gen_sec = (time.time() - t0) / len(sub)

    with ProcessPoolExecutor(max_workers=16) as ex:
        tasks = [(c, r["sequence"], ca_gts[r["id"]], 15.0) for c, r in zip(codes, sub)]
        res = list(ex.map(_exec_one, tasks))

    tms = [x["tm_score"] for x in res]
    lddts = [x["lddt"] for x in res]
    valids = [x["valid"] for x in res]
    nat_tm_mean = float(np.mean(native_tms))
    tm_mean = float(np.mean(tms))
    lo, hi = bootstrap_ci(tms)

    out = {
        "n": len(sub),
        "native_tm": round(nat_tm_mean, 4),
        "native_lddt": round(float(np.mean(native_lddts)), 4),
        "tf_loss": round(float(np.mean(tf_losses)), 4),
        "gen_tm": round(tm_mean, 4),
        "gen_tm_ci95": [lo, hi],
        "ratio_to_native": round(tm_mean / max(nat_tm_mean, 1e-6), 4),
        "gen_lddt": round(float(np.mean(lddts)), 4),
        "valid": round(float(np.mean(valids)), 4),
        "tok_mean": round(float(np.mean(tok_lens)), 1),
        "sec_per_prot": round(gen_sec, 2),
        "sample_code": codes[0][:1200] if codes else "",
        "sample_tm": round(tms[0], 4) if tms else 0.0,
        "sample_native_tm": round(native_tms[0], 4) if native_tms else 0.0,
    }

    if do_controls and len(sub) >= 16:
        # Swapped-state control on first 16 length-matched proteins (8 pairs)
        csub = sub[:16]
        swap_codes, mask_codes = [], []
        for k in range(0, len(csub), 2):
            r0, r1 = csub[k], csub[k + 1]
            for r_seq, f_swap in [(r0, folds[r1["id"]]), (r1, folds[r0["id"]])]:
                msgs = make_messages(r_seq["sequence"], fmt)
                raw_s = agent.generate(msgs, fold=f_swap, max_new_tokens=max_new_tokens, temperature=0.0)
                swap_codes.append(extract_python_code(raw_s) or raw_s)
                raw_m = agent.generate(msgs, fold=None, max_new_tokens=max_new_tokens, temperature=0.0)
                mask_codes.append(extract_python_code(raw_m) or raw_m)
        with ProcessPoolExecutor(max_workers=16) as ex:
            s_res = list(ex.map(_exec_one, [(c, r["sequence"], ca_gts[r["id"]], 15.0) for c, r in zip(swap_codes, csub)]))
            m_res = list(ex.map(_exec_one, [(c, r["sequence"], ca_gts[r["id"]], 15.0) for c, r in zip(mask_codes, csub)]))
        m16 = float(np.mean(tms[:16]))
        s16 = float(np.mean([x["tm_score"] for x in s_res]))
        z16 = float(np.mean([x["tm_score"] for x in m_res]))
        out["matched16_tm"] = round(m16, 4)
        out["swapped16_tm"] = round(s16, 4)
        out["delta_match_swap"] = round(m16 - s16, 4)
        out["masked16_tm"] = round(z16, 4)

    if hasattr(agent, "selector") and agent.state_source == "layer_mix":
        w = torch.softmax(agent.selector.layer_logits.detach().cpu(), dim=0).numpy()
        top5 = np.argsort(-w)[:5]
        out["top5_layers"] = [(int(l), round(float(w[l]), 4)) for l in top5]

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--reader", choices=["kv_cache", "residue_indexed", "cross_attn"], default="residue_indexed")
    ap.add_argument("--state_source", choices=["h_in", "mid_l18", "final", "rows", "layer_mix"], default="layer_mix")
    ap.add_argument("--adapt_mode", choices=["frozen_folder", "joint_lora"], default="frozen_folder")
    ap.add_argument("--writer_rank", type=int, default=64)
    ap.add_argument("--code_format", default="addr_wp_s4")
    ap.add_argument("--target_source", choices=["gt_ca", "rf_pred"], default="gt_ca")
    ap.add_argument("--fold_anchor_weight", type=float, default=0.5)
    ap.add_argument("--train_jsonl", default=str(PROJ / "data/clean_splits/train_clean_v3.jsonl"))
    ap.add_argument("--train_esmc", nargs="+", required=True)
    ap.add_argument("--dev_jsonl", default=str(PROJ / "data/clean_splits/dev_val.jsonl"))
    ap.add_argument("--dev_esmc", default=str(CACHE / "dev_val.safetensors"))
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--max_len", type=int, default=320)
    ap.add_argument("--max_new_tokens", type=int, default=700)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--n_eval", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init_ckpt", default="")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    out_dir = PROJ / "results/rumifold_code" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    print(f"=== [{args.name}] reader={args.reader} state={args.state_source} adapt={args.adapt_mode} fmt={args.code_format} tgt={args.target_source} ===")
    rf = RumiFold.from_pretrained(os.environ.get("RUMIFOLD_BASE", "rumifold-95k"), device="cuda")
    agent = RumiFoldCodeAgent(
        rf, reader=args.reader, state_source=args.state_source,
        adapt_mode=args.adapt_mode, writer_rank=args.writer_rank, writer_alpha=float(args.writer_rank),
    )
    if args.init_ckpt:
        agent.load_trainable(args.init_ckpt)
        print(f"Loaded init_ckpt: {args.init_ckpt}")

    n_params = sum(p.numel() for p in agent.trainable_parameters())
    print(f"Trainable parameters: {n_params/1e6:.2f}M")

    train_embs = load_esmc_dir_or_file(args.train_esmc)
    train_rows = [json.loads(l) for l in open(args.train_jsonl)]
    train_rows = [r for r in train_rows if r["id"] in train_embs and len(r["sequence"]) <= args.max_len]
    dev_embs = load_file(args.dev_esmc)
    dev_rows = [json.loads(l) for l in open(args.dev_jsonl)]
    print(f"Train items with ESMC-6B: {len(train_rows)} | Dev items: {len(dev_rows)}")

    opt = torch.optim.AdamW(agent.trainable_parameters(), lr=args.lr, weight_decay=0.01)
    total_opt_steps = args.steps
    def lr_lambda(s):
        warm = max(20, int(0.05 * total_opt_steps))
        if s < warm: return (s + 1) / warm
        prog = (s - warm) / max(1, total_opt_steps - warm)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    tok = rf.tok
    end_id = tok.convert_tokens_to_ids(END_TOK)
    dev = rf.lm_head_weight.device
    rng = random.Random(args.seed)

    history = []
    best_tm = -1.0
    t_start = time.time()

    for step in range(1, args.steps + 1):
        agent.train()
        opt.zero_grad(set_to_none=True)
        step_ce, step_fold, step_toks = 0.0, 0.0, 0

        for _ in range(args.grad_accum):
            r = rng.choice(train_rows)
            pid = r["id"]
            ca_gt = np.load(r["npz_path"])["ca"].astype(np.float32)
            esm = train_embs[pid].to(dev)
            fold = agent.fold_protein(esm, grad=(args.adapt_mode == "joint_lora"))
            ca_tgt = fold.translation.detach().float().cpu().numpy().astype(np.float32) if args.target_source == "rf_pred" else ca_gt

            msgs = make_messages(r["sequence"], args.code_format)
            prompt = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
            prompt = list(prompt["input_ids"]) if hasattr(prompt, "keys") else list(prompt)
            ans = "```python\n" + format_code(ca_tgt, args.code_format) + "```"
            tgt = tok.encode(ans, add_special_tokens=False) + [end_id]
            ids = torch.tensor(prompt + tgt, device=dev)

            logits = agent.text_logits(ids, fold=fold)
            ce = F.cross_entropy(logits[len(prompt) - 1:len(ids) - 1], ids[len(prompt):])
            loss = ce
            f_val = 0.0
            if args.adapt_mode == "joint_lora" and args.fold_anchor_weight > 0:
                fl = ca_kabsch_loss(fold.translation, torch.from_numpy(ca_gt))
                loss = loss + args.fold_anchor_weight * fl
                f_val = float(fl.detach().item())

            (loss / args.grad_accum).backward()
            step_ce += float(ce.detach().item()) / args.grad_accum
            step_fold += f_val / args.grad_accum
            step_toks += len(tgt)

        torch.nn.utils.clip_grad_norm_(agent.trainable_parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 25 == 0 or step == 1:
            dt = time.time() - t_start
            print(f"[{args.name}] step={step:4d}/{args.steps} | ce={step_ce:.4f} | fold_anc={step_fold:.4f} | lr={sched.get_last_lr()[0]:.2e} | toks={step_toks} | {dt/60:.1f}m", flush=True)

        if step % args.eval_every == 0 or step == args.steps:
            ev = eval_dev(agent, dev_rows, dev_embs, args.code_format, args.max_new_tokens, n_eval=args.n_eval, do_controls=True)
            ev["step"] = step
            ev["train_ce"] = round(step_ce, 4)
            history.append(ev)
            print(
                f"  >>> EVAL step={step} | native={ev['native_tm']:.4f} | GEN_TM={ev['gen_tm']:.4f} ({ev['ratio_to_native']*100:.1f}% of nat) "
                f"| lDDT={ev['gen_lddt']:.4f} | valid={ev['valid']*100:.1f}% | tf_ce={ev['tf_loss']:.4f} "
                f"| match16={ev.get('matched16_tm',0):.4f} swap16={ev.get('swapped16_tm',0):.4f} (d={ev.get('delta_match_swap',0):+.4f}) mask16={ev.get('masked16_tm',0):.4f} "
                f"| toks={ev['tok_mean']:.0f} | {ev['sec_per_prot']}s/p",
                flush=True,
            )
            if "top5_layers" in ev:
                print(f"      top5_layers: {ev['top5_layers']}", flush=True)
            if ev["gen_tm"] > best_tm:
                best_tm = ev["gen_tm"]
                agent.save_trainable(str(out_dir / "best.pt"))
            (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    agent.save_trainable(str(out_dir / "last.pt"))
    print(f"=== [{args.name}] DONE! best_dev{args.n_eval}_tm={best_tm:.4f} ===", flush=True)


if __name__ == "__main__":
    main()
