"""Multi-GPU DDP One-Shot N-to-C Protein Construction Trainer (4x or 8x H100).

Features:
  - Sharded ESM-C 6B embedding loading (each rank loads its subset of shards -> 64k+ proteins, low RAM)
  - Exact manual all_reduce(AVG) over trainable WriterLoRA + Reader parameters
  - 8-GPU PARALLEL dev evaluation (evals 40 proteins in ~10 min instead of 100 min!) + 3h NCCL timeout
"""
from __future__ import annotations
import argparse, datetime, json, math, os, random, re, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file


from rumifold.model import RumiFold
import fold_kit, n2c_kit
from sandbox_3d import extract_python_code
from standalone_contract import run_standalone_fold
from rf_readers import RumiFoldCodeAgent
from rf_train_n2c import make_n2c_messages, build_target_code

PROJ = Path(__file__).resolve().parent.parent
CACHE = Path(os.environ.get("RFRL_ESMC_CACHE", "esmc_cache"))
END_TOK = "<|im_end|>"


def load_rank_esmc_shards(cache_dirs: list[str], rank: int, world_size: int) -> dict[str, torch.Tensor]:
    files = []
    for d in cache_dirs:
        p = Path(d)
        if p.is_dir():
            files.extend(sorted(p.glob("*.safetensors")))
        elif p.is_file():
            files.append(p)
    assert files, f"No safetensors found in {cache_dirs}"
    if len(files) >= world_size:
        my_files = [f for i, f in enumerate(files) if i % world_size == rank]
    else:
        my_files = files
    embs = {}
    for f in my_files:
        embs.update(load_file(str(f)))
    return embs


def eval_n2c_ddp(
    agent: RumiFoldCodeAgent,
    dev_rows: list[dict],
    dev_embs: dict,
    writer_mode: str,
    rank: int,
    world_size: int,
    max_new_tokens: int = 3600,
    n_eval: int = 24,
    do_controls: bool = False,
) -> dict:
    """Parallelized evaluation across all DDP ranks (~8x faster!)."""
    agent.eval()
    dev = agent.rf.lm_head_weight.device
    sub = dev_rows[:n_eval]
    my_indices = list(range(rank, len(sub), world_size))
    t0 = time.time()

    local_recs = []
    for idx in my_indices:
        r = sub[idx]
        pid, seq = r["id"], r["sequence"]
        ca_gt = np.load(r["npz_path"])["ca"].astype(np.float32)
        with torch.no_grad():
            fold = agent.fold_protein(dev_embs[pid].to(dev), grad=False)
        ca_rf = fold.translation.float().cpu().numpy().astype(np.float32)
        if ca_rf.ndim == 3:
            ca_rf = ca_rf[0]
        m_nat = fold_kit.eval_3d_fold(ca_rf, ca_gt)

        msgs = make_n2c_messages(seq, writer_mode)
        raw = agent.generate(msgs, fold=fold, max_new_tokens=max_new_tokens, temperature=0.0)
        n_toks = len(agent.rf.tok.encode(raw, add_special_tokens=False))
        code = extract_python_code(raw) or raw

        n_m = 0
        _m = re.search(r'OPS\s*=\s*"([^"]*)"', code)
        _ops_str = _m.group(1) if _m else code
        for part in _ops_str.split(";"):
            ps = part.strip().split()
            if ps and ps[0] in ("H", "E"):
                nums = [x for x in ps[1:] if not x.startswith("A/")]
                if nums and nums[0].isdigit():
                    n_m += int(nums[0])
        cov = n_m / max(1, len(seq) - 3)

        sres = run_standalone_fold(code, seq, msa=None, timeout_sec=15.0)
        if sres["status"] == "ok":
            m = fold_kit.eval_3d_fold(sres["coords"], ca_gt)
            gen_tm, gen_ld, val = m["tm_score"], m["lddt"], 1.0
        else:
            gen_tm, gen_ld, val = 0.0, 0.0, 0.0

        sw_tm = None
        if do_controls and idx < 8:
            r_sw = sub[(idx + 4) % 8]
            with torch.no_grad():
                fold_sw = agent.fold_protein(dev_embs[r_sw["id"]].to(dev), grad=False)
            raw_sw = agent.generate(msgs, fold=fold_sw, max_new_tokens=max_new_tokens, temperature=0.0)
            code_sw = extract_python_code(raw_sw) or raw_sw
            sres_sw = run_standalone_fold(code_sw, seq, msa=None, timeout_sec=15.0)
            sw_tm = fold_kit.eval_3d_fold(sres_sw["coords"], ca_gt)["tm_score"] if sres_sw["status"] == "ok" else 0.0

        local_recs.append({
            "idx": idx, "id": pid, "nat_tm": m_nat["tm_score"], "nat_ld": m_nat["lddt"],
            "gen_tm": gen_tm, "gen_ld": gen_ld, "val": val,
            "toks": n_toks, "cov": cov, "sw_tm": sw_tm,
        })

    gathered = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, local_recs)
    all_recs = sorted([x for g in gathered for x in g], key=lambda d: d["idx"])

    nat_tms = [x["nat_tm"] for x in all_recs]
    nat_lds = [x["nat_ld"] for x in all_recs]
    gen_tms = [x["gen_tm"] for x in all_recs]
    gen_lds = [x["gen_ld"] for x in all_recs]
    valids = [x["val"] for x in all_recs]
    toks_list = [x["toks"] for x in all_recs]
    covs = [x["cov"] for x in all_recs]

    res = {
        "n_eval": len(all_recs),
        "native_tm": float(np.mean(nat_tms)),
        "native_lddt": float(np.mean(nat_lds)),
        "gen_tm": float(np.mean(gen_tms)),
        "gen_lddt": float(np.mean(gen_lds)),
        "ratio_tm": float(np.mean(gen_tms) / max(1e-6, np.mean(nat_tms))),
        "ratio_lddt": float(np.mean(gen_lds) / max(1e-6, np.mean(nat_lds))),
        "valid": float(np.mean(valids)),
        "mean_toks": float(np.mean(toks_list)),
        "motif_cov": float(np.mean(covs)),
        "wall_sec": float(time.time() - t0),
    }
    if do_controls and len(all_recs) >= 8:
        res["match8_tm"] = float(np.mean([x["gen_tm"] for x in all_recs[:8]]))
        res["swap8_tm"] = float(np.mean([x["sw_tm"] for x in all_recs[:8] if x["sw_tm"] is not None]))
    res["gen_tm_se"] = float(np.std(gen_tms) / math.sqrt(max(1, len(gen_tms))))
    res["records"] = all_recs  # per-protein results, for paired comparisons across checkpoints
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--train_jsonl", default=str(PROJ / "data/clean_splits/train_150k_clean_v3.jsonl"))
    ap.add_argument("--esmc_dirs", nargs="+", required=True)
    ap.add_argument("--reader", choices=["residue_indexed", "kv_cache", "cross_attn"], default="residue_indexed")
    ap.add_argument("--writer_mode", choices=["angles", "motifs"], default="motifs")
    ap.add_argument("--target_source", choices=["rf_pred", "gt_ca", "mix50"], default="rf_pred")
    ap.add_argument("--angle_q", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=0.93)
    ap.add_argument("--n_contacts", type=int, default=0)
    ap.add_argument("--writer_rank", type=int, default=128)
    ap.add_argument("--inline_window", type=int, default=4)
    ap.add_argument("--symmetric_window", action="store_true")
    ap.add_argument("--no_addressing", action="store_true")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--max_len", type=int, default=200)
    ap.add_argument("--max_new_tokens", type=int, default=3600)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--n_eval", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init_ckpt", default="")
    ap.add_argument("--do_controls", action="store_true")
    args = ap.parse_args()

    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(hours=3))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")

    random.seed(args.seed + rank * 1009)
    np.random.seed(args.seed + rank * 1009)
    torch.manual_seed(args.seed + rank * 1009)

    out_dir = PROJ / "results/rumifold_code" / args.name
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps({**vars(args), "world_size": world_size}, indent=2))
        print(
            f"=== N2C DDP Trainer [{args.name}] world={world_size} mode={args.writer_mode} "
            f"tau={args.tau} contacts={args.n_contacts} win={args.inline_window}(sym={args.symmetric_window}) "
            f"eff_batch={world_size*args.grad_accum} steps={args.steps} ===",
            flush=True,
        )
    dist.barrier()

    rf = RumiFold.from_pretrained(os.environ.get("RUMIFOLD_BASE", "rumifold-95k"), device=f"cuda:{local_rank}")
    use_addr = (not args.no_addressing) and (args.reader == "residue_indexed")
    agent = RumiFoldCodeAgent(
        rf,
        reader=args.reader,
        state_source="final",
        adapt_mode="frozen_folder",
        writer_rank=args.writer_rank,
        inline_window=args.inline_window,
        symmetric_window=args.symmetric_window,
    )
    if args.init_ckpt:
        agent.load_trainable(args.init_ckpt)
        if rank == 0:
            print(f"Loaded init_ckpt -> {args.init_ckpt}", flush=True)

    trainable = list(agent.trainable_parameters())
    for p in trainable:
        dist.broadcast(p.data, src=0)

    train_embs = load_rank_esmc_shards(args.esmc_dirs, rank, world_size)
    all_rows = [json.loads(l) for l in open(args.train_jsonl)]
    train_rows = [r for r in all_rows if r["id"] in train_embs and 45 <= len(r["sequence"]) <= args.max_len]
    print(f"[rank {rank}] Train pool on this rank: {len(train_rows)} proteins (45..{args.max_len}aa)", flush=True)

    dev_embs = load_file(str(CACHE / "dev_val.safetensors"))
    dev_rows = [json.loads(l) for l in open(PROJ / "data/clean_splits/dev_val.jsonl")]

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    tok = rf.tok
    end_id = tok.convert_tokens_to_ids(END_TOK)
    rng = random.Random(args.seed + rank * 7919)

    def lr_at(step: int) -> float:
        warm = min(60, args.steps // 10)
        if step <= warm:
            return args.lr * (step / max(1, warm))
        prog = (step - warm) / max(1, args.steps - warm)
        return args.lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))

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
                if ca_src.ndim == 3:
                    ca_src = ca_src[0]
            elif args.target_source == "gt_ca":
                ca_src = np.load(r["npz_path"])["ca"].astype(np.float32)
            else:
                if rng.random() < 0.5:
                    ca_src = fold.translation.float().cpu().numpy().astype(np.float32)
                    if ca_src.ndim == 3:
                        ca_src = ca_src[0]
                else:
                    ca_src = np.load(r["npz_path"])["ca"].astype(np.float32)

            target_text = build_target_code(
                ca_src,
                args.writer_mode,
                angle_q=args.angle_q,
                tau=args.tau,
                use_addressing=use_addr,
                n_contacts=args.n_contacts,
            )
            msgs = make_n2c_messages(seq, args.writer_mode)
            prompt = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
            prompt = list(prompt["input_ids"]) if hasattr(prompt, "keys") else list(prompt)
            tgt_ids = tok.encode(target_text, add_special_tokens=False) + [end_id]
            ids = torch.tensor(prompt + tgt_ids, device=dev)

            logits = agent.text_logits(ids, fold=fold)
            pred = logits[len(prompt) - 1 : len(ids) - 1]
            tgt = ids[len(prompt) :]
            loss = F.cross_entropy(pred.float(), tgt)
            (loss / args.grad_accum).backward()
            tot_ce += float(loss.detach().item()) / args.grad_accum
            tot_toks += len(tgt_ids)

        for p in trainable:
            if p.grad is None:
                p.grad = torch.zeros_like(p.data)
            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        ce_t = torch.tensor([tot_ce, float(tot_toks // args.grad_accum)], device=dev)
        dist.all_reduce(ce_t, op=dist.ReduceOp.AVG)

        if rank == 0 and (step == 1 or step % 25 == 0):
            print(
                f"[{args.name}] step={step:4d}/{args.steps} | ce={ce_t[0].item():.4f} | lr={lr_cur:.2e} | "
                f"mean_toks={int(ce_t[1].item())} | {(time.time()-t0)/60:.1f}m",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ev = eval_n2c_ddp(
                agent, dev_rows, dev_embs, args.writer_mode,
                rank=rank, world_size=world_size,
                max_new_tokens=args.max_new_tokens,
                n_eval=args.n_eval,
                do_controls=args.do_controls,
            )
            if rank == 0:
                ev["step"] = step
                ev["train_ce"] = round(float(ce_t[0].item()), 4)
                ev.pop("records", None)
                history.append(ev)
                print(
                    f"  >>> N2C-DDP EVAL step={step} (n={ev['n_eval']}) | nat_TM={ev['native_tm']:.4f} (lDDT={ev['native_lddt']:.4f}) | "
                    f"GEN_TM={ev['gen_tm']:.4f} ({100*ev['ratio_tm']:.1f}%) | GEN_lDDT={ev['gen_lddt']:.4f} ({100*ev['ratio_lddt']:.1f}%) | "
                    f"val={100*ev['valid']:.1f}% | toks={ev['mean_toks']:.0f} | cov={100*ev['motif_cov']:.1f}% | "
                    f"match8={ev.get('match8_tm',0):.4f} swap8={ev.get('swap8_tm',0):.4f} | wall={ev['wall_sec']:.0f}s",
                    flush=True,
                )
                agent.save_trainable(str(out_dir / f"step_{step}.pt"))
                if ev["gen_tm"] > best_tm:
                    best_tm = ev["gen_tm"]
                    agent.save_trainable(str(out_dir / "best.pt"))
                (out_dir / "history.json").write_text(json.dumps(history, indent=2))
            dist.barrier()

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
