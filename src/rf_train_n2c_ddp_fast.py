"""Faster drop-in version of rf_train_n2c_ddp.py (same model, loss, eval, checkpoints).

What changed vs rf_train_n2c_ddp.py (training math is unchanged: per-protein mean CE, averaged over the
effective batch, manual all_reduce(AVG), AdamW, same LR schedule):

  1. Batched text pass: each rank runs its `micro_bs` proteins through the writer in ONE padded forward/backward
     (per-sample RumiFold KV prefixes are padded and masked) instead of one protein at a time.
  2. Length-matched sampling: every step all ranks draw proteins from the same length bin (shared RNG, bin
     probability = global bin population), so the 8 GPUs finish together instead of waiting for the slowest,
     and padding inside a batch stays small.
  3. Target programs are built in a per-rank process pool, in parallel, instead of serially on the main thread.
  4. Resume: --resume_ckpt/--start_step continue the same LR schedule; optimizer state is saved at every eval
     (opt_last.pt) and restored with --resume_opt.

Effective batch = world_size * micro_bs * grad_accum (default 8 * 4 * 1 = 32, same as the old --grad_accum 4).
"""
from __future__ import annotations
import argparse, datetime, json, math, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file


from rumifold.model import RumiFold, SINK, keys_values, _Prefix
from rf_readers import RumiFoldCodeAgent
from rf_train_n2c import make_n2c_messages, build_target_code
from rf_train_n2c_ddp import load_rank_esmc_shards, eval_n2c_ddp

PROJ = Path(__file__).resolve().parent.parent
CACHE = Path(os.environ.get("RFRL_ESMC_CACHE", "esmc_cache"))
END_TOK = "<|im_end|>"


# --------------------------------------------------------------------------------------------------------------
# Batched writer forward (residue_indexed / kv_cache readers), numerically matching RumiFoldCodeAgent.text_logits
# --------------------------------------------------------------------------------------------------------------
def batched_target_logits(agent: RumiFoldCodeAgent, ids_list: list[torch.Tensor], folds: list, prompt_lens: list[int],
                          return_hidden: bool = False):
    """For each sample b returns logits [len(ids_b) - prompt_len_b, vocab] predicting ids_b[prompt_len_b:],
    i.e. exactly text_logits(ids_b, fold_b)[prompt_len_b - 1 : len(ids_b) - 1], but in one padded batch."""
    assert agent.reader in ("residue_indexed", "kv_cache"), "batched path supports residue_indexed / kv_cache"
    agent.set_writer_active(True)
    qwen = agent.rf.fold_model.qwen
    dev = agent.rf.lm_head_weight.device
    W = agent.rf.lm_head_weight
    embed = qwen.get_input_embeddings()
    B = len(ids_list)

    zero = torch.zeros(1, dtype=torch.long, device=dev)
    sink = qwen(inputs_embeds=embed(torch.tensor([[SINK]], device=dev)), position_ids=zero[None],
                use_cache=False, output_hidden_states=True)
    sink_kv = keys_values(qwen, sink.hidden_states, zero)
    first = (sink.last_hidden_state[0] @ W.T)[0]
    dtype = sink.last_hidden_state.dtype

    # Per-sample prefix KV (sink + residues) -> padded [B, Hkv, Pmax, D] per layer
    per_kv, P_list = [], []
    for fold in folds:
        rkv = keys_values(qwen, fold.hidden, fold.positions)
        per_kv.append(rkv)
        P_list.append(1 + rkv[0][0].shape[2])
    Pmax = max(P_list)
    kv = []
    for l in range(len(qwen.layers)):
        ks, vs = [], []
        for b in range(B):
            k = torch.cat([sink_kv[l][0], per_kv[b][l][0]], 2)
            v = torch.cat([sink_kv[l][1], per_kv[b][l][1]], 2)
            pad = Pmax - k.shape[2]
            if pad:
                k = F.pad(k, (0, 0, 0, pad)); v = F.pad(v, (0, 0, 0, pad))
            ks.append(k); vs.append(v)
        kv.append((torch.cat(ks, 0), torch.cat(vs, 0)))
    del per_kv

    # Per-sample query sequence (text tokens interleaved with inline residue rows)
    qs, is_text_list, starts = [], [], []
    for ids, fold in zip(ids_list, folds):
        emb = embed(ids)
        inline_map = {}
        rows = None
        if agent.reader == "residue_indexed":
            rows = agent._get_inline_rows(fold, emb.dtype)
            for pos_idx, res_idx in agent.rf.addresses.find(ids.tolist(), len(rows)):
                inline_map[pos_idx] = res_idx
        parts, is_text = [], []
        for i in range(1, len(ids)):
            parts.append(emb[i:i + 1]); is_text.append(True)
            if i in inline_map:
                r = inline_map[i]
                parts.append(rows[r:r + 1]); is_text.append(False)
        qs.append(torch.cat(parts)); is_text_list.append(is_text)
        starts.append(int(fold.positions.max()) + 1)
    n_list = [len(q) for q in qs]
    Tmax = max(n_list)
    Q = torch.stack([F.pad(q, (0, 0, 0, Tmax - len(q))) for q in qs])  # [B, Tmax, dim]
    pos = torch.stack([s + torch.arange(Tmax, device=dev) for s in starts])  # [B, Tmax]

    neg = torch.finfo(dtype).min
    mask = torch.zeros(B, 1, Tmax, Pmax + Tmax, device=dev, dtype=dtype)
    for b, P in enumerate(P_list):
        if P < Pmax:
            mask[b, :, :, P:Pmax] = neg
    mask[:, :, :, Pmax:] = torch.triu(torch.full((Tmax, Tmax), neg, device=dev, dtype=dtype), diagonal=1)

    rope = qwen.rotary_emb(Q, pos)
    cache = _Prefix(kv)
    h = Q
    for layer in qwen.layers:
        def _step(x, layer=layer):
            out = layer.forward(x, attention_mask=mask, position_ids=pos, past_key_values=cache,
                                use_cache=False, position_embeddings=rope)
            return out[0] if isinstance(out, tuple) else out
        if torch.is_grad_enabled() and agent.training:
            h = torch.utils.checkpoint.checkpoint(_step, h, use_reentrant=False)
        else:
            h = _step(h)
    h = qwen.norm(h)

    outs = []
    for b in range(B):
        n, Pl, L_ids = n_list[b], prompt_lens[b], len(ids_list[b])
        text = torch.nonzero(torch.tensor(is_text_list[b], device=dev)).flatten()
        predictor = torch.cat([text[1:] - 1, torch.tensor([n - 1], device=dev)])
        # full logits row k (k>=1) = h[predictor[k-1]]; we need rows Pl-1 .. L_ids-2
        if Pl - 1 == 0:
            sel = predictor[0: L_ids - 2]
            lg = torch.cat([first[None], h[b, sel] @ W.T])
        else:
            sel = predictor[Pl - 2: L_ids - 2]
            if return_hidden:  # hidden state that predicts each target token (caller projects onto the tokens it needs)
                outs.append(h[b, sel]); continue
            lg = h[b, sel] @ W.T
        outs.append(lg.float())
    return outs


def enable_fast_lora(agent: RumiFoldCodeAgent) -> int:
    """Writer pass only: use a bf16 copy of (base + frozen RumiFold LoRA) and run the writer LoRA in bf16 with its
    fp32 master weights cast per call. Removes the per-projection fp32 activation casts, which dominate step time.
    The folding pass (writer inactive) still uses the original fp32 LoRA path, so folds are unchanged."""
    import types
    from rf_readers import WriterLoRAWrapper

    def fwd(self, x):
        if self.writer_active and not self._merged:
            y = F.linear(x, self._fast_w, self.orig.base.bias)
            return y + F.linear(F.linear(x, (self.wa.weight * self.scale).to(x.dtype)), self.wb.weight.to(x.dtype))
        return WriterLoRAWrapper.forward(self, x)

    n = 0
    for m in agent.modules():
        if isinstance(m, WriterLoRAWrapper):
            with torch.no_grad():
                w = m.orig.base.weight
                delta = (m.orig.b.weight @ m.orig.a.weight) * m.orig.scale
                m._fast_w = (w.float() + delta).to(w.dtype).contiguous()
            m.forward = types.MethodType(fwd, m)
            n += 1
    return n


def _build_target(args_tuple):
    ca, writer_mode, angle_q, tau, use_addr, n_contacts, mode, seed, dart_window, dart_nsm = args_tuple
    if mode == "dart_ef":
        from n2c_dart import build_dart_ef_pieces
        return build_dart_ef_pieces(ca, seed=seed, angle_q=angle_q, window=dart_window, noise_scale_max=dart_nsm)
    if mode == "dart":
        from n2c_dart import build_dart_target
        return build_dart_target(ca, seed=seed, angle_q=angle_q, window=dart_window, noise_scale_max=dart_nsm,
                                 use_addressing=use_addr)
    return build_target_code(ca, writer_mode, angle_q=angle_q, tau=tau, use_addressing=use_addr, n_contacts=n_contacts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--train_jsonl", default=str(PROJ / "data/clean_splits/train_150k_clean_v3.jsonl"))
    ap.add_argument("--esmc_dirs", nargs="+", required=True)
    ap.add_argument("--reader", choices=["residue_indexed", "kv_cache"], default="residue_indexed")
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
    ap.add_argument("--micro_bs", type=int, default=4, help="proteins per batched forward on each rank")
    ap.add_argument("--grad_accum", type=int, default=1, help="batched forwards per step on each rank")
    ap.add_argument("--target_mode", choices=["standard", "dart", "dart_ef"], default="standard",
                    help="dart = noise-injected corrective residue-step targets (see n2c_dart.py)")
    ap.add_argument("--ef_version", type=int, default=1, help="2 = add the fold look-ahead block to execution feedback")
    ap.add_argument("--dart_window", type=int, default=12, help="residues used to locate the drifted chain (0 = whole prefix)")
    ap.add_argument("--dart_noise_scale_max", type=float, default=1.5, help="per-protein noise scale ~ U(0, this) x model-level error")
    ap.add_argument("--baseline_eval", default="", help="per-protein eval JSON with 'records' for a paired delta at each eval")
    ap.add_argument("--eval_mode", choices=["batched", "legacy"], default="batched",
                    help="batched = decode each rank's eval proteins together (n2c_ef_infer.eval_many_ddp)")
    ap.add_argument("--eval_bs", type=int, default=8)
    ap.add_argument("--n_len_bins", type=int, default=8)
    ap.add_argument("--max_batch_tokens", type=int, default=9000, help="split a micro-batch above this many tokens")
    ap.add_argument("--target_workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--max_len", type=int, default=200)
    ap.add_argument("--max_new_tokens", type=int, default=3600)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--n_eval", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init_ckpt", default="")
    ap.add_argument("--do_controls", action="store_true")
    ap.add_argument("--resume_ckpt", default="", help="trainable weights to resume from (e.g. step_200.pt)")
    ap.add_argument("--start_step", type=int, default=0, help="last completed step of the run being resumed")
    ap.add_argument("--rewarm_steps", type=int, default=20, help="LR re-warmup when resuming without optimizer state")
    ap.add_argument("--resume_opt", default="", help="optimizer state (opt_last.pt) to restore, if available")
    ap.add_argument("--no_fast_lora", action="store_true", help="keep the original fp32 LoRA path in the writer pass")
    ap.add_argument("--max_steps_this_run", type=int, default=0, help="stop after this many steps (benchmarking)")
    args = ap.parse_args()
    import n2c_dart; n2c_dart.EF_VERSION = args.ef_version

    # Start the target-builder workers BEFORE CUDA/NCCL initialise, so the forked children are clean.
    import multiprocessing as mp
    pool = ProcessPoolExecutor(max_workers=args.target_workers, mp_context=mp.get_context("fork"))
    list(pool.map(abs, range(args.target_workers * 2)))

    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(hours=3))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")

    random.seed(args.seed + rank * 1009 + args.start_step)
    np.random.seed(args.seed + rank * 1009 + args.start_step)
    torch.manual_seed(args.seed + rank * 1009 + args.start_step)

    out_dir = PROJ / "results/rumifold_code" / args.name
    eff_batch = world_size * args.micro_bs * args.grad_accum
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg_name = "config.json" if args.start_step == 0 else f"config_resume_{args.start_step}.json"
        (out_dir / cfg_name).write_text(json.dumps({**vars(args), "world_size": world_size, "trainer": "fast"}, indent=2))
        print(
            f"=== N2C DDP FAST Trainer [{args.name}] world={world_size} mode={args.writer_mode} tau={args.tau} "
            f"win={args.inline_window}(sym={args.symmetric_window}) micro_bs={args.micro_bs} accum={args.grad_accum} "
            f"eff_batch={eff_batch} steps={args.steps} start_step={args.start_step} ===",
            flush=True,
        )
    dist.barrier()

    rf = RumiFold.from_pretrained(os.environ.get("RUMIFOLD_BASE", "rumifold-95k"), device=f"cuda:{local_rank}")
    use_addr = (not args.no_addressing) and (args.reader == "residue_indexed")
    agent = RumiFoldCodeAgent(
        rf, reader=args.reader, state_source="final", adapt_mode="frozen_folder",
        writer_rank=args.writer_rank, inline_window=args.inline_window, symmetric_window=args.symmetric_window,
    )
    load_path = args.resume_ckpt or args.init_ckpt
    if load_path:
        agent.load_trainable(load_path)
        if rank == 0:
            print(f"Loaded trainable weights <- {load_path}", flush=True)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if not args.no_fast_lora:
        n_fast = enable_fast_lora(agent)
        if rank == 0:
            print(f"fast LoRA path enabled on {n_fast} projections", flush=True)

    trainable = list(agent.trainable_parameters())
    for p in trainable:
        dist.broadcast(p.data, src=0)

    train_embs = load_rank_esmc_shards(args.esmc_dirs, rank, world_size)
    all_rows = [json.loads(l) for l in open(args.train_jsonl)]
    train_rows = [r for r in all_rows if r["id"] in train_embs and 45 <= len(r["sequence"]) <= args.max_len]
    del all_rows
    print(f"[rank {rank}] Train pool on this rank: {len(train_rows)} proteins (45..{args.max_len}aa)", flush=True)

    # Global length histogram -> shared quantile bins
    hist = torch.zeros(args.max_len + 1, dtype=torch.float64, device=dev)
    for r in train_rows:
        hist[len(r["sequence"])] += 1
    dist.all_reduce(hist)
    cdf = (hist.cumsum(0) / hist.sum()).cpu().numpy()
    edges = [45] + [int(np.searchsorted(cdf, q)) for q in np.linspace(0, 1, args.n_len_bins + 1)[1:-1]] + [args.max_len + 1]
    edges = sorted(set(edges))
    bins = [[r for r in train_rows if lo <= len(r["sequence"]) < hi] for lo, hi in zip(edges[:-1], edges[1:])]
    gcount = torch.tensor([len(b) for b in bins], dtype=torch.float64, device=dev)
    dist.all_reduce(gcount)
    bin_p = (gcount / gcount.sum()).cpu().numpy()
    if rank == 0:
        print(f"Length bins {edges} | global counts {gcount.long().tolist()}", flush=True)

    dev_embs = load_file(str(CACHE / "dev_val.safetensors"))
    dev_rows = [json.loads(l) for l in open(PROJ / "data/clean_splits/dev_val.jsonl")]
    base_by_id = {}
    if args.baseline_eval and Path(args.baseline_eval).exists():
        base_by_id = {r["id"]: r for r in json.loads(Path(args.baseline_eval).read_text()).get("records", []) if "id" in r}

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    opt_restored = False
    if args.resume_opt and Path(args.resume_opt).exists():
        opt.load_state_dict(torch.load(args.resume_opt, map_location=dev))
        opt_restored = True
        if rank == 0:
            print(f"Restored optimizer state <- {args.resume_opt}", flush=True)
    tok = rf.tok
    end_id = tok.convert_tokens_to_ids(END_TOK)
    rng = random.Random(args.seed + rank * 7919 + args.start_step)
    shared_rng = np.random.default_rng(args.seed + 424242 + args.start_step)  # identical on all ranks

    def lr_at(step: int) -> float:
        warm = min(60, args.steps // 10)
        if step <= warm:
            return args.lr * (step / max(1, warm))
        prog = (step - warm) / max(1, args.steps - warm)
        return args.lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    history, best_tm = [], -1.0
    hist_path = out_dir / "history.json"
    if args.start_step > 0 and hist_path.exists():
        history = [h for h in json.loads(hist_path.read_text()) if h.get("step", 0) <= args.start_step]
        if history:
            best_tm = max(h["gen_tm"] for h in history)
    t0 = time.time()
    last_step = args.steps if not args.max_steps_this_run else min(args.steps, args.start_step + args.max_steps_this_run)

    for step in range(args.start_step + 1, last_step + 1):
        lr_cur = lr_at(step)
        if args.start_step > 0 and not opt_restored and args.rewarm_steps > 0:
            lr_cur *= min(1.0, (step - args.start_step) / args.rewarm_steps)  # fresh Adam moments: brief re-warmup
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        agent.train()
        opt.zero_grad(set_to_none=True)
        tot_ce, tot_toks, n_seen = 0.0, 0, 0
        n_per_step = args.micro_bs * args.grad_accum

        for _ in range(args.grad_accum):
            b_idx = int(shared_rng.choice(len(bins), p=bin_p))
            pool_b = bins[b_idx] if bins[b_idx] else train_rows
            batch = [rng.choice(pool_b) for _ in range(args.micro_bs)]

            folds, futs = [], []
            for r in batch:
                with torch.no_grad():
                    fold = agent.fold_protein(train_embs[r["id"]].to(dev), grad=False)
                folds.append(fold)
                if args.target_source == "rf_pred" or (args.target_source == "mix50" and rng.random() < 0.5):
                    ca_src = fold.translation.float().cpu().numpy().astype(np.float32)
                    if ca_src.ndim == 3:
                        ca_src = ca_src[0]
                else:
                    ca_src = np.load(r["npz_path"])["ca"].astype(np.float32)
                futs.append(pool.submit(_build_target, (ca_src, args.writer_mode, args.angle_q, args.tau, use_addr, args.n_contacts,
                                                        args.target_mode, rng.getrandbits(31), args.dart_window, args.dart_noise_scale_max)))

            ids_list, prompt_lens, tgts = [], [], []
            for r, fu in zip(batch, futs):
                target = fu.result()
                msgs = make_n2c_messages(r["sequence"], args.writer_mode)
                prompt = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
                prompt = list(prompt["input_ids"]) if hasattr(prompt, "keys") else list(prompt)
                if isinstance(target, list):  # (text, is_feedback) pieces: feedback tokens are inputs only
                    tgt_ids, labels = [], []
                    for text, is_fb in target:
                        t_ids = tok.encode(text, add_special_tokens=False)
                        tgt_ids += t_ids
                        labels += ([-100] * len(t_ids)) if is_fb else t_ids
                    tgt_ids.append(end_id); labels.append(end_id)
                else:
                    tgt_ids = tok.encode(target, add_special_tokens=False) + [end_id]
                    labels = tgt_ids
                ids_list.append(torch.tensor(prompt + tgt_ids, device=dev))
                prompt_lens.append(len(prompt))
                tgts.append(torch.tensor(labels, device=dev))
                tot_toks += len(tgt_ids)

            # split into sub-batches under a token budget (memory guard for batches of long proteins)
            groups, cur, cur_tok = [], [], 0
            for j, ids in enumerate(ids_list):
                if cur and cur_tok + len(ids) > args.max_batch_tokens:
                    groups.append(cur); cur, cur_tok = [], 0
                cur.append(j); cur_tok += len(ids)
            groups.append(cur)
            for g in groups:
                logits = batched_target_logits(agent, [ids_list[j] for j in g], [folds[j] for j in g], [prompt_lens[j] for j in g])
                losses = [F.cross_entropy(lg, tgts[j], ignore_index=-100) for lg, j in zip(logits, g)]
                loss = torch.stack(losses).sum() / n_per_step
                loss.backward()
                tot_ce += float(sum(l.detach().item() for l in losses)) / n_per_step
                del logits, losses, loss
            n_seen += len(batch)
            del folds

        for p in trainable:
            if p.grad is None:
                p.grad = torch.zeros_like(p.data)
            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        ce_t = torch.tensor([tot_ce, float(tot_toks / max(1, n_seen))], device=dev)
        dist.all_reduce(ce_t, op=dist.ReduceOp.AVG)
        if rank == 0 and (step == args.start_step + 1 or step % 25 == 0):
            el = time.time() - t0
            done = step - args.start_step
            print(
                f"[{args.name}] step={step:4d}/{args.steps} | ce={ce_t[0].item():.4f} | lr={lr_cur:.2e} | "
                f"mean_toks={int(ce_t[1].item())} | {el/60:.1f}m | {el/done:.2f}s/step",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            if rank == 0:                                    # save before eval so an eval crash never loses training
                agent.save_trainable(str(out_dir / f"step_{step}.pt"))
                torch.save(opt.state_dict(), out_dir / "opt_last.pt")
                (out_dir / "opt_last_step.txt").write_text(str(step))
            if args.eval_mode == "batched":
                from n2c_ef_infer import eval_many_ddp
                ev = eval_many_ddp(agent, dev_rows, dev_embs, args.writer_mode, rank=rank, world_size=world_size,
                                   max_new_tokens=args.max_new_tokens, n_eval=args.n_eval,
                                   use_feedback=(args.target_mode == "dart_ef"), eval_bs=args.eval_bs)
            elif args.target_mode == "dart_ef":
                from n2c_ef_infer import eval_n2c_ef_ddp
                ev = eval_n2c_ef_ddp(agent, dev_rows, dev_embs, args.writer_mode, rank=rank, world_size=world_size,
                                     max_new_tokens=args.max_new_tokens, n_eval=args.n_eval)
            else:
                ev = eval_n2c_ddp(
                    agent, dev_rows, dev_embs, args.writer_mode, rank=rank, world_size=world_size,
                    max_new_tokens=args.max_new_tokens, n_eval=args.n_eval, do_controls=args.do_controls,
                )
            if rank == 0:
                ev["step"] = step
                ev["train_ce"] = round(float(ce_t[0].item()), 4)
                recs = ev.pop("records", [])
                if base_by_id:
                    d = np.array([(r["gen_tm"] - base_by_id[r["id"]]["gen_tm"], r["gen_ld"] - base_by_id[r["id"]]["gen_ld"])
                                  for r in recs if r["id"] in base_by_id])
                    if len(d) > 1:
                        se = d.std(axis=0, ddof=1) / math.sqrt(len(d))
                        ev.update(paired_n=len(d), d_tm_vs_base=float(d[:, 0].mean()), d_tm_vs_base_se=float(se[0]),
                                  d_lddt_vs_base=float(d[:, 1].mean()), d_lddt_vs_base_se=float(se[1]),
                                  win_rate_vs_base=float((d[:, 0] > 0).mean()))
                (out_dir / f"eval_step{step}.json").write_text(json.dumps({"step": step, **ev, "records": recs}, indent=1))
                history.append(ev)
                print(
                    f"  >>> N2C-DDP EVAL step={step} (n={ev['n_eval']}) | nat_TM={ev['native_tm']:.4f} (lDDT={ev['native_lddt']:.4f}) | "
                    f"GEN_TM={ev['gen_tm']:.4f} ({100*ev['ratio_tm']:.1f}%) | GEN_lDDT={ev['gen_lddt']:.4f} ({100*ev['ratio_lddt']:.1f}%) | "
                    f"val={100*ev['valid']:.1f}% | toks={ev['mean_toks']:.0f} | cov={100*ev['motif_cov']:.1f}% | "
                    f"match8={ev.get('match8_tm',0):.4f} swap8={ev.get('swap8_tm',0):.4f} | wall={ev['wall_sec']:.0f}s",
                    flush=True,
                )
                if "paired_n" in ev:
                    print(f"  >>> PAIRED vs baseline (n={ev['paired_n']}): dTM={ev['d_tm_vs_base']:+.4f} +/- {ev['d_tm_vs_base_se']:.4f} | "
                          f"dlDDT={ev['d_lddt_vs_base']:+.4f} +/- {ev['d_lddt_vs_base_se']:.4f} | TM win-rate={100*ev['win_rate_vs_base']:.0f}%", flush=True)
                agent.save_trainable(str(out_dir / f"step_{step}.pt"))
                torch.save(opt.state_dict(), out_dir / "opt_last.pt")
                (out_dir / "opt_last_step.txt").write_text(str(step))
                if ev["gen_tm"] > best_tm:
                    best_tm = ev["gen_tm"]
                    agent.save_trainable(str(out_dir / "best.pt"))
                hist_path.write_text(json.dumps(history, indent=2))
            dist.barrier()

    pool.shutdown(wait=False, cancel_futures=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
