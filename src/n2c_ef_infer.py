"""Execution-feedback (EF) decoding + DDP eval for N2C programs trained with n2c_dart.build_dart_ef_pieces.

During greedy decoding, whenever the model ends an OPS step with ';' and the built chain reaches a feedback point
(n2c_dart.needs_feedback), the partial OPS is executed and n2c_dart.feedback_text(...) is force-fed as tokens,
exactly as the feedback pieces appeared (loss-masked) in training. Inline residue rows are fed on address
closure exactly as in RumiFoldCodeAgent.generate_batch.
"""
from __future__ import annotations
import re, time
from collections import deque
import numpy as np
import torch
import torch.distributed as dist
from transformers import DynamicCache

from rumifold.model import STOP
import fold_kit, n2c_kit
from n2c_dart import feedback_text, needs_feedback, fold_ca
from sandbox_3d import extract_python_code
from standalone_contract import run_standalone_fold
from rf_train_n2c import make_n2c_messages

_OPS_RE = re.compile(r'OPS\s*=\s*"([^"]*)$')


def _built_points(text: str):
    m = _OPS_RE.search(text)
    if not m:
        return None
    ch = n2c_kit.N2CChain(3.80, 3.80, 110.0)
    try:
        ch.run_ops(m.group(1))
    except Exception:
        return None
    return np.asarray(ch._pts, dtype=np.float64)


@torch.inference_mode()
def generate_ef(agent, messages, fold, max_new_tokens: int = 3600, temperature: float = 0.0, use_feedback: bool = True):
    tok = agent.rf.tok
    with agent.merged_inference():
        qwen = agent.rf.fold_model.qwen
        dev = agent.rf.lm_head_weight.device
        embed = qwen.get_input_embeddings()
        W = agent.rf.lm_head_weight
        ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        ids = list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)
        emb = embed(torch.tensor(ids, device=dev))
        dtype = emb.dtype

        cache = DynamicCache()
        kv = agent.rf._prefix(fold)
        P = kv[0][0].shape[2]
        for l, (k, v) in enumerate(kv):
            cache.update(k, v, l)
        start = int(fold.positions.max()) + 1
        rows, L = None, 0
        if agent.reader == "residue_indexed":
            rows = agent._get_inline_rows(fold, dtype)
            L = len(rows)
            at = dict(agent.rf.addresses.find(ids, L))
            parts = []
            for i in range(1, len(ids)):
                parts.append(emb[i:i + 1])
                if i in at:
                    parts.append(rows[at[i]:at[i] + 1])
            q = torch.cat(parts)
        else:
            q = emb[1:]
        n = len(q)
        pos = start + torch.arange(n, device=dev)
        mask = torch.zeros(n, P + n, device=dev, dtype=dtype)
        mask[:, P:] = torch.triu(torch.full((n, n), torch.finfo(dtype).min, device=dev, dtype=dtype), diagonal=1)
        h_all = agent._run_text_layers(qwen, q, pos, mask, kv_prefix=None, cross_kvs=None, cache=cache)
        last_h = h_all[-1]
        next_pos = start + n

        def feed(e):
            nonlocal last_h, next_pos
            h = agent._run_text_layers_batched(qwen, e.view(1, 1, -1), torch.tensor([[next_pos]], device=dev), mask=None, cache=cache)
            last_h = h[0, -1]
            next_pos += 1

        ad = agent.rf.addresses
        new, fed, forced, fb_done = [], set(), deque(), set()
        n_forced = 0
        text_so_far = ""
        while len(new) - n_forced < max_new_tokens:
            if forced:
                t = forced.popleft()
                new.append(t); n_forced += 1
                feed(embed(torch.tensor([t], device=dev))[0])
                continue
            logits = (last_h @ W.T).float()
            if temperature > 0:
                t = int(torch.multinomial(torch.softmax(logits / temperature, -1), 1).item())
            else:
                t = int(logits.argmax().item())
            if t in STOP:
                break
            new.append(t)
            t_emb = embed(torch.tensor([t], device=dev))[0]
            if rows is not None:
                tail = (ids[-16:] + new)[-16:]
                off = (len(ids) + len(new)) - len(tail)
                hit = ad.closed(tail, L)
                if hit is not None and (off + hit[0]) not in fed:
                    fed.add(off + hit[0])
                    feed(rows[hit[1]])
                    if ROW_REPREDICT:
                        new.pop()      # token after the row is re-predicted from the row, exactly as in training
                        continue
            feed(t_emb)
            if use_feedback:
                piece = tok.decode([t])
                if piece.endswith(";"):
                    text_so_far = tok.decode(new)
                    pts = _built_points(text_so_far)
                    if pts is not None and len(pts) >= 3 and needs_feedback(len(pts)) and len(pts) not in fb_done:
                        fb_done.add(len(pts))
                        forced.extend(tok.encode(feedback_text(pts, F=fold_ca(fold)), add_special_tokens=False))
        return tok.decode(new, skip_special_tokens=True).strip(), len(new) - n_forced


def eval_n2c_ef_ddp(agent, dev_rows, dev_embs, writer_mode, rank, world_size, max_new_tokens=3600, n_eval=64,
                    use_feedback=True) -> dict:
    agent.eval()
    dev = agent.rf.lm_head_weight.device
    sub = dev_rows[:n_eval]
    t0 = time.time()
    local = []
    for idx in range(rank, len(sub), world_size):
        r = sub[idx]
        pid, seq = r["id"], r["sequence"]
        ca_gt = np.load(r["npz_path"])["ca"].astype(np.float32)
        with torch.no_grad():
            fold = agent.fold_protein(dev_embs[pid].to(dev), grad=False)
        ca_rf = fold.translation.float().cpu().numpy().astype(np.float32)
        ca_rf = ca_rf[0] if ca_rf.ndim == 3 else ca_rf
        m_nat = fold_kit.eval_3d_fold(ca_rf, ca_gt)
        raw, n_toks = generate_ef(agent, make_n2c_messages(seq, writer_mode), fold, max_new_tokens=max_new_tokens,
                                  use_feedback=use_feedback)
        code = extract_python_code(raw) or raw
        sres = run_standalone_fold(code, seq, msa=None, timeout_sec=15.0)
        if sres["status"] == "ok":
            m = fold_kit.eval_3d_fold(sres["coords"], ca_gt)
            m_rf = fold_kit.eval_3d_fold(sres["coords"], ca_rf)
            gen_tm, gen_ld, val, tm_rf = m["tm_score"], m["lddt"], 1.0, m_rf["tm_score"]
        else:
            gen_tm, gen_ld, val, tm_rf = 0.0, 0.0, 0.0, 0.0
        local.append({"idx": idx, "id": pid, "L": len(seq), "nat_tm": m_nat["tm_score"], "nat_ld": m_nat["lddt"],
                      "gen_tm": gen_tm, "gen_ld": gen_ld, "tm_vs_rf": tm_rf, "val": val, "toks": n_toks, "cov": 0.0})
    gathered = [None] * world_size
    dist.all_gather_object(gathered, local)
    recs = sorted([x for g in gathered for x in g], key=lambda d: d["idx"])
    a = lambda k: np.array([x[k] for x in recs], dtype=float)
    res = {
        "n_eval": len(recs), "native_tm": float(a("nat_tm").mean()), "native_lddt": float(a("nat_ld").mean()),
        "gen_tm": float(a("gen_tm").mean()), "gen_lddt": float(a("gen_ld").mean()),
        "tm_vs_rf": float(a("tm_vs_rf").mean()),
        "ratio_tm": float(a("gen_tm").mean() / max(1e-6, a("nat_tm").mean())),
        "ratio_lddt": float(a("gen_ld").mean() / max(1e-6, a("nat_ld").mean())),
        "valid": float(a("val").mean()), "mean_toks": float(a("toks").mean()), "motif_cov": 0.0,
        "gen_tm_se": float(a("gen_tm").std() / np.sqrt(max(1, len(recs)))),
        "wall_sec": float(time.time() - t0), "records": recs,
    }
    return res


# ----------------------------------------------------------------------------------------------------------------
# Batched multi-protein greedy decoding (throughput): lanes = different proteins, each with its own RumiFold
# prefix, prompt, inline-row feeding and (optionally) execution-feedback injection. Per-lane prefill caches are
# right-padded to a common length and the padding is masked; every decode step feeds exactly one embedding per
# lane (token, inline row, forced feedback token, or a dummy for finished lanes), as generate_ef does for one lane.
# ----------------------------------------------------------------------------------------------------------------
# Training predicts the token after an address from the inline residue row; the old decode chose it from the address's
# last digit (an untrained position) and then fed the row. ROW_REPREDICT=True matches training.
ROW_REPREDICT = True


def _prefill_lane(agent, qwen, embed, messages, fold):
    tok = agent.rf.tok
    dev = agent.rf.lm_head_weight.device
    ids = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
    ids = list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)
    emb = embed(torch.tensor(ids, device=dev))
    dtype = emb.dtype
    cache = DynamicCache()
    kv = agent.rf._prefix(fold)
    P = kv[0][0].shape[2]
    for l, (k, v) in enumerate(kv):
        cache.update(k, v, l)
    start = int(fold.positions.max()) + 1
    rows, L = None, 0
    if agent.reader == "residue_indexed":
        rows = agent._get_inline_rows(fold, dtype)
        L = len(rows)
        at = dict(agent.rf.addresses.find(ids, L))
        parts = []
        for i in range(1, len(ids)):
            parts.append(emb[i:i + 1])
            if i in at:
                parts.append(rows[at[i]:at[i] + 1])
        q = torch.cat(parts)
    else:
        q = emb[1:]
    n = len(q)
    pos = start + torch.arange(n, device=dev)
    mask = torch.zeros(n, P + n, device=dev, dtype=dtype)
    mask[:, P:] = torch.triu(torch.full((n, n), torch.finfo(dtype).min, device=dev, dtype=dtype), diagonal=1)
    h_all = agent._run_text_layers(qwen, q, pos, mask, kv_prefix=None, cross_kvs=None, cache=cache)
    kvs = [(cache.layers[l].keys, cache.layers[l].values) if hasattr(cache, "layers") else (cache.key_cache[l], cache.value_cache[l])
           for l in range(len(qwen.layers))]
    return dict(ids=ids, rows=rows, L=L, last_h=h_all[-1], next_pos=start + n, kvs=kvs, S=kvs[0][0].shape[2],
                fold_ca=fold_ca(fold))


@torch.inference_mode()
def generate_many(agent, messages_list, folds, max_new_tokens: int = 3600, use_feedback: bool = False):
    tok = agent.rf.tok
    B = len(messages_list)
    with agent.merged_inference():
        qwen = agent.rf.fold_model.qwen
        dev = agent.rf.lm_head_weight.device
        embed = qwen.get_input_embeddings()
        W = agent.rf.lm_head_weight
        lanes = [_prefill_lane(agent, qwen, embed, m, f) for m, f in zip(messages_list, folds)]
        dtype = lanes[0]["last_h"].dtype
        Smax = max(x["S"] for x in lanes)
        cache = DynamicCache()
        for l in range(len(qwen.layers)):
            ks, vs = [], []
            for x in lanes:
                k, v = x["kvs"][l]
                pad = Smax - k.shape[2]
                ks.append(F_pad(k, pad)); vs.append(F_pad(v, pad))
            cache.update(torch.cat(ks, 0), torch.cat(vs, 0), l)
        for x in lanes:
            del x["kvs"]
        max_steps = max_new_tokens * 2 + 512
        neg = torch.finfo(dtype).min
        mask = torch.zeros(B, 1, 1, Smax + max_steps, device=dev, dtype=dtype)
        for b, x in enumerate(lanes):
            if x["S"] < Smax:
                mask[b, :, :, x["S"]:Smax] = neg
        last_h = torch.stack([x["last_h"] for x in lanes])
        next_pos = torch.tensor([[x["next_pos"]] for x in lanes], device=dev, dtype=torch.long)
        ad = agent.rf.addresses
        dummy = embed(torch.tensor([next(iter(STOP))], device=dev))[0]
        st = [dict(new=[], fed=set(), forced=deque(), fb_done=set(), done=False, queued=None, n_forced=0) for _ in range(B)]
        for step in range(max_steps):
            logits = (last_h @ W.T).float()
            greedy = logits.argmax(-1).tolist()
            embs = []
            for b, s in enumerate(st):
                x = lanes[b]
                if s["done"]:
                    embs.append(dummy); continue
                if s["queued"] is not None:
                    embs.append(s["queued"]); s["queued"] = None; continue
                if s["forced"]:
                    t = s["forced"].popleft(); s["new"].append(t); s["n_forced"] += 1
                    embs.append(embed(torch.tensor([t], device=dev))[0]); continue
                t = greedy[b]
                if t in STOP or len(s["new"]) - s["n_forced"] >= max_new_tokens:
                    s["done"] = True; embs.append(dummy); continue
                s["new"].append(t)
                t_emb = embed(torch.tensor([t], device=dev))[0]
                hit = None
                if x["rows"] is not None:
                    tail = (x["ids"][-16:] + s["new"])[-16:]
                    off = (len(x["ids"]) + len(s["new"])) - len(tail)
                    h = ad.closed(tail, x["L"])
                    if h is not None and (off + h[0]) not in s["fed"]:
                        hit = h; s["fed"].add(off + h[0])
                if hit is not None and ROW_REPREDICT:
                    s["new"].pop(); embs.append(x["rows"][hit[1]])   # re-predict the next token from the row (as in training)
                    continue
                elif hit is not None:
                    embs.append(x["rows"][hit[1]]); s["queued"] = t_emb
                else:
                    embs.append(t_emb)
                if use_feedback and tok.decode([t]).endswith(";"):
                    pts = _built_points(tok.decode(s["new"]))
                    if pts is not None and len(pts) >= 3 and needs_feedback(len(pts)) and len(pts) not in s["fb_done"]:
                        s["fb_done"].add(len(pts))
                        s["forced"].extend(tok.encode(feedback_text(pts, F=x["fold_ca"]), add_special_tokens=False))
            if all(s["done"] for s in st):
                break
            e = torch.stack(embs).unsqueeze(1)
            h = agent._run_text_layers_batched(qwen, e, next_pos, mask=mask[:, :, :, :Smax + step + 1], cache=cache)
            last_h = h[:, -1, :]
            next_pos = next_pos + 1
        return [(tok.decode(s["new"], skip_special_tokens=True).strip(), len(s["new"]) - s["n_forced"]) for s in st]


def F_pad(k, pad):
    return torch.nn.functional.pad(k, (0, 0, 0, pad)) if pad else k


def eval_many_ddp(agent, dev_rows, dev_embs, writer_mode, rank, world_size, max_new_tokens=3600, n_eval=64,
                  use_feedback=False, eval_bs=8) -> dict:
    """Same metrics/records as eval_n2c_ef_ddp, but each rank decodes its proteins in batches of eval_bs."""
    agent.eval()
    dev = agent.rf.lm_head_weight.device
    sub = dev_rows[:n_eval]
    t0 = time.time()
    mine = list(range(rank, len(sub), world_size))
    local = []
    for c in range(0, len(mine), eval_bs):
        chunk = mine[c:c + eval_bs]
        folds, msgs, metas = [], [], []
        for idx in chunk:
            r = sub[idx]
            with torch.no_grad():
                fold = agent.fold_protein(dev_embs[r["id"]].to(dev), grad=False)
            ca_rf = fold.translation.float().cpu().numpy().astype(np.float32)
            ca_rf = ca_rf[0] if ca_rf.ndim == 3 else ca_rf
            ca_gt = np.load(r["npz_path"])["ca"].astype(np.float32)
            folds.append(fold); msgs.append(make_n2c_messages(r["sequence"], writer_mode)); metas.append((idx, r, ca_rf, ca_gt))
        outs = generate_many(agent, msgs, folds, max_new_tokens=max_new_tokens, use_feedback=use_feedback)
        del folds
        for (idx, r, ca_rf, ca_gt), (raw, n_toks) in zip(metas, outs):
            m_nat = fold_kit.eval_3d_fold(ca_rf, ca_gt)
            code = extract_python_code(raw) or raw
            sres = run_standalone_fold(code, r["sequence"], msa=None, timeout_sec=15.0)
            if sres["status"] == "ok":
                m = fold_kit.eval_3d_fold(sres["coords"], ca_gt); m_rf = fold_kit.eval_3d_fold(sres["coords"], ca_rf)
                gen_tm, gen_ld, val, tm_rf = m["tm_score"], m["lddt"], 1.0, m_rf["tm_score"]
            else:
                gen_tm, gen_ld, val, tm_rf = 0.0, 0.0, 0.0, 0.0
            local.append({"idx": idx, "id": r["id"], "L": len(r["sequence"]), "nat_tm": m_nat["tm_score"], "nat_ld": m_nat["lddt"],
                          "gen_tm": gen_tm, "gen_ld": gen_ld, "tm_vs_rf": tm_rf, "val": val, "toks": n_toks, "cov": 0.0})
    gathered = [None] * world_size
    dist.all_gather_object(gathered, local)
    recs = sorted([x for g in gathered for x in g], key=lambda d: d["idx"])
    a = lambda k: np.array([x[k] for x in recs], dtype=float)
    return {
        "n_eval": len(recs), "native_tm": float(a("nat_tm").mean()), "native_lddt": float(a("nat_ld").mean()),
        "gen_tm": float(a("gen_tm").mean()), "gen_lddt": float(a("gen_ld").mean()), "tm_vs_rf": float(a("tm_vs_rf").mean()),
        "ratio_tm": float(a("gen_tm").mean() / max(1e-6, a("nat_tm").mean())),
        "ratio_lddt": float(a("gen_ld").mean() / max(1e-6, a("nat_ld").mean())),
        "valid": float(a("val").mean()), "mean_toks": float(a("toks").mean()), "motif_cov": 0.0,
        "gen_tm_se": float(a("gen_tm").std() / np.sqrt(max(1, len(recs)))),
        "wall_sec": float(time.time() - t0), "records": recs,
    }
