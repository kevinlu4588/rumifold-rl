"""Single-GPU shard of a benchmark eval with the batched greedy decoder (fixed row-repredict decoder).

python scripts/bench_eval_v12.py CKPT BENCH OUT_JSON RANK WORLD [fb|nofb]
env: EF_VERSION (1|2), BENCH_MAX_LEN (default 1500), RUMIFOLD_BASE (default rumifold-95k), RFRL_BENCH_DIR, RFRL_ESMC_CACHE

Per protein we record: writer program vs truth (TM, lDDT, CA-RMSD after Kabsch, validity), writer vs the RumiFold
fold it reads (TM, lDDT), and the RumiFold fold itself vs truth (the frozen folder's ceiling for the writer).
"""
import json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, torch
from safetensors.torch import load_file
from rumifold.model import RumiFold
from rf_readers import RumiFoldCodeAgent
from rf_train_n2c import make_n2c_messages
from rf_train_n2c_ddp_fast import enable_fast_lora
import n2c_ef_infer
import n2c_dart
from sandbox_3d import extract_python_code
from standalone_contract import run_standalone_fold
import fold_kit
from bench_extra import fb_score

from bench_paths import BENCHES

CKPT, BENCH, OUT, RANK, WORLD = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
FB = (sys.argv[6] if len(sys.argv) > 6 else "fb") == "fb"
n2c_ef_infer.ROW_REPREDICT = True
n2c_dart.EF_VERSION = int(os.environ.get("EF_VERSION", "1"))
MAXL = int(os.environ.get("BENCH_MAX_LEN", "1500"))
dev = "cuda:0"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cuda.enable_cudnn_sdp(False)


def ca_rmsd(P, T):
    P = np.asarray(P, np.float64); T = np.asarray(T, np.float64)
    R, t = n2c_dart._kabsch(P, T)
    return float(np.sqrt(np.mean(np.sum((P @ R.T + t - T) ** 2, -1))))


jsonl, embf = BENCHES[BENCH]
rows = [json.loads(l) for l in open(jsonl)]
rows = [r for r in rows if len(r["sequence"]) <= MAXL]
order = sorted(range(len(rows)), key=lambda i: len(rows[i]["sequence"]))    # similar lengths batch together
mine = order[RANK::WORLD]
done = {}
if os.path.exists(OUT):
    done = {x["id"]: x for x in json.load(open(OUT))}

rf = RumiFold.from_pretrained(os.environ.get("RUMIFOLD_BASE", "rumifold-95k"), device=dev)
agent = RumiFoldCodeAgent(rf, reader="residue_indexed", state_source="final", adapt_mode="frozen_folder", writer_rank=128, inline_window=4)
agent.load_trainable(CKPT); enable_fast_lora(agent); agent.eval()
embs = load_file(embf)
recs = list(done.values())
t0 = time.time()
c = 0
while c < len(mine):
    L0 = len(rows[mine[c]]["sequence"])
    bs = 16 if L0 <= 300 else (6 if L0 <= 450 else 4)   # decode is per-step overhead bound: wider batches ~free
    idxs = [i for i in mine[c:c + bs] if rows[i]["id"] not in done]
    c += bs
    if not idxs:
        continue
    rr = [rows[i] for i in idxs]
    folds = [agent.fold_protein(embs[r["id"]].to(dev)) for r in rr]
    maxL = max(len(r["sequence"]) for r in rr)
    outs = n2c_ef_infer.generate_many(agent, [make_n2c_messages(r["sequence"], "motifs") for r in rr], folds,
                                      max_new_tokens=max(4800, 16 * maxL + 400), use_feedback=FB)
    for i, r, f, (raw, n) in zip(idxs, rr, folds, outs):
        ca_rf = n2c_dart.fold_ca(f).astype(np.float32)
        ca_gt = np.load(r["npz_path"])["ca"].astype(np.float32)
        ok_gt = np.all(np.isfinite(ca_gt), -1)
        s = run_standalone_fold(extract_python_code(raw) or raw, r["sequence"], msa=None, timeout_sec=60)
        rec = {"id": r["id"], "L": len(r["sequence"]), "toks": n}
        mn = fold_kit.eval_3d_fold(ca_rf[ok_gt], ca_gt[ok_gt])
        rec.update(nat_tm=mn["tm_score"], nat_ld=mn["lddt"], nat_rmsd=ca_rmsd(ca_rf[ok_gt], ca_gt[ok_gt]))
        rec["nat_rmsd_score"], rec["nat_fb"] = fb_score(ca_rf[ok_gt], ca_gt[ok_gt], mn["tm_score"], mn["lddt"])
        if s["status"] == "ok" and np.asarray(s["coords"]).shape == ca_gt.shape:
            P = np.asarray(s["coords"], np.float32)
            m = fold_kit.eval_3d_fold(P[ok_gt], ca_gt[ok_gt]); mr = fold_kit.eval_3d_fold(P, ca_rf)
            rec.update(val=1.0, gen_tm=m["tm_score"], gen_ld=m["lddt"], gen_rmsd=ca_rmsd(P[ok_gt], ca_gt[ok_gt]),
                       tm_vs_rf=mr["tm_score"], ld_vs_rf=mr["lddt"], clash=m["clash_frac"], bond_rmse=m["bond_rmse"])
            rec["rmsd_score"], rec["fb"] = fb_score(P[ok_gt], ca_gt[ok_gt], m["tm_score"], m["lddt"])
        else:
            rec.update(val=0.0, gen_tm=0.0, gen_ld=0.0, gen_rmsd=None, tm_vs_rf=0.0, ld_vs_rf=0.0, clash=None, bond_rmse=None)
        recs.append(rec); done[r["id"]] = rec
    del folds
    json.dump(recs, open(OUT, "w"))
    print(f"[{BENCH} r{RANK}] {len(recs)}/{len(mine)} L~{maxL} {time.time() - t0:.0f}s", flush=True)
json.dump(recs, open(OUT, "w"))
print("done", len(recs))
