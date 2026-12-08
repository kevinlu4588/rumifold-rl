"""C2F variant: single-GPU shard of a benchmark eval with the batched greedy decoder (fixed row-repredict decoder).

python scripts/bench_eval_c2f.py CKPT BENCH OUT_JSON RANK WORLD [fb|nofb]
env: BENCH_MAX_LEN (default 1500), BENCH_MIN_LEN (default 0), SAVE_DIR (write programs and C-alpha PDBs),
     RUMIFOLD_BASE (default rumifold-95k), RFRL_BENCH_DIR, RFRL_ESMC_CACHE

Per protein we record: writer program vs truth (TM, lDDT, CA-RMSD after Kabsch, validity), writer vs the RumiFold
fold it reads (TM, lDDT), and the RumiFold fold itself vs truth (the frozen folder's ceiling for the writer).
"""
import json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src" / "c2f"), str(ROOT / "src")]   # c2f modules shadow the shared ones
import numpy as np, torch
from safetensors.torch import load_file
from rumifold.model import RumiFold
from rf_readers import RumiFoldCodeAgent
from rf_train_n2c import make_n2c_messages
import n2c_dart
from sandbox_3d import extract_python_code
import standalone_contract
standalone_contract.SRC_DIR = ROOT / "src" / "c2f"          # sandboxed programs import the c2f n2c_kit (has coarse_fine)
standalone_contract.EXTRA_PATHS = [ROOT / "src"]
run_standalone_fold = standalone_contract.run_standalone_fold
import fold_kit
from bench_extra import fb_score
from bench_paths import BENCHES

CKPT, BENCH, OUT, RANK, WORLD = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
FB = (sys.argv[6] if len(sys.argv) > 6 else "fb") == "fb"
n2c_dart.EF_VERSION = int(os.environ.get("EF_VERSION", "1"))
MAXL = int(os.environ.get("BENCH_MAX_LEN", "1500"))
MINL = int(os.environ.get("BENCH_MIN_LEN", "0"))
SAVE_DIR = os.environ.get("SAVE_DIR")   # if set: write each final program (ID.py) and its C-alpha trace (ID.pdb) here
_AA3 = {"A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
        "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL"}


def save_prediction(pid, seq, code, coords):
    os.makedirs(SAVE_DIR, exist_ok=True)
    open(os.path.join(SAVE_DIR, f"{pid}.py"), "w").write(code if code.endswith("\n") else code + "\n")
    if coords is not None:
        with open(os.path.join(SAVE_DIR, f"{pid}.pdb"), "w") as fh:
            for i, (aa, (x, y, z)) in enumerate(zip(seq, np.asarray(coords, np.float32)), 1):
                fh.write(f"ATOM  {i:5d}  CA  {_AA3.get(aa, 'UNK')} A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n")
            fh.write("END\n")
from c2f_program import canonical_program
dev = "cuda:0"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cuda.enable_cudnn_sdp(False)


def ca_rmsd(P, T):
    P = np.asarray(P, np.float64); T = np.asarray(T, np.float64)
    R, t = n2c_dart._kabsch(P, T)
    return float(np.sqrt(np.mean(np.sum((P @ R.T + t - T) ** 2, -1))))


jsonl, embf = BENCHES[BENCH]
rows = [json.loads(l) for l in open(jsonl)]
rows = [r for r in rows if MINL <= len(r["sequence"]) <= MAXL]
order = sorted(range(len(rows)), key=lambda i: len(rows[i]["sequence"]))    # similar lengths batch together
mine = order[RANK::WORLD]
done = {}
if os.path.exists(OUT):
    done = {x["id"]: x for x in json.load(open(OUT))}

rf = RumiFold.from_pretrained(os.environ.get("RUMIFOLD_BASE", "rumifold-95k"), device=dev)
agent = RumiFoldCodeAgent(rf, reader="residue_indexed", state_source="final", adapt_mode="frozen_folder", writer_rank=128, inline_window=4, symmetric_window=False)
agent.load_trainable(CKPT); agent.eval()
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
    raws = agent.generate_multi([(make_n2c_messages(r["sequence"], "c2f"), f, [0.0]) for r, f in zip(rr, folds)],
                                max_new_tokens=max(4800, 16 * maxL + 400))
    outs = [(x[0], len(agent.rf.tok.encode(x[0], add_special_tokens=False))) for x in raws]
    for i, r, f, (raw, n) in zip(idxs, rr, folds, outs):
        ca_rf = n2c_dart.fold_ca(f).astype(np.float32)
        ca_gt = np.load(r["npz_path"])["ca"].astype(np.float32)
        ok_gt = np.all(np.isfinite(ca_gt), -1)
        code = extract_python_code(raw) or raw
        s = run_standalone_fold(code, r["sequence"], msa=None, timeout_sec=60)
        if s["status"] != "ok" or np.asarray(s["coords"]).shape != ca_gt.shape:
            canon = canonical_program(code)           # the program is defined by its COARSE and OPS strings
            s2 = run_standalone_fold(canon, r["sequence"], msa=None, timeout_sec=60) if canon else None
            if s2 and s2["status"] == "ok" and np.asarray(s2["coords"]).shape == ca_gt.shape:
                code, s = canon, s2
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
        if SAVE_DIR:
            save_prediction(r["id"], r["sequence"], code, s["coords"] if rec["val"] > 0 else None)
        recs.append(rec); done[r["id"]] = rec
    del folds
    json.dump(recs, open(OUT, "w"))
    print(f"[{BENCH} r{RANK}] {len(recs)}/{len(mine)} L~{maxL} {time.time() - t0:.0f}s", flush=True)
json.dump(recs, open(OUT, "w"))
print("done", len(recs))
