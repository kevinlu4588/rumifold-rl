"""Predict a C-alpha trace for one protein with a RumiFold-RL writer.

The frozen RumiFold folder reads ESM-C 6B features and folds the protein; the writer (a LoRA on the same Qwen3-8B)
reads that fold and writes a short Python program; the program is executed in a sandbox to give the coordinates.

    # 1) ESM-C features (RumiFold repo):  python scripts/make_esmc_features.py --sequence SEQ --out feats.safetensors
    # 2) predict:
    python scripts/predict.py --writer c2f --features feats.safetensors --sequence SEQ --out pred.pdb

--writer c2f   G3B coarse-to-fine writer (best; default)        --writer v12   motif/angle writer with execution feedback
--ckpt         local writer .pt; default downloads it from the Hugging Face repo (--hf-repo)
"""
import argparse, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WRITERS = {"c2f": "g3b-c2f/writer.pt", "v12": "v12/writer.pt"}

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--writer", choices=list(WRITERS), default="c2f")
p.add_argument("--ckpt", help="local writer checkpoint (.pt); default: download from --hf-repo")
p.add_argument("--hf-repo", default="RumiFold/rumifold-rl")
p.add_argument("--base", default=os.environ.get("RUMIFOLD_BASE", "rumifold-95k"), help="frozen RumiFold folder (name or dir)")
p.add_argument("--features", required=True, help="ESM-C 6B final-layer features (safetensors, key 'embeddings')")
p.add_argument("--sequence", required=True)
p.add_argument("--out", default="pred.pdb", help=".pdb (C-alpha only) or .npy")
p.add_argument("--program-out", help="also save the generated program here")
p.add_argument("--device", default="cuda:0")
a = p.parse_args()

if a.writer == "c2f":
    sys.path[:0] = [str(ROOT / "src" / "c2f"), str(ROOT / "src")]
else:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np, torch
from rumifold.model import RumiFold
from rumifold.io import load_features
from rf_readers import RumiFoldCodeAgent
from rf_train_n2c import make_n2c_messages
from sandbox_3d import extract_python_code
import standalone_contract

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cuda.enable_cudnn_sdp(False)

ckpt = a.ckpt
if ckpt is None:
    from huggingface_hub import hf_hub_download
    ckpt = hf_hub_download(a.hf_repo, WRITERS[a.writer])

seq = a.sequence.strip().upper()
rf = RumiFold.from_pretrained(a.base, device=a.device)
emb = load_features(a.features)
if emb.shape[0] != len(seq):
    sys.exit(f"features have {emb.shape[0]} residues but the sequence has {len(seq)}")
max_new = max(4800, 16 * len(seq) + 400)

if a.writer == "c2f":
    standalone_contract.SRC_DIR = ROOT / "src" / "c2f"
    standalone_contract.EXTRA_PATHS = [ROOT / "src"]
    agent = RumiFoldCodeAgent(rf, reader="residue_indexed", state_source="final", adapt_mode="frozen_folder",
                              writer_rank=128, inline_window=4, symmetric_window=False)
    agent.load_trainable(ckpt); agent.eval()
    with torch.no_grad():
        fold = agent.fold_protein(emb.to(a.device))
        raw = agent.generate_multi([(make_n2c_messages(seq, "c2f"), fold, [0.0])], max_new_tokens=max_new)[0][0]
else:
    import n2c_dart, n2c_ef_infer
    from rf_train_n2c_ddp_fast import enable_fast_lora
    n2c_ef_infer.ROW_REPREDICT = True
    n2c_dart.EF_VERSION = int(os.environ.get("EF_VERSION", "1"))
    agent = RumiFoldCodeAgent(rf, reader="residue_indexed", state_source="final", adapt_mode="frozen_folder",
                              writer_rank=128, inline_window=4)
    agent.load_trainable(ckpt); enable_fast_lora(agent); agent.eval()
    with torch.no_grad():
        fold = agent.fold_protein(emb.to(a.device))
        raw = n2c_ef_infer.generate_many(agent, [make_n2c_messages(seq, "motifs")], [fold],
                                         max_new_tokens=max_new, use_feedback=True)[0][0]

code = extract_python_code(raw) or raw
res = standalone_contract.run_standalone_fold(code, seq, msa=None, timeout_sec=60)
if res["status"] != "ok" and a.writer == "c2f":
    from c2f_program import canonical_program
    canon = canonical_program(code)                # the program is defined by its COARSE and OPS strings
    if canon:
        code, res = canon, standalone_contract.run_standalone_fold(canon, seq, msa=None, timeout_sec=60)
if a.program_out:
    Path(a.program_out).write_text(code)
if res["status"] != "ok":
    sys.exit(f"program did not run: {res.get('error', res['status'])}")

ca = np.asarray(res["coords"], np.float32)
if a.out.endswith(".npy"):
    np.save(a.out, ca)
else:
    three = {"A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS",
             "I": "ILE", "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP",
             "Y": "TYR", "V": "VAL"}
    with open(a.out, "w") as f:
        for i, (aa, (x, y, z)) in enumerate(zip(seq, ca), 1):
            f.write(f"ATOM  {i:5d}  CA  {three.get(aa, 'UNK')} A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n")
        f.write("END\n")
print("wrote", a.out)
