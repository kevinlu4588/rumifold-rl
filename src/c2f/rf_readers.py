"""Modular Folded-Workspace Readers for Intact RumiFold-95k Code Generation.

Supports:
  - Readers:
      1. "kv_cache":        RumiFold native 36-layer KV-cache prefix (_prefix(fold))
      2. "residue_indexed": Native KV-cache + direct inline residue-state injection at every A/<pos>
      3. "cross_attn":      Direct gated cross-attention to per-residue folded states at 9 Qwen layers
  - State sources (for residue_indexed & cross_attn):
      "h_in" (Pass-2 input), "mid_l18", "final", "rows" (h+recycle(z)), "layer_mix" (learned 37-layer softmax)
  - Adaptation modes:
      "frozen_folder": Folder LoRA 100% frozen (0.000 damage to native fold) + separate Writer LoRA (rank=64)
      "joint_lora":    Unfreeze RumiFold-95k LoRA (rank=256) with folding-loss anchor
"""
from __future__ import annotations

import contextlib
import math
import re
import torch
from torch import nn
import torch.nn.functional as F
from transformers import DynamicCache

from rumifold.model import LoRA, SINK, STOP, keys_values, _Prefix


class WriterLoRAWrapper(nn.Module):
    """Wraps a frozen RumiFold LoRA layer with an extra LoRA active ONLY during code/text generation."""
    def __init__(self, orig_lora: LoRA, rank: int = 64, alpha: float = 64.0):
        super().__init__()
        self.orig = orig_lora
        self.orig.requires_grad_(False)
        in_f = orig_lora.base.in_features
        out_f = orig_lora.base.out_features
        self.scale = alpha / rank
        self.wa = nn.Linear(in_f, rank, bias=False, dtype=torch.float32)
        self.wb = nn.Linear(rank, out_f, bias=False, dtype=torch.float32)
        nn.init.normal_(self.wa.weight, std=0.02)
        nn.init.zeros_(self.wb.weight)
        self.writer_active = False
        self._merged = False
        self._saved_base = None

    @torch.no_grad()
    def decouple_text_lora(self):
        """Freeze a snapshot of the folding LoRA for the text (writer) pass, so the folding LoRA (self.orig) can train
        while the text pass keeps the original folding weights; the folder then reaches the writer only through the
        fold states it produces."""
        self.register_buffer("text_a", self.orig.a.weight.detach().clone(), persistent=False)
        self.register_buffer("text_b", self.orig.b.weight.detach().clone(), persistent=False)
        self.decoupled = True

    @torch.no_grad()
    def merge_for_inference(self):
        if self._merged:
            return
        w = self.orig.base.weight.data
        self._saved_base = w.clone()
        if getattr(self, "decoupled", False) and self.writer_active:
            delta = (self.text_b @ self.text_a) * self.orig.scale
        else:
            delta = (self.orig.b.weight @ self.orig.a.weight) * self.orig.scale
        if self.writer_active:
            delta = delta + (self.wb.weight @ self.wa.weight) * self.scale
        w.add_(delta.to(w.dtype))
        self._merged = True

    @torch.no_grad()
    def unmerge_for_training(self):
        if not self._merged:
            return
        self.orig.base.weight.data.copy_(self._saved_base)
        self._saved_base = None
        self._merged = False

    def forward(self, x):
        if self._merged:
            return self.orig.base(x)
        if getattr(self, "decoupled", False) and self.writer_active:
            y = self.orig.base(x) + (F.linear(F.linear(x.float(), self.text_a), self.text_b) * self.orig.scale).to(x.dtype)
        else:
            y = self.orig(x)
        if self.writer_active:
            y = y + (self.wb(self.wa(x.float())) * self.scale).to(x.dtype)
        return y


def _sinusoidal_pos(L: int, dim: int, device) -> torch.Tensor:
    pos = torch.arange(L, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(L, dim, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class StateSelector(nn.Module):
    """Selects or mixes per-residue states [L, 4096] from a RumiFold Fold object."""
    def __init__(self, source: str = "layer_mix", n_layers: int = 37, dim: int = 4096):
        super().__init__()
        self.source = source
        self.dim = dim
        if source == "layer_mix":
            self.layer_logits = nn.Parameter(torch.zeros(n_layers, dtype=torch.float32))
            self.norm = nn.LayerNorm(dim)
        else:
            self.norm = nn.LayerNorm(dim)

    def forward(self, fold) -> torch.Tensor:
        if self.source == "h_in":
            x = fold.hidden[0][0].float()
        elif self.source == "mid_l18":
            x = fold.hidden[18][0].float()
        elif self.source == "final":
            x = fold.states.float()
        elif self.source == "rows":
            x = fold.rows.float()
        elif self.source == "layer_mix":
            w = torch.softmax(self.layer_logits, dim=0)
            # Stack normalized per-layer states [37, L, 4096]
            acc = 0.0
            for l, h in enumerate(fold.hidden):
                hl = h[0].float()
                hl = hl / (hl.norm(dim=-1, keepdim=True).clamp_min(1e-6)) * math.sqrt(self.dim)
                acc = acc + w[l] * hl
            x = acc
        else:
            raise ValueError(f"Unknown state source: {self.source}")
        return self.norm(x)


class GatedCrossAttnBlock(nn.Module):
    """Lightweight bottleneck gated cross-attention from code tokens to per-residue folded states."""
    def __init__(self, dim: int = 4096, inner_dim: int = 512, n_heads: int = 8):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = inner_dim // n_heads
        self.q_norm = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, inner_dim, bias=False)
        self.k_proj = nn.Linear(dim, inner_dim, bias=False)
        self.v_proj = nn.Linear(dim, inner_dim, bias=False)
        self.o_proj = nn.Linear(inner_dim, dim, bias=False)
        self.gate = nn.Parameter(torch.zeros(()))

    def precompute_kv(self, mem: torch.Tensor):
        # mem: [L, dim] float32
        L = mem.shape[0]
        k = self.k_proj(mem).view(L, self.n_heads, self.head_dim).transpose(0, 1).unsqueeze(0)  # [1, H, L, D]
        v = self.v_proj(mem).view(L, self.n_heads, self.head_dim).transpose(0, 1).unsqueeze(0)
        return k, v

    def forward(self, h: torch.Tensor, kv: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        # h: [1, T, dim] bf16
        dtype = h.dtype
        T = h.shape[1]
        k, v = kv
        q = self.q_proj(self.q_norm(h.float())).view(1, T, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)  # [1, H, T, D]
        out = out.transpose(1, 2).contiguous().view(1, T, -1)
        out = self.o_proj(out) * self.gate.tanh()
        return h + out.to(dtype)


class RumiFoldCodeAgent(nn.Module):
    """Wraps intact RumiFold-95k with pluggable workspace reader and writer adaptation."""
    CROSS_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31, 35}

    def __init__(
        self,
        rf,
        reader: str = "residue_indexed",
        state_source: str = "layer_mix",
        adapt_mode: str = "frozen_folder",
        writer_rank: int = 64,
        inline_window: int = 1,
        symmetric_window: bool = False,
        writer_alpha: float = 64.0,
    ):
        super().__init__()
        self.rf = rf
        self.reader = reader
        self.inline_window = int(inline_window)
        self.symmetric_window = bool(symmetric_window)
        self.win_adapter = None
        self.state_source = state_source
        self.adapt_mode = adapt_mode
        dim = rf.fold_model.qwen.config.hidden_size
        dev = rf.lm_head_weight.device

        # Freeze everything first
        rf.requires_grad_(False)

        self.writer_wrappers = []
        if adapt_mode == "frozen_folder":
            for module in list(rf.fold_model.qwen.modules()):
                for name, child in list(module.named_children()):
                    if isinstance(child, LoRA):
                        w = WriterLoRAWrapper(child, rank=writer_rank, alpha=writer_alpha).to(dev)
                        setattr(module, name, w)
                        self.writer_wrappers.append(w)
        elif adapt_mode == "joint_lora":
            for k, p in rf.named_parameters():
                if ".base." not in k and (k.endswith(".a.weight") or k.endswith(".b.weight")):
                    p.requires_grad_(True)
        else:
            raise ValueError(f"Unknown adapt_mode: {adapt_mode}")

        # Reader-specific modules
        if reader in ("residue_indexed", "cross_attn"):
            self.selector = StateSelector(state_source, n_layers=37, dim=dim).to(dev)
        if reader == "residue_indexed":
            self.win_adapter = None
            if self.inline_window > 1:
                w_out = nn.Linear(512, dim)
                nn.init.zeros_(w_out.weight); nn.init.zeros_(w_out.bias)
                self.win_adapter = nn.ModuleDict({
                    "ln": nn.LayerNorm(dim),
                    "down": nn.Linear(dim, 512),
                    "conv": nn.Conv1d(512, 512, kernel_size=self.inline_window),
                    "up": w_out,
                }).to(dev)
            self.inline_proj = nn.Sequential(
                nn.Linear(dim, dim),
                nn.SiLU(),
                nn.Linear(dim, dim),
            ).to(dev)
            # Small init so step 0 starts close to scaled normalized state
            nn.init.normal_(self.inline_proj[-1].weight, std=0.01)
            nn.init.zeros_(self.inline_proj[-1].bias)
        if reader == "cross_attn":
            self.pos_proj = nn.Linear(dim, dim, bias=False).to(dev)
            nn.init.normal_(self.pos_proj.weight, std=0.02)
            self.cross_blocks = nn.ModuleDict({
                str(l): GatedCrossAttnBlock(dim=dim, inner_dim=512, n_heads=8).to(dev)
                for l in sorted(self.CROSS_LAYERS)
            })

    def set_writer_active(self, active: bool):
        for w in self.writer_wrappers:
            w.writer_active = active

    def unfreeze_folder(self):
        """Make the folding LoRA (A/B of every RumiFold LoRA) trainable, decoupled from the text pass (see
        WriterLoRAWrapper.decouple_text_lora). Structure head, bridge and recycling stay frozen."""
        assert self.adapt_mode == "frozen_folder"
        for w in self.writer_wrappers:
            w.decouple_text_lora()
            w.orig.a.weight.requires_grad_(True)
            w.orig.b.weight.requires_grad_(True)
        self.folder_trainable = True

    def folder_parameters(self):
        return [p for w in self.writer_wrappers for p in (w.orig.a.weight, w.orig.b.weight)]

    def fold_protein(self, esm: torch.Tensor, grad: bool = False):
        self.set_writer_active(False)
        if grad and getattr(self, "folder_trainable", False):
            n = len(esm)
            chain = torch.zeros(n, dtype=torch.long, device=esm.device)
            idx = torch.arange(n, dtype=torch.long, device=esm.device)
            return self.rf.fold_model(esm, chain, idx)
        if grad and self.adapt_mode == "joint_lora":
            n = len(esm)
            dev = esm.device
            chain = torch.zeros(n, dtype=torch.long, device=dev)
            idx = torch.arange(n, dtype=torch.long, device=dev)
            return self.rf.fold_model(esm, chain, idx)
        with torch.no_grad():
            return self.rf.fold(esm)

    def _get_inline_rows(self, fold, dtype) -> torch.Tensor:
        s = self.selector(fold)  # [L, dim] float32
        out = s + self.inline_proj(s)
        if self.win_adapter is not None:
            h = F.gelu(self.win_adapter["down"](self.win_adapter["ln"](s)))  # [L, 512]
            if self.symmetric_window:
                pad_l = (self.inline_window - 1) // 2
                pad_r = (self.inline_window - 1) - pad_l
                h_pad = F.pad(h.T.unsqueeze(0), (pad_l, pad_r), mode="replicate")
            else:
                h_pad = F.pad(h.T.unsqueeze(0), (self.inline_window - 1, 0), mode="replicate")
            c = F.gelu(self.win_adapter["conv"](h_pad)).squeeze(0).T  # [L, 512]
            out = out + self.win_adapter["up"](c)
        return (out * self.rf.fold_model.embedding_scale).to(dtype)

    def _get_cross_kvs(self, fold) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        s = self.selector(fold)  # [L, dim] float32
        pe = _sinusoidal_pos(len(s), s.shape[-1], s.device)
        mem = s + self.pos_proj(pe)
        return {int(k): blk.precompute_kv(mem) for k, blk in self.cross_blocks.items()}

    def _run_text_layers(self, qwen, q, pos, mask, kv_prefix=None, cross_kvs=None, cache=None):
        rope = qwen.rotary_emb(q[None], pos[None])
        h = q[None]
        if cache is None and kv_prefix is not None:
            cache = _Prefix(kv_prefix)
        for l, layer in enumerate(qwen.layers):
            def _step(x, layer=layer, l=l):
                out = layer.forward(
                    x,
                    attention_mask=mask[None, None] if mask is not None else None,
                    position_ids=pos[None],
                    past_key_values=cache,
                    use_cache=(cache is not None and not isinstance(cache, _Prefix)),
                    position_embeddings=rope,
                )
                if isinstance(out, tuple):
                    out = out[0]
                if cross_kvs is not None and l in cross_kvs:
                    out = self.cross_blocks[str(l)](out, cross_kvs[l])
                return out
            if torch.is_grad_enabled() and self.training and not getattr(self, "no_grad_ckpt", False):
                h = torch.utils.checkpoint.checkpoint(_step, h, use_reentrant=False)
            else:
                h = _step(h)
        return qwen.norm(h)[0]

    def text_logits(self, ids: torch.Tensor, fold=None) -> torch.Tensor:
        """Compute next-token logits [len(ids), vocab] with gradients."""
        self.set_writer_active(True)
        qwen = self.rf.fold_model.qwen
        dev = self.rf.lm_head_weight.device
        embed = qwen.get_input_embeddings()
        emb = embed(ids)
        dtype = emb.dtype

        if fold is None:
            n = len(ids)
            pos = torch.arange(n, device=dev)
            mask = torch.triu(torch.full((n, n), torch.finfo(dtype).min, device=dev, dtype=dtype), diagonal=1)
            h = self._run_text_layers(qwen, emb, pos, mask, kv_prefix=None, cross_kvs=None)
            return (h @ self.rf.lm_head_weight.T).float()

        if self.reader == "cross_attn":
            n = len(ids)
            pos = torch.arange(n, device=dev)
            mask = torch.triu(torch.full((n, n), torch.finfo(dtype).min, device=dev, dtype=dtype), diagonal=1)
            cross_kvs = self._get_cross_kvs(fold)
            h = self._run_text_layers(qwen, emb, pos, mask, kv_prefix=None, cross_kvs=cross_kvs)
            return (h @ self.rf.lm_head_weight.T).float()

        # kv_cache or residue_indexed: both use RumiFold native _prefix(fold)
        zero = torch.zeros(1, dtype=torch.long, device=dev)
        sink = qwen(inputs_embeds=embed(torch.tensor([[SINK]], device=dev)), position_ids=zero[None],
                    use_cache=False, output_hidden_states=True)
        pairs = zip(keys_values(qwen, sink.hidden_states, zero), keys_values(qwen, fold.hidden, fold.positions))
        kv = [(torch.cat([sk, rk], 2), torch.cat([sv, rv], 2)) for (sk, sv), (rk, rv) in pairs]
        P = kv[0][0].shape[2]

        inline_map = {}
        if self.reader == "residue_indexed":
            rows = self._get_inline_rows(fold, dtype)
            L = len(rows)
            for pos_idx, res_idx in self.rf.addresses.find(ids.tolist(), L):
                inline_map[pos_idx] = res_idx
        else:
            rows = None

        parts, is_text = [], []
        for i in range(1, len(ids)):
            parts.append(emb[i:i + 1]); is_text.append(True)
            if i in inline_map:
                r = inline_map[i]
                parts.append(rows[r:r + 1]); is_text.append(False)
        q = torch.cat(parts)
        n = len(q)
        pos = int(fold.positions.max()) + 1 + torch.arange(n, device=dev)
        mask = torch.zeros(n, P + n, device=dev, dtype=dtype)
        mask[:, P:] = torch.triu(torch.full((n, n), torch.finfo(dtype).min, device=dev, dtype=dtype), diagonal=1)
        h = self._run_text_layers(qwen, q, pos, mask, kv_prefix=kv, cross_kvs=None)
        text = torch.nonzero(torch.tensor(is_text, device=dev)).flatten()
        predictor = torch.cat([text[1:] - 1, torch.tensor([n - 1], device=dev)])
        first = (sink.last_hidden_state[0] @ self.rf.lm_head_weight.T)[0]
        return torch.cat([first[None], h[predictor] @ self.rf.lm_head_weight.T]).float()

    @torch.inference_mode()
    def generate(self, messages, fold=None, max_new_tokens: int = 512, temperature: float = 0.0) -> str:
        if self.reader != "cross_attn":
            return self.generate_batch(messages, fold=fold, n_samples=1, temperatures=[temperature], max_new_tokens=max_new_tokens)[0]
        self.set_writer_active(True)
        qwen = self.rf.fold_model.qwen
        dev = self.rf.lm_head_weight.device
        embed = qwen.get_input_embeddings()
        ids = self.rf.tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        ids = list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)
        emb = embed(torch.tensor(ids, device=dev))
        dtype = emb.dtype
        cache = DynamicCache()

        cross_kvs = None
        rows = None
        L = 0
        if fold is not None and self.reader == "cross_attn":
            cross_kvs = self._get_cross_kvs(fold)
            q = emb
            P, start = 0, 0
        elif fold is not None:
            kv = self.rf._prefix(fold)
            P = kv[0][0].shape[2]
            for l, (k, v) in enumerate(kv):
                cache.update(k, v, l)
            start = int(fold.positions.max()) + 1
            if self.reader == "residue_indexed":
                rows = self._get_inline_rows(fold, dtype)
                L = len(rows)
                at = dict(self.rf.addresses.find(ids, L))
                parts = []
                for i in range(1, len(ids)):
                    parts.append(emb[i:i + 1])
                    if i in at:
                        parts.append(rows[at[i]:at[i] + 1])
                q = torch.cat(parts)
            else:
                q = emb[1:]
        else:
            q, P, start = emb, 0, 0

        n = len(q)
        pos = start + torch.arange(n, device=dev)
        mask = torch.zeros(n, P + n, device=dev, dtype=dtype)
        mask[:, P:] = torch.triu(torch.full((n, n), torch.finfo(dtype).min, device=dev, dtype=dtype), diagonal=1)
        h_all = self._run_text_layers(qwen, q, pos, mask, kv_prefix=None, cross_kvs=cross_kvs, cache=cache)
        last_h = h_all[-1]
        next_pos = start + n

        def _feed(e):
            nonlocal last_h, next_pos
            h_step = self._run_text_layers(
                qwen, e.view(1, -1), torch.tensor([next_pos], device=dev),
                mask=None, kv_prefix=None, cross_kvs=cross_kvs, cache=cache,
            )
            last_h = h_step[-1]
            next_pos += 1

        ad = self.rf.addresses
        new, fed = [], set()
        for _ in range(max_new_tokens):
            logits = (last_h @ self.rf.lm_head_weight.T).float()
            if temperature > 0.0:
                probs = torch.softmax(logits / temperature, dim=-1)
                token = int(torch.multinomial(probs, 1).item())
            else:
                token = int(logits.argmax().item())
            if token in STOP:
                break
            new.append(token)
            if rows is not None:
                hit = ad.closed(ids + new, L)
                if hit is not None and hit[0] not in fed:
                    _feed(rows[hit[1]])
                    fed.add(hit[0])
            _feed(embed(torch.tensor([token], device=dev)))
        return self.rf.tok.decode(new, skip_special_tokens=True).strip()


    @contextlib.contextmanager
    def merged_inference(self):
        """Temporarily merge frozen RumiFold LoRA + Writer LoRA into base weights for 1-GEMM bf16 decoding."""
        self.set_writer_active(True)
        for w in self.writer_wrappers:
            w.merge_for_inference()
        try:
            yield
        finally:
            for w in self.writer_wrappers:
                w.unmerge_for_training()

    def _run_text_layers_batched(self, qwen, q, pos, mask=None, cache=None):
        """Batched forward through Qwen layers: q [B, S, D], pos [B, S]."""
        rope = qwen.rotary_emb(q, pos)
        h = q
        for layer in qwen.layers:
            out = layer.forward(
                h,
                attention_mask=mask,
                position_ids=pos,
                past_key_values=cache,
                use_cache=(cache is not None),
                position_embeddings=rope,
            )
            h = out[0] if isinstance(out, tuple) else out
        return qwen.norm(h)

    @torch.inference_mode()
    def generate_batch(
        self,
        messages,
        fold=None,
        n_samples: int = 6,
        temperatures: list[float] | None = None,
        max_new_tokens: int = 3200,
    ) -> list[str]:
        """Decode n_samples rollouts for the SAME protein in ONE batched forward pass!
        Uses merged-LoRA bf16 GEMMs + exact per-lane queued-embedding state machine for inline A/k injection
        + O(1) tail-slice address detection.
        """
        B = int(n_samples)
        if temperatures is None:
            temperatures = [0.0] + [0.25] * (B - 1)
        assert len(temperatures) == B

        with self.merged_inference():
            qwen = self.rf.fold_model.qwen
            dev = self.rf.lm_head_weight.device
            embed = qwen.get_input_embeddings()
            ids = self.rf.tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
            ids = list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)
            emb = embed(torch.tensor(ids, device=dev))
            dtype = emb.dtype

            cache1 = DynamicCache()
            rows = None
            L = 0
            if fold is not None:
                kv = self.rf._prefix(fold)
                P = kv[0][0].shape[2]
                for l, (k, v) in enumerate(kv):
                    cache1.update(k, v, l)
                start = int(fold.positions.max()) + 1
                if self.reader == "residue_indexed":
                    rows = self._get_inline_rows(fold, dtype)
                    L = len(rows)
                    at = dict(self.rf.addresses.find(ids, L))
                    parts = []
                    for i in range(1, len(ids)):
                        parts.append(emb[i:i + 1])
                        if i in at:
                            parts.append(rows[at[i]:at[i] + 1])
                    q = torch.cat(parts)
                else:
                    q = emb[1:]
            else:
                q, P, start = emb, 0, 0

            # Prefill prompt ONCE at B=1
            n = len(q)
            pos = start + torch.arange(n, device=dev)
            mask = torch.zeros(n, P + n, device=dev, dtype=dtype)
            mask[:, P:] = torch.triu(torch.full((n, n), torch.finfo(dtype).min, device=dev, dtype=dtype), diagonal=1)
            h_all = self._run_text_layers(qwen, q, pos, mask, kv_prefix=None, cross_kvs=None, cache=cache1)
            last_h = h_all[-1].unsqueeze(0).expand(B, -1).contiguous()  # [B, D]
            next_pos = start + n

            # Expand prefilled DynamicCache to [B, H, seq, d]
            cache = DynamicCache()
            for l in range(len(qwen.layers)):
                if hasattr(cache1, "layers"):
                    k_l = cache1.layers[l].keys
                    v_l = cache1.layers[l].values
                else:
                    k_l = cache1.key_cache[l]
                    v_l = cache1.value_cache[l]
                cache.update(k_l.expand(B, -1, -1, -1).contiguous(), v_l.expand(B, -1, -1, -1).contiguous(), l)
            del cache1

            ad = self.rf.addresses
            lm_w = self.rf.lm_head_weight
            stop_id = next(iter(STOP))
            dummy_emb = embed(torch.tensor([stop_id], device=dev))[0]

            new_toks = [[] for _ in range(B)]
            fed = [set() for _ in range(B)]
            done = [False] * B
            queued_emb = [None] * B  # When lane b hits A/k, feed rows[r] this step and embed(tok) next step
            prompt_tail = ids[-16:]
            prompt_len = len(ids)

            max_steps = max_new_tokens + (L + 64 if rows is not None else 0)
            for _ in range(max_steps):
                if all(done):
                    break
                # Compute logits for lanes that are active and NOT feeding a queued token embedding
                need_sample = [b for b in range(B) if (not done[b]) and (queued_emb[b] is None)]
                if need_sample:
                    h_sel = last_h[need_sample]  # [M, D]
                    logits_sel = (h_sel @ lm_w.T).float()  # [M, V]
                    sampled = {}
                    for j, b in enumerate(need_sample):
                        temp = temperatures[b]
                        if temp > 0.0:
                            probs = torch.softmax(logits_sel[j] / temp, dim=-1)
                            tok_b = int(torch.multinomial(probs, 1).item())
                        else:
                            tok_b = int(logits_sel[j].argmax().item())
                        sampled[b] = tok_b

                step_embs = []
                for b in range(B):
                    if done[b]:
                        step_embs.append(dummy_emb)
                    elif queued_emb[b] is not None:
                        step_embs.append(queued_emb[b])
                        queued_emb[b] = None
                    else:
                        tok_b = sampled[b]
                        if rows is not None and getattr(self, "stop_at_L", True) and tok_b in self._semi_ids():
                            tok_b = self._maybe_close_ops(new_toks[b], tok_b, L)
                        if tok_b in STOP or len(new_toks[b]) >= max_new_tokens:
                            done[b] = True
                            step_embs.append(dummy_emb)
                        else:
                            new_toks[b].append(tok_b)
                            tok_emb = embed(torch.tensor([tok_b], device=dev))[0]
                            hit = None
                            if rows is not None:
                                tail = (prompt_tail + new_toks[b])[-16:]
                                offset = (prompt_len + len(new_toks[b])) - len(tail)
                                h_rel = ad.closed(tail, L)
                                if h_rel is not None:
                                    abs_idx = offset + h_rel[0]
                                    if abs_idx not in fed[b]:
                                        hit = (abs_idx, h_rel[1])
                            if hit is not None:
                                fed[b].add(hit[0])
                                step_embs.append(rows[hit[1]])
                                queued_emb[b] = tok_emb
                            else:
                                step_embs.append(tok_emb)

                if all(done):
                    break
                e_batch = torch.stack(step_embs, dim=0).unsqueeze(1)  # [B, 1, D]
                pos_b = torch.full((B, 1), next_pos, device=dev, dtype=torch.long)
                h_step = self._run_text_layers_batched(qwen, e_batch, pos_b, mask=None, cache=cache)
                last_h = h_step[:, -1, :]  # [B, D]
                next_pos += 1

            return [self.rf.tok.decode(nt, skip_special_tokens=True).strip() for nt in new_toks]

    @torch.inference_mode()
    def generate_multi(self, items, max_new_tokens: int = 3200, force_mask: bool = False) -> list[list[str]]:
        """Like generate_batch, but for SEVERAL proteins in one decode.

        items: list of (messages, fold, temperatures); protein i gets len(temperatures_i) lanes.
        Each protein is prefilled on its own (exactly as generate_batch does), then the per-protein KV caches are
        left-padded to a common length and decoded together; padded key slots are masked, and each lane keeps its own
        RoPE position, inline rows, address state and chain length. Returns one list of strings per protein.
        """
        assert self.reader == "residue_indexed"
        with self.merged_inference():
            qwen = self.rf.fold_model.qwen
            dev = self.rf.lm_head_weight.device
            embed = qwen.get_input_embeddings()
            n_layers = len(qwen.layers)
            prot = []  # per protein: dict(ids, rows, L, last_h, next_pos, k[l], v[l])
            for messages, fold, temps in items:
                ids = self.rf.tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)
                ids = list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)
                emb = embed(torch.tensor(ids, device=dev))
                dtype = emb.dtype
                cache1 = DynamicCache()
                kv = self.rf._prefix(fold)
                P = kv[0][0].shape[2]
                for l, (k, v) in enumerate(kv):
                    cache1.update(k, v, l)
                start = int(fold.positions.max()) + 1
                rows = self._get_inline_rows(fold, dtype)
                L = len(rows)
                at = dict(self.rf.addresses.find(ids, L))
                parts = []
                for i in range(1, len(ids)):
                    parts.append(emb[i:i + 1])
                    if i in at:
                        parts.append(rows[at[i]:at[i] + 1])
                q = torch.cat(parts)
                n = len(q)
                pos = start + torch.arange(n, device=dev)
                mask = torch.zeros(n, P + n, device=dev, dtype=dtype)
                mask[:, P:] = torch.triu(torch.full((n, n), torch.finfo(dtype).min, device=dev, dtype=dtype), diagonal=1)
                h_all = self._run_text_layers(qwen, q, pos, mask, kv_prefix=None, cross_kvs=None, cache=cache1)
                if hasattr(cache1, "layers"):
                    ks = [cache1.layers[l].keys for l in range(n_layers)]
                    vs = [cache1.layers[l].values for l in range(n_layers)]
                else:
                    ks, vs = list(cache1.key_cache), list(cache1.value_cache)
                prot.append(dict(ids=ids, rows=rows, L=L, last_h=h_all[-1], next_pos=start + n, k=ks, v=vs,
                                 T=ks[0].shape[2], temps=list(temps)))
                del cache1

            # lanes
            lane_p = [pi for pi, p in enumerate(prot) for _ in p["temps"]]
            temperatures = [t for p in prot for t in p["temps"]]
            B = len(lane_p)
            Tmax = max(p["T"] for p in prot)
            cache = DynamicCache()
            for l in range(n_layers):
                kl, vl = [], []
                for p in prot:
                    G = len(p["temps"])
                    pad = Tmax - p["T"]
                    k = F.pad(p["k"][l], (0, 0, pad, 0)) if pad else p["k"][l]
                    v = F.pad(p["v"][l], (0, 0, pad, 0)) if pad else p["v"][l]
                    kl.append(k.expand(G, -1, -1, -1)); vl.append(v.expand(G, -1, -1, -1))
                cache.update(torch.cat(kl).contiguous(), torch.cat(vl).contiguous(), l)
            for p in prot:
                del p["k"], p["v"]
            neg = torch.finfo(dtype).min
            use_mask = force_mask or any(p["T"] != Tmax for p in prot)  # no padding -> same unmasked path as generate_batch
            key_mask = torch.zeros(B, Tmax, device=dev, dtype=dtype)
            for b, pi in enumerate(lane_p):
                pad = Tmax - prot[pi]["T"]
                if pad:
                    key_mask[b, :pad] = neg
            last_h = torch.stack([prot[pi]["last_h"] for pi in lane_p]).contiguous()  # [B, D]
            next_pos = torch.tensor([prot[pi]["next_pos"] for pi in lane_p], device=dev, dtype=torch.long)

            ad = self.rf.addresses
            lm_w = self.rf.lm_head_weight
            stop_id = next(iter(STOP))
            dummy_emb = embed(torch.tensor([stop_id], device=dev))[0]
            new_toks = [[] for _ in range(B)]
            fed = [set() for _ in range(B)]
            done = [False] * B
            queued_emb = [None] * B
            max_steps = max_new_tokens + max(p["L"] for p in prot) + 64
            zero_col = torch.zeros(B, 1, device=dev, dtype=dtype)
            for _ in range(max_steps):
                if all(done):
                    break
                need_sample = [b for b in range(B) if (not done[b]) and (queued_emb[b] is None)]
                sampled = {}
                if need_sample:
                    logits_sel = (last_h[need_sample] @ lm_w.T).float()
                    for j, b in enumerate(need_sample):
                        temp = temperatures[b]
                        if temp > 0.0:
                            sampled[b] = int(torch.multinomial(torch.softmax(logits_sel[j] / temp, dim=-1), 1).item())
                        else:
                            sampled[b] = int(logits_sel[j].argmax().item())
                step_embs = []
                for b in range(B):
                    p = prot[lane_p[b]]
                    if done[b]:
                        step_embs.append(dummy_emb)
                    elif queued_emb[b] is not None:
                        step_embs.append(queued_emb[b]); queued_emb[b] = None
                    else:
                        tok_b = sampled[b]
                        if getattr(self, "stop_at_L", True) and tok_b in self._semi_ids():
                            tok_b = self._maybe_close_ops(new_toks[b], tok_b, p["L"])
                        if tok_b in STOP or len(new_toks[b]) >= max_new_tokens:
                            done[b] = True
                            step_embs.append(dummy_emb)
                        else:
                            new_toks[b].append(tok_b)
                            tok_emb = embed(torch.tensor([tok_b], device=dev))[0]
                            tail = (p["ids"][-16:] + new_toks[b])[-16:]
                            offset = (len(p["ids"]) + len(new_toks[b])) - len(tail)
                            h_rel = ad.closed(tail, p["L"])
                            hit = None
                            if h_rel is not None and (offset + h_rel[0]) not in fed[b]:
                                hit = (offset + h_rel[0], h_rel[1])
                            if hit is not None:
                                fed[b].add(hit[0])
                                step_embs.append(p["rows"][hit[1]])
                                queued_emb[b] = tok_emb
                            else:
                                step_embs.append(tok_emb)
                if all(done):
                    break
                key_mask = torch.cat([key_mask, zero_col], dim=1)
                e_batch = torch.stack(step_embs, dim=0).unsqueeze(1)  # [B, 1, D]
                h_step = self._run_text_layers_batched(qwen, e_batch, next_pos[:, None],
                                                       mask=key_mask[:, None, None, :] if use_mask else None, cache=cache)
                last_h = h_step[:, -1, :]
                next_pos = next_pos + 1

            texts = [self.rf.tok.decode(nt, skip_special_tokens=True).strip() for nt in new_toks]
            out, b = [], 0
            for p in prot:
                G = len(p["temps"])
                out.append(texts[b:b + G]); b += G
            return out

    def _semi_ids(self):
        """Token ids whose text contains ';' (cached)."""
        if getattr(self, "_semi_cache", None) is None:
            tok = self.rf.tok
            self._semi_cache = {i for t, i in tok.get_vocab().items() if ";" in tok.convert_tokens_to_string([t])}
            enc = tok.encode('"\n', add_special_tokens=False)
            self._close_ids = enc
        return self._semi_cache

    def _maybe_close_ops(self, toks, tok_b, L):
        """Grammar guard: inside OPS = "...", once residue L has been placed, a ';' (start of another item) is
        replaced by the closing quote + newline, exactly as in the training targets. Prevents the writer running
        past the chain end (A/L+1, A/L+2, ...) until max_new_tokens and leaving the string unterminated."""
        text = self.rf.tok.decode(toks, skip_special_tokens=True)
        k = text.rfind('OPS = "')
        if k < 0:
            return tok_b
        body = text[k + 7:]
        if '"' in body:
            return tok_b
        idx = [int(m) for m in re.findall(r"A/(\d+)", body)]
        if idx and max(idx) >= L and len(self._close_ids) == 1:
            self.n_forced_close = getattr(self, "n_forced_close", 0) + 1
            return self._close_ids[0]
        return tok_b

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def save_trainable(self, path: str):
        sd = {k: v.detach().cpu() for k, v in self.state_dict().items()
              if k in {n for n, p in self.named_parameters() if p.requires_grad}}
        torch.save({
            "reader": self.reader,
            "state_source": self.state_source,
            "adapt_mode": self.adapt_mode,
            "state_dict": sd,
        }, path)

    def load_trainable(self, path: str):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.load_state_dict(ckpt["state_dict"], strict=False)
