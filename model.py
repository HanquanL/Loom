"""The Loom model: a decoder-only transformer (GPT).

You implement the forward bodies. Each TODO is one concept.
Shapes: B = batch, T = sequence length (<= block_size), C = n_embd.
"""
import torch
import torch.nn as nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with a causal (no-peeking-ahead) mask."""

    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)   # q,k,v in one matmul
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.register_buffer("mask", torch.tril(
            torch.ones(cfg.block_size, cfg.block_size)
        ).view(1, 1, cfg.block_size, cfg.block_size))

    def forward(self, x):  # x: (B, T, C)
        B, T, C = x.shape
        # TODO:
        # 1. q, k, v = self.qkv(x).split(self.n_embd, dim=2)   each (B,T,C)
        # 2. reshape each to (B, n_head, T, head_dim) so heads run in parallel
        #    head_dim = C // n_head; use .view(B,T,nh,hd).transpose(1,2)
        # 3. att = (q @ k.transpose(-2,-1)) / sqrt(head_dim)    (B,nh,T,T)
        # 4. att = att.masked_fill(self.mask[:,:,:T,:T] == 0, float('-inf'))
        # 5. att = softmax(att, dim=-1); att = self.attn_drop(att)
        # 6. y = att @ v                                        (B,nh,T,hd)
        # 7. y = y.transpose(1,2).reshape(B,T,C)   # merge heads
        # 8. return self.resid_drop(self.proj(y))
        raise NotImplementedError


class MLP(nn.Module):
    """Position-wise feed-forward net (per-token 'thinking')."""

    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        # TODO: self.fc -> F.gelu -> self.proj -> self.drop
        raise NotImplementedError


class Block(nn.Module):
    """One transformer block: attention + MLP, each with a residual."""

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        # TODO (pre-norm):
        #   x = x + self.attn(self.ln1(x))
        #   x = x + self.mlp(self.ln2(x))
        #   return x
        raise NotImplementedError


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.tok_emb.weight = self.head.weight  # weight tying

    def forward(self, idx, targets=None):  # idx: (B, T) token ids
        B, T = idx.shape
        device = idx.device
        # TODO:
        # 1. tok = self.tok_emb(idx)                              (B,T,C)
        # 2. pos = self.pos_emb(torch.arange(T, device=device))   (T,C)
        # 3. x = self.drop(tok + pos)
        # 4. for block in self.blocks: x = block(x); then x = self.ln_f(x)
        # 5. logits = self.head(x)                                (B,T,vocab)
        # 6. loss = None
        #    if targets is not None:
        #        loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
        #                               targets.view(-1))
        # 7. return logits, loss
        raise NotImplementedError

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        # TODO: loop max_new_tokens times:
        #   idx_cond = idx[:, -self.cfg.block_size:]      # crop to context
        #   logits, _ = self(idx_cond)
        #   logits = logits[:, -1, :] / temperature       # last step only
        #   if top_k: keep only the top_k logits, set rest to -inf
        #   probs = F.softmax(logits, dim=-1)
        #   nxt = torch.multinomial(probs, num_samples=1)
        #   idx = torch.cat([idx, nxt], dim=1)
        # return idx
        raise NotImplementedError
