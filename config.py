"""All hyperparameters for Loom, in one place."""
from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 65      # set from data/meta.pkl (~65 chars; ~50k once BPE)
    block_size: int = 256     # context length: how many tokens the model sees
    n_layer: int = 6          # number of transformer blocks
    n_head: int = 6           # attention heads per block
    n_embd: int = 384         # hidden dimension (must be divisible by n_head)
    dropout: float = 0.2


@dataclass
class TrainConfig:
    batch_size: int = 64
    max_iters: int = 5000
    eval_interval: int = 250
    eval_iters: int = 200
    learning_rate: float = 3e-4
    weight_decay: float = 1e-1
    grad_clip: float = 1.0
    device: str = "cuda"      # auto-falls back to mps/cpu in train.py
    out_dir: str = "checkpoints"
