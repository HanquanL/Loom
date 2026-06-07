"""Training loop for Loom. The plumbing is done; you write the loop."""
import os
import pickle
import numpy as np
import torch
from config import ModelConfig, TrainConfig
from model import GPT


def get_batch(split, data_dir, block_size, batch_size, device):
    data = np.memmap(os.path.join(data_dir, f"{split}.bin"),
                     dtype=np.uint16, mode="r")
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


def pick_device(want):
    if want == "cuda" and torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    tcfg = TrainConfig()
    device = pick_device(tcfg.device)
    print("device:", device)

    data_dir = "data"
    meta = pickle.load(open(os.path.join(data_dir, "meta.pkl"), "rb"))
    mcfg = ModelConfig(vocab_size=meta["vocab_size"])

    model = GPT(mcfg).to(device)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")
    optim = torch.optim.AdamW(model.parameters(), lr=tcfg.learning_rate,
                              weight_decay=tcfg.weight_decay)

    # TODO: the training loop
    # for it in range(tcfg.max_iters):
    #     if it % tcfg.eval_interval == 0:
    #         # model.eval(); under torch.no_grad(), average loss over
    #         # eval_iters batches of 'train' and 'val'; print; save checkpoint
    #         # torch.save({'model': model.state_dict(), 'cfg': mcfg}, ...)
    #         # model.train()
    #     x, y = get_batch("train", data_dir, mcfg.block_size, tcfg.batch_size, device)
    #     logits, loss = model(x, y)
    #     optim.zero_grad(set_to_none=True)
    #     loss.backward()
    #     torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
    #     optim.step()
    raise NotImplementedError


if __name__ == "__main__":
    main()
