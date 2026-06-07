"""Load a checkpoint and generate text. Finish the TODOs once training works."""
import os
import pickle
import torch
from model import GPT

# TODO:
# 1. meta = pickle.load(open("data/meta.pkl","rb")); itos = meta["itos"]
# 2. ckpt = torch.load("checkpoints/ckpt.pt"); model = GPT(ckpt["cfg"])
#    model.load_state_dict(ckpt["model"]); model.eval()
# 3. start = "\n"; idx = torch.tensor([[meta["stoi"][c] for c in start]])
# 4. out = model.generate(idx, max_new_tokens=500)[0].tolist()
# 5. print("".join(itos[i] for i in out))
