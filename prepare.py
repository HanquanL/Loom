"""Download a small corpus and encode it for training (char-level).

No tokenizer needed: the vocab is just the set of unique characters.
Writes train.bin / val.bin (uint16 ids) and meta.pkl (char<->id maps).
"""
import os
import pickle
import requests
import numpy as np

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    raw = os.path.join(HERE, "input.txt")
    if not os.path.exists(raw):
        print("downloading tinyshakespeare...")
        text = requests.get(URL, timeout=30).text
        open(raw, "w").write(text)
    else:
        text = open(raw).read()

    chars = sorted(set(text))
    vocab_size = len(chars)
    print(f"{len(text):,} chars, vocab size {vocab_size}")

    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    encode = lambda s: [stoi[c] for c in s]

    n = len(text)
    train = np.array(encode(text[: int(n * 0.9)]), dtype=np.uint16)
    val = np.array(encode(text[int(n * 0.9):]), dtype=np.uint16)
    train.tofile(os.path.join(HERE, "train.bin"))
    val.tofile(os.path.join(HERE, "val.bin"))
    pickle.dump({"vocab_size": vocab_size, "stoi": stoi, "itos": itos},
                open(os.path.join(HERE, "meta.pkl"), "wb"))
    print("wrote train.bin, val.bin, meta.pkl")


if __name__ == "__main__":
    main()
