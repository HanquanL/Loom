"""BPE tokenizer -- milestone 2.

The char-level setup in data/prepare.py needs no tokenizer. Once Loom trains
and samples coherent text, implement Byte-Pair Encoding here to move from
characters to subword tokens (shorter sequences, real vocabulary).

Doing BPE yourself is ~150 lines and very worthwhile. To start faster you can
wrap the `tokenizers` library instead.
"""
# TODO (milestone 2):
#   train(text, vocab_size) -> learned merges
#   encode(s) -> list[int]
#   decode(ids) -> str
