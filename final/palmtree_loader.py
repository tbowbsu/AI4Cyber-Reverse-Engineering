"""
Loads the pretrained PalmTree instruction encoder on CPU or GPU.

Fixes three problems in the handbook's FunBoundary code:
  1. The checkpoint and vocab were pickled when PalmTree's code lived in a package
     called `bert_pytorch`. That package isn't in the handbook repo, so torch.load fails.
     We alias `bert_pytorch.*` to PalmTree's `src/palmtree` package (vendored in ./palmtree_src).
  2. config.py hard-codes USE_CUDA=True, which crashes on machines without a GPU.
  3. PyTorch >= 2.6 defaults to weights_only=True, which refuses whole pickled models.

PalmTree is frozen (never fine-tuned), so each distinct instruction only needs to be
encoded once. `encode_unique` caches embeddings, which makes CPU training practical.
"""
import importlib
import os
import pkgutil
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "palmtree_src"))

import palmtree  # noqa: E402  (PalmTree's src/palmtree package)


def _alias_bert_pytorch():
    sys.modules["bert_pytorch"] = palmtree
    for mod in pkgutil.walk_packages(palmtree.__path__, prefix="palmtree."):
        real = importlib.import_module(mod.name)
        sys.modules["bert_pytorch" + mod.name[len("palmtree"):]] = real


_alias_bert_pytorch()
from palmtree.dataset.vocab import WordVocab  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = os.path.join(HERE, "palmtree_model", "transformer.ep19")
VOCAB_PATH = os.path.join(HERE, "palmtree_model", "vocab")
MAX_TOKENS = 20  # same per-instruction token limit as the handbook's eval_utils.encode


class PalmTreeEncoder:
    def __init__(self, model_path=MODEL_PATH, vocab_path=VOCAB_PATH, device=DEVICE):
        self.device = device
        self.vocab = WordVocab.load_vocab(vocab_path)
        self.model = torch.load(model_path, map_location=device, weights_only=False)
        self.model.eval()

    def _tokenize(self, text):
        seq = [self.vocab.sos_index] + self.vocab.to_seq(text) + [self.vocab.eos_index]
        seg = [1] * len(seq)
        seq, seg = seq[:MAX_TOKENS], seg[:MAX_TOKENS]
        pad = MAX_TOKENS - len(seq)
        return seq + [0] * pad, seg + [0] * pad

    @torch.no_grad()
    def encode(self, instructions, batch_size=1024):
        """Return an (N, 128) array: mean of the transformer's hidden states per instruction."""
        out = []
        for i in range(0, len(instructions), batch_size):
            toks = [self._tokenize(t) for t in instructions[i:i + batch_size]]
            seq = torch.LongTensor([t[0] for t in toks]).to(self.device)
            seg = torch.LongTensor([t[1] for t in toks]).to(self.device)
            hidden = self.model.forward(seq, seg)
            out.append(hidden.mean(dim=1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 128), dtype=np.float32)

    def encode_unique(self, instructions, batch_size=1024, verbose=True):
        """Encode each distinct instruction once. Returns (embedding matrix, index of each input)."""
        uniq, inverse = np.unique(np.asarray(instructions, dtype=object), return_inverse=True)
        if verbose:
            print(f"PalmTree: encoding {len(uniq):,} distinct instructions "
                  f"({len(instructions):,} total) on {self.device}")
        emb = np.zeros((len(uniq), 128), dtype=np.float32)
        for i in range(0, len(uniq), batch_size * 8):
            emb[i:i + batch_size * 8] = self.encode(list(uniq[i:i + batch_size * 8]), batch_size)
            if verbose:
                print(f"  {min(i + batch_size * 8, len(uniq)):,}/{len(uniq):,}", flush=True)
        return emb, inverse
