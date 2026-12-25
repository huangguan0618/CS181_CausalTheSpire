"""Opt-in CPU collation for the v2.2 same-observation datasets.

Build the upstream extension in an isolated directory with its native/build.py,
then set SPIRE_FAST_TRAIN=1 and SPIRE_COLLATE_EXTENSION=/path/to/_native...so.
No change to the simulator or inference tokenizer. Limit extra packing space
per training process with SPIRE_TRAIN_PACK_MIB (default 8192).
"""
import importlib.util
import os

import numpy as np


def _kernel():
    path = os.getenv("SPIRE_COLLATE_EXTENSION")
    if path:
        spec = importlib.util.spec_from_file_location("_native", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"invalid collation extension {path}")
        ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)
    else:
        from spire.tokenize import _native as ext
    return getattr(ext, "collate_idx", None)


def pack_size(blocks):
    # Account for the arrays, concatenated offsets and SampleBlock's Python row lists.
    return sum(sum(getattr(b, key).nbytes for key in
                   ("types", "raw", "rel", "edges", "cond", "history"))
               + len(b) * 512 + (0 if b.ban_cards is None else b.ban_cards.nbytes)
               for b in blocks)


def pack(blocks):
    limit = int(os.getenv("SPIRE_TRAIN_PACK_MIB", "8192")) * 2**20
    if pack_size(blocks) > limit or len({b.ban_cards is None for b in blocks}) > 1:
        return None
    kernel = _kernel()
    if kernel is None:
        return None
    return IndexedBatch(type(blocks[0]).concat(blocks), kernel)


class IndexedBatch:
    """Compute the original natural shape from counts, then gather in one C call."""

    def __init__(self, block, kernel):
        self.block = block
        self.kernel = kernel
        self.check = True

    def collate(self, ids, tokenizer):
        import torch
        from spire.tokenize import _align

        b = self.block
        cfg = tokenizer.config
        ids = np.ascontiguousarray(ids, np.int64)
        c = b.counts[ids]
        rows = int(c.sum())
        kids = _align(int(c[:, 1].sum()), cfg.child_align)
        variables = _align(int(c[:, 2].sum()), cfg.child_align)
        tokens = cfg.bucket(int(c[:, 0].max()))
        actions = _align(int(c[:, 3].max()), cfg.action_align)
        edges = _align(int((b.edge0[ids + 1] - b.edge0[ids]).sum()), cfg.child_align)
        out = {
            "types": np.empty(rows, np.int64),
            "raw": np.empty((rows, tokenizer.width), np.int16),
            "rel": np.empty((rows, 3), np.int64),
            "dest": np.empty(rows, np.int64),
            "edges": np.empty((edges, 3), np.int64),
            "tok_mask": np.empty((len(ids), tokens), bool),
            "act_mask": np.empty((len(ids), actions), bool),
            "kid_mask": np.empty(kids, bool),
            "var_mask": np.empty(variables, bool),
            "cond": np.empty((len(ids), 6), np.int64),
        }
        self.kernel(b.types, b.raw, b.rel, b.edges, b.cond, b.counts, b.row0, b.edge0,
                    ids, tokens, actions, kids, variables, *out.values())
        out["history"] = b.history[ids]
        if b.ban_cards is not None:
            out["ban_card_ids"] = b.ban_cards[ids]
        tensors = {k: torch.from_numpy(v) for k, v in out.items()}
        if self.check:
            reference = tokenizer.collate([b[int(i)] for i in ids])
            if (reference.keys() != tensors.keys() or any(
                    v.dtype != reference[k].dtype or not torch.equal(v, reference[k]) for k,v in tensors.items())):
                raise ValueError("indexed collation differs from reference")
            self.check = False
        return tensors, c[:, 3]
