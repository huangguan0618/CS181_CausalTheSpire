"""Optional real replay: set SPIRE_TEST_WORKSPACE and SPIRE_COLLATE_EXTENSION."""
from contextlib import closing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from counterspire.distill import train_cache


class PackTests(unittest.TestCase):
    def setUp(self):
        fields = ("types", "raw", "rel", "edges", "cond", "history")
        self.block = type("Block", (), {"__len__": lambda self: 10})()
        for field in fields:
            setattr(self.block, field, np.ones((2, 3), dtype=np.int16))
        self.block.ban_cards = None

    def test_budget_fallback_before_native_load(self):
        with patch.dict(os.environ, SPIRE_TRAIN_PACK_MIB="0"):
            with patch.object(train_cache, "_kernel", side_effect=AssertionError):
                self.assertIsNone(train_cache.pack([self.block]))

    def test_no_kernel_fallback(self):
        with patch.object(train_cache, "_kernel", return_value=None):
            self.assertIsNone(train_cache.pack([self.block]))

    def test_mixed_ban_support_falls_back(self):
        other = type(self.block)()
        other.__dict__.update(vars(self.block))
        other.ban_cards = np.zeros((10, 3), np.int16)
        with patch.object(train_cache, "_kernel", side_effect=AssertionError):
            self.assertIsNone(train_cache.pack([self.block, other]))

    @unittest.skipUnless(os.getenv("SPIRE_TEST_WORKSPACE"), "requires R2 student, R3 shards and native kernel")
    def test_real_batch_identity(self):
        from time import perf_counter
        import torch
        from scripts.distill import cf_audit
        from counterspire.distill import parallel, softkl_training as st

        root = Path(os.environ["SPIRE_TEST_WORKSPACE"])
        collection = root / "runs/sameobs-4m-r3-full/dagger"
        sources = [(collection, r) for r in parallel.read_stage(collection, "collect")[:8]]
        with TemporaryDirectory() as out, closing(
                cf_audit.prior.load_runtime(cf_audit.setup(root), "cpu", Path(out))) as rt:
            p = rt.student
            cfg = dict(st.CONFIG, batch_size=256, same_observation=True)
            ref, fast = [st.Dataset(sources, dict(cfg, fast_train=flag)) for flag in (False, True)]
            self.assertIsNotNone(fast.indexed)
            batches = list(ref.batches(np.arange(len(ref.tokens)), p.tokenizer, np.random.default_rng(2401)))
            for ids in batches:
                first, second = [d.batch(ids, p) for d in (ref, fast)]
                self.assertEqual(first[0].keys(), second[0].keys())
                for k in first[0]:
                    torch.testing.assert_close(first[0][k], second[0][k], atol=0, rtol=0)
                for a, b in zip(first[1:], second[1:], strict=True):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
            for d in (ref, fast, fast, ref):
                start = perf_counter()
                for _ in range(8):
                    for ids in batches:
                        d.batch(ids, p)
                print("indexed", d.indexed is not None, "CPU ms/batch",
                      (perf_counter() - start) * 1e3 / (8 * len(batches)))
