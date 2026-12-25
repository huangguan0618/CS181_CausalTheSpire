"""Check exact singleton shared-batch inference against locked runtime."""
from contextlib import closing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from counterspire.distill import clean_data, clean_model
from scripts.cluster import fast_policy


class ExactTests(unittest.TestCase):
    def test_independent_collation_fail_closed(self):
        class Drift:
            def __init__(self):
                self.calls = 0

            def collate(self, samples):
                self.calls += 1
                return {"raw": torch.tensor([self.calls])}

        tokenizer = Drift()
        policy = SimpleNamespace(tokenizer=tokenizer, device="cpu")
        rt = SimpleNamespace(student=policy, teacher=policy)
        with self.assertRaisesRegex(ValueError, "same-observation encoding differs"):
            fast_policy.shared_batch(rt, object())
        self.assertEqual(tokenizer.calls, 2)

    def test_graph_output_check(self):
        expected = {"logits": torch.tensor([[1.0, float("-inf")]]), "value": torch.tensor([1.0])}
        fast_policy._equal_outputs(expected, {name: x.clone() for name, x in expected.items()})
        actual = {**expected, "value": expected["value"] + 0.01}
        with self.assertRaisesRegex(RuntimeError, "changed FP32 forward"):
            fast_policy._equal_outputs(expected, actual)


@unittest.skipUnless(os.environ.get("CLEAN_KD_LOCAL_QA") == "1", "requires actual local QA snapshot")
class ActualPolicyTest(unittest.TestCase):
    def test_real_shared_batch_positions(self):
        assets = clean_model.local_assets()
        with TemporaryDirectory(prefix="fast-policy-") as directory:
            checkpoint = Path(directory) / "init.pt"
            clean_model.initialize(assets, checkpoint, 7101, smoke=True)
            with closing(clean_model.open_runtime(assets, checkpoint, directory, smoke=True)) as rt:
                with rt.open(clean_model.QA_SEED) as game, torch.no_grad():
                    prefix = []
                    while len(prefix) < 24 and not game.done:
                        expected = clean_data._position(rt, game, prefix)
                        actual = fast_policy.fast_position(rt, game, prefix)
                        fast_policy.compare_position(expected, actual)
                        prefix.append(int(expected[2].argmax()))
                        game.step(prefix[-1])
                    self.assertGreaterEqual(len(prefix), 10)


if __name__ == "__main__":
    unittest.main()
