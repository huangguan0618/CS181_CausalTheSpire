import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch
from scripts.course import branch_replay as br


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.rt = SimpleNamespace(provenance=dict(student_sha256='s', teacher_sha256='t'),
                                  student='s', teacher='t', character='test', ascension=0)
        self.node = dict(id='n', seed=42, prefix=[], step=0, student_win=False, replay_hashes=['h'],
                         student_action=0, teacher_action=1)
        self.orig = dict(id='n', provenance=self.rt.provenance, character='test', ascension=0,
                         student_sha256='s', seed='42', cap_timeout=False, win=False)

    def run_pair(self):
        return br.paired_batch(self.rt, [self.node], {'n': self.orig}, student_sha='s',
                               teacher_sha='t', out=None)['n']

    def test_wrong_policy(self):
        self.orig['student_sha256'] = 'other'
        with self.assertRaisesRegex(ValueError,'natural'):
            self.run_pair()

    def test_stale_record(self):
        original = self.orig
        for field, val in [('id','other'),('win',True),('provenance',{}),('ascension',1)]:
            self.orig = {**original,field:val}
            with self.assertRaisesRegex(ValueError,'natural'):
                self.run_pair()

    def test_delta_and_cap(self):
        game = SimpleNamespace(logits=lambda p: [1,0] if p=='s' else [0,1])
        for outcome, expected in [(True,1),(False,0),(None,None)]:
            with patch.object(br.vector,'lanes',return_value=nullcontext([self.rt])), \
                 patch.object(br.stages,'replay',return_value=nullcontext(game)), \
                 patch.object(br,'rollout',return_value={'n':{'win':outcome}}):
                self.assertEqual(self.run_pair()['delta'],expected)
