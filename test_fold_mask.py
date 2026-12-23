"""Regression tests for phase-1 graph and Transformer masking."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from data import Dataset, DEFAULT_DATA
from model import Ranker
from trainer import Trainer


def trainer(data, enabled=True, tokens=24):
    model = Ranker(data, width=8, layers=1, set_layers=1, set_encoder=enabled,
                   set_tokens=tokens, set_chunk=0)
    args = SimpleNamespace(seed=42, mask_fraction=0.5, lr=0.001, encoder_every=1,
                           negatives=1, batch_size=2, novel_weight=1)
    evidence = SimpleNamespace(pair_count=np.zeros(data.n_pairs, dtype=int))
    return Trainer(data, model, evidence, args, 'cpu')


def tiny():
    data = Dataset.__new__(Dataset)
    data.ids = {'drug': ['a', 'b', 'c'], 'disease': ['x', 'y'], 'gene': ['g']}
    data.types = list(data.ids)
    data.offset = {'drug': 0, 'disease': 3, 'gene': 5}
    data.n_drugs = data.n_pairs = 3
    data.n_relations = 4
    data.roles = {'drug_disease_positive': {(0, 0), (1, 1)}}
    data.train_pairs = np.array([0])
    data.by_disease = data.by_pair = {'train': {}}
    data.edges = []
    for r, edge in enumerate((np.array([[0, 1], [3, 4]]), np.array([[0], [5]]))):
        data.edges.extend([(r, 0, edge), (r+2, 1, edge[::-1].copy())])
    return data


class FoldMaskTest(unittest.TestCase):
    def test_refill_and_cache(self):
        t = trainer(tiny(), tokens=1)
        self.assertEqual(t.model.set_token_ids[0, 0].item(), 3)
        edges, (ids, slots, mask) = t._fold_inputs(np.array([[0, 0]]))
        self.assertEqual(ids[0, 0].item(), 5)
        self.assertEqual(slots[0, 0].item(), 1)
        self.assertFalse(mask[3].any())
        self.assertEqual(ids[1, 0].item(), 4)
        self.assertEqual(t.model.set_token_ids[0, 0].item(), 3)
        self.assertEqual(edges[0][2].tolist(), [[1], [4]])
        self.assertEqual(edges[1][2].tolist(), [[4], [1]])
        self.assertFalse(t.data.set_inputs(1, edges=[])[2].any())
        self.assertIsNone(trainer(tiny(), False)._fold_inputs(np.array([[0, 0]]))[1])

    def test_training_uses_fold_tokens(self):
        t = trainer(tiny())
        seen = []
        hook = t.model.set_encoder.register_forward_pre_hook(
            lambda module, args: seen.append(args[-1].sum(1).tolist()))
        try:
            t.pretrain(1, 1)
            self.assertCountEqual(seen, [[1, 1, 0, 0, 1], [2, 0, 0, 1, 0]])
            self.assertTrue(torch.isfinite(t.model.set_encoder.out.weight).all())
            t._encode()
            self.assertEqual(seen[-1], [2, 1, 0, 1, 1])
            t.args.mask_fraction = 0
            with patch.object(t, '_fold_inputs', side_effect=AssertionError):
                t.pretrain(1, 1)
            self.assertEqual(seen[-1], [2, 1, 0, 1, 1])
        finally:
            hook.remove()

    def test_all_indications(self):
        data = Dataset(DEFAULT_DATA)
        t = trainer(data)
        pairs = np.array(sorted(data.roles['drug_disease_positive']))
        self.assertGreater(len(pairs), 0)
        for fold in np.array_split(t.rng.permutation(pairs), 7):
            edges, (tokens, _, mask) = t._fold_inputs(fold)
            x, y = fold.T
            y = y + data.offset['disease']
            for src, dst in ((x, y), (y, x)):
                self.assertFalse(((tokens.numpy()[src] == dst[:, None]) & mask.numpy()[src]).any())
            hidden = np.r_[x*t.node_count+y, y*t.node_count+x]
            for _, _, index in edges:
                a, b = index.numpy()
                self.assertFalse(np.isin(a*t.node_count+b, hidden).any())


if __name__ == '__main__':
    unittest.main()
