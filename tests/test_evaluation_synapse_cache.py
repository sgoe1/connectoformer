import tempfile
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

# Test the cache module without importing the unrelated model/sklearn stack
# through morpho_encoder.__init__ (these tests require only NumPy and Torch).
spec = importlib.util.spec_from_file_location('synapse_cache_under_test',
    Path(__file__).resolve().parents[1] / 'connectoformer/synapse_node_labels.py')
cache_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache_module)
SynapseCacheCompatibilityError = cache_module.SynapseCacheCompatibilityError
get_synapse_node_cache_path = cache_module.get_synapse_node_cache_path
load_evaluation_synapse_cache = cache_module.load_evaluation_synapse_cache


class EvaluationSynapseCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.cfg = SimpleNamespace(cache_dir=self.temp.name, k_nodes=128,
                                   hierarchical_summary_tokens=16, traversal_order='bfs')
        self.dataset = SimpleNamespace(is_varlen=True)
        self.path = Path(get_synapse_node_cache_path(self.temp.name, is_varlen=True,
                         traversal_order='bfs', hierarchical_summary_tokens=16))
        self.cache = dict(K='varlen', M_MAX=2, neuron_ids=torch.tensor([100, 200]),
                          pre_node_idx=torch.tensor([0]), traversal_order='bfs',
                          hierarchical_summary_tokens=16)

    def test_exact_cache_loads(self):
        torch.save(self.cache, self.path)
        actual = load_evaluation_synapse_cache(self.cfg, self.dataset, [100, 200])
        self.assertEqual(actual['hierarchical_summary_tokens'], 16)

    def test_h0_is_not_a_fallback(self):
        torch.save(dict(self.cache, hierarchical_summary_tokens=0),
                   self.path.with_name('synapse_node_labels_varlen_bfs.pt'))
        with self.assertRaises(FileNotFoundError):
            load_evaluation_synapse_cache(self.cfg, self.dataset, [100, 200])
        self.assertIsNone(load_evaluation_synapse_cache(self.cfg, self.dataset,
                                                       [100, 200], required=False))

    def test_incompatible_metadata_fails_even_for_optional_plots(self):
        for changes in ({'hierarchical_summary_tokens': 0}, {'traversal_order': 'dfs'},
                        {'neuron_ids': torch.tensor([200, 100])}):
            with self.subTest(changes=changes):
                torch.save(dict(self.cache, **changes), self.path)
                with self.assertRaises(SynapseCacheCompatibilityError):
                    load_evaluation_synapse_cache(self.cfg, self.dataset, [100, 200], required=False)

    def test_fixed_k_metadata(self):
        self.dataset.is_varlen = False
        fixed = Path(get_synapse_node_cache_path(self.temp.name, k_nodes=128))
        torch.save(dict(self.cache, K=128), fixed)
        self.assertEqual(load_evaluation_synapse_cache(self.cfg, self.dataset, [100, 200])['K'], 128)

    def test_legacy_evaluators_do_not_hardcode_h0(self):
        root = Path(__file__).resolve().parents[1]
        for name in ('eval_synapse_localization_soft.py', 'eval_synapse_contact_distances.py'):
            source = (root / 'eval' / name).read_text()
            self.assertNotIn('synapse_node_labels_varlen_bfs.pt', source)
            self.assertIn('load_evaluation_synapse_cache', source)


if __name__ == '__main__':
    unittest.main()
