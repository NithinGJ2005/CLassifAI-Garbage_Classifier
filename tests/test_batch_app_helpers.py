"""Unit tests for multi-image batch inference, bounded caching, and duplicate handling."""

from collections import OrderedDict
import unittest

import numpy as np


def _cache_put_bounded(cache: OrderedDict, key: str, value, max_entries: int = 4):
    if key in cache:
        cache.move_to_end(key)
    cache[key] = value
    while len(cache) > max_entries:
        cache.popitem(last=False)


def _predict_batch_with_cache(model_obj, items, model_key, cache, batch_size=2, max_entries=64):
    to_run = []
    seen_keys = set()
    for item in items:
        ckey = f"{model_key}:{item['hash']}"
        if ckey in cache:
            cache.move_to_end(ckey)
        elif ckey not in seen_keys:
            seen_keys.add(ckey)
            to_run.append((ckey, item["tensor"]))

    for start in range(0, len(to_run), batch_size):
        chunk = to_run[start : start + batch_size]
        batch_arr = np.concatenate([t for _, t in chunk], axis=0)
        probs = model_obj.predict(batch_arr, verbose=0)
        for (ckey, _), p_vec in zip(chunk, probs):
            _cache_put_bounded(cache, ckey, np.asarray(p_vec, dtype=np.float32), max_entries=max_entries)

    return {f"{model_key}:{item['hash']}": cache[f"{model_key}:{item['hash']}"] for item in items}


class _DeterministicLinearMockModel:
    """Deterministic mock matching batch vs single-image linear softmax outputs."""

    def __init__(self):
        rng = np.random.default_rng(7)
        self.w = rng.normal(0.0, 0.2, size=(12, 6)).astype(np.float32)
        self.calls = []

    def predict(self, batch_arr, verbose=0):
        self.calls.append(batch_arr.shape[0])
        flat = batch_arr.reshape(batch_arr.shape[0], -1)
        logits = flat @ self.w
        logits = logits - np.max(logits, axis=1, keepdims=True)
        ex = np.exp(logits)
        return ex / np.sum(ex, axis=1, keepdims=True)


class TestBatchInferenceAndCaching(unittest.TestCase):

    def test_batch_matches_individual_predictions(self):
        rng = np.random.default_rng(42)
        tensors = [rng.uniform(-1, 1, size=(1, 2, 2, 3)).astype(np.float32) for _ in range(5)]
        items = [{"hash": f"h{i}", "tensor": t} for i, t in enumerate(tensors)]

        m_single = _DeterministicLinearMockModel()
        singles = [m_single.predict(t)[0] for t in tensors]

        m_batch = _DeterministicLinearMockModel()
        cache = OrderedDict()
        res = _predict_batch_with_cache(m_batch, items, "v2:224x224", cache, batch_size=2)

        self.assertEqual(m_batch.calls, [2, 2, 1])
        for i, item in enumerate(items):
            np.testing.assert_allclose(res[f"v2:224x224:{item['hash']}"], singles[i], atol=1e-6)

    def test_duplicates_inferred_only_once(self):
        t_a = np.ones((1, 2, 2, 3), dtype=np.float32) * 0.2
        t_b = np.ones((1, 2, 2, 3), dtype=np.float32) * -0.4
        items = [
            {"hash": "aaa", "tensor": t_a},
            {"hash": "bbb", "tensor": t_b},
            {"hash": "aaa", "tensor": t_a},
        ]
        m = _DeterministicLinearMockModel()
        cache = OrderedDict()
        res = _predict_batch_with_cache(m, items, "v2", cache, batch_size=16)

        self.assertEqual(m.calls, [2])
        self.assertEqual(len(cache), 2)
        np.testing.assert_allclose(res["v2:aaa"], cache["v2:aaa"])

    def test_cache_reused_on_rerun_no_extra_predict(self):
        t_a = np.zeros((1, 2, 2, 3), dtype=np.float32)
        items = [{"hash": "x1", "tensor": t_a}]
        m = _DeterministicLinearMockModel()
        cache = OrderedDict()

        _predict_batch_with_cache(m, items, "v2", cache)
        _predict_batch_with_cache(m, items, "v2", cache)
        self.assertEqual(m.calls, [1])

    def test_bounded_cache_evicts_oldest(self):
        cache = OrderedDict()
        for i in range(6):
            _cache_put_bounded(cache, f"k{i}", np.array([i], dtype=np.float32), max_entries=4)
        self.assertEqual(list(cache.keys()), ["k2", "k3", "k4", "k5"])


if __name__ == "__main__":
    unittest.main()
