"""vllm32 adapter: which models get one KV cache group (full + sliding-window attention without recurrent layers),
from their config.json alone (no GPU)."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcpu_core.adapters.vllm32 import one_kv_group  # noqa: E402


def model(cfg):
    d = tempfile.mkdtemp()
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(cfg, f)
    return d


class OneKvGroup(unittest.TestCase):
    def test_cases(self):
        cases = [
            ({"model_type": "gpt_oss", "layer_types": ["sliding_attention", "full_attention"]}, True),
            ({"model_type": "gemma3", "text_config": {"model_type": "gemma3_text"}}, True),   # no layer_types listed
            ({"model_type": "gemma2"}, True),
            ({"model_type": "qwen3", "sliding_window": None}, False),
            ({"model_type": "qwen3_5", "text_config": {"layer_types": ["linear_attention", "full_attention"]}}, False),
            ({"model_type": "x", "layer_types": ["sliding_attention", "full_attention", "linear_attention"]}, False),
            ({"model_type": "mistral", "layer_types": ["full_attention"]}, False),
        ]
        for cfg, want in cases:
            self.assertEqual(one_kv_group(model(cfg)), want, cfg)

    def test_switch_off_and_missing_config(self):
        d = model({"model_type": "gpt_oss", "layer_types": ["sliding_attention", "full_attention"]})
        os.environ["GCPU_ONE_KV_GROUP"] = "0"
        try:
            self.assertFalse(one_kv_group(d))
        finally:
            del os.environ["GCPU_ONE_KV_GROUP"]
        self.assertFalse(one_kv_group(tempfile.mkdtemp()))


if __name__ == "__main__":
    unittest.main(verbosity=1)
