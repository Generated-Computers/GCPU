"""`gcpu` model manager, without network or GPU: which files a download takes, the settings file, model lookup by
name, run options for --save, the config renames for vLLM, and that `rm` deletes only folders `gcpu pull` made."""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "sandbox", "py", "frontend"))
import gcpu_models as gm  # noqa: E402

GCPU = os.path.join(ROOT, "gcpu")


def mb(n):
    return n << 20


def wjson(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f)


def rjson(path):
    with open(path) as f:
        return json.load(f)


def wfile(path, data):
    with open(path, "wb" if isinstance(data, bytes) else "w") as f:
        f.write(data)


class SelectFiles(unittest.TestCase):
    def test_sharded_safetensors_and_tokenizer(self):
        files = [("config.json", 1), ("generation_config.json", 1), ("model-00001-of-00002.safetensors", mb(4000)),
                 ("model-00002-of-00002.safetensors", mb(3000)), ("model.safetensors.index.json", 1),
                 ("tokenizer.json", mb(7)), ("tokenizer_config.json", 1), ("merges.txt", mb(2)), ("vocab.json", mb(3)),
                 ("README.md", 1), ("LICENSE", 1)]
        self.assertEqual(gm.select_files(files), sorted(n for n, _ in files))

    def test_skips_other_formats_and_duplicates(self):
        files = [("config.json", 1), ("model-00001-of-00002.safetensors", 5), ("model-00002-of-00002.safetensors", 5),
                 ("model.safetensors.index.json", 1), ("consolidated.safetensors", 10),          # Mistral duplicate
                 ("original/consolidated.00.pth", 10), ("original/params.json", 1),             # Meta's own format
                 ("pytorch_model.bin", 10), ("flax_model.msgpack", 10), ("model.gguf", 10), ("onnx/model.onnx", 10),
                 ("tokenizer.model", mb(1)), ("figures/plot.png", 5), ("big_unknown_blob", mb(100))]
        self.assertEqual(gm.select_files(files), ["config.json", "model-00001-of-00002.safetensors",
                                                  "model-00002-of-00002.safetensors", "model.safetensors.index.json",
                                                  "tokenizer.model"])

    def test_bin_weights_only_without_safetensors(self):
        files = [("config.json", 1), ("pytorch_model.bin", 10), ("tokenizer.json", 1)]
        self.assertEqual(gm.select_files(files), ["config.json", "pytorch_model.bin", "tokenizer.json"])

    def test_subfolder_tokenizer_and_custom_code(self):
        files = [("config.json", 1), ("model.safetensors", 5), ("tokenizer-compat/tokenizer.json", 1),
                 ("tokenizer-compat/chat_template.jinja", 1), ("modeling_x.py", 1)]
        self.assertEqual(len(gm.select_files(files)), 5)


class Choose(unittest.TestCase):
    def test_include_exclude_all(self):
        files = [("config.json", 1), ("model.safetensors", 5), ("README.md", 1), ("original/w.pth", 5), ("x.onnx", 5)]
        self.assertEqual(gm.choose_files(files, include=["original/*"]), ["README.md", "config.json", "model.safetensors",
                                                                          "original/w.pth"])
        self.assertEqual(gm.choose_files(files, exclude=["*.md"]), ["config.json", "model.safetensors"])
        self.assertEqual(gm.choose_files(files, all_files=True, exclude=["*.onnx"]),
                         ["README.md", "config.json", "model.safetensors", "original/w.pth"])

    def test_generative(self):
        for a in ("Qwen3ForCausalLM", "Qwen2_5_VLForConditionalGeneration", "GPT2LMHeadModel", "GptOssForCausalLM"):
            self.assertTrue(gm.generative(a), a)
        for a in ("BertModel", "Qwen3ForSequenceClassification", "VoyageQwen3BidirectionalEmbedModel", "LlamaForRewardModel"):
            self.assertFalse(gm.generative(a), a)


class Context(unittest.TestCase):
    def test_default_max_model_len(self):
        sys.path.insert(0, os.path.join(ROOT, "sandbox", "py"))
        import model_tok
        with tempfile.TemporaryDirectory() as d:
            for cfg, want in (({"max_position_embeddings": 8192}, 8192), ({"max_position_embeddings": 131072}, 32768),
                              ({"text_config": {"max_position_embeddings": 4096}}, 4096), ({}, 32768)):
                wjson(cfg, os.path.join(d, "config.json"))
                self.assertEqual(model_tok.default_max_model_len(d), want, cfg)

    def test_default_buckets(self):
        sys.path.insert(0, os.path.join(ROOT, "sandbox", "py", "frontend"))
        src = open(os.path.join(ROOT, "sandbox", "py", "frontend", "gcpu_serve.py")).read()
        ns = {}
        exec(src[src.index("def default_buckets"):src.index("def boot_args")], ns)
        self.assertEqual(ns["default_buckets"](12), "1,2,4,8,16")
        self.assertEqual(ns["default_buckets"](32), "1,2,4,8,16,32")
        self.assertEqual(ns["default_buckets"](500), "1,2,4,8,16,32,64")


class Configs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        os.environ["GCPU_HOME"] = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()
        os.environ.pop("GCPU_HOME", None)

    def test_defaults_and_types(self):
        c = gm.Config()
        self.assertEqual(c.models_dir, os.path.join(self.tmp.name, "models"))
        c.set("defaults.gpu_mem", "0.9")
        c.set("defaults.thinking", "true")
        c.set("defaults.port", "8899")
        c.save()
        d = gm.Config().d["defaults"]
        self.assertEqual(d, {"gpu_mem": 0.9, "thinking": True, "port": 8899})
        self.assertEqual(oct(os.stat(c.path).st_mode & 0o777), "0o600")
        with self.assertRaises(SystemExit):
            gm.parse_value("port", "eighty")

    def test_serve_args(self):
        self.assertEqual(gm.serve_args({"gpu": "1", "gpu_mem": 0.9, "thinking": True, "keep_work": False}),
                         ["--gpu", "1", "--gpu-mem", "0.9", "--thinking"])
        self.assertEqual(gm.serve_args({"boot_extra": "--batch-invariant"}), ["--boot-extra=--batch-invariant"])
        with self.assertRaises(SystemExit):
            gm.serve_args({"no_such_option": 1})

    def test_model_settings_keys_with_dots_and_slashes(self):
        c = gm.Config()
        c.models["Qwen/Qwen2.5-7B-Instruct"] = {"path": "/x"}
        c.set("models.Qwen/Qwen2.5-7B-Instruct.settings.gpu_mem", "0.7")
        self.assertEqual(c.models["Qwen/Qwen2.5-7B-Instruct"]["settings"], {"gpu_mem": 0.7})
        c.unset("models.Qwen/Qwen2.5-7B-Instruct.settings.gpu_mem")
        self.assertEqual(c.models["Qwen/Qwen2.5-7B-Instruct"]["settings"], {})

    def test_resolve(self):
        c = gm.Config()
        d = os.path.join(self.tmp.name, "m")
        os.makedirs(d)
        c.models["Qwen/Qwen3-8B"] = {"path": d}
        c.models["Qwen/Qwen3-0.6B"] = {"path": "/nowhere"}
        self.assertEqual(gm.resolve(c, "Qwen/Qwen3-8B"), ("Qwen/Qwen3-8B", d))
        self.assertEqual(gm.resolve(c, "qwen3-8b"), ("Qwen/Qwen3-8B", d))          # its last part, any case
        self.assertEqual(gm.resolve(c, d), ("Qwen/Qwen3-8B", d))                   # its folder
        self.assertEqual(gm.resolve(c, "meta-llama/Llama-3.1-8B"), ("meta-llama/Llama-3.1-8B", None))
        with self.assertRaises(SystemExit):
            gm.resolve(c, "8B")                                                     # a fragment is not a name
        self.assertEqual(gm.folder_name("Qwen/Qwen3-8B"), "Qwen--Qwen3-8B")
        self.assertEqual(gm.folder_name("Qwen/Qwen3-8B", "v1.0"), "Qwen--Qwen3-8B@v1.0")

    def test_rm_only_pulled_folders(self):
        c = gm.Config()
        mine, other = os.path.join(self.tmp.name, "mine"), os.path.join(self.tmp.name, "other")
        for p in (mine, other):
            os.makedirs(p)
            wfile(os.path.join(p, "w.safetensors"), b"x" * 100)
        wfile(os.path.join(mine, gm.MARK), "{}")
        c.models["a/mine"], c.models["a/other"] = {"path": mine}, {"path": other}
        self.assertGreaterEqual(gm.remove(c, "a/mine"), 100)
        self.assertFalse(os.path.exists(mine))
        with self.assertRaises(SystemExit):
            gm.remove(c, "a/other")
        self.assertTrue(os.path.exists(other))


class Renames(unittest.TestCase):
    def test_qwen4_view_in_place(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
                   "text_config": {"model_type": "qwen4_moe_text"}, "vision_config": {"model_type": "qwen4_moe_vision"}}
            wjson(cfg, os.path.join(d, "config.json"))
            self.assertIn("qwen4_exp", gm.apply_fixups(d))
            new = rjson(os.path.join(d, "config.json"))
            self.assertEqual(new["architectures"], ["Qwen4ExpForConditionalGeneration"])
            self.assertEqual(new["text_config"]["model_type"], "qwen4_exp_text")
            self.assertEqual(rjson(os.path.join(d, "config.orig.json")), cfg)
            self.assertIn("qwen4_exp", gm.apply_fixups(d))                         # again after a re-download: same
            self.assertIsNone(gm.fixed_config({"model_type": "qwen3"})[1] or None)

    def test_mixed_attention(self):
        both = {"model_type": "gpt_oss", "layer_types": ["sliding_attention", "full_attention"]}
        self.assertEqual(gm.mixed_attention(both), "one")
        self.assertTrue(gm.describe(dict(both, architectures=["GptOssForCausalLM"]), {"GptOssForCausalLM"})["supported"])
        self.assertIsNone(gm.mixed_attention({"text_config": {"layer_types": ["linear_attention", "full_attention"]}}))
        three = {"layer_types": ["linear_attention", "full_attention", "sliding_attention"], "architectures": ["X"]}
        self.assertEqual(gm.mixed_attention(three), "recurrent")
        self.assertFalse(gm.describe(three, {"X"})["supported"])
        self.assertEqual(gm.mixed_attention({"model_type": "gemma3", "text_config": {"model_type": "gemma3_text"}}), "one")
        self.assertIsNone(gm.mixed_attention({"model_type": "mistral", "sliding_window": None}))

    def test_describe(self):
        d = gm.describe({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "torch_dtype": "bfloat16"},
                        {"Qwen3ForCausalLM"})
        self.assertTrue(d["supported"])
        self.assertEqual(d["quantization"], "bfloat16")
        d = gm.describe({"architectures": ["MadeUpForCausalLM"], "model_type": "x"}, {"Qwen3ForCausalLM"})
        self.assertFalse(d["supported"])


class Cli(unittest.TestCase):
    def test_run_options_for_save(self):
        sys.path.insert(0, ROOT)
        import importlib.machinery
        import importlib.util
        spec = importlib.util.spec_from_loader("gcpu_cli", importlib.machinery.SourceFileLoader("gcpu_cli", GCPU))
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        self.assertEqual(cli.parse_serve_opts(["--gpu", "2", "--gpu-mem=0.9", "--thinking", "--unknown", "x"]),
                         {"gpu": "2", "gpu_mem": 0.9, "thinking": True})
        self.assertEqual(cli.drop_opts(["--gpu", "2", "--no-freeze", "--gpu-mem=0.9", "--thinking", "--x", "y"],
                                       {"gpu", "gpu_mem", "thinking"}), ["--no-freeze", "--x", "y"])
        self.assertEqual(cli.parse_env(["A=1", "B_2=x=y"]), {"A": "1", "B_2": "x=y"})
        with self.assertRaises(SystemExit):
            cli.parse_env(["1BAD=2"])

    def test_config_and_dry_run_end_to_end(self):
        with tempfile.TemporaryDirectory() as h:
            env = dict(os.environ, GCPU_HOME=h)
            run = lambda *a: subprocess.run([sys.executable, GCPU] + list(a), env=env, capture_output=True, text=True)  # noqa: E731
            self.assertEqual(run("config", "set", "gpu", "3").returncode, 0)
            self.assertNotEqual(run("config", "set", "defaults.bogus", "1").returncode, 0)
            m = os.path.join(h, "model")
            os.makedirs(m)
            wjson({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}, os.path.join(m, "config.json"))
            r = run("run", m, "--port", "8890", "--save", "--dry-run", "--force")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("--gpu 3", r.stdout)
            self.assertIn("--port 8890", r.stdout)
            r = run("run", m, "--dry-run", "--port", "8891", "--force")            # the command line wins over --save
            self.assertIn("--port 8891", r.stdout)
            self.assertNotIn("8890", r.stdout)
            self.assertEqual(r.stdout.count("--port"), 1)
            self.assertEqual(run("config", "set", "defaults.env.MY_VAR", "7").returncode, 0)
            r = run("run", m, "--dry-run", "--force", "--env", "OTHER=1")
            self.assertIn("[MY_VAR=7]", r.stdout)
            self.assertIn("[OTHER=1]", r.stdout)
            self.assertNotEqual(run("config", "set", "defaults.env.1x", "7").returncode, 0)


FAKE_SERVE = r"""
import argparse, json, sys
from aiohttp import web
ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int); a, _ = ap.parse_known_args()
async def health(r): return web.json_response({"ok": True})
async def chat(r): return web.json_response({"choices": [{"message": {"content": "port %d" % a.port}}]})
app = web.Application(); app.router.add_get("/health", health); app.router.add_post("/v1/chat/completions", chat)
print(json.dumps({"event": "serving", "port": a.port}), flush=True)
web.run_app(app, host="127.0.0.1", port=a.port, print=None)
"""


class Replicas(unittest.TestCase):
    def test_dp_router_end_to_end(self):
        """gcpu run --dp 2: two servers (stand-ins) behind a router; ps shows them; stopping the router stops all."""
        try:
            import aiohttp  # noqa: F401
        except ImportError:
            self.skipTest("aiohttp is not installed")
        import socket
        import urllib.request

        def free_base():
            for base in range(18900, 19400, 10):
                ok = True
                for q in range(base, base + 3):
                    s = socket.socket()
                    try:
                        s.bind(("127.0.0.1", q))
                    except OSError:
                        ok = False
                    finally:
                        s.close()
                if ok:
                    return base
            raise RuntimeError("no free ports")
        with tempfile.TemporaryDirectory() as h:
            fake = os.path.join(h, "fake_gcpu_serve.py")             # "gcpu_serve.py" in its command line, as the real one
            with open(fake, "w") as f:
                f.write(FAKE_SERVE)
            env = dict(os.environ, GCPU_HOME=h, GCPU_SERVE_SCRIPT=fake)
            run = lambda *a: subprocess.run([sys.executable, GCPU] + list(a), env=env, capture_output=True, text=True, timeout=120)  # noqa: E731
            m = os.path.join(h, "model")
            os.makedirs(m)
            wjson({"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}, os.path.join(m, "config.json"))
            self.assertNotEqual(run("run", m, "--dp", "3", "--gpu", "0,1", "--force", "--dry-run").returncode, 0)
            P = free_base()
            r = run("run", m, "--dp", "2", "--gpu", "0,1", "--port", str(P), "--force", "--timeout", "60")
            try:
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn("ready after", r.stdout)
                ps = run("ps").stdout
                self.assertIn("router -> ports %d,%d" % (P + 1, P + 2), ps)
                self.assertEqual(ps.count("behind the router on %d" % P), 2, ps)
                h1 = json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % P, timeout=10))
                self.assertTrue(h1["ok"] and len(h1["servers"]) == 2, h1)
                req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % P, json.dumps(
                    {"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode(), {"content-type": "application/json"})
                with urllib.request.urlopen(req, timeout=10) as resp:
                    body = json.load(resp)
                    self.assertIn(resp.headers["x-gcpu-server"], ("0", "1"))
                    self.assertIn(body["choices"][0]["message"]["content"], ("port %d" % (P + 1), "port %d" % (P + 2)))
            finally:
                st = run("stop", str(P))
            self.assertEqual(st.returncode, 0, st.stdout + st.stderr)
            self.assertIn("no gcpu server running", run("ps").stdout)


if __name__ == "__main__":
    unittest.main(verbosity=1)
