"""Models and settings for the `gcpu` command: download a model from Hugging Face into a folder you choose, check
that GCPU can run it before the download, remember it, and keep your defaults (GPU, port, memory, ...) in one file.

Everything lives under GCPU_HOME (default ~/.gcpu): config.json holds the settings and the list of downloaded models;
models go to models_dir (default GCPU_HOME/models, change it with `gcpu config set models_dir /big/disk/models`), one
folder per model (Qwen/Qwen3-8B -> Qwen--Qwen3-8B), or to any folder given with `gcpu pull --dir`.
"""
import datetime
import fnmatch
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(HERE) not in sys.path:
    sys.path.insert(0, os.path.dirname(HERE))        # sandbox/py: model_tok
MARK = ".gcpu-model.json"          # in every folder `gcpu pull` made; `gcpu rm` deletes only such folders

# gcpu_serve options the config may set for every run ("defaults") or for one model ("settings")
SERVE_KEYS = {
    "gpu": str, "port": int, "agents": int, "api_slots": int, "api_parked": int, "max_model_len": int,
    "decode_buckets": str, "gpu_mem": float, "adapter": str, "api_keys": str, "spec_mtp": int, "boot_extra": str,
    "served_model_name": str, "thinking": bool, "default_max_tokens": int, "sampling_defaults": str, "profile": str,
    "agent_max_new": int, "encoder": str, "log_dir": str, "work_dir": str, "keep_work": bool, "allow_host_jail": bool,
    "python": str, "py_cubin": str, "host": str, "allow_no_auth": bool, "trust_remote_code": bool,
}
# not a server flag: environment variables for the server ({"VLLM_...": "1"}), in defaults or a model's settings
ENV_KEY = "env"
TOP_KEYS = {"models_dir": str, "hf_token": str, "hf_endpoint": str}


def home():
    return os.path.abspath(os.path.expanduser(os.environ.get("GCPU_HOME") or "~/.gcpu"))


# ---- config -----------------------------------------------------------------------------------------------------------
class Config:
    """GCPU_HOME/config.json: {"models_dir", "hf_token", "hf_endpoint", "defaults": {...}, "models": {name: {...}}}."""

    def __init__(self, path=None):
        self.path = path or os.path.join(home(), "config.json")
        try:
            with open(self.path, encoding="utf-8") as f:
                self.d = json.load(f)
        except FileNotFoundError:
            self.d = {}
        except ValueError as ex:
            raise SystemExit("gcpu: %s is not valid JSON (%s); fix or delete it" % (self.path, ex))
        self.d.setdefault("defaults", {})
        self.d.setdefault("models", {})

    @property
    def models_dir(self):
        return os.path.abspath(os.path.expanduser(self.d.get("models_dir") or os.path.join(home(), "models")))

    @property
    def models(self):
        return self.d["models"]

    def token(self):
        """The Hugging Face token: config, else $HF_TOKEN, else what `hf auth login` stored (huggingface_hub finds it)."""
        return self.d.get("hf_token") or os.environ.get("HF_TOKEN") or None

    def save(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        tmp = self.path + ".tmp"
        with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
            json.dump(self.d, f, indent=2, sort_keys=True)
            f.write("\n")
        os.replace(tmp, self.path)                     # 0600: it may hold a token and API keys

    # dotted keys: models_dir, defaults.gpu, models.Qwen/Qwen3-8B.settings.gpu_mem
    def set(self, key, value):
        node, parts = self.d, key.split(".")
        if parts[0] == "models" and len(parts) > 2:     # model names contain dots and slashes: models.<name>.settings.<k>
            name, rest = _split_model_key(key, self.models)
            node, parts = self.models.setdefault(name, {}), rest
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = parse_value(parts[-1], value)

    def unset(self, key):
        node, parts = self.d, key.split(".")
        if parts[0] == "models" and len(parts) > 2:
            name, rest = _split_model_key(key, self.models)
            node, parts = self.models.get(name, {}), rest
        for p in parts[:-1]:
            node = node.get(p, {})
        node.pop(parts[-1], None)


def _split_model_key(key, models):
    body = key[len("models."):]
    for name in sorted(models, key=len, reverse=True):
        if body.startswith(name + "."):
            return name, body[len(name) + 1:].split(".")
    raise SystemExit("gcpu: no model in the config matches %r (see `gcpu models`)" % key)


def parse_value(key, value):
    """Typed value for a known key ('true'/'false' for switches); a JSON value or the string for others."""
    typ = SERVE_KEYS.get(key) or TOP_KEYS.get(key)
    if typ is bool:
        if str(value).lower() in ("1", "true", "yes", "on"):
            return True
        if str(value).lower() in ("0", "false", "no", "off"):
            return False
        raise SystemExit("gcpu: %s takes true or false, not %r" % (key, value))
    if typ in (int, float):
        try:
            return typ(value)
        except ValueError:
            raise SystemExit("gcpu: %s takes a number, not %r" % (key, value))
    if typ is str:
        return str(value)
    try:
        return json.loads(value)
    except ValueError:
        return value


def serve_args(settings):
    """gcpu_serve arguments for a dict of SERVE_KEYS (unknown keys are refused, false switches are left out)."""
    out = []
    for k, v in settings.items():
        if k == ENV_KEY:
            continue
        if k not in SERVE_KEYS:
            raise SystemExit("gcpu: unknown run setting %r (known: %s)" % (k, ", ".join(sorted(SERVE_KEYS))))
        if v is None or v is False:
            continue
        flag = "--" + k.replace("_", "-")
        if v is True:
            out.append(flag)
        elif str(v).startswith("-"):                    # "--boot-extra=--x": a separate "--x" would read as an option
            out.append("%s=%s" % (flag, v))
        else:
            out += [flag, str(v)]
    return out


# ---- naming and lookup ------------------------------------------------------------------------------------------------
def is_repo_id(s):
    """Qwen/Qwen3-8B (org/name, no such local path)."""
    return s.count("/") == 1 and not s.startswith((".", "/", "~")) and not os.path.exists(s)


def folder_name(repo, revision=None):
    name = repo.replace("/", "--")
    return name if not revision or revision == "main" else "%s@%s" % (name, revision.replace("/", "-"))


def resolve(cfg, model):
    """(name, path) of a model given as a path, a downloaded model's name or a unique part of it; (repo, None) for a
    Hugging Face name that is not downloaded yet. Raises SystemExit if nothing (or more than one model) matches."""
    p = os.path.abspath(os.path.expanduser(model))
    if os.path.isdir(p):
        for name, m in cfg.models.items():
            if os.path.abspath(m.get("path", "")) == p:
                return name, p
        return p, p
    if model in cfg.models:
        return model, cfg.models[model]["path"]
    low = model.lower()
    hits = [n for n in cfg.models if n.lower() == low or n.lower().endswith("/" + low) or n.split("@")[0].split("/")[-1].lower() == low]
    if len(hits) == 1:
        return hits[0], cfg.models[hits[0]]["path"]
    if len(hits) > 1:
        raise SystemExit("gcpu: %r matches several models: %s" % (model, ", ".join(hits)))
    if is_repo_id(model):
        return model, None
    near = [n for n in cfg.models if low in n.lower()]
    hint = " Did you mean %s?" % " or ".join(near[:3]) if near else ""
    raise SystemExit("gcpu: no model %r: not a folder, not downloaded (see `gcpu models`), not a Hugging Face name.%s" % (model, hint))


# ---- what to download -------------------------------------------------------------------------------------------------
SKIP_DIRS = ("original/", "onnx/", "openvino/", "tf/", "flax/", "coreml/", "gguf/", "mlx/", "metal/", "imgs/",
             "images/", "assets/", "figures/", ".github/")
SKIP_EXT = (".pth", ".pt", ".msgpack", ".h5", ".onnx", ".onnx_data", ".gguf", ".ckpt", ".tflite", ".mlmodel", ".ot",
            ".npz", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".pdf")
SMALL_EXT = (".json", ".jinja", ".txt", ".model", ".tiktoken", ".py", ".md", ".vocab", ".merges", ".yaml", ".yml")


def select_files(files):
    """The files of a repository GCPU needs, from [(name, size)]: safetensors weights (PyTorch .bin only when there are
    none), configs, tokenizer files, custom model code; not other formats (GGUF, ONNX, TF, Flax), Meta's `original/`
    checkpoints, consolidated duplicates or pictures. Returns the names."""
    names = {n for n, _ in files}
    usable = [n for n in names if not n.startswith(SKIP_DIRS)]
    st = [n for n in usable if n.endswith(".safetensors")]
    hf_shards = any(n.endswith("model.safetensors.index.json") or fnmatch.fnmatch(os.path.basename(n), "model*.safetensors")
                    for n in usable)
    keep = []
    for n, size in files:
        low = n.lower()
        if n.startswith(SKIP_DIRS):
            continue
        if low.endswith(".safetensors"):
            if hf_shards and os.path.basename(low).startswith("consolidated"):
                continue                                # Mistral's single-file copy of the same weights
            keep.append(n)
        elif low.endswith(".bin"):
            if not st and ("pytorch_model" in low or "adapter_model" in low):
                keep.append(n)
        elif low.endswith(SKIP_EXT):
            continue
        elif low.endswith(SMALL_EXT) or os.path.basename(n) in ("LICENSE", "NOTICE", "USE_POLICY"):
            keep.append(n)
        elif size is not None and size < 16 << 20:      # other small files (tokenizer data without an extension, ...)
            keep.append(n)
    return sorted(keep)


def choose_files(files, include=(), exclude=(), all_files=False):
    """select_files(), or every file with all_files; plus files matching an include glob, minus exclude globs."""
    pick = {n for n, _ in files} if all_files else set(select_files(files))
    pick |= {n for n, _ in files if any(fnmatch.fnmatch(n, g) for g in include)}
    return sorted(n for n in pick if not any(fnmatch.fnmatch(n, g) for g in exclude))


# ---- checking a model before it is downloaded ------------------------------------------------------------------------
def _hf(cfg):
    if cfg.d.get("hf_endpoint"):
        os.environ.setdefault("HF_ENDPOINT", cfg.d["hf_endpoint"])
    import huggingface_hub
    return huggingface_hub


def supported_archs():
    """Model architectures the engine can load: vLLM's model registry (GCPU runs vLLM's model code in its graphs)."""
    try:
        from vllm.model_executor.models import ModelRegistry
        return set(ModelRegistry.get_supported_archs())
    except Exception:  # noqa: BLE001 - vLLM missing or broken: say so in the report instead
        return None


# Checkpoints vLLM 0.32 has the code for under another name: the config fields to rename (a "view")
FIXUPS = {
    "qwen4_moe": {("architectures",): ["Qwen4ExpForConditionalGeneration"], ("model_type",): "qwen4_exp",
                  ("text_config", "model_type"): "qwen4_exp_text", ("vision_config", "model_type"): "qwen4_exp_vision"},
}


def fixed_config(cfg_json):
    """(config after the known renames, True if any applied)."""
    fx = FIXUPS.get(str(cfg_json.get("model_type", "")).lower())
    if not fx:
        return cfg_json, False
    c = json.loads(json.dumps(cfg_json))
    for path, value in fx.items():
        d = c
        for k in path[:-1]:
            d = d.setdefault(k, {})
        d[path[-1]] = value
    return c, True


def _adapter(mtype):
    import model_tok
    return model_tok.adapter_for_type(mtype)


# architectures vLLM registers that are not text generators (GCPU serves chat and completion only)
NON_GENERATIVE = ("ForSequenceClassification", "ForTokenClassification", "ForRewardModel", "ForEmbedding",
                  "EmbedModel", "EmbeddingModel", "ForProcessRewardModel", "ForQuestionAnswering", "ForMaskedLM")


def generative(arch):
    return not (arch.endswith(NON_GENERATIVE) or (arch.endswith("Model") and not arch.endswith(("LMHeadModel", "ForCausalLM"))))


# attention layer kinds that each need a KV cache of their own; GCPU's engine runs models with one (plus the recurrent
# state of linear-attention layers). Model types that mix them even where config.json lists no layer_types:
PAGED_KINDS = {"full_attention", "sliding_attention", "chunked_attention", "local_attention"}
MIXED_TYPES = {"gemma2", "gemma3", "gemma3_text", "gemma3n", "gemma3n_text", "cohere2", "gpt_oss"}


def mixed_attention(cfg_json):
    """"one": full + sliding-window attention only (GCPU runs it with one KV cache), "recurrent": mixed and with
    recurrent layers too (not supported), None: one kind of attention."""
    t = cfg_json.get("text_config") or cfg_json
    kinds = set(t.get("layer_types") or [])
    if kinds:
        if len(kinds & PAGED_KINDS) <= 1:
            return None
        return "one" if not (kinds - PAGED_KINDS) else "recurrent"
    return "one" if str(t.get("model_type") or cfg_json.get("model_type") or "").lower() in MIXED_TYPES else None


def describe(cfg_json, archs):
    """What GCPU will do with a model of this config.json: supported?, engine adapter, MTP, quantization, notes."""
    c, fixed = fixed_config(cfg_json)
    arch = (c.get("architectures") or ["?"])[0]
    mtype = str(c.get("model_type", "")).lower()
    text = c.get("text_config") or c
    mtp = any(k in text for k in ("mtp_num_hidden_layers", "num_nextn_predict_layers")) or "mtp" in text
    q = (c.get("quantization_config") or text.get("quantization_config") or {}).get("quant_method")
    out = dict(architecture=arch, model_type=mtype, renamed=fixed, quantization=q or str(c.get("torch_dtype") or text.get("torch_dtype") or "?"),
               adapter=_adapter(mtype), mtp=bool(mtp), notes=[])
    if archs is None:
        out["supported"] = None
        out["notes"].append("could not load vLLM to check the architecture")
    else:
        out["supported"] = arch in archs and generative(arch)
        if arch not in archs:
            out["notes"].append("%s is not in this vLLM's model list" % arch)
        elif not generative(arch):
            out["notes"].append("%s is an embedding or classification model; GCPU serves text generation" % arch)
    mixed = mixed_attention(c)
    if mixed == "recurrent":
        out["supported"] = False
        out["notes"].append("it mixes full, sliding-window and recurrent layers; GCPU's engine runs one attention KV cache "
                            "next to recurrent state")
    elif mixed == "one":
        out["notes"].append("full + sliding-window attention: the window layers keep every block like full attention "
                            "(more KV memory than vLLM's)")
    if mtp and not mtype.startswith("qwen4"):
        out["notes"].append("it has MTP layers, but GCPU speculates with them only on Qwen4-style models (set spec_mtp "
                            "to try); it decodes without speculation")
    return out


def gpu_memory():
    """[(index, name, total MiB, compute capability)] of the GPUs, from nvidia-smi ([] without one)."""
    import subprocess
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return []
    out = []
    for line in r.stdout.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 4:
            try:
                out.append((int(parts[0]), parts[1], int(float(parts[2])), parts[3]))
            except ValueError:
                pass
    return out


def gpu_usage():
    """{index: (MiB used, [pids of compute processes])} from nvidia-smi ({} without one)."""
    import subprocess
    try:
        g = subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20).stdout
        a = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_bus_id", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    procs = {}
    for line in a.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit():
            procs.setdefault(parts[1].lower(), []).append(int(parts[0]))
    out = {}
    for line in g.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3:
            try:
                out[int(parts[0])] = (int(float(parts[2])), procs.get(parts[1].lower(), []))
            except ValueError:
                pass
    return out


def inspect(cfg, repo, revision=None, include=(), exclude=(), all_files=False):
    """Everything known about a Hugging Face model before downloading it: files to fetch, their size, support, fit.
    include/exclude: glob patterns that add or drop files from GCPU's choice (all_files: start from every file)."""
    hf = _hf(cfg)
    api = hf.HfApi(token=cfg.token())
    try:
        info = api.model_info(repo, revision=revision, files_metadata=True)
    except (OSError, ConnectionError) as ex:
        raise SystemExit("gcpu: cannot reach Hugging Face (%s). Offline? A mirror: `gcpu config set hf_endpoint URL`" %
                         (str(ex).splitlines() or [type(ex).__name__])[0][:200])
    except hf.errors.GatedRepoError:
        raise SystemExit("gcpu: %s is gated: accept its license on https://huggingface.co/%s, then log in "
                         "(`hf auth login`) or `gcpu config set hf_token <token>`" % (repo, repo))
    except hf.errors.RepositoryNotFoundError:
        raise SystemExit("gcpu: no model %s on Hugging Face (private models need a token: `gcpu config set hf_token ...`)" % repo)
    except hf.errors.RevisionNotFoundError:
        raise SystemExit("gcpu: %s has no revision %r" % (repo, revision))
    files = [(s.rfilename, s.size) for s in (info.siblings or [])]
    pick = choose_files(files, include, exclude, all_files)
    size = sum((s or 0) for n, s in files if n in set(pick))
    cj, why = {}, "no config.json: not a Transformers model"
    if "config.json" in {n for n, _ in files}:
        try:
            cfg_path = hf.hf_hub_download(repo, "config.json", revision=info.sha, token=cfg.token())
            with open(cfg_path, encoding="utf-8") as f:
                cj = json.load(f)
        except hf.errors.GatedRepoError:
            raise SystemExit("gcpu: %s is gated: accept its license on https://huggingface.co/%s with the account you "
                             "log in with (`hf auth login`, or `gcpu config set hf_token <token>`)" % (repo, repo))
        except Exception as ex:  # noqa: BLE001
            why = "could not read its config.json (%s)" % (str(ex).splitlines() or [type(ex).__name__])[0][:160]
    d = describe(cj, supported_archs()) if cj else dict(supported=False, notes=[why])
    if not any(n.endswith((".safetensors", ".bin")) for n in pick):
        d["supported"] = False
        d["notes"].append("no safetensors or PyTorch weights (GGUF, ONNX and other formats are not supported)")
    return dict(repo=repo, revision=info.sha, files=pick, bytes=size, model=d, gated=bool(getattr(info, "gated", False)))


def fit_notes(nbytes, gpu_mem=0.80):
    """Will the weights fit on one GPU at this memory share? Notes for the report."""
    gpus = gpu_memory()
    if not gpus:
        return ["no NVIDIA GPU found (nvidia-smi)"]
    total = min(g[2] for g in gpus) * (1 << 20)
    if nbytes > total * gpu_mem:
        return ["the weights (%s) need more than %.0f%% of one GPU's %s: GCPU runs one model per GPU, so it will not "
                "start (tensor parallel is experimental)" % (human(nbytes), gpu_mem * 100, human(total))]
    if nbytes > total * gpu_mem * 0.85:
        return ["tight fit: the weights take most of the memory, leaving little for the KV cache (raise gpu_mem or "
                "lower max_model_len)"]
    return []


def human(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000 or unit == "TB":
            return ("%.0f %s" if unit in ("B", "KB") else "%.1f %s") % (n, unit)
        n /= 1000.0


def disk_free(path):
    p = path
    while not os.path.exists(p):
        p = os.path.dirname(p) or "/"
    return shutil.disk_usage(p).free


# ---- download ---------------------------------------------------------------------------------------------------------
def pull(cfg, repo, revision=None, folder=None, force=False, yes=False, workers=8, log=print, include=(), exclude=(),
         all_files=False):
    """Download repo (only the files GCPU needs) into folder (default models_dir/<org>--<name>), resume a partial
    download, apply the known config renames, record it in the config. Returns (name, path)."""
    rep = inspect(cfg, repo, revision, include=include, exclude=exclude, all_files=all_files)
    m = rep["model"]
    path = os.path.abspath(os.path.expanduser(folder)) if folder else os.path.join(cfg.models_dir, folder_name(repo, revision))
    log("%s (%s): %d files, %s -> %s" % (repo, rep["revision"][:12], len(rep["files"]), human(rep["bytes"]), path))
    report(m, log)
    for n in fit_notes(rep["bytes"], float(cfg.d["defaults"].get("gpu_mem", 0.80))):
        log("  note: " + n)
    if m.get("supported") is False and not force:
        raise SystemExit("gcpu: GCPU cannot run this model; nothing was downloaded (--force downloads it anyway)")
    have = sum(os.path.getsize(os.path.join(path, n)) for n in rep["files"] if os.path.isfile(os.path.join(path, n)))
    free = disk_free(path)
    if rep["bytes"] - have > free * 0.98 and not force:
        raise SystemExit("gcpu: not enough disk space in %s: %s needed, %s free (choose another folder with --dir, or "
                         "`gcpu config set models_dir ...`)" % (os.path.dirname(path), human(rep["bytes"] - have), human(free)))
    if os.path.isdir(path) and os.listdir(path) and not os.path.exists(os.path.join(path, MARK)) and not force:
        raise SystemExit("gcpu: %s exists and was not made by `gcpu pull`; choose an empty folder (or --force)" % path)
    if not yes and sys.stdin.isatty():
        if input("download %s? [Y/n] " % human(max(0, rep["bytes"] - have))).strip().lower() not in ("", "y", "yes"):
            raise SystemExit("gcpu: cancelled")
    os.makedirs(path, exist_ok=True)
    _write_mark(path, dict(repo=repo, revision=rep["revision"], complete=False))
    hf = _hf(cfg)
    hf.snapshot_download(repo, revision=rep["revision"], local_dir=path, allow_patterns=rep["files"],
                         token=cfg.token(), max_workers=workers)
    renamed = apply_fixups(path)
    if renamed:
        log("  renamed config fields for this vLLM (%s; the original is config.orig.json)" % renamed)
    name = repo if not revision or revision == "main" else "%s@%s" % (repo, revision)
    entry = cfg.models.get(name, {})
    entry.update(repo=repo, revision=rep["revision"], path=path, bytes=rep["bytes"],
                 pulled=datetime.datetime.now().isoformat(timespec="seconds"), model=m)
    cfg.models[name] = entry
    cfg.save()
    _write_mark(path, dict(repo=repo, revision=rep["revision"], complete=True))
    log("ready: %s  (run it: gcpu run %s)" % (path, name))
    return name, path


def _write_mark(path, d):
    with open(os.path.join(path, MARK), "w", encoding="utf-8") as f:
        json.dump(d, f, indent=2)


def apply_fixups(path):
    """Rename config fields so this vLLM loads the model (see FIXUPS). Keeps config.orig.json. Returns what changed."""
    cp, orig = os.path.join(path, "config.json"), os.path.join(path, "config.orig.json")
    src = orig if os.path.exists(orig) else cp
    if not os.path.exists(src):
        return None
    with open(src, encoding="utf-8") as f:
        c = json.load(f)
    fixed, changed = fixed_config(c)
    if not changed:
        return None
    if not os.path.exists(orig):
        shutil.copyfile(cp, orig)
    with open(cp, "w", encoding="utf-8") as f:
        json.dump(fixed, f, indent=2)
    return "%s -> %s" % (c.get("model_type"), fixed.get("model_type"))


def report(m, log=print):
    sup = {True: "yes", False: "NO", None: "unknown"}[m.get("supported")]
    log("  runs on GCPU: %s | architecture %s | %s | engine adapter %s%s" % (
        sup, m.get("architecture", "?"), m.get("quantization", "?"), m.get("adapter", "?"), " | MTP" if m.get("mtp") else ""))
    for n in m.get("notes", []):
        log("  note: " + n)


def folder_size(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def remove(cfg, name):
    """Delete a downloaded model's folder (only one `gcpu pull` made) and forget it. Returns the bytes freed."""
    m = cfg.models.get(name)
    if not m:
        raise SystemExit("gcpu: %r is not a downloaded model (see `gcpu models`)" % name)
    path = m["path"]
    freed = 0
    if os.path.isdir(path):
        if not os.path.exists(os.path.join(path, MARK)):
            raise SystemExit("gcpu: %s was not made by `gcpu pull`; not deleting it (`gcpu forget %s` drops the entry)" % (path, name))
        freed = folder_size(path)
        shutil.rmtree(path)
    del cfg.models[name]
    cfg.save()
    return freed
