# Models: download, run, settings

The `gcpu` command at the top of the repository downloads models from Hugging Face, checks that GCPU can run them,
starts the server and remembers your settings.

```bash
./gcpu pull Qwen/Qwen3-8B          # download
./gcpu run Qwen/Qwen3-8B           # start the OpenAI-compatible server on http://127.0.0.1:8811
```

`gcpu run` downloads the model first if you don't have it yet. Put the repository on your `PATH` (or
`ln -s $PWD/gcpu ~/.local/bin/gcpu`) to type `gcpu` anywhere.

## Before the download

`gcpu pull` (and `gcpu info`, which downloads nothing) looks at the model on Hugging Face first:

```
$ ./gcpu info Qwen/Qwen4-35B-A3B-FP8
Qwen/Qwen4-35B-A3B-FP8 (96ea0a8503ca): 55 files, 60.2 GB
  runs on GCPU: yes | architecture Qwen4ExpForConditionalGeneration | fp8 | engine adapter vllm32 | MTP
  would download to: /home/you/.gcpu/models/Qwen--Qwen4-35B-A3B-FP8
```

- **Can GCPU run it?** The model's architecture must be one the installed vLLM has code for (GCPU runs vLLM's model
  code inside its own CUDA graphs). Models in other formats (GGUF, ONNX, MLX) are refused before anything is downloaded.
- **What is downloaded:** safetensors weights, configs, tokenizer files and custom model code. Not the other formats
  of the same weights (Meta's `original/` checkpoints, Mistral's `consolidated.safetensors`, PyTorch `.bin` next to
  safetensors, Flax, TF), so a download is often half the repository's size.
- **Disk space:** the download stops before it starts if the folder's disk is too small.
- **GPU memory:** a note if the weights would not fit on one GPU at your `gpu_mem` share.
- **Gated models** (Llama, Gemma, ...): accept the license on the model's page, then `hf auth login` or
  `./gcpu config set hf_token hf_...`.

Downloads resume: run the same `gcpu pull` again after an interruption. Checkpoints that this vLLM knows under another
name are fixed on the way: for Qwen4 the four config fields that `scripts/make_qwen4_view.py` used to rename are
renamed in place (the original stays as `config.orig.json`), so no view is needed.

## Where models go

| | |
|---|---|
| default folder | `~/.gcpu/models/<org>--<name>`, e.g. `~/.gcpu/models/Qwen--Qwen3-8B` |
| change it for all models | `./gcpu config set models_dir /big/disk/models` |
| one model somewhere else | `./gcpu pull Qwen/Qwen3-8B --dir /big/disk/qwen3` |
| a revision | `./gcpu pull Qwen/Qwen3-8B --revision <branch, tag or commit>` |
| other files | `--include 'original/*'`, `--exclude '*.md'`, `--all-files` (glob patterns, repeatable) |
| a model you already have | `./gcpu run /path/to/model` (any folder with config.json and weights) |
| everything under another home | `GCPU_HOME=/srv/gcpu ./gcpu ...` (config and default models folder) |

## Running

`gcpu run MODEL [options]` starts `sandbox/py/frontend/gcpu_serve.py`; every option of that server works:

```bash
./gcpu run Qwen3-8B --gpu 1 --port 8812 --gpu-mem 0.9 --max-model-len 16384
./gcpu run Qwen3-8B --gpu auto -d        # on an idle GPU, in the background; prints the URL when it is ready
./gcpu run Qwen3-8B --api-keys "team:sk-team" --host 0.0.0.0   # reachable from other machines (keys required)
./gcpu run Qwen3-8B --env VLLM_LOGGING_LEVEL=DEBUG   # environment variables for the server (repeatable)
./gcpu run Qwen3-8B --dry-run            # print the server command, start nothing
```

Before it starts, `gcpu run` refuses a GPU another process is using and a port that is taken (`--force` starts
anyway); `--gpu auto` takes the idle GPU with the most free memory.

Servers in the background:

```bash
./gcpu ps                       # port, state (booting / serving), GPU, pid, uptime, model
./gcpu chat Qwen3-8B "Hello"    # ask it; streams the answer, then tokens, time to first token and tokens/s
./gcpu chat                     # a chat session with the only running server
./gcpu logs Qwen3-8B -f         # its log
./gcpu stop Qwen3-8B            # or a port, or --all
```

Defaults the server picks for you: the context length is 32768 tokens, or the model's own if it is shorter (SmolLM2:
8192, OLMo-2: 4096); a chat-only server takes 32 API requests at once (4 next to GPU agents) and captures decode graphs
up to that batch size. Override with `--max-model-len`, `--api-slots`, `--decode-buckets`.

Python code shipped with a model (a custom tokenizer) runs only with `--trust-remote-code`, except Qwen4's encoder.

MODEL is a downloaded model's name (`Qwen/Qwen3-8B`, or just `Qwen3-8B` when that is unambiguous), a folder, or a
Hugging Face name to download first (`--yes` skips the question, `--dir` picks its folder). Clients ask for the model by
its Hugging Face name (`"model": "Qwen/Qwen3-8B"`).

The server picks the engine settings for the model: with vLLM 0.32 every model runs on the `vllm32` adapter, Qwen4
speculates with its MTP layers, and the GPU agent runtime starts for models whose tokenizer it supports (Qwen3.5 and
Qwen4; other models serve the chat API only, and the server says so).

## Settings

Settings live in `~/.gcpu/config.json` (mode 0600). Precedence: command line > the model's saved settings > `defaults`.

```bash
./gcpu config                                  # show
./gcpu config set gpu 1                        # a default for every run (same as defaults.gpu)
./gcpu config set gpu_mem 0.9
./gcpu config set api_keys "team:sk-team"
./gcpu config unset gpu
./gcpu run Qwen3-8B --gpu 2 --max-model-len 8192 --save    # remember these for this model only
./gcpu config set hf_endpoint https://hf-mirror.example    # a Hugging Face mirror
./gcpu config set gpu auto                                 # always take an idle GPU
./gcpu config set defaults.env.VLLM_LOGGING_LEVEL INFO     # an environment variable for every run
./gcpu run Qwen3-8B --env VLLM_X=1 --save                  # ... or for one model
```

Run settings: `gpu`, `port`, `gpu_mem`, `max_model_len`, `agents`, `api_slots`, `api_parked`, `decode_buckets`,
`adapter`, `api_keys`, `spec_mtp`, `boot_extra`, `served_model_name`, `thinking`, `default_max_tokens`,
`sampling_defaults`, `profile`, `agent_max_new`, `encoder`, `log_dir`, `work_dir`, `keep_work`, `allow_host_jail`,
`python`, `py_cubin`, `host`, `allow_no_auth`, `trust_remote_code` (the `gcpu_serve.py` options of the same names;
`gpu` also takes `auto`), and `env` (environment variables). Other settings: `models_dir`, `hf_token`, `hf_endpoint`.

## Managing models

```bash
./gcpu models                  # name, size, can it run, engine, folder; and free space
./gcpu rm Qwen/Qwen3-8B        # delete the folder (only folders gcpu pull made) and forget it
./gcpu forget Qwen/Qwen3-8B    # forget it, keep the folder
```

## Checking the machine and building

```bash
./gcpu doctor     # GPUs, CUDA compiler, engine built for this GPU?, Python packages vs requirements.txt,
                  # Hugging Face login, models folder free space, GPU python3 for agents
./gcpu build      # make for this GPU (ARCH=sm_80 on A100, sm_90 H100, sm_100 B200, sm_103 B300)
```

## Tested

On one B300 with vLLM 0.32, each model downloaded with `gcpu pull` (or already on disk), started with `gcpu run`
(defaults, 45% of the GPU's memory), asked two questions (capital of France, 17 x 3), then timed on a 256-token answer
(one request):

| Model | Format | Answers | Boot | One request |
|---|---|---|---|---|
| Qwen/Qwen3-0.6B | bf16 | right | 45 s | 792 tokens/s |
| meta-llama/Llama-3.2-1B-Instruct | bf16 | right | 20 s | 908 tokens/s |
| allenai/OLMo-2-0425-1B-Instruct | bf16 | right | 35 s | 864 tokens/s |
| deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B | bf16 | right (reasons first) | 30 s | 616 tokens/s |
| Qwen/Qwen2.5-1.5B-Instruct-AWQ | AWQ | right | 55 s | 559 tokens/s |
| HuggingFaceTB/SmolLM2-1.7B-Instruct | bf16 | right | 30 s | 647 tokens/s |
| ibm-granite/granite-3.3-2b-instruct | bf16 | right | 40 s | 403 tokens/s |
| Qwen/Qwen2.5-VL-3B-Instruct | bf16, text only | right | 30 s | 392 tokens/s |
| microsoft/Phi-4-mini-instruct | bf16 | right | 40 s | 405 tokens/s |
| Qwen3.5-4B (GPU agents on) | bf16 | right | 65 s | 325 tokens/s |
| mistralai/Mistral-7B-Instruct-v0.3 | bf16 | right | 50 s | 274 tokens/s |
| Qwen/Qwen3-8B | bf16 | right | 45 s | 263 tokens/s |
| Qwen/Qwen3-8B-FP8 | fp8 | right | 65 s | 256 tokens/s |
| Qwen3-30B-A3B (MoE) | bf16 | right | 90 s | 319 tokens/s |
| Gemma 3 1B (unsloth/gemma-3-1b-it) | bf16, full + sliding attention | right | 50 s | 703 tokens/s |
| Gemma 2 2B (unsloth/gemma-2-2b-it) | bf16, full + sliding attention | right | 40 s | 460 tokens/s |
| openai/gpt-oss-20b | mxfp4, full + sliding attention, harmony | right | 80 s | 499 tokens/s |

Qwen4-35B-A3B FP8 and Qwen3.8-Flash-Next NVFP4 run on the same engine path ([B300_RESULTS.md](B300_RESULTS.md)).

Models that mix full and sliding-window attention (gpt-oss, Gemma 2/3, Cohere 2) run with one KV cache: the window
layers keep every block like full attention, so they use more KV memory than in vLLM, and their kernels still look at
the window only. gpt-oss answers in OpenAI's harmony format; the chat API returns its analysis channel as
`reasoning_content`, the final channel as `content` and `commentary to=functions.NAME` as tool calls.

Not supported, and said so before downloading: models that mix full, sliding-window and recurrent layers; embedding and
classification models; GGUF, ONNX and MLX files. Gated models need their license accepted on Hugging Face first.

Speed through the chat API, Qwen3-8B, same GPU, 256-token answers, clients sending back to back (output tokens/s):

| Clients | GCPU | vLLM 0.32 |
|---|---|---|
| 1 | 261 | 268 |
| 8 | 2069 | 2139 |
| 32 | 7859 | 8131 |
