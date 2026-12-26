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
| a model you already have | `./gcpu run /path/to/model` (any folder with config.json and weights) |
| everything under another home | `GCPU_HOME=/srv/gcpu ./gcpu ...` (config and default models folder) |

## Running

`gcpu run MODEL [options]` starts `sandbox/py/frontend/gcpu_serve.py`; every option of that server works:

```bash
./gcpu run Qwen3-8B --gpu 1 --port 8812 --gpu-mem 0.9 --max-model-len 16384
./gcpu run Qwen3-8B --api-keys "team:sk-team" --thinking
./gcpu run Qwen3-8B --dry-run            # print the server command, start nothing
```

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
```

Run settings: `gpu`, `port`, `gpu_mem`, `max_model_len`, `agents`, `api_slots`, `api_parked`, `decode_buckets`,
`adapter`, `api_keys`, `spec_mtp`, `boot_extra`, `served_model_name`, `thinking`, `default_max_tokens`,
`sampling_defaults`, `profile`, `agent_max_new`, `encoder`, `log_dir`, `work_dir`, `keep_work`, `allow_host_jail`,
`python`, `py_cubin` (the `gcpu_serve.py` options of the same names). Other settings: `models_dir`, `hf_token`,
`hf_endpoint`.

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

On a B300 with vLLM 0.32: `gcpu run` downloaded and served Qwen/Qwen2.5-1.5B-Instruct in one command, and answered
correctly with Qwen/Qwen3-0.6B, Qwen/Qwen3-8B and meta-llama/Llama-3.2-1B-Instruct. Qwen4-35B-A3B FP8 and
Qwen3.8-Flash-Next NVFP4 run on the same engine path (see [B300_RESULTS.md](B300_RESULTS.md)).
