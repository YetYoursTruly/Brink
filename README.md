# Brink

**Brink is a portable, local terminal chat app that tries the GPU first and
repairs invalid GPU activations on the CPU.** It is aimed mainly at machines
where GPU inference is unreliable. CPU-only chat always remains available.

![Brink GPU-first inference and CPU repair flow](assets/brink-hybrid.svg)
The diagrams prefer Anthropic Serif for headlines, Anthropic Sans for body
copy, and Anthropic Mono for compact labels. Fonts are not bundled; each family
falls back to a suitable system font if it is not installed.

> [!WARNING]
> Brink is **not a speed-up for healthy GPUs**. On a healthy GPU it follows the
> normal GPU path, where ordinary model runtimes are already the right tool.
> Brink's special value is attempting to recover when GPU math becomes invalid.
> Repairing layers on the CPU adds work and may be slower than a healthy
> GPU-only run. If a repair is not supported or fails, Brink retries the reply
> on the CPU.

## What it does

- Runs chat locally with Hugging Face Transformers; prompts do not go to a
  hosted chat API.
- Defaults to CPU. `--device cuda` opts into GPU-first inference.
- Caps Brink's CUDA allocation below the observed 60% VRAM trouble threshold.
- Detects non-finite token scores and checks hidden states to locate the first
  invalid decoder layer.
- Keeps the valid prefix on the GPU and recomputes the affected suffix,
  normalization, and output head on CPU in FP32.
- Retries the whole reply on CPU if layer repair is unsupported or runs out of
  memory.
- Keeps a small CLI and a CPU-only training script. Training never uses CUDA.

Layer repair currently expects a compatible decoder layout (`model.layers`,
`model.norm`, and `lm_head`). It is a recovery path, not a way to make arbitrary
models or defective hardware safe. Check the console diagnostics and review
model output; Brink cannot repair corrupted files, drivers, or hardware.

## Reported timing

The comparison below is **the user's report**, not a benchmark I independently
ran. The user reports the same prompt at the start of a fresh chat, on the same
machine: about **5 seconds on CPU** versus about **0.5 seconds with Brink's
GPU-first path** (roughly 10x for that one reply).

![User-reported 5 second CPU and 0.5 second Brink comparison](assets/reported-latency.svg)

This is one observation, not an average or a guarantee. The exact prompt text,
CPU model, software versions, output token count, and whether startup/model
loading was included were not recorded. The environment used while preparing
this README reports an NVIDIA RTX 4060 with 8 GiB VRAM; that fact alone does
not establish all conditions of the earlier timing. Model size, token count,
drivers, CUDA version, thermals, and other GPU load can change latency
substantially.

For a future apples-to-apples check, use the same local checkpoint, exact
prompt, token limit, and fresh conversation in both modes. `--timing` reports
generation duration (including any repair/retry) but excludes model download
and loading. Do not benchmark a GPU that is overheating, unstable, or showing
hardware errors.

## Install

Requirements: Python 3.10+ and enough RAM for the chosen model. CPU mode works
without an NVIDIA GPU. GPU mode requires an NVIDIA GPU and a PyTorch build with
working CUDA support.

### Linux or macOS

```bash
git clone https://github.com/YetYoursTruly/Brink.git
cd Brink
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
```

### Windows PowerShell

```powershell
git clone https://github.com/YetYoursTruly/Brink.git
cd Brink
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
```

The commands above install CPU PyTorch. For NVIDIA CUDA, install the PyTorch
build matching your OS and CUDA driver using the
[official PyTorch selector](https://pytorch.org/get-started/locally/) instead
of the CPU-only install command. Brink never silently turns an unavailable
CUDA device into a claimed GPU run: `--device cuda` exits with an error when
CUDA is unavailable.

### Install the release wheel

The [v0.1.1 release](https://github.com/YetYoursTruly/Brink/releases/tag/v0.1.1)
also includes a small, cross-platform Python wheel for the Brink CLI:
[`brink_chat-0.1.0-py3-none-any.whl`](https://github.com/YetYoursTruly/Brink/releases/download/v0.1.1/brink_chat-0.1.0-py3-none-any.whl).
After installing Python, PyTorch, and Transformers using the steps above,
download the wheel and install it with:

```bash
python -m pip install --no-deps ./brink_chat-0.1.0-py3-none-any.whl
```

The wheel contains Brink's Python CLI, not model weights or native runtimes.
It still needs Python 3.10+, PyTorch, and Transformers installed separately.

The first run downloads the selected Hugging Face model into its normal local
cache. No model is downloaded into this Git repository.

## Chat

```bash
brink
```

The default is CPU and `HuggingFaceTB/SmolLM2-1.7B-Instruct`. Try a single
prompt or explicitly opt into the GPU path:

```bash
brink "Hello! Introduce yourself in one sentence."
brink --device cuda --timing "Hello! Introduce yourself in one sentence."
```

Useful options:

```text
brink --help
brink --model MODEL_ID_OR_LOCAL_DIRECTORY
brink --device cpu|cuda
brink --max-new-tokens 128
brink --temperature 0.7 --top-p 0.9
brink --timing
```

Without a prompt, Brink starts an interactive chat. Type `/exit` or `/quit` to
leave. `--timing` prints the generation time and final execution mode after
each response. It measures generation and any repair/retry, not model loading.

## The Monika checkpoint used for comparison

The project includes a small dataset and CPU-only training code. The resulting
local checkpoint is a fine-tune of
[`HuggingFaceTB/SmolLM2-360M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)
using 90 Linux-assistant examples. The checkpoint itself is about 1.45 GB, so
it is distributed separately from the Git source:

1. Download `monika-smollm2-360m.tar.gz` from the
   [Brink v0.1.1 release](https://github.com/YetYoursTruly/Brink/releases/tag/v0.1.1)
   into the repository root. This is a large file; this command resumes a
   partial download:

   ```bash
   curl --fail --location --retry 5 --retry-all-errors --continue-at - \
     --output monika-smollm2-360m.tar.gz \
     https://github.com/YetYoursTruly/Brink/releases/download/v0.1.1/monika-smollm2-360m.tar.gz
   ```

2. Verify it against [`MODEL-SHA256SUMS`](MODEL-SHA256SUMS) with
   `sha256sum -c MODEL-SHA256SUMS`. **Do not extract it if verification fails**;
   delete/retry the incomplete download.
3. Extract its contents into the repository's `model/` directory with
   `tar -xzf monika-smollm2-360m.tar.gz -C model`. The archive files are
   packaged as readable files (mode `0644`).
4. Use the same checkpoint in both modes:

   ```bash
   brink --model model --device cpu --timing "PASTE THE SAME PROMPT HERE"
   brink --model model --device cuda --timing "PASTE THE SAME PROMPT HERE"
   ```

PowerShell download/resume:

```powershell
curl.exe -fL --retry 5 --retry-all-errors -C - `
  -o .\monika-smollm2-360m.tar.gz `
  https://github.com/YetYoursTruly/Brink/releases/download/v0.1.1/monika-smollm2-360m.tar.gz
```

Verify with `Get-FileHash .\monika-smollm2-360m.tar.gz -Algorithm SHA256` and
compare its hash with [`MODEL-SHA256SUMS`](MODEL-SHA256SUMS), then extract with
`tar -xzf .\monika-smollm2-360m.tar.gz -C model`.

`model/training_metadata.json` records its base model and training settings.
The checkpoint derives from SmolLM2, whose model card lists Apache-2.0. See
[MODEL-LICENSE.md](MODEL-LICENSE.md) for the model attribution and terms.

### Train your own checkpoint

The checked-in dataset has 90 short Linux-assistant examples. Training is
explicitly CPU-only; it does not use or stress a GPU:

```bash
python train.py --model HuggingFaceTB/SmolLM2-360M-Instruct \
  --dataset dataset.jsonl --output model --epochs 3 --batch-size 1
```

Training starts from the upstream 360M model and may produce different weights
because example order is shuffled. Use the release checkpoint when you need the
same weights as the reported test.

## Source files

| File | Purpose |
|---|---|
| [`brink.py`](brink.py) | CLI, Transformers loading, GPU checks, repair and CPU retry |
| [`chat.py`](chat.py) | Compatibility entry point for the earlier `python chat.py` command |
| [`train.py`](train.py) | CPU-only fine-tuning code and dataset validation |
| [`dataset.jsonl`](dataset.jsonl) | The 90 training examples |
| [`tests/test_brink.py`](tests/test_brink.py) | Dependency-light CLI and dataset validation tests |
| [`pyproject.toml`](pyproject.toml) | Install metadata and `brink` command |
| [`MODEL-LICENSE.md`](MODEL-LICENSE.md) | Upstream checkpoint attribution and license |
| [`MODEL-SHA256SUMS`](MODEL-SHA256SUMS) | Release checkpoint archive integrity hash |
| [`assets/brink-hybrid.svg`](assets/brink-hybrid.svg) | Inference/repair diagram used above |
| [`assets/reported-latency.svg`](assets/reported-latency.svg) | Caveated visual of the reported timing |

The Monika checkpoint files are `config.json`, `generation_config.json`,
`model.safetensors`, `tokenizer.json`, `tokenizer_config.json`,
`special_tokens_map.json`, `chat_template.jinja`, `merges.txt`, `vocab.json`,
`training_metadata.json`, and `LICENSE-APACHE-2.0.txt`; they are inside the
release archive, not Git.
`model/README.md` explains how to place them.

> **Model-name note:** this release checkpoint is Monika's 360M SmolLM2
> fine-tune. It is not Kod's separate `MonikaLLM` alias, which refers to
> `Qwen/Qwen3-8B-GGUF:Q4_K_M`. Brink's repair code uses Transformers model
> layers and does not load that GGUF file directly.

## Tests

```bash
python -m unittest discover -s tests -v
```

These tests do not download model weights or run CUDA inference.

## License

Brink source code is MIT-licensed; see [LICENSE](LICENSE). The fine-tuned
checkpoint is based on SmolLM2-360M-Instruct and retains its separate
Apache-2.0 model terms; see [MODEL-LICENSE.md](MODEL-LICENSE.md) and
[`LICENSE-APACHE-2.0.txt`](LICENSE-APACHE-2.0.txt).

## AI usage

GPT 6 Luna assisted with the development of Brink. The project's original idea
was inspired by Claude Sonnet 5.6.
