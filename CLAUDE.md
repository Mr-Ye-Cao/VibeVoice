# VibeVoice ASR Inference Guide

Complete guide for running VibeVoice ASR (Microsoft's 7B speech-to-text model) on this machine.
Written after a 2-hour setup session on 2026-02-01 to preserve all institutional knowledge.

## Hardware & Environment

| Component | Value |
|-----------|-------|
| GPU | NVIDIA GeForce RTX 5090 (32 GB VRAM, Blackwell) |
| NVIDIA Driver | 580.95.05 (CUDA capability 13.0) |
| OS | Ubuntu 24.04.3 LTS |
| Model | `microsoft/VibeVoice-ASR` — Qwen2.5-7B based, bfloat16, 8 safetensor shards (~18 GB) |
| Model cache | `/home/ye/.cache/huggingface/hub/models--microsoft--VibeVoice-ASR/snapshots/d0c9efdb8d614685062c04425d91e01b6f37d944` |

## Two Inference Modes

There are two working ways to run inference. Use whichever fits your needs.

---

## Mode 1: Direct Inference (conda `sam-audio`)

Simpler setup. Single-file Python script. No server needed. Good for one-off transcriptions.

**Performance**: ~67 tokens/sec, ~243 seconds for 26-min audio, ~20.5 GB VRAM.

### Prerequisites

The `sam-audio` conda env already has everything installed:

```
conda: sam-audio
Python: 3.11
PyTorch: 2.9.1+cu128
transformers: 4.57.3
accelerate, librosa, numba, scipy, pydub, soundfile, xformers
vibevoice: 1.0.0 (editable install from /home/ye/ml-experiments/VibeVoice)
```

VibeVoice is installed in editable mode. If you ever need to reinstall:
```bash
conda activate sam-audio
cd /home/ye/ml-experiments/VibeVoice
pip install -e .
```

### Running Direct Inference

**Basic usage** (prints to stdout, truncated at 50 segments):
```bash
conda activate sam-audio
cd /home/ye/ml-experiments/VibeVoice

python demo/vibevoice_asr_inference_from_file.py \
    --model_path microsoft/VibeVoice-ASR \
    --audio_files /path/to/audio.wav \
    --max_new_tokens 32768
```

**Saving full transcript to file** (use this Python snippet):
```python
import torch, json, time
from vibevoice.modular.modeling_vibevoice_asr import VibeVoiceASRForConditionalGeneration
from vibevoice.processor.vibevoice_asr_processor import VibeVoiceASRProcessor

model_path = "microsoft/VibeVoice-ASR"
audio_path = "/path/to/audio.wav"

processor = VibeVoiceASRProcessor.from_pretrained(
    model_path, language_model_pretrained_name="Qwen/Qwen2.5-7B"
)
model = VibeVoiceASRForConditionalGeneration.from_pretrained(
    model_path, dtype=torch.bfloat16, attn_implementation="sdpa", trust_remote_code=True
).to("cuda").eval()

inputs = processor(
    audio=[audio_path], sampling_rate=None,
    return_tensors="pt", padding=True, add_generation_prompt=True
)
inputs = {k: v.to("cuda") if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

with torch.no_grad():
    output_ids = model.generate(
        **inputs, max_new_tokens=32768,
        pad_token_id=processor.pad_id,
        eos_token_id=processor.tokenizer.eos_token_id,
        do_sample=False,
    )

generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
generated_text = processor.decode(generated_ids, skip_special_tokens=True)
segments = processor.post_process_transcription(generated_text)

# Save JSON
with open("transcript.json", "w") as f:
    json.dump(segments, f, indent=2, ensure_ascii=False)

# Save readable text
with open("transcript.txt", "w") as f:
    for seg in segments:
        f.write(f"[{seg.get('start_time','?')} - {seg.get('end_time','?')}] "
                f"Speaker {seg.get('speaker_id','?')}: {seg.get('text','')}\n")
```

### Audio Format Notes

- The model expects **24 kHz mono audio** internally. The processor handles resampling.
- Supported: WAV, MP3, FLAC, OGG, M4A (anything ffmpeg can decode).
- **Apple Voice Memos (.qta)**: Must be pre-converted. See Blocker #2 below.

Convert any audio to compatible WAV:
```bash
ffmpeg -i input.qta -map 0:0 -ac 1 -ar 16000 output.wav
```

### Attention Backend

PyTorch SDPA already uses flash attention kernels natively (`flash_sdp_enabled=True`).
The `flash-attn` pip package is **not needed** — it gives negligible improvement over SDPA.
The demo script defaults to `--attn_implementation auto` which selects SDPA on this setup.

---

## Mode 2: vLLM Server (Docker)

Higher throughput server mode with OpenAI-compatible API. Better for repeated/concurrent requests.

**Performance**: ~92 tokens/sec, ~174 seconds for 26-min audio. 37% faster than direct inference.

### Prerequisites

- Docker installed and running
- NVIDIA Container Toolkit installed (see Blocker #5 below if not installed)
- Docker image: `vllm/vllm-openai:latest` (already pulled)
- vLLM plugin compatibility patches applied (already done in `vllm_plugin/model.py` — see Blockers #6, #7)

### Starting the vLLM Server

```bash
MODEL_PATH="/root/.cache/huggingface/hub/models--microsoft--VibeVoice-ASR/snapshots/d0c9efdb8d614685062c04425d91e01b6f37d944"

docker run -d --gpus all --name vibevoice-vllm \
  --ipc=host -p 8000:8000 \
  -e VIBEVOICE_FFMPEG_MAX_CONCURRENCY=64 \
  -e PYTORCH_ALLOC_CONF=expandable_segments:True \
  -v /home/ye/ml-experiments/VibeVoice:/app \
  -v /home/ye/.cache/huggingface:/root/.cache/huggingface \
  -w /app --entrypoint bash \
  vllm/vllm-openai:latest \
  -c "pip install -e /app 2>&1 | tail -3 && \
      exec vllm serve $MODEL_PATH \
        --served-model-name vibevoice \
        --trust-remote-code \
        --dtype bfloat16 \
        --max-num-seqs 16 \
        --max-model-len 20000 \
        --max-num-batched-tokens 20000 \
        --gpu-memory-utilization 0.75 \
        --enforce-eager \
        --no-enable-prefix-caching \
        --enable-chunked-prefill \
        --chat-template-content-format openai \
        --tensor-parallel-size 1 \
        --allowed-local-media-path /app \
        --port 8000"
```

**Wait ~45 seconds** for the server to load the model and start. Monitor with:
```bash
docker logs -f vibevoice-vllm
```

Look for `Application startup complete.` to confirm the server is ready.

Verify:
```bash
curl -s http://localhost:8000/v1/models | python3 -m json.tool
```

### Critical vLLM Server Parameters

| Parameter | Value | Why |
|-----------|-------|-----|
| `gpu-memory-utilization` | **0.75** | Must leave ~8 GB free for audio encoder. 0.92 causes OOM on long audio. See Blocker #8. |
| `max-model-len` | **20000** | Reduced from 65536 to fit KV cache. 65536 needs 3.5 GB KV cache alone. |
| `max-num-batched-tokens` | **20000** | Must be <= max-model-len. |
| `max-num-seqs` | **16** | Reduced from 64 to save memory. |
| `enforce-eager` | yes | Disables CUDA graphs. Required for compatibility with custom audio encoder. |
| `no-enable-prefix-caching` | yes | Prefix caching not compatible with multimodal audio inputs. |

### Sending Requests to the Server

**Using the built-in test script**:
```bash
conda activate sam-audio
cd /home/ye/ml-experiments/VibeVoice
python vllm_plugin/tests/test_api.py /path/to/audio.mp3
```

**Using curl (base64-encoded audio)**:
```bash
AUDIO_B64=$(base64 -w0 audio.mp3)
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "vibevoice",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant that transcribes audio input into text output in JSON format."},
      {"role": "user", "content": [
        {"type": "audio_url", "audio_url": {"url": "data:audio/mpeg;base64,'$AUDIO_B64'"}},
        {"type": "text", "text": "This is a 60.00 seconds audio, please transcribe it with these keys: Start time, End time, Speaker ID, Content"}
      ]}
    ],
    "max_tokens": 8192,
    "temperature": 0.0,
    "stream": true
  }'
```

**Using Python requests**:
```python
import requests, json, base64

with open("audio.mp3", "rb") as f:
    audio_b64 = base64.b64encode(f.read()).decode()

response = requests.post("http://localhost:8000/v1/chat/completions", json={
    "model": "vibevoice",
    "messages": [
        {"role": "system", "content": "You are a helpful assistant that transcribes audio input into text output in JSON format."},
        {"role": "user", "content": [
            {"type": "audio_url", "audio_url": {"url": f"data:audio/mpeg;base64,{audio_b64}"}},
            {"type": "text", "text": "This is a 60.00 seconds audio, please transcribe it with these keys: Start time, End time, Speaker ID, Content"}
        ]}
    ],
    "max_tokens": 8192,
    "temperature": 0.0,
    "stream": False,
})

result = response.json()
print(result["choices"][0]["message"]["content"])
```

### Stopping the Server

```bash
docker stop vibevoice-vllm && docker rm vibevoice-vllm
```

### Restarting After Reboot

After a system reboot, Docker and the NVIDIA runtime should auto-start. Just re-run the `docker run` command above. The model is cached, so startup is fast (~45 seconds).

---

## Blockers Encountered & Resolutions

### Blocker #1: Unnecessary Conda Env Creation

**Problem**: Initially created a new `vibevoice` conda env and tried to install everything from scratch, including building `flash-attn` from source (requires CUDA toolkit, takes 30+ min to compile).

**Resolution**: The existing `sam-audio` conda env already had all necessary dependencies (PyTorch, transformers, accelerate, librosa, etc.). Just needed `pip install -e .` to install VibeVoice. Deleted the redundant `vibevoice` env.

**Lesson**: Always check existing conda envs first with `conda env list` and `conda run -n <env> pip list`.

### Blocker #2: Apple Voice Memos .qta Format

**Problem**: The input file `Serena-Datacurve-meet1.qta` is Apple QuickTime format with two audio streams. VibeVoice's audio loading (via ffprobe) returned two sample rates (`48000\n48000`), causing `invalid literal for int() with base 10` error. Soundfile also can't read .qta directly.

**Resolution**: Pre-convert with ffmpeg, explicitly selecting the first audio stream:
```bash
ffmpeg -i file.qta -map 0:0 -ac 1 -ar 16000 file.wav
```
Also created an MP3 version for smaller file size (12 MB vs 48 MB WAV):
```bash
ffmpeg -i file.wav -codec:a libmp3lame -qscale:a 2 file.mp3
```

**Lesson**: Always convert exotic audio formats to WAV or MP3 before feeding to VibeVoice.

### Blocker #3: Transcript Truncation (print_result caps at 50 segments)

**Problem**: The demo script's `print_result()` function only displays the first 50 segments and truncates raw text at 500 chars. For a 26-minute meeting with 152 segments, most of the transcript was hidden.

**Resolution**: Wrote a separate script using `processor.post_process_transcription()` to save the full transcript to JSON and TXT files. See the "Saving full transcript to file" Python snippet in Mode 1 above.

**Lesson**: The demo script is for quick verification only. For full transcripts, use the processor API directly and save to files.

### Blocker #4: flash-attn Not Needed

**Problem**: Suspected slow inference was due to missing `flash-attn` package. Attempted to build from source which required CUDA toolkit and 30+ min compilation.

**Resolution**: Profiling showed PyTorch SDPA (`attn_implementation="sdpa"`) already uses flash attention kernels natively:
```python
torch.backends.cuda.flash_sdp_enabled()  # True
```
The `flash-attn` pip package provides marginal improvement at best. SDPA is sufficient.

**Lesson**: Check `torch.backends.cuda.flash_sdp_enabled()` before trying to install flash-attn. On modern PyTorch (>=2.0) with CUDA, SDPA already includes flash attention.

### Blocker #5: Docker GPU Not Working (NVIDIA Container Toolkit Missing)

**Problem**: `docker run --gpus all` failed with:
```
docker: Error response from daemon: could not select device driver "" with capabilities: [[gpu]]
```

**Resolution**: Install NVIDIA Container Toolkit:
```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Verify: `docker run --gpus all --rm nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi`

**Lesson**: NVIDIA Container Toolkit is a one-time install. After a fresh Ubuntu install, always install it before trying Docker GPU workloads.

### Blocker #6: vLLM 0.15.0 — AudioMediaIO Import Error

**Problem**: The VibeVoice vLLM plugin (`vllm_plugin/model.py`) imported `AudioMediaIO` from `vllm.multimodal.audio`, but vLLM 0.15.0 moved it to `vllm.multimodal.utils`:
```
AttributeError: module 'vllm.multimodal.audio' has no attribute 'AudioMediaIO'
```

**Resolution**: Changed the import in `vllm_plugin/model.py` (line 75-96) to try both locations:
```python
import vllm.multimodal.utils as _vllm_utils_module
try:
    import vllm.multimodal.audio as _vllm_audio_module
    _OriginalAudioMediaIO = getattr(_vllm_audio_module, "AudioMediaIO", None)
except ImportError:
    _vllm_audio_module = None
    _OriginalAudioMediaIO = None

if _OriginalAudioMediaIO is None:
    _OriginalAudioMediaIO = _vllm_utils_module.AudioMediaIO
```

**Lesson**: vLLM's internal module layout changes between minor versions. Always use try/except imports for cross-version compatibility. This fix is already applied in the repo.

### Blocker #7: vLLM 0.15.0 — BaseDummyInputsBuilder Import Error

**Problem**: `BaseDummyInputsBuilder` and `ProcessorInputs` moved from `vllm.multimodal.profiling` to `vllm.multimodal.processing` in vLLM 0.15.0:
```
ModuleNotFoundError: No module named 'vllm.multimodal.profiling'
```

**Resolution**: Changed the import in `vllm_plugin/model.py` (line ~128) to try both locations:
```python
try:
    from vllm.multimodal.profiling import BaseDummyInputsBuilder, ProcessorInputs
except ImportError:
    from vllm.multimodal.processing import BaseDummyInputsBuilder, ProcessorInputs
```

**Lesson**: Same as Blocker #6. This fix is already applied in the repo.

### Blocker #8: vLLM OOM During Audio Encoding

**Problem**: With `gpu-memory-utilization=0.92`, vLLM pre-allocates almost all VRAM for KV cache, leaving only ~368 MB free. When the audio encoder processes long audio (26 min = 37.7M samples), it needs ~704 MB, causing:
```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 704.00 MiB.
```

**Resolution**: Reduced `gpu-memory-utilization` from 0.92 to **0.75** and `max-model-len` from 37000 to **20000**. This leaves ~8 GB free for the audio encoder to work with.

Memory breakdown at 0.75 utilization:
- Total VRAM: 32 GB
- vLLM allocation (0.75): 24 GB
- Model weights: ~18.2 GB
- KV cache: ~5.8 GB (enough for max_model_len=20000)
- Free for audio encoder: ~8 GB

**Lesson**: Multimodal models with custom encoders need extra GPU memory beyond what vLLM pre-allocates. Always leave headroom with a lower `gpu-memory-utilization` value. For this model, 0.75 is the sweet spot.

### Blocker #9: vLLM 0.14.1 embed_multimodal Returning Empty (Earlier Attempt)

**Problem**: Before switching to Docker with vLLM 0.15.0, we tried vLLM 0.14.1 in a conda env (`vibevoice-vllm`). The server started but inference failed with:
```
AssertionError: Expected number of multimodal embeddings to match number of input items: 1, but got len(mm_embeddings)=0
```
The audio was being loaded but the plugin's `embed_multimodal` was returning empty embeddings.

**Resolution**: Abandoned vLLM 0.14.1 in conda. Used Docker with vLLM 0.15.0 instead, which has a more robust multimodal pipeline. The compatibility fixes in Blockers #6 and #7 made the plugin work with 0.15.0.

**Lesson**: vLLM's multimodal support is evolving rapidly. Use the latest version (0.15.0+) for best compatibility. The Docker image (`vllm/vllm-openai:latest`) is the easiest way to get a working vLLM.

### Blocker #10: start_server.py Hangs on Model Download

**Problem**: The `vllm_plugin/scripts/start_server.py` script calls `huggingface_hub.snapshot_download()` which hangs for a long time even when the model is already cached, apparently doing hash verification on the 18 GB of safetensor files.

**Resolution**: Bypass `start_server.py` entirely. Use the cached model path directly in the `vllm serve` command:
```
/root/.cache/huggingface/hub/models--microsoft--VibeVoice-ASR/snapshots/d0c9efdb8d614685062c04425d91e01b6f37d944
```
The tokenizer files are already generated in this directory. No need to re-run `generate_tokenizer_files` if they exist.

**Lesson**: For faster startup, always point `vllm serve` directly at the cached model snapshot path instead of using the HuggingFace model ID.

---

## Output Format

VibeVoice ASR outputs structured JSON with speaker diarization:

```json
[
  {"Start": 0.0, "End": 3.25, "Speaker": 0, "Content": "Hello, how are you?"},
  {"Start": 3.5, "End": 7.41, "Speaker": 1, "Content": "I'm fine, thanks."},
  {"Start": 7.41, "End": 14.44, "Speaker": 0, "Content": "Let's get started."}
]
```

The direct inference mode returns parsed segments via `processor.post_process_transcription()` with keys: `start_time`, `end_time`, `speaker_id`, `text`.

The vLLM mode returns raw JSON text in the chat completion response that you parse with `json.loads()`.

---

## Model Architecture Quick Reference

- **Base**: Qwen2.5-7B (decoder-only LLM)
- **Audio encoder**: Dual VAE tokenizers (acoustic 64-dim + semantic 128-dim) with SpeechConnector projections
- **Audio tokenization rate**: 7.5 Hz (compress_ratio=3200, at 24 kHz sample rate)
- **Special tokens**: `<|AUDIO|>` (151665), `<|audio_bos|>` (151666), `<|audio_eos|>` (151667)
- **Speech tokens**: `<|object_ref_start|>` (speech_start), `<|box_start|>` (speech_pad), `<|object_ref_end|>` (speech_end)
- **Streaming**: Enabled by default for audio > 60 seconds, segmented encoding with cache

---

## File Layout

```
/home/ye/ml-experiments/VibeVoice/
  CLAUDE.md                              # This file
  pyproject.toml                         # Project deps + vLLM plugin entry point
  demo/
    vibevoice_asr_inference_from_file.py  # Direct inference script (Mode 1)
  vllm_plugin/
    __init__.py                          # Plugin registration (AutoConfig, AutoTokenizer, ModelRegistry)
    model.py                             # vLLM model wrapper (audio encoder, multimodal processor)
    inputs.py                            # Audio input mapper
    tests/
      test_api.py                        # vLLM API test script with streaming
    scripts/
      start_server.py                    # One-click server launcher (slow — use direct docker run instead)
    tools/
      generate_tokenizer_files.py        # Generates vocab.json, merges.txt, tokenizer.json, etc.
  vibevoice/
    modular/
      modeling_vibevoice_asr.py          # Core ASR model (VibeVoiceASRForConditionalGeneration)
      configuration_vibevoice.py         # VibeVoiceConfig
      modular_vibevoice_tokenizer.py     # Acoustic/Semantic VAE tokenizers
      modular_vibevoice_text_tokenizer.py # VibeVoiceASRTextTokenizerFast
    processor/
      vibevoice_asr_processor.py         # VibeVoiceASRProcessor (audio loading, prompt building)
      audio_utils.py                     # FFmpeg audio loading utilities
```

---

## Cleanup Notes

- The `vibevoice-vllm` conda env can be deleted — Docker is the working vLLM approach:
  ```bash
  conda env remove -n vibevoice-vllm
  ```
- The `vibevoice` conda env was already deleted during the session.
- Docker image `vllm/vllm-openai:latest` and `nvidia/cuda:12.8.0-base-ubuntu24.04` are cached on disk.
