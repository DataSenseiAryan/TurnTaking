# AGENTS.md

## Cursor Cloud specific instructions

### Repository overview

This is a monorepo containing three AI/ML research projects for speech and language processing:

| Project | Path | Description |
|---|---|---|
| **Smart Turn** | `smart-turn/` | Audio-native turn detection model (main product). Whisper Tiny-based, ONNX inference. |
| **FocalCodec** | `focalcodec/` | Low-bitrate speech codec. Also used as an experimental encoder in Smart Turn. |
| **ShunyaSpeech** | `ShunyaSpeech/` | Generative speech foundation model (research, requires CUDA GPU). |

### Virtual environment

A shared Python 3.12 venv at `/workspace/venv` covers both Smart Turn and FocalCodec. Activate it with `source /workspace/venv/bin/activate`.

### Running services

**Smart Turn inference (CPU, no GPU needed):**
```bash
cd /workspace/smart-turn
python predict.py <path_to_wav>
```
The ONNX model must be present at `smart-turn/smart-turn-v3.1.onnx`. If missing, download the CPU model from HuggingFace (`pipecat-ai/smart-turn-v3`, file `smart-turn-v3.2-cpu.onnx`) and symlink it:
```bash
python -c "from huggingface_hub import hf_hub_download; p=hf_hub_download('pipecat-ai/smart-turn-v3','smart-turn-v3.2-cpu.onnx'); print(p)"
ln -sf <downloaded_path> smart-turn/smart-turn-v3.1.onnx
```

**FocalCodec demo (CPU, no GPU needed):**
```bash
cd /workspace/focalcodec
python demo.py audios/librispeech-dev-clean/251-118436-0003.wav --output-file /tmp/reconstruction.wav
```
On first run, the pretrained model is downloaded from HuggingFace via `torch.hub`.

**ShunyaSpeech** requires a CUDA GPU and is not runnable in CPU-only cloud environments.

### Linting

The `focalcodec/` subproject has a `.pre-commit-config.yaml` with `black` (24.3.0) and `isort` (5.13.2). Run lint checks with:
```bash
black --check <files>
isort --check-only <files>
```

### Testing

There are no automated test suites (no pytest, unittest, etc.). Validation is done by running inference scripts:
- `smart-turn/predict.py` for Smart Turn
- `focalcodec/demo.py` for FocalCodec

### Gotchas

- The ONNX model filename in `inference.py` is hardcoded to `smart-turn-v3.1.onnx`, but the HuggingFace repo only has `smart-turn-v3.2-cpu.onnx` and `smart-turn-v3.2-gpu.onnx`. Symlink the v3.2 CPU model to the expected filename.
- `onnxruntime-gpu` from `requirements.txt` will fail to install without CUDA. Use `onnxruntime` (CPU) instead in GPU-less environments.
- `torchcodec` is needed for training data loading but not for inference.
- The `smart-turn/requirements.txt` pins `torch==2.9.0` for GPU. For CPU-only, install from the PyTorch CPU index: `pip install torch==2.9.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cpu`.
