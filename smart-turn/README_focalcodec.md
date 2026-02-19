# FocalCodec Turn-Taking Models

Experimental turn-taking models that replace the Whisper Tiny encoder with a FocalCodec (WavLM) encoder, and compare two classification head architectures:

- **Mamba variant** -- Mamba2 state space model blocks (O(n) sequence modeling)
- **Attention variant** -- Standard Transformer self-attention blocks (O(n^2) baseline)

Both share an identical frozen FocalCodec encoder, attention pooling layer, and linear classifier. Only the sequence backbone differs, enabling a clean comparison of inference latency and accuracy.

## Architecture

```
Audio (16kHz mono, up to 8s)
    |
    v
FocalCodec Encoder (WavLM, frozen)
    |
    v
Features (batch, 400, 1024)
    |
    +---> Mamba2 SSM x4 layers   (variant A)
    |         or
    +---> MultiHead Attention x4 (variant B)
    |
    v
Attention Pooling -> (batch, 1024)
    |
    v
Linear(1024, 1) -> Sigmoid -> Binary Prediction
    0 = Incomplete turn, 1 = Complete turn
```

### Differences from original Smart Turn v3

| | Smart Turn v3 | FocalCodec Mamba | FocalCodec Attention |
|---|---|---|---|
| Encoder | Whisper Tiny (384-dim) | FocalCodec WavLM (1024-dim) | FocalCodec WavLM (1024-dim) |
| Encoder trainable | Yes (fine-tuned) | No (frozen) | No (frozen) |
| Classification head | MLP (384->256->64->1) | Mamba2 x4 + Linear | MHA x4 + FFN + Linear |
| Input format | Mel spectrogram (80x800) | Raw waveform (128k samples) | Raw waveform (128k samples) |
| ONNX export | Full model in one file | Head only (encoder stays PyTorch) | Head only |
| Sequence complexity | O(n^2) attention in encoder | O(n) SSM | O(n^2) attention |

## Setup

### Prerequisites

- Python 3.10+
- CUDA GPU (required for Mamba2; attention variant works on CPU but is slow)
- The `focalcodec` repo must be cloned alongside this project (already present at `../focalcodec/`)

### Install dependencies

```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install base requirements
pip install -r requirements_focalcodec.txt

# Install FocalCodec from local repo
pip install -e ../focalcodec

# Install mamba_ssm (requires CUDA toolkit)
pip install mamba_ssm causal-conv1d
```

**Note on `mamba_ssm`:** This package compiles custom CUDA kernels during installation and requires a matching CUDA toolkit. If installation fails, ensure `nvcc --version` matches your PyTorch CUDA version. The attention variant works without `mamba_ssm`.

### Environment variables

```bash
# Required for training (Weights & Biases logging)
export WANDB_API_KEY="your-wandb-api-key"
```

## File structure

```
smart-turn/
    train_focalcodec_mamba.py      # Library module: models, training, export, benchmark
    train_focalcodec_local.py      # CLI entrypoint for training/benchmarking
    inference_focalcodec.py        # Importable inference module
    predict_focalcodec.py          # Single-file prediction CLI
    requirements_focalcodec.txt    # Dependencies
    README_focalcodec.md           # This file
```

## Training

All training uses `train_focalcodec_local.py` as the entrypoint, matching the original `train_local.py` interface.

### Train the Mamba2 SSM variant

```bash
python train_focalcodec_local.py --training-run-name focal-mamba-v1 --model mamba
```

### Train the Attention variant

```bash
python train_focalcodec_local.py --training-run-name focal-attn-v1 --model attention
```

### Training options

```bash
python train_focalcodec_local.py \
    --training-run-name focal-mamba-v1 \
    --model mamba \
    --output-dir ./output \
    --epochs 4 \
    --batch-size 64 \
    --lr 5e-5
```

### What happens during training

1. FocalCodec pretrained encoder is downloaded from HuggingFace (`lucadellalib/focalcodec_50hz`) and frozen
2. Datasets are downloaded from HuggingFace (`pipecat-ai/smart-turn-data-v3.2-train` and `test`)
3. Training runs with AdamW optimizer, cosine LR schedule, and BCEWithLogitsLoss
4. Evaluation runs every 500 steps on eval set and external test sets
5. Metrics are logged to Weights & Biases
6. Best checkpoint (by F1) and final checkpoint are saved to `./output/<run-name>/`
7. For the attention variant, an ONNX export is automatically generated at `./output/<run-name>/exports/head_fp32.onnx`

### Output directory structure

```
output/<run-name>/
    best.pt                     # Best checkpoint (by F1 score)
    final.pt                    # Final checkpoint after all epochs
    checkpoint-500.pt           # Periodic checkpoints
    checkpoint-1000.pt
    exports/
        head_fp32.onnx          # ONNX export (attention variant only)
```

### Checkpoint format

Checkpoints (`.pt` files) contain:
- `backbone_type` -- "mamba" or "attention"
- `config` -- Full training config dict
- `model_state_dict` -- Trainable head weights only (excludes frozen FocalCodec encoder to save space)
- `optimizer_state_dict` -- Optimizer state for resuming
- `scheduler_state_dict` -- LR scheduler state
- `global_step` -- Training step number
- `best_f1` -- Best F1 score seen so far

The frozen FocalCodec encoder is re-downloaded from HuggingFace when loading a checkpoint.

## Inference

### Single file prediction

```bash
# Using a trained checkpoint
python predict_focalcodec.py path/to/audio.wav --checkpoint ./output/focal-mamba-v1/best.pt

# Output:
# Prediction: Complete
# Probability of complete: 0.8732
```

Supported audio formats: WAV, MP3, FLAC, OGG (anything librosa can read). Audio is automatically resampled to 16kHz mono.

### As a Python module

```python
import inference_focalcodec

# Set the checkpoint path (do this once before first prediction)
inference_focalcodec.CHECKPOINT_PATH = "./output/focal-mamba-v1/best.pt"

# Predict on a numpy array (16kHz mono float32)
import numpy as np
audio = np.random.randn(16000 * 5).astype(np.float32)  # 5 seconds

result = inference_focalcodec.predict_endpoint(audio)
print(result["prediction"])   # 0 (incomplete) or 1 (complete)
print(result["probability"])  # float between 0 and 1
```

### Batch inference in Python

```python
from train_focalcodec_mamba import FocalCodecInference

engine = FocalCodecInference("./output/focal-mamba-v1/best.pt", device="cuda")

# Single prediction
result = engine.predict(audio_array)

# Batch prediction
results = engine.predict_batch([audio1, audio2, audio3])
```

### ONNX inference (attention variant only)

The attention variant head can be exported to ONNX. At inference time, the FocalCodec encoder still runs in PyTorch and the head runs via ONNX Runtime:

```python
from train_focalcodec_mamba import FocalCodecONNXInference

engine = FocalCodecONNXInference(
    onnx_path="./output/focal-attn-v1/exports/head_fp32.onnx",
    device="cuda",
)

result = engine.predict(audio_array)
```

**Why can't Mamba be exported to ONNX?** Mamba2 uses custom Triton/CUDA kernels for its selective scan operations. These are not traceable by `torch.onnx.export`. The Mamba variant uses PyTorch inference only.

## Benchmarking

### Latency benchmark (both variants, no training needed)

Compares inference latency of Mamba vs Attention using randomly initialized models. Useful for measuring the raw speed difference before committing to a training run.

```bash
python train_focalcodec_local.py --latency-benchmark
```

This measures:
- **Head-only latency** -- Just the classification backbone (excludes encoder). Isolates SSM vs Attention.
- **End-to-end latency** -- Full pipeline including FocalCodec encoder.
- Reports mean, median, P95, P99 latency and throughput for each variant.
- Prints a comparison showing Mamba's speedup factor over Attention.

### Accuracy + latency benchmark (from a trained checkpoint)

Runs the full test dataset through a trained model and generates a markdown report with accuracy, per-language breakdown, and latency measurements.

```bash
# Benchmark a single checkpoint
python train_focalcodec_local.py --benchmark ./output/focal-mamba-v1/best.pt

# Benchmark all checkpoints in a directory
python train_focalcodec_local.py --benchmark ./output/focal-mamba-v1/
```

The markdown report is saved to `<checkpoint_dir>/benchmarks/<model_name>.md` and contains:
- Overall accuracy, precision, recall, F1
- Per-language accuracy breakdown
- Head-only and end-to-end latency (mean, P50, P95, P99)
- Throughput in samples/sec

### ONNX export

```bash
# Export attention variant head to ONNX
python train_focalcodec_local.py --export ./output/focal-attn-v1/best.pt
```

Output: `./output/focal-attn-v1/best_head.onnx`

This exports only the classification head (backbone + pooling + classifier). The FocalCodec encoder is not included in the ONNX file -- it must still run in PyTorch at inference time.

## Recommended workflow

```bash
# 1. Train both variants
python train_focalcodec_local.py --training-run-name focal-mamba-v1 --model mamba
python train_focalcodec_local.py --training-run-name focal-attn-v1 --model attention

# 2. Benchmark both
python train_focalcodec_local.py --benchmark ./output/focal-mamba-v1/best.pt
python train_focalcodec_local.py --benchmark ./output/focal-attn-v1/best.pt

# 3. Compare the markdown reports
cat ./output/focal-mamba-v1/benchmarks/best.md
cat ./output/focal-attn-v1/benchmarks/best.md

# 4. Quick latency comparison (no training needed)
python train_focalcodec_local.py --latency-benchmark

# 5. Run inference on audio files
python predict_focalcodec.py test_audio.wav --checkpoint ./output/focal-mamba-v1/best.pt
```

## Configuration

Default training configuration is defined in `train_focalcodec_mamba.py` in the `CONFIG` dict. Key parameters:

- `focalcodec_config`: `"lucadellalib/focalcodec_50hz"` -- Pretrained FocalCodec model
- `sample_rate`: 16000
- `max_audio_seconds`: 8
- `hidden_dim`: 1024
- `num_backbone_layers`: 4
- `mamba_d_state`: 64, `mamba_d_conv`: 4, `mamba_expand`: 2, `mamba_headdim`: 64
- `attn_num_heads`: 8, `attn_ffn_mult`: 2
- `learning_rate`: 5e-5
- `num_epochs`: 4
- `train_batch_size`: 64
- `warmup_ratio`: 0.2

Datasets:
- Training: `pipecat-ai/smart-turn-data-v3.2-train`
- Test: `pipecat-ai/smart-turn-data-v3.2-test`
