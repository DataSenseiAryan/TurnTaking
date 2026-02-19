"""
Turn-taking model using FocalCodec encoder with two classification head variants:
  - Variant A: Mamba2 SSM blocks (O(n) sequence modeling)
  - Variant B: Transformer self-attention blocks (O(n^2) baseline)

Both share a frozen FocalCodec WavLM encoder, attention pooling, and linear classifier.
This enables direct comparison of inference latency and accuracy.

This is a library module.  Use train_focalcodec_local.py or train_focalcodec_modal.py
as entrypoints, matching the original smart-turn project layout.
"""

import json
import logging
import math
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
log = logging.getLogger("focalcodec_turn")
if not log.handlers:
    log.setLevel(logging.INFO)
    _fmt = logging.Formatter("%(asctime)s - %(name)s \t| %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    _ch = logging.StreamHandler()
    _ch.setLevel(logging.INFO)
    _ch.setFormatter(_fmt)
    log.addHandler(_ch)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CONFIG = {
    "focalcodec_config": "lucadellalib/focalcodec_50hz",
    "sample_rate": 16_000,
    "max_audio_seconds": 8,

    "datasets_training": ["pipecat-ai/smart-turn-data-v3.2-train"],
    "datasets_test": ["pipecat-ai/smart-turn-data-v3.2-test"],

    "hidden_dim": 1024,
    "num_backbone_layers": 4,

    # Mamba2 SSM params (matches ShunyaSpeech)
    "mamba_d_state": 64,
    "mamba_d_conv": 4,
    "mamba_expand": 2,
    "mamba_headdim": 64,

    # Attention params
    "attn_num_heads": 8,
    "attn_ffn_mult": 2,
    "attn_dropout": 0.1,

    "learning_rate": 5e-5,
    "num_epochs": 4,
    "train_batch_size": 64,
    "eval_batch_size": 64,
    "warmup_ratio": 0.2,
    "weight_decay": 0.01,

    "eval_steps": 500,
    "save_steps": 500,
    "logging_steps": 100,
    "gradient_clip_norm": 1.0,
    "num_workers": 4,
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def count_parameters(model: nn.Module, only_trainable: bool = True) -> int:
    if only_trainable:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def truncate_or_pad_audio(audio_array: np.ndarray, n_seconds: int = 8, sample_rate: int = 16_000) -> np.ndarray:
    max_samples = n_seconds * sample_rate
    if len(audio_array) > max_samples:
        return audio_array[-max_samples:]
    elif len(audio_array) < max_samples:
        padding = max_samples - len(audio_array)
        return np.pad(audio_array, (padding, 0), mode="constant", constant_values=0)
    return audio_array

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class MambaBlock(nn.Module):
    """Single Mamba2 SSM block with pre-norm and residual."""

    def __init__(self, d_model: int, d_state: int = 64, d_conv: int = 4,
                 expand: int = 2, headdim: int = 64):
        super().__init__()
        from mamba_ssm import Mamba2
        from mamba_ssm.ops.triton.layer_norm import RMSNorm
        self.norm = RMSNorm(d_model)
        self.mamba = Mamba2(
            d_model=d_model, d_state=d_state, d_conv=d_conv,
            expand=expand, headdim=headdim,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mamba(self.norm(x))


class AttentionBlock(nn.Module):
    """Standard Transformer block with MHA + FFN, pre-norm, and residuals."""

    def __init__(self, d_model: int, num_heads: int = 8, ffn_mult: int = 2,
                 dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ffn_mult, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(x)
        x = x + self.attn(normed, normed, normed, need_weights=False)[0]
        x = x + self.ffn(self.norm2(x))
        return x


class FocalCodecTurnModel(nn.Module):
    """
    Turn-taking classifier built on a frozen FocalCodec encoder.

    Args:
        codec: Pre-loaded FocalCodec instance (will be frozen).
        backbone_type: "mamba" or "attention".
        cfg: Config dict.
    """

    def __init__(self, codec, backbone_type: str, cfg: dict):
        super().__init__()
        self.backbone_type = backbone_type
        hidden = cfg["hidden_dim"]
        n_layers = cfg["num_backbone_layers"]

        # Frozen encoder
        self.codec = codec
        self.codec.eval()
        for p in self.codec.parameters():
            p.requires_grad_(False)

        # Sequence backbone
        if backbone_type == "mamba":
            self.backbone = nn.ModuleList([
                MambaBlock(
                    d_model=hidden,
                    d_state=cfg["mamba_d_state"],
                    d_conv=cfg["mamba_d_conv"],
                    expand=cfg["mamba_expand"],
                    headdim=cfg["mamba_headdim"],
                ) for _ in range(n_layers)
            ])
        elif backbone_type == "attention":
            self.backbone = nn.ModuleList([
                AttentionBlock(
                    d_model=hidden,
                    num_heads=cfg["attn_num_heads"],
                    ffn_mult=cfg["attn_ffn_mult"],
                    dropout=cfg["attn_dropout"],
                ) for _ in range(n_layers)
            ])
        else:
            raise ValueError(f"Unknown backbone_type: {backbone_type}")

        self.final_norm = nn.LayerNorm(hidden)

        # Attention pooling (learned weighted sum over sequence)
        self.pool_attention = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
        )

        self.classifier = nn.Linear(hidden, 1)

        self._init_weights()

    def _init_weights(self):
        for module in [self.pool_attention, self.classifier]:
            for m in module.modules() if isinstance(module, nn.Sequential) else [module]:
                if isinstance(m, nn.Linear):
                    m.weight.data.normal_(mean=0.0, std=0.1)
                    if m.bias is not None:
                        m.bias.data.zero_()

    @torch.no_grad()
    def extract_features(self, waveform: torch.Tensor) -> torch.Tensor:
        """Run frozen FocalCodec encoder. waveform: (B, T)."""
        return self.codec.sig_to_feats(waveform)  # (B, seq, 1024)

    def forward_head(self, feats: torch.Tensor) -> torch.Tensor:
        """Classification head only (for latency benchmarking). feats: (B, seq, D)."""
        x = feats
        for block in self.backbone:
            x = block(x)
        x = self.final_norm(x)
        attn_w = F.softmax(self.pool_attention(x), dim=1)
        pooled = torch.sum(x * attn_w, dim=1)
        return self.classifier(pooled)  # (B, 1)

    def forward(self, waveform: torch.Tensor, labels: Optional[torch.Tensor] = None):
        feats = self.extract_features(waveform)
        logits = self.forward_head(feats)

        if labels is not None:
            pos_count = (labels == 1).sum().float()
            neg_count = (labels == 0).sum().float()
            pos_weight = (neg_count / pos_count).clamp(min=0.1, max=10.0)
            loss = F.binary_cross_entropy_with_logits(
                logits.view(-1), labels.float().view(-1),
                pos_weight=pos_weight,
            )
            return {"loss": loss, "logits": torch.sigmoid(logits.detach())}

        return {"logits": torch.sigmoid(logits)}


class HeadOnlyWrapper(nn.Module):
    """Thin wrapper that only contains the trainable head (no codec).
    Useful for ONNX export where the encoder runs separately."""

    def __init__(self, full_model: FocalCodecTurnModel):
        super().__init__()
        self.backbone = full_model.backbone
        self.final_norm = full_model.final_norm
        self.pool_attention = full_model.pool_attention
        self.classifier = full_model.classifier

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        x = feats
        for block in self.backbone:
            x = block(x)
        x = self.final_norm(x)
        attn_w = F.softmax(self.pool_attention(x), dim=1)
        pooled = torch.sum(x * attn_w, dim=1)
        logits = self.classifier(pooled)
        return torch.sigmoid(logits)

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class TurnTakingDataset(Dataset):
    """Wraps a HuggingFace dataset, returns raw waveform tensors."""

    def __init__(self, hf_dataset, max_seconds: int = 8, sample_rate: int = 16_000):
        self.dataset = hf_dataset
        self.max_seconds = max_seconds
        self.sample_rate = sample_rate

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        audio = np.array(sample["audio"]["array"], dtype=np.float32)
        audio = truncate_or_pad_audio(audio, self.max_seconds, self.sample_rate)
        label = 1 if sample["endpoint_bool"] else 0
        return {
            "waveform": torch.from_numpy(audio),
            "labels": torch.tensor(label, dtype=torch.long),
            "language": sample.get("language", "eng"),
            "dataset": sample.get("dataset", "unknown"),
        }


def collate_fn(batch: List[dict]) -> dict:
    waveforms = torch.stack([b["waveform"] for b in batch])
    labels = torch.stack([b["labels"] for b in batch])
    return {
        "waveform": waveforms,
        "labels": labels,
        "language": [b["language"] for b in batch],
        "dataset": [b["dataset"] for b in batch],
    }


def prepare_datasets(cfg: dict):
    try:
        import torchcodec  # noqa: F401
    except ImportError:
        raise RuntimeError("Missing required dependency 'torchcodec'")

    from datasets import load_dataset, concatenate_datasets, load_from_disk

    def load_ds(path):
        if path.startswith("/"):
            return load_from_disk(path)["train"]
        return load_dataset(path)["train"]

    sr = cfg["sample_rate"]
    max_s = cfg["max_audio_seconds"]

    train_splits, eval_splits, test_splits = [], [], {}

    for path in cfg["datasets_training"]:
        name = path.split("/")[-1]
        log.info(f"Loading training dataset '{name}'...")
        ds = load_ds(path)
        split = ds.train_test_split(test_size=0.1, seed=42)
        train_splits.append(split["train"])
        eval_splits.append(split["test"])

    merged_train = concatenate_datasets(train_splits).shuffle(seed=42)
    merged_eval = concatenate_datasets(eval_splits)

    for path in cfg["datasets_test"]:
        name = path.split("/")[-1]
        log.info(f"Loading test dataset '{name}'...")
        test_splits[name] = load_ds(path)

    merged_test = concatenate_datasets(list(test_splits.values())).shuffle(seed=42)

    wrap = lambda ds: TurnTakingDataset(ds, max_s, sr)  # noqa: E731

    return {
        "training": wrap(merged_train),
        "eval": wrap(merged_eval),
        "test": {k: wrap(v) for k, v in test_splits.items()},
        "test_merged": wrap(merged_test),
    }

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(probs: np.ndarray, labels: np.ndarray) -> dict:
    preds = (probs > 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
    }

# ---------------------------------------------------------------------------
# Cosine LR with warmup
# ---------------------------------------------------------------------------

def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model: FocalCodecTurnModel, dataloader: DataLoader, device: torch.device,
             desc: str = "eval") -> Tuple[dict, np.ndarray, np.ndarray]:
    model.eval()
    all_probs, all_labels = [], []
    total_loss = 0.0
    n_batches = 0

    for batch in dataloader:
        waveform = batch["waveform"].to(device)
        labels = batch["labels"].to(device)
        out = model(waveform, labels=labels)
        total_loss += out["loss"].item()
        n_batches += 1
        all_probs.append(out["logits"].squeeze(-1).cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)
    metrics = compute_metrics(all_probs, all_labels)
    metrics["loss"] = total_loss / max(n_batches, 1)
    log.info(f"[{desc}] loss={metrics['loss']:.4f}  acc={metrics['accuracy']:.4f}  "
             f"prec={metrics['precision']:.4f}  rec={metrics['recall']:.4f}  f1={metrics['f1']:.4f}")
    return metrics, all_probs, all_labels


def evaluate_by_category(dataset: TurnTakingDataset, probs: np.ndarray, labels: np.ndarray,
                         column: str, wandb_prefix: str, global_step: int):
    """Compute and log per-category (e.g. language) metrics."""
    import wandb

    underlying = dataset.dataset
    if not (hasattr(underlying, "column_names") and column in underlying.column_names):
        return

    categories = underlying[column]
    cat_data: Dict[str, dict] = {}
    for i, cat in enumerate(categories):
        key = str(cat).lower() if cat is not None else "unknown"
        if key not in cat_data:
            cat_data[key] = {"probs": [], "labels": []}
        cat_data[key]["probs"].append(probs[i])
        cat_data[key]["labels"].append(labels[i])

    accs = {}
    for cat, data in cat_data.items():
        if len(data["labels"]) == 0:
            continue
        m = compute_metrics(np.array(data["probs"]), np.array(data["labels"]))
        accs[cat] = m["accuracy"]
        wandb.log({
            f"exttest/{wandb_prefix}_{cat}_accuracy": m["accuracy"],
            f"exttest/{wandb_prefix}_{cat}_f1": m["f1"],
            f"exttest/{wandb_prefix}_{cat}_samples": len(data["labels"]),
            "train/global_step": global_step,
        })

    if accs:
        wandb.log({
            f"exttest/{wandb_prefix}_mean_accuracy": np.mean(list(accs.values())),
            f"exttest/{wandb_prefix}_min_accuracy": min(accs.values()),
            "train/global_step": global_step,
        })

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def load_focalcodec(cfg: dict, device: torch.device):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "focalcodec"))
    from focalcodec import FocalCodec

    log.info(f"Loading FocalCodec from '{cfg['focalcodec_config']}'...")
    codec = FocalCodec.from_pretrained(cfg["focalcodec_config"])
    codec.eval().requires_grad_(False)
    codec.to(device)
    log.info("FocalCodec loaded and frozen.")
    return codec


def do_training_run(run_name: str, backbone_type: str, output_dir: str = "./output"):
    import wandb

    device = get_device()
    log.info(f"Device: {device}")
    log.info(f"Backbone: {backbone_type}")

    wandb_api_key = os.environ.get("WANDB_API_KEY")
    if not wandb_api_key:
        raise ValueError("WANDB_API_KEY environment variable not set")

    wandb.init(
        project="focalcodec-turn-taking",
        name=run_name,
        config={**CONFIG, "backbone_type": backbone_type},
    )

    codec = load_focalcodec(CONFIG, device)
    model = FocalCodecTurnModel(codec, backbone_type, CONFIG).to(device)

    trainable = count_parameters(model, only_trainable=True)
    total = count_parameters(model, only_trainable=False)
    log.info(f"Parameters - trainable: {trainable:,}  total: {total:,}")
    wandb.log({"model/trainable_params": trainable, "model/total_params": total})

    datasets = prepare_datasets(CONFIG)

    train_loader = DataLoader(
        datasets["training"], batch_size=CONFIG["train_batch_size"], shuffle=True,
        num_workers=CONFIG["num_workers"], pin_memory=True, collate_fn=collate_fn,
        prefetch_factor=4, drop_last=True,
    )
    eval_loader = DataLoader(
        datasets["eval"], batch_size=CONFIG["eval_batch_size"], shuffle=False,
        num_workers=CONFIG["num_workers"], pin_memory=True, collate_fn=collate_fn,
    )
    test_loaders = {
        name: DataLoader(
            ds, batch_size=CONFIG["eval_batch_size"], shuffle=False,
            num_workers=CONFIG["num_workers"], pin_memory=True, collate_fn=collate_fn,
        )
        for name, ds in datasets["test"].items()
    }

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"],
    )

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * CONFIG["num_epochs"]
    warmup_steps = int(total_steps * CONFIG["warmup_ratio"])
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    log.info(f"Steps/epoch: {steps_per_epoch}  total_steps: {total_steps}  warmup: {warmup_steps}")

    run_output = os.path.join(output_dir, run_name)
    os.makedirs(run_output, exist_ok=True)

    global_step = 0
    best_f1 = 0.0
    start_time = datetime.now()

    for epoch in range(CONFIG["num_epochs"]):
        model.train()
        epoch_loss = 0.0
        log.info(f"=== Epoch {epoch + 1}/{CONFIG['num_epochs']} ===")

        for batch_idx, batch in enumerate(train_loader):
            waveform = batch["waveform"].to(device)
            labels = batch["labels"].to(device)

            out = model(waveform, labels=labels)
            loss = out["loss"]

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                filter(lambda p: p.requires_grad, model.parameters()),
                CONFIG["gradient_clip_norm"],
            )
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            global_step += 1

            if global_step % CONFIG["logging_steps"] == 0:
                elapsed = (datetime.now() - start_time).total_seconds()
                eta_min = (elapsed / global_step) * (total_steps - global_step) / 60
                lr = scheduler.get_last_lr()[0]
                log.info(
                    f"step {global_step}/{total_steps}  loss={loss.item():.4f}  "
                    f"lr={lr:.2e}  ETA={eta_min:.1f}min"
                )
                wandb.log({
                    "train/loss": loss.item(),
                    "train/lr": lr,
                    "train/global_step": global_step,
                })

            if global_step % CONFIG["eval_steps"] == 0:
                metrics, _, _ = evaluate(model, eval_loader, device, desc="eval")
                wandb.log({f"eval/{k}": v for k, v in metrics.items()} | {"train/global_step": global_step})

                for ds_name, loader in test_loaders.items():
                    test_m, test_probs, test_labels = evaluate(model, loader, device, desc=f"test/{ds_name}")
                    wandb.log({f"exttest/{ds_name}_{k}": v for k, v in test_m.items()} | {"train/global_step": global_step})

                    evaluate_by_category(
                        datasets["test"][ds_name], test_probs, test_labels,
                        "language", f"{ds_name}_lang", global_step,
                    )

                if metrics["f1"] > best_f1:
                    best_f1 = metrics["f1"]
                    best_path = os.path.join(run_output, "best.pt")
                    save_checkpoint(model, optimizer, scheduler, global_step, best_f1, best_path)
                    log.info(f"New best F1={best_f1:.4f} — saved to {best_path}")

                model.train()

            if global_step % CONFIG["save_steps"] == 0:
                ckpt_path = os.path.join(run_output, f"checkpoint-{global_step}.pt")
                save_checkpoint(model, optimizer, scheduler, global_step, best_f1, ckpt_path)

        avg_epoch_loss = epoch_loss / max(batch_idx + 1, 1)
        log.info(f"Epoch {epoch + 1} avg loss: {avg_epoch_loss:.4f}")

    # Final evaluation
    log.info("--- Final evaluation ---")
    final_metrics, _, _ = evaluate(model, eval_loader, device, desc="final/eval")
    wandb.log({f"final/eval_{k}": v for k, v in final_metrics.items()})

    for ds_name, loader in test_loaders.items():
        test_m, _, _ = evaluate(model, loader, device, desc=f"final/test/{ds_name}")
        wandb.log({f"final/test_{ds_name}_{k}": v for k, v in test_m.items()})

    final_path = os.path.join(run_output, "final.pt")
    save_checkpoint(model, optimizer, scheduler, global_step, best_f1, final_path)

    # ONNX export (attention variant only)
    if backbone_type == "attention":
        onnx_dir = os.path.join(run_output, "exports")
        os.makedirs(onnx_dir, exist_ok=True)
        onnx_path = os.path.join(onnx_dir, "head_fp32.onnx")
        export_to_onnx(model, onnx_path)
    else:
        log.info("Skipping ONNX export for Mamba variant (custom CUDA kernels not exportable).")

    total_min = (datetime.now() - start_time).total_seconds() / 60
    log.info(f"Training finished in {total_min:.1f} minutes. Best F1={best_f1:.4f}")

    wandb.finish()
    return final_path


def save_checkpoint(model, optimizer, scheduler, global_step, best_f1, path):
    state = {
        "backbone_type": model.backbone_type,
        "config": CONFIG,
        "global_step": global_step,
        "best_f1": best_f1,
        "model_state_dict": {
            k: v for k, v in model.state_dict().items() if not k.startswith("codec.")
        },
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
    }
    torch.save(state, path)
    log.info(f"Checkpoint saved: {path}")


def load_checkpoint(path: str, device: torch.device) -> FocalCodecTurnModel:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    backbone_type = ckpt["backbone_type"]

    codec = load_focalcodec(cfg, device)
    model = FocalCodecTurnModel(codec, backbone_type, cfg).to(device)

    head_state = ckpt["model_state_dict"]
    missing, unexpected = model.load_state_dict(head_state, strict=False)
    codec_missing = [k for k in missing if k.startswith("codec.")]
    real_missing = [k for k in missing if not k.startswith("codec.")]
    if real_missing:
        log.warning(f"Missing non-codec keys: {real_missing}")
    if unexpected:
        log.warning(f"Unexpected keys: {unexpected}")

    log.info(f"Loaded checkpoint: step={ckpt['global_step']}  best_f1={ckpt['best_f1']:.4f}")
    return model

# ---------------------------------------------------------------------------
# Latency benchmark
# ---------------------------------------------------------------------------

def run_benchmark(device_str: str = "cuda", num_runs: int = 500, batch_size: int = 1):
    device = torch.device(device_str)
    log.info(f"=== Latency Benchmark on {device} ===")
    log.info(f"Runs: {num_runs}  Batch size: {batch_size}")

    codec = load_focalcodec(CONFIG, device)

    max_samples = CONFIG["max_audio_seconds"] * CONFIG["sample_rate"]
    dummy_waveform = torch.randn(batch_size, max_samples, device=device)

    with torch.no_grad():
        dummy_feats = codec.sig_to_feats(dummy_waveform)
    feat_shape = dummy_feats.shape
    log.info(f"Feature shape for {CONFIG['max_audio_seconds']}s audio: {feat_shape}")

    results = {}

    for backbone_type in ["mamba", "attention"]:
        log.info(f"\n--- {backbone_type.upper()} variant ---")
        try:
            model = FocalCodecTurnModel(codec, backbone_type, CONFIG).to(device)
        except Exception as e:
            log.warning(f"Cannot create {backbone_type} model: {e}")
            continue

        model.eval()

        trainable = count_parameters(model, only_trainable=True)
        log.info(f"Trainable parameters: {trainable:,}")

        # Warmup
        with torch.no_grad():
            for _ in range(10):
                model.forward_head(dummy_feats)

        if device.type == "cuda":
            torch.cuda.synchronize()

        # Benchmark: head only
        head_times = []
        with torch.no_grad():
            for _ in range(num_runs):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                model.forward_head(dummy_feats)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                head_times.append((time.perf_counter() - t0) * 1000)

        # Benchmark: end-to-end (encoder + head)
        e2e_times = []
        with torch.no_grad():
            for _ in range(num_runs):
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                model(dummy_waveform)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                e2e_times.append((time.perf_counter() - t0) * 1000)

        head_arr = np.array(head_times)
        e2e_arr = np.array(e2e_times)

        results[backbone_type] = {
            "trainable_params": trainable,
            "head_mean_ms": float(np.mean(head_arr)),
            "head_median_ms": float(np.median(head_arr)),
            "head_p95_ms": float(np.percentile(head_arr, 95)),
            "head_p99_ms": float(np.percentile(head_arr, 99)),
            "e2e_mean_ms": float(np.mean(e2e_arr)),
            "e2e_median_ms": float(np.median(e2e_arr)),
            "e2e_p95_ms": float(np.percentile(e2e_arr, 95)),
            "e2e_p99_ms": float(np.percentile(e2e_arr, 99)),
            "throughput_samples_per_sec": float(batch_size / (np.mean(e2e_arr) / 1000)),
        }

        r = results[backbone_type]
        log.info(f"  Head-only  — mean: {r['head_mean_ms']:.2f}ms  median: {r['head_median_ms']:.2f}ms  "
                 f"p95: {r['head_p95_ms']:.2f}ms  p99: {r['head_p99_ms']:.2f}ms")
        log.info(f"  End-to-end — mean: {r['e2e_mean_ms']:.2f}ms  median: {r['e2e_median_ms']:.2f}ms  "
                 f"p95: {r['e2e_p95_ms']:.2f}ms  p99: {r['e2e_p99_ms']:.2f}ms")
        log.info(f"  Throughput: {r['throughput_samples_per_sec']:.1f} samples/sec")

    # Comparison
    if "mamba" in results and "attention" in results:
        m, a = results["mamba"], results["attention"]
        log.info("\n=== COMPARISON ===")
        log.info(f"  Params  — Mamba: {m['trainable_params']:,}  Attention: {a['trainable_params']:,}")

        head_speedup = a["head_mean_ms"] / m["head_mean_ms"]
        e2e_speedup = a["e2e_mean_ms"] / m["e2e_mean_ms"]
        log.info(f"  Head speedup (Mamba vs Attn): {head_speedup:.2f}x")
        log.info(f"  E2E  speedup (Mamba vs Attn): {e2e_speedup:.2f}x")
        log.info(f"  Head latency reduction: {a['head_mean_ms'] - m['head_mean_ms']:.2f}ms "
                 f"({(1 - m['head_mean_ms']/a['head_mean_ms'])*100:.1f}%)")

    log.info(f"\nFull results:\n{json.dumps(results, indent=2)}")
    return results

# ---------------------------------------------------------------------------
# ONNX Export
# ---------------------------------------------------------------------------

def export_to_onnx(model: FocalCodecTurnModel, output_path: str, opset_version: int = 18):
    """Export the classification head to ONNX.

    The FocalCodec encoder runs in PyTorch; only the head is exported.
    NOTE: Mamba2 uses custom Triton/CUDA kernels that cannot be traced by
    torch.onnx.export.  This function only works for the 'attention' variant.
    """
    import onnx
    import onnxruntime as ort

    if model.backbone_type == "mamba":
        log.warning("Mamba2 uses custom CUDA kernels — ONNX export is not supported. "
                     "Use PyTorch inference instead.")
        return None

    log.info("Exporting attention head to ONNX...")
    head = HeadOnlyWrapper(model).eval().cpu()

    seq_len = CONFIG["max_audio_seconds"] * CONFIG["sample_rate"] // 320  # WavLM downsample factor
    hidden = CONFIG["hidden_dim"]
    dummy_b1 = torch.randn(1, seq_len, hidden)
    dummy_b2 = torch.randn(2, seq_len, hidden)

    with torch.no_grad():
        out1 = head(dummy_b1)
        out2 = head(dummy_b2)
        assert out1.shape == (1, 1), f"Expected (1,1), got {out1.shape}"
        assert out2.shape == (2, 1), f"Expected (2,1), got {out2.shape}"

    torch.onnx.export(
        head,
        (dummy_b2,),
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["features"],
        output_names=["probability"],
        dynamic_axes={
            "features": {0: "batch_size"},
            "probability": {0: "batch_size"},
        },
        verbose=False,
    )

    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)

    session = ort.InferenceSession(output_path)
    np_out1 = session.run(None, {"features": dummy_b1.numpy()})[0]
    np_out2 = session.run(None, {"features": dummy_b2.numpy()})[0]
    assert np_out1.shape == (1, 1), f"ONNX verification failed: expected (1,1), got {np_out1.shape}"
    assert np_out2.shape == (2, 1), f"ONNX verification failed: expected (2,1), got {np_out2.shape}"

    log.info(f"ONNX model exported and verified: {output_path}")
    return output_path


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

class FocalCodecInference:
    """PyTorch inference for both Mamba and Attention variants."""

    def __init__(self, checkpoint_path: str, device: Optional[str] = None):
        self.device = torch.device(device) if device else get_device()
        self.model = load_checkpoint(checkpoint_path, self.device)
        self.model.eval()
        self.sample_rate = CONFIG["sample_rate"]
        self.max_seconds = CONFIG["max_audio_seconds"]

    @torch.no_grad()
    def predict(self, audio_array: np.ndarray) -> dict:
        """Predict turn completion from raw audio.

        Args:
            audio_array: 1-D float32 numpy array at 16 kHz.

        Returns:
            dict with 'prediction' (0 or 1) and 'probability' (float).
        """
        audio = truncate_or_pad_audio(audio_array, self.max_seconds, self.sample_rate)
        waveform = torch.from_numpy(audio).unsqueeze(0).to(self.device)
        out = self.model(waveform)
        prob = out["logits"].squeeze().item()
        return {"prediction": int(prob > 0.5), "probability": prob}

    @torch.no_grad()
    def predict_batch(self, audio_arrays: List[np.ndarray]) -> List[dict]:
        """Batch prediction."""
        processed = [
            torch.from_numpy(truncate_or_pad_audio(a, self.max_seconds, self.sample_rate))
            for a in audio_arrays
        ]
        waveforms = torch.stack(processed).to(self.device)
        out = self.model(waveforms)
        probs = out["logits"].squeeze(-1).cpu().numpy()
        return [
            {"prediction": int(p > 0.5), "probability": float(p)}
            for p in probs
        ]


class FocalCodecONNXInference:
    """ONNX inference for the Attention variant (head only).

    The FocalCodec encoder still runs in PyTorch; only the classification head
    is an ONNX model.
    """

    def __init__(self, onnx_path: str, focalcodec_config: Optional[str] = None,
                 device: Optional[str] = None):
        import onnxruntime as ort

        self.device = torch.device(device) if device else get_device()
        fc_cfg = focalcodec_config or CONFIG["focalcodec_config"]
        self.codec = load_focalcodec({**CONFIG, "focalcodec_config": fc_cfg}, self.device)
        self.sample_rate = CONFIG["sample_rate"]
        self.max_seconds = CONFIG["max_audio_seconds"]

        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = ort.get_available_providers()
        if "CUDAExecutionProvider" in providers and self.device.type == "cuda":
            prov = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            prov = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(onnx_path, sess_options=so, providers=prov)
        self.input_name = self.session.get_inputs()[0].name
        log.info(f"ONNX session ready (provider: {self.session.get_providers()[0]})")

    @torch.no_grad()
    def _extract_features(self, waveform: torch.Tensor) -> np.ndarray:
        feats = self.codec.sig_to_feats(waveform)
        return feats.cpu().numpy().astype(np.float32)

    def predict(self, audio_array: np.ndarray) -> dict:
        audio = truncate_or_pad_audio(audio_array, self.max_seconds, self.sample_rate)
        waveform = torch.from_numpy(audio).unsqueeze(0).to(self.device)
        feats_np = self._extract_features(waveform)
        prob = self.session.run(None, {self.input_name: feats_np})[0][0].item()
        return {"prediction": int(prob > 0.5), "probability": prob}

    def predict_batch(self, audio_arrays: List[np.ndarray]) -> List[dict]:
        processed = [
            torch.from_numpy(truncate_or_pad_audio(a, self.max_seconds, self.sample_rate))
            for a in audio_arrays
        ]
        waveforms = torch.stack(processed).to(self.device)
        feats_np = self._extract_features(waveforms)
        probs = self.session.run(None, {self.input_name: feats_np})[0].squeeze(-1)
        return [
            {"prediction": int(p > 0.5), "probability": float(p)}
            for p in probs
        ]


# ---------------------------------------------------------------------------
# Accuracy benchmark on dataset
# ---------------------------------------------------------------------------

def benchmark_accuracy(model: FocalCodecTurnModel, device: torch.device,
                       limit: Optional[int] = None, batch_size: int = 64,
                       markdown_output: Optional[str] = None):
    """Run full accuracy + latency benchmark on the test dataset.

    Produces a markdown report similar to the original benchmark.py.
    """
    datasets = prepare_datasets(CONFIG)
    results: Dict[str, Any] = {
        "backbone_type": model.backbone_type,
        "trainable_params": count_parameters(model, only_trainable=True),
    }

    # ---- accuracy on each test split ----
    log.info("=== Accuracy evaluation ===")
    all_test_metrics = {}

    for ds_name, ds in datasets["test"].items():
        actual_ds = ds
        if limit is not None:
            actual_ds = torch.utils.data.Subset(ds, list(range(min(limit, len(ds)))))

        loader = DataLoader(
            actual_ds, batch_size=batch_size, shuffle=False,
            num_workers=CONFIG["num_workers"], pin_memory=True, collate_fn=collate_fn,
        )
        metrics, probs, labels = evaluate(model, loader, device, desc=f"accuracy/{ds_name}")

        # per-language
        underlying = ds.dataset
        lang_metrics = {}
        if hasattr(underlying, "column_names") and "language" in underlying.column_names:
            languages = underlying["language"][:len(probs)] if limit else underlying["language"]
            lang_data: Dict[str, dict] = defaultdict(lambda: {"probs": [], "labels": []})
            for i, lang in enumerate(languages):
                key = str(lang).lower() if lang else "unknown"
                lang_data[key]["probs"].append(probs[i])
                lang_data[key]["labels"].append(labels[i])
            for lang, data in lang_data.items():
                if data["labels"]:
                    lang_metrics[lang] = compute_metrics(np.array(data["probs"]), np.array(data["labels"]))
                    lang_metrics[lang]["sample_count"] = len(data["labels"])

        all_test_metrics[ds_name] = {
            "overall": {**metrics, "sample_count": len(probs)},
            "per_language": lang_metrics,
        }

    results["accuracy"] = all_test_metrics

    # ---- latency (head only + end-to-end) ----
    log.info("=== Latency measurement ===")
    max_samples = CONFIG["max_audio_seconds"] * CONFIG["sample_rate"]
    dummy = torch.randn(1, max_samples, device=device)
    with torch.no_grad():
        dummy_feats = model.extract_features(dummy)

    # warmup
    model.eval()
    with torch.no_grad():
        for _ in range(20):
            model.forward_head(dummy_feats)
            model(dummy)

    num_runs = 200
    head_times, e2e_times = [], []
    with torch.no_grad():
        for _ in range(num_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model.forward_head(dummy_feats)
            if device.type == "cuda":
                torch.cuda.synchronize()
            head_times.append((time.perf_counter() - t0) * 1000)

        for _ in range(num_runs):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()
            e2e_times.append((time.perf_counter() - t0) * 1000)

    head_arr, e2e_arr = np.array(head_times), np.array(e2e_times)
    results["latency"] = {
        "head_mean_ms": float(np.mean(head_arr)),
        "head_p50_ms": float(np.median(head_arr)),
        "head_p95_ms": float(np.percentile(head_arr, 95)),
        "head_p99_ms": float(np.percentile(head_arr, 99)),
        "e2e_mean_ms": float(np.mean(e2e_arr)),
        "e2e_p50_ms": float(np.median(e2e_arr)),
        "e2e_p95_ms": float(np.percentile(e2e_arr, 95)),
        "e2e_p99_ms": float(np.percentile(e2e_arr, 99)),
        "throughput_sps": float(1.0 / (np.mean(e2e_arr) / 1000)),
    }

    log.info(f"Head  — mean={results['latency']['head_mean_ms']:.2f}ms  "
             f"p50={results['latency']['head_p50_ms']:.2f}ms  "
             f"p95={results['latency']['head_p95_ms']:.2f}ms")
    log.info(f"E2E   — mean={results['latency']['e2e_mean_ms']:.2f}ms  "
             f"p50={results['latency']['e2e_p50_ms']:.2f}ms  "
             f"p95={results['latency']['e2e_p95_ms']:.2f}ms")

    # ---- Markdown report ----
    report = _format_benchmark_report(results)

    if markdown_output:
        os.makedirs(os.path.dirname(markdown_output) or ".", exist_ok=True)
        with open(markdown_output, "w") as f:
            f.write(report)
        log.info(f"Markdown report saved to {markdown_output}")
    else:
        print(report)

    return results


def _format_benchmark_report(results: Dict) -> str:
    lines = []
    lines.append(f"# FocalCodec Turn-Taking Benchmark Report")
    lines.append(f"\n**Backbone:** `{results['backbone_type']}`")
    lines.append(f"**Trainable parameters:** {results['trainable_params']:,}")
    lines.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Accuracy
    lines.append("\n## Accuracy Results")
    for ds_name, data in results["accuracy"].items():
        ov = data["overall"]
        lines.append(f"\n### {ds_name}")
        lines.append(f"**Samples:** {ov['sample_count']:,}")
        lines.append(f"\n| Metric | Value |")
        lines.append(f"|--------|-------|")
        lines.append(f"| Accuracy | {ov['accuracy']:.4f} |")
        lines.append(f"| Precision | {ov['precision']:.4f} |")
        lines.append(f"| Recall | {ov['recall']:.4f} |")
        lines.append(f"| F1 | {ov['f1']:.4f} |")
        lines.append(f"| Loss | {ov['loss']:.4f} |")

        if data["per_language"]:
            lines.append(f"\n**Per-language breakdown:**\n")
            lines.append("| Language | Samples | Accuracy | F1 |")
            lines.append("|----------|---------|----------|-----|")
            sorted_langs = sorted(data["per_language"].items(),
                                  key=lambda x: x[1]["accuracy"], reverse=True)
            for lang, m in sorted_langs:
                lines.append(f"| {lang} | {m['sample_count']:,} | {m['accuracy']:.4f} | {m['f1']:.4f} |")

    # Latency
    lat = results["latency"]
    lines.append("\n## Inference Latency")
    lines.append("\n| Measurement | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) |")
    lines.append("|-------------|-----------|----------|----------|----------|")
    lines.append(f"| Head only | {lat['head_mean_ms']:.2f} | {lat['head_p50_ms']:.2f} | "
                 f"{lat['head_p95_ms']:.2f} | {lat['head_p99_ms']:.2f} |")
    lines.append(f"| End-to-end | {lat['e2e_mean_ms']:.2f} | {lat['e2e_p50_ms']:.2f} | "
                 f"{lat['e2e_p95_ms']:.2f} | {lat['e2e_p99_ms']:.2f} |")
    lines.append(f"\n**Throughput:** {lat['throughput_sps']:.1f} samples/sec")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Top-level entrypoints (matching original train.py API)
# ---------------------------------------------------------------------------

def do_benchmark_run(checkpoint_paths: List[str]):
    """Benchmark one or more trained checkpoints (accuracy + latency).

    Mirrors the original train.do_benchmark_run() interface.
    """
    device = get_device()

    for ckpt_path in checkpoint_paths:
        log.info(f"Benchmarking: {ckpt_path}")
        model = load_checkpoint(ckpt_path, device)
        model.eval()

        report_dir = os.path.join(os.path.dirname(ckpt_path), "benchmarks")
        os.makedirs(report_dir, exist_ok=True)
        model_name = os.path.basename(ckpt_path).replace(".pt", "")
        md_path = os.path.join(report_dir, f"{model_name}.md")

        benchmark_accuracy(model, device, markdown_output=md_path)
