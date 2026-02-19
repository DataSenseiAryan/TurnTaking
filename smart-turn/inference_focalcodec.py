"""
Inference module for FocalCodec turn-taking models.
Mirrors the interface of the original inference.py.

Usage as a module:
    from inference_focalcodec import predict_endpoint

    result = predict_endpoint(audio_array)  # 16kHz float32 numpy array
    print(result["prediction"])   # 0 or 1
    print(result["probability"])  # float

Set the checkpoint path before first use:
    import inference_focalcodec
    inference_focalcodec.CHECKPOINT_PATH = "./output/focal-mamba-v1/best.pt"
"""

import numpy as np
import torch

import train_focalcodec_mamba as train

CHECKPOINT_PATH = "focal-turn-best.pt"

_model = None
_device = None


def _ensure_loaded():
    global _model, _device
    if _model is not None:
        return
    _device = train.get_device()
    _model = train.load_checkpoint(CHECKPOINT_PATH, _device)
    _model.eval()


def predict_endpoint(audio_array):
    """
    Predict whether an audio segment is complete (turn ended) or incomplete.

    Mirrors the original inference.predict_endpoint() interface.

    Args:
        audio_array: Numpy array containing audio samples at 16kHz mono float32.

    Returns:
        Dictionary containing prediction results:
        - prediction: 1 for complete, 0 for incomplete
        - probability: Probability of completion (sigmoid output)
    """
    _ensure_loaded()

    audio_array = train.truncate_or_pad_audio(
        np.asarray(audio_array, dtype=np.float32),
        n_seconds=train.CONFIG["max_audio_seconds"],
        sample_rate=train.CONFIG["sample_rate"],
    )

    waveform = torch.from_numpy(audio_array).unsqueeze(0).to(_device)

    with torch.no_grad():
        out = _model(waveform)

    probability = out["logits"].squeeze().item()
    prediction = 1 if probability > 0.5 else 0

    return {
        "prediction": prediction,
        "probability": probability,
    }


if __name__ == "__main__":
    dummy_audio = np.random.randn(16000).astype(np.float32)

    result = predict_endpoint(dummy_audio)
    print(f"Prediction: {result['prediction']}")
    print(f"Probability: {result['probability']:.4f}")
