"""
Single-file prediction CLI for FocalCodec turn-taking models.
Mirrors the interface of the original predict.py.

Usage:
    python predict_focalcodec.py <path_to_audio_file>
    python predict_focalcodec.py <path_to_audio_file> --checkpoint ./output/best.pt
"""

import sys

import numpy as np

import inference_focalcodec


def main():
    checkpoint = None
    file_path = None

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--checkpoint" and i + 1 < len(args):
            checkpoint = args[i + 1]
            i += 2
        elif not args[i].startswith("-"):
            file_path = args[i]
            i += 1
        else:
            i += 1

    if file_path is None:
        print("Usage: python predict_focalcodec.py <path_to_file> [--checkpoint path.pt]")
        sys.exit(1)

    if checkpoint is not None:
        inference_focalcodec.CHECKPOINT_PATH = checkpoint

    try:
        import librosa

        print(f"Loading audio file: {file_path}")
        audio, sr = librosa.load(file_path, sr=None, mono=True)

        print(f"Loaded audio with sample rate: {sr} Hz, duration: {len(audio) / sr:.2f} seconds")

        if sr != 16000:
            print(f"Resampling from {sr}Hz to 16000Hz")
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        if np.max(np.abs(audio)) > 1.0:
            audio = audio / np.max(np.abs(audio))

        print("Running endpoint prediction...")
        result = inference_focalcodec.predict_endpoint(audio)

        print("\nResults:")
        print(f"Prediction: {'Complete' if result['prediction'] == 1 else 'Incomplete'}")
        print(f"Probability of complete: {result['probability']:.4f}")

    except Exception as e:
        print(f"Error processing audio file: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
