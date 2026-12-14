"""
Downloads the Depth Anything V2 Small (ViT-S) ONNX model (~98 MB) into
ai-service/weights/depth_anything_v2_vits.onnx for Tier 2A metric-calibrated
monocular depth estimation on non-LiDAR iOS / Android devices.

Usage:
    python scripts/download_depth_anything_v2.py
"""
import os
import sys
import urllib.request

DEFAULT_URL = os.getenv(
    "DEPTH_ANYTHING_ONNX_URL",
    "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx",
)
TARGET_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "weights", "depth_anything_v2_vits.onnx")
)


def main():
    os.makedirs(os.path.dirname(TARGET_PATH), exist_ok=True)
    if os.path.isfile(TARGET_PATH) and os.path.getsize(TARGET_PATH) > 10 * 1024 * 1024:
        print(f"Already present: {TARGET_PATH} ({os.path.getsize(TARGET_PATH) / (1024 * 1024):.1f} MB)")
        return

    print(f"Downloading Depth Anything V2 Small ONNX from:\n  {DEFAULT_URL}\nto:\n  {TARGET_PATH}")

    def _progress(block_num, block_size, total_size):
        if total_size > 0:
            pct = min(100.0, block_num * block_size * 100.0 / total_size)
            sys.stdout.write(f"\r  Progress: {pct:5.1f}%")
            sys.stdout.flush()

    urllib.request.urlretrieve(DEFAULT_URL, TARGET_PATH, reporthook=_progress)
    print(f"\nDone! Saved {os.path.getsize(TARGET_PATH) / (1024 * 1024):.1f} MB to {TARGET_PATH}")


if __name__ == "__main__":
    main()
