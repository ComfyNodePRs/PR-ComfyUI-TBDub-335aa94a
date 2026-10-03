"""MediaPipe worker shim (patch P3 in tbdub_patches.py).

Started by the official ``preprocessing_mediapipe.preprocess_video_with_mediapipe`` with the official worker
arguments (``--worker --video ... --model ... --report ...``) after the runtime pointed that module's
``__file__`` here. It passes the face landmarker model to MediaPipe as bytes (``model_asset_buffer``), because
MediaPipe 0.10.21 cannot open an absolute ``model_asset_path`` on Windows, and then runs the official
``_preprocess_video_in_process`` unchanged. CPU only (the parent sets CUDA_VISIBLE_DEVICES="").
"""

import argparse
import os
import sys
from pathlib import Path


def main() -> int:
    up = os.environ.get("TBDUB_UPSTREAM_DIR")
    if not up or not Path(up, "preprocessing_mediapipe.py").is_file():
        print("TBDUB_UPSTREAM_DIR does not point to the TBDub checkout", file=sys.stderr)
        return 2
    sys.path.insert(0, str(Path(up).resolve()))
    sys.path.insert(1, str(Path(__file__).resolve().parent))
    parser = argparse.ArgumentParser(description="TBDub MediaPipe worker (Windows model-path shim).")
    parser.add_argument("--worker", action="store_true", required=True)
    parser.add_argument("--video", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--report", required=True)
    options = parser.parse_args()

    import tbdub_patches

    tbdub_patches.model_asset_buffer_options()
    import preprocessing_mediapipe

    preprocessing_mediapipe._preprocess_video_in_process(options.video, options.model, options.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
