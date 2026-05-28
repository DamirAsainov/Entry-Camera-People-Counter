"""
Entry Camera People Counter
----------------------------
Main entry point.  Run:
    python run.py --video data/entry_camera.mp4

Optional flags (see --help).
"""

import argparse
import sys
from pathlib import Path

from pipeline import EntryCounterPipeline


def parse_args():
    p = argparse.ArgumentParser(
        description="Count people entering / exiting a construction site checkpoint."
    )
    p.add_argument(
        "--video",
        default="data/entry_camera.mp4",
        help="Path to the source video file.",
    )
    p.add_argument(
        "--sample-rate",
        type=int,
        default=2,
        help=(
            "Process every Nth frame (default=2 → ~10 fps from a 20-fps source). "
            "Higher values are faster but may miss fast walkers."
        ),
    )
    p.add_argument(
        "--output-dir",
        default="results",
        help="Directory where summary.json, events.csv, etc. are written.",
    )
    p.add_argument(
        "--save-debug-frames",
        action="store_true",
        default=False,
        help="Save annotated sample frames to results/debug/.",
    )
    p.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="YOLOv8 detection confidence threshold (default 0.35).",
    )
    p.add_argument(
        "--device",
        default=None,
        help="Torch device override, e.g. 'cpu', 'cuda:0'. Auto-detected if omitted.",
    )
    # Bonus PPE flag
    p.add_argument(
        "--ppe",
        action="store_true",
        default=False,
        help="Run optional VLM-based PPE classification on best-crop per track.",
    )
    p.add_argument(
        "--openrouter-key",
        default=None,
        help=(
            "OpenRouter API key for the PPE bonus.  "
            "Alternatively set env-var OPENROUTER_API_KEY."
        ),
    )
    return p.parse_args()


def main():
    args = parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"[ERROR] Video not found: {video_path}")
        print("  Place the video at data/entry_camera.mp4 or pass --video <path>.")
        sys.exit(1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pipeline = EntryCounterPipeline(
        video_path=video_path,
        sample_rate=args.sample_rate,
        output_dir=output_dir,
        save_debug=args.save_debug_frames,
        conf_threshold=args.conf,
        device=args.device,
    )

    summary = pipeline.run()

    # ── Print summary to terminal ──────────────────────────────────────────
    print("\n" + "=" * 50)
    print("  RESULTS")
    print("=" * 50)
    print(f"  Entries  : {summary['entries']}")
    print(f"  Exits    : {summary['exits']}")
    print(f"  Unknown  : {summary['unknown_tracks']}")
    print(f"  Outputs  : {output_dir}/")
    print("=" * 50 + "\n")

    # ── Optional PPE bonus ─────────────────────────────────────────────────
    if args.ppe:
        import os
        key = args.openrouter_key or os.getenv("OPENROUTER_API_KEY")
        if not key:
            print(
                "[WARN] --ppe requested but no API key found.  "
                "Pass --openrouter-key or set OPENROUTER_API_KEY."
            )
        else:
            from ppe_classifier import PPEClassifier
            clf = PPEClassifier(api_key=key, output_dir=output_dir)
            clf.classify_tracks(pipeline.track_store)
            print(f"[PPE] Results written to {output_dir}/ppe_events.csv")


if __name__ == "__main__":
    main()
