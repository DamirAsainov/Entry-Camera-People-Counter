# Entry Camera People Counter

A lightweight, reproducible pipeline that counts unique people **entering** and
**exiting** a construction-site checkpoint booth from a single overhead/angled
camera.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place the video
mkdir -p data
cp /path/to/entry_camera.mp4 data/

# 3. Run (processes every 2nd frame by default)
python run.py

# Optional flags
python run.py --sample-rate 4        # faster, trades recall on quick walkers
python run.py --save-debug-frames    # writes annotated frames to results/debug/
python run.py --conf 0.40            # stricter detection (fewer false positives)
python run.py --device cuda:0        # explicit GPU selection

# Bonus: PPE classification
export OPENROUTER_API_KEY="sk-or-..."
python run.py --ppe
```

**Outputs** are written to `results/`:

| File | Description |
|------|-------------|
| `summary.json` | Entry/exit/unknown totals + run metadata |
| `events.csv` | One row per track with direction, timestamps, confidence |
| `ppe_events.csv` | (bonus) helmet / vest classification per counted track |
| `debug/*.jpg` | (optional) annotated frames sampled every 300 processed frames |

---

## Approach

### Detector: YOLOv8n

I chose **YOLOv8n** (Ultralytics, ~6 MB weights) because:

- It is the fastest YOLO v8 variant and runs comfortably on CPU for a 10-fps
  effective stream.
- It is pretrained on COCO, where class 0 is "person", which matches the task
  exactly.
- No fine-tuning is needed for a reasonable baseline; the checkpoint-booth
  context is similar to the training distribution.
- It installs with a single `pip install ultralytics` and auto-downloads weights
  on first use.

The confidence threshold is set to **0.35** by default.  Lowering it finds
partially occluded people but increases false positives from shadows and
background objects; raising it risks missing distant or side-profile detections.

### Tracker: SimpleTracker (IoU-based greedy match)

Rather than pulling in a full ByteTrack or DeepSORT dependency — which can be
fragile to install across environments — I implemented a self-contained
**IoU-based greedy tracker** (`SimpleTracker` in `pipeline.py`).  It:

1. Matches new detections to existing tracks by highest IoU (≥ 0.30).
2. Increments a `disappeared` counter for unmatched tracks; retires them after
   **15 consecutive missed frames** (~1.5 s at 10 fps).
3. Creates a new track for every unmatched detection.

This is simpler than ByteTrack's two-stage Kalman matching but sufficient for
a low-crowd, relatively slow-moving checkpoint scenario.  The main tradeoff is
that **ID switches are more likely during occlusion** (two people crossing
paths), which can cause one physical person to be counted twice.

### Direction Classification

The camera is fixed and oriented so that people **entering the site** walk from
the upper-left (checkpoint gate) toward the lower-right (site interior), and
people **exiting** walk in the opposite direction.

For each completed track I compute a **diagonal displacement score**:

```
Δx = (mean centroid x over last 3 frames) − (mean centroid x over first 3 frames)
Δy = (mean centroid y over last 3 frames) − (mean centroid y over first 3 frames)

net = (Δx / frame_width) + (Δy / frame_height)
```

- `net > +0.08` → **entry** (moved right + down)
- `net < −0.08` → **exit** (moved left + up)
- Otherwise → **unknown**

The threshold of 0.08 (8 % of frame extent per axis) is a conservative guard
against jitter.  It is exposed as a constant (`DIRECTION_THRESHOLD`) so it can
be tuned once an annotated ground-truth subset is available.

Smoothing the start/end positions over a 3-frame window significantly reduces
noise from detection jitter without requiring a Kalman filter.

### Frame Sampling

Processing every **2nd frame** (`--sample-rate 2`) halves the compute cost
while keeping an effective rate of **10 fps** from the 20-fps source.  This is
sufficient to track normal walking pace (≈ 1–2 m/s) across the field of view.

Tradeoff: at higher sample rates (4–5) very fast runs or quick turnarounds near
the edge of the frame may be missed; at sample rate 1 the pipeline is more
accurate but roughly 2× slower.

### Track Filtering

Tracks with **fewer than 8 processed frames** are marked `unknown` and excluded
from the entry/exit counts.  This eliminates:

- Momentary false detections (reflections, partial limbs at frame edge)
- Detections of people who do not cross the checkpoint (lingering nearby)
- Very fast passers-by where direction cannot be reliably estimated

---

## Known Failure Cases

| Failure mode | Likely impact | Mitigation |
|---|---|---|
| **ID switch on occlusion** | One person counted twice | Would need a re-ID feature (e.g. OSNet) to fix properly |
| **Group entry (tailgating)** | Merged bounding boxes → single track for two people | Smaller NMS IoU threshold or pose-based separation |
| **Partial frame entry/exit** | Track starts/ends near edge; direction displacement too small | Could add an edge-proximity trigger to force classification |
| **Static person (guard in booth)** | Appears as many short tracks or one long "unknown" track | Filtered by `unknown` bucket; guard centroids don't move enough to pass threshold |
| **Camera angle ambiguity** | If camera is rotated or tilted, UL→LR assumption breaks | Calibration step (manual zone annotation via config) would fix this |
| **Low light / motion blur** | Detection recall drops; tracks fragment | Frame-level enhancement (CLAHE) before detection |

---

## What I Would Improve With More Time

1. **Proper ByteTrack or BoTSORT** – The Kalman prediction step handles short
   occlusions much better than pure IoU matching.

2. **Re-ID embedding** – A lightweight OSNet or FastReID model appended to the
   tracker would survive the 15-frame disappearance window and recover the same
   identity after a long occlusion.

3. **Annotated calibration zones** – Rather than relying on a global diagonal
   heuristic, draw entry/exit lines in a config YAML (pixel coordinates).
   A track is "entry" if its centroid crosses the line from the entry side.

4. **Ground-truth evaluation** – Label ~5 minutes of video and compute
   precision/recall for counts at several threshold settings to pick the best
   operating point.

5. **Multi-GPU stream parallelism** – For a production system with 20+ cameras
   the pipeline would be refactored into an async producer-consumer with one
   YOLO inference process per GPU and per-camera tracker state isolated in
   worker threads (mirroring the existing VLM detector architecture).

---

## Bonus: PPE Classification

When `--ppe` is passed and `OPENROUTER_API_KEY` is set, the pipeline sends the
**single best-quality crop** from each counted track to
`google/gemma-3-27b-it:free` (OpenRouter free tier) with a structured JSON
prompt.

Design decisions:

- **One crop per track** – minimises API cost; the crop with highest YOLO
  confidence is selected.
- **Minimum crop size 64×96 px** – crops smaller than this are labelled
  `unclear` without an API call, as the VLM cannot reliably identify PPE at
  that resolution.
- **Strict JSON-only system prompt** – makes the response easy to parse and
  avoids markdown wrapping (which is stripped as a fallback anyway).
- **Rate-limit sleep of 1.2 s** – stays well within the free-tier limit.
- **No key ever in source code** – key is read from env-var or CLI flag only.

---

## Project Structure

```
entry_counter/
├── run.py              # CLI entry point
├── pipeline.py         # Detector, tracker, direction logic, output writing
├── ppe_classifier.py   # (Bonus) VLM-based PPE classification
├── requirements.txt
├── README.md
└── results/
    ├── summary.json
    ├── events.csv
    ├── ppe_events.csv  # (bonus)
    └── debug/          # (optional annotated frames)
```
