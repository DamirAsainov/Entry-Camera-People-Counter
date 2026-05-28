# ML/CV Intern Task: Entry Camera People Counter

## Context

We are building computer vision for construction-site activity monitoring. This
exercise uses one real entry-camera video from a people checkpoint. Your task is
to build a small pipeline that counts how many unique people enter and leave the
site.

The video is provided locally at:

```text
data/entry_camera.mp4
```

Video details:

- Camera: D05, people checkpoint booth
- Duration: 30 minutes
- Resolution: 2560 x 1440
- FPS: 20
- Frames: 36,000

## Required Task

Build a runnable Python solution that:

1. Loads the provided video.
2. Detects people using a pretrained detector or a simple CV pipeline.
3. Tracks people well enough to avoid counting the same person repeatedly.
4. Classifies each completed track as:
   - `entry`: moving from the upper-left/checkpoint side toward the lower-right/site side
   - `exit`: moving in the opposite direction
   - `unknown`: too short, static, occluded, or otherwise ambiguous
5. Produces a final count of:
   - total entries
   - total exits
   - unknown/ignored tracks

You may sample frames to make the solution faster, but explain the tradeoff.

## Expected Output

Include these files in your submission:

```text
README.md
requirements.txt or environment instructions
run.py or equivalent entry point
results/summary.json
results/events.csv
```

Your `README.md` must explain your approach in plain language:

- which detector/tracker you used and why
- how you decide whether a track is `entry`, `exit`, or `unknown`
- any frame sampling, thresholds, zones, or heuristics you used
- the main failure cases you observed
- what you would improve with more time

`summary.json` should look like:

```json
{
  "video": "entry_camera.mp4",
  "entries": 0,
  "exits": 0,
  "unknown_tracks": 0,
  "frame_sample_rate": 1,
  "notes": "Short explanation of assumptions and known failure cases."
}
```

`events.csv` should contain one row per counted person/track:

```text
track_id,direction,start_time_s,end_time_s,confidence,notes
```

Optional but useful:

- Save a few annotated frames or short clips that show correct counts and failure cases.
- Add a simple visualization of tracks and direction arrows.

## Rules

- Do not share, publish, upload, or redistribute the provided video or any
  derived frames/clips outside this interview task.
- Do not manually count the answer and hard-code it.
- Do not require paid services for the required part.
- Do not commit API keys or secrets.
- You may use public pretrained models, open-source trackers, OpenCV, PyTorch,
  Ultralytics, Hugging Face models, or similar tools.
- Keep the solution simple enough for us to run and inspect.

## Bonus: PPE Classification With a VLM

As an optional bonus, use a free VLM API, for example a
Gemma-family model through OpenRouter/Google AI Studio if available, to classify PPE on selected
person crops or event snapshots.

For each counted person where the crop is clear enough, classify:

- `helmet`: yes / no / unclear
- `safety_vest`: yes / no / unclear

Add the VLM output to a separate file:

```text
results/ppe_events.csv
```

Suggested columns:

```text
track_id,direction,timestamp_s,helmet,safety_vest,vlm_confidence,vlm_notes
```

For the bonus, we care more about clean integration and sensible prompting than
perfect PPE accuracy. Limit calls to representative crops so the solution is
cheap and easy to reproduce.

## Scoring Criteria

Core task: 100 points

- 20 pts: runnable and reproducible setup
- 25 pts: people detection and tracking quality
- 20 pts: correct entry/exit direction logic and counting
- 10 pts: sensible handling of short, duplicate, static, and ambiguous tracks
- 10 pts: useful outputs, including `summary.json` and `events.csv`
- 10 pts: code clarity, organization, and maintainability
- 5 pts: short analysis of limitations and likely failure cases

Bonus: up to 15 points

- 7 pts: useful VLM-based PPE classification
- 4 pts: safe API handling, no committed secrets, controlled cost/rate limits
- 4 pts: clear PPE output and examples of crops reviewed by the VLM

## What We Are Looking For

Strong submissions usually have a simple baseline, honest assumptions, and clear
debug artifacts. We do not expect a perfect production system. We do expect you
to explain how your counting works, where it fails, and what you would improve
with more time.
