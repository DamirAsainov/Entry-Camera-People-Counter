"""
ppe_classifier.py – Bonus: VLM-based PPE classification.

For each counted track that has a usable person crop we call a VLM
(google/gemma-3-27b-it via OpenRouter) and ask it to classify:
  - helmet:       yes / no / unclear
  - safety_vest:  yes / no / unclear

Design choices
──────────────
- We send ONE crop per track (the highest-confidence frame crop) to keep cost low.
- We skip tracks where the crop is too small (< 64x96 px) or direction == "unknown".
- The prompt is kept concise and JSON-only so parsing is reliable.
- All API keys come from the caller; none are ever hardcoded.
- A conservative rate-limit sleep prevents hitting free-tier quotas.
"""

import base64
import csv
import json
import os
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from pipeline import TrackStore, TrackedPerson

# ── Prompt template ───────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a construction-site safety inspector. "
    "Examine the provided image of a single worker and respond ONLY with a "
    "valid JSON object with exactly these keys: "
    '{"helmet": "yes"|"no"|"unclear", '
    '"safety_vest": "yes"|"no"|"unclear", '
    '"confidence": "high"|"medium"|"low", '
    '"notes": "<one short sentence>"}'
    " Do not include any text outside the JSON."
)

USER_PROMPT = (
    "Is this construction worker wearing (a) a hard hat / helmet and "
    "(b) a high-visibility safety vest? Respond only in JSON."
)

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "google/gemma-3-27b-it:free"   # free tier; swap if needed
RATE_LIMIT_SLEEP = 1.2                  # seconds between requests
MIN_CROP_W = 64
MIN_CROP_H = 96


def _encode_crop(crop: np.ndarray, max_long_side: int = 320) -> str:
    """Resize and base64-encode a BGR crop for the VLM API."""
    h, w = crop.shape[:2]
    scale = min(1.0, max_long_side / max(h, w, 1))
    if scale < 1.0:
        crop = cv2.resize(crop, (int(w * scale), int(h * scale)))
    _, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def _call_vlm(api_key: str, b64_image: str, retries: int = 2) -> dict:
    import urllib.request
    import urllib.error

    payload = json.dumps({
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{b64_image}"
                        },
                    },
                    {"type": "text", "text": USER_PROMPT},
                ],
            },
        ],
        "max_tokens": 150,
        "temperature": 0.1,
    }).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "HTTP-Referer": "https://github.com/entry-counter",
        "X-Title": "PPE-Classifier",
    }

    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(
                OPENROUTER_URL, data=payload, headers=headers, method="POST"
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"].strip()
            # Strip markdown fences if the model adds them
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
            return json.loads(content)
        except (urllib.error.HTTPError, json.JSONDecodeError, KeyError) as e:
            if attempt < retries:
                time.sleep(2 ** attempt)
            else:
                return {
                    "helmet": "unclear",
                    "safety_vest": "unclear",
                    "confidence": "low",
                    "notes": f"API error: {e}",
                }


class PPEClassifier:

    def __init__(self, api_key: str, output_dir: Path = Path("results")):
        self.api_key = api_key
        self.output_dir = output_dir

    def classify_tracks(self, track_store: TrackStore) -> None:
        """Classify PPE for all counted (non-unknown) tracks with valid crops."""
        fieldnames = [
            "track_id", "direction", "timestamp_s",
            "helmet", "safety_vest", "vlm_confidence", "vlm_notes",
        ]
        ppe_path = self.output_dir / "ppe_events.csv"
        rows = []

        candidates = [
            tp for tp in track_store.completed.values()
            if tp.direction in ("entry", "exit")
            and tp.best_crop is not None
        ]

        print(f"[PPE] Classifying {len(candidates)} tracks via VLM …")

        for tp in candidates:
            crop = tp.best_crop
            h, w = crop.shape[:2]
            if w < MIN_CROP_W or h < MIN_CROP_H:
                result = {
                    "helmet": "unclear",
                    "safety_vest": "unclear",
                    "confidence": "low",
                    "notes": "crop too small",
                }
            else:
                b64 = _encode_crop(crop)
                result = _call_vlm(self.api_key, b64)
                time.sleep(RATE_LIMIT_SLEEP)

            ts = round((tp.start_time_s + tp.end_time_s) / 2, 2)
            rows.append({
                "track_id": tp.track_id,
                "direction": tp.direction,
                "timestamp_s": ts,
                "helmet": result.get("helmet", "unclear"),
                "safety_vest": result.get("safety_vest", "unclear"),
                "vlm_confidence": result.get("confidence", "low"),
                "vlm_notes": result.get("notes", ""),
            })
            print(
                f"  track #{tp.track_id:3d} ({tp.direction}) → "
                f"helmet={result.get('helmet','?')}  "
                f"vest={result.get('safety_vest','?')}  "
                f"conf={result.get('confidence','?')}"
            )

        with open(ppe_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        print(f"[PPE] Wrote {len(rows)} rows to {ppe_path}")
