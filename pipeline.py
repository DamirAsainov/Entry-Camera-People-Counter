"""
pipeline.py – Core counting pipeline.

Architecture
────────────
  VideoReader  →  YOLOv8n (person detector)  →  ByteTrack  →  TrackStore
                                                               ↓
                                                      DirectionClassifier
                                                               ↓
                                                       OutputWriter

Direction logic
───────────────
The camera is a top-down / angled view of a checkpoint booth.
People walking INTO the site move from the upper-left region (checkpoint)
toward the lower-right region (site interior).

We split the frame diagonally and classify a completed track by comparing
the centroid position at track start vs. track end:

    Δx = cx_end - cx_start   (positive = rightward)
    Δy = cy_end - cy_start   (positive = downward)

    net_displacement = Δx + Δy          # diagonal projection

If net_displacement >  DIRECTION_THRESHOLD  → "entry"  (UL → LR)
If net_displacement < -DIRECTION_THRESHOLD  → "exit"   (LR → UL)
Else                                        → "unknown"

Tracks shorter than MIN_TRACK_FRAMES are always "unknown".
"""

import csv
import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

# ── Configuration constants ────────────────────────────────────────────────────
MIN_TRACK_FRAMES: int = 5          # fewer frames → unknown
DIRECTION_THRESHOLD: float = 0.05  # fraction of frame diagonal
MAX_DISAPPEARED: int = 25          # ByteTrack lost-track patience (frames)
IOU_THRESHOLD: float = 0.30        # ByteTrack association IoU
DEBUG_FRAME_INTERVAL: int = 300    # save a debug frame every N processed frames


# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class TrackedPerson:
    track_id: int
    centroids: List[Tuple[float, float]] = field(default_factory=list)
    boxes: List[Tuple[float, float, float, float]] = field(default_factory=list)  # x1y1x2y2
    confs: List[float] = field(default_factory=list)
    frame_indices: List[int] = field(default_factory=list)
    best_crop: Optional[np.ndarray] = None   # for PPE bonus
    best_crop_conf: float = 0.0

    # Filled in after the track is finalised
    direction: Optional[str] = None
    start_time_s: Optional[float] = None
    end_time_s: Optional[float] = None
    confidence: Optional[float] = None


class TrackStore:
    """Holds all active and completed tracks."""

    def __init__(self):
        self.active: Dict[int, TrackedPerson] = {}
        self.completed: Dict[int, TrackedPerson] = {}

    def update(self, track_id: int, cx: float, cy: float,
               box: Tuple, conf: float, frame_idx: int,
               crop: Optional[np.ndarray] = None):
        if track_id not in self.active:
            self.active[track_id] = TrackedPerson(track_id=track_id)
        tp = self.active[track_id]
        tp.centroids.append((cx, cy))
        tp.boxes.append(box)
        tp.confs.append(conf)
        tp.frame_indices.append(frame_idx)
        if crop is not None and conf > tp.best_crop_conf:
            tp.best_crop = crop.copy()
            tp.best_crop_conf = conf

    def retire(self, track_id: int, fps: float, sample_rate: int):
        if track_id not in self.active:
            return
        tp = self.active.pop(track_id)
        tp.start_time_s = round(tp.frame_indices[0] * sample_rate / fps, 2)
        tp.end_time_s = round(tp.frame_indices[-1] * sample_rate / fps, 2)
        tp.confidence = round(float(np.mean(tp.confs)), 3)
        self.completed[track_id] = tp

    def retire_all(self, fps: float, sample_rate: int):
        for tid in list(self.active.keys()):
            self.retire(tid, fps, sample_rate)


# ── Simple ByteTrack-style IoU tracker (no external dependency) ───────────────

def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorised IoU between box arrays of shape (N,4) and (M,4)."""
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    ix1 = np.maximum(ax1[:, None], bx1[None, :])
    iy1 = np.maximum(ay1[:, None], by1[None, :])
    ix2 = np.minimum(ax2[:, None], bx2[None, :])
    iy2 = np.minimum(ay2[:, None], by2[None, :])
    inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / (union + 1e-6)


class SimpleTracker:
    """
    Lightweight IoU-based tracker.

    Tracks are matched greedily by highest IoU.  Unmatched detections spawn new
    tracks; tracks that go unmatched for MAX_DISAPPEARED frames are retired.
    """

    def __init__(self, iou_thresh: float = IOU_THRESHOLD,
                 max_disappeared: int = MAX_DISAPPEARED):
        self.iou_thresh = iou_thresh
        self.max_disappeared = max_disappeared
        self._next_id = 1
        # track_id → last known box (x1,y1,x2,y2)
        self._tracks: Dict[int, np.ndarray] = {}
        self._disappeared: Dict[int, int] = defaultdict(int)

    def update(self, detections: np.ndarray) -> List[Tuple[int, np.ndarray, float]]:
        """
        Parameters
        ----------
        detections : ndarray of shape (N, 5) = [x1, y1, x2, y2, conf]

        Returns
        -------
        List of (track_id, box[4], conf) for every matched/new active track.
        Also returns list of retired track ids via self.just_retired.
        """
        self.just_retired: List[int] = []

        if len(detections) == 0:
            for tid in list(self._tracks.keys()):
                self._disappeared[tid] += 1
                if self._disappeared[tid] > self.max_disappeared:
                    del self._tracks[tid]
                    del self._disappeared[tid]
                    self.just_retired.append(tid)
            return []

        det_boxes = detections[:, :4]
        det_confs = detections[:, 4]

        if not self._tracks:
            results = []
            for box, conf in zip(det_boxes, det_confs):
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = box
                self._disappeared[tid] = 0
                results.append((tid, box, float(conf)))
            return results

        track_ids = list(self._tracks.keys())
        track_boxes = np.stack([self._tracks[t] for t in track_ids])
        iou_mat = _iou(track_boxes, det_boxes)  # (T, D)

        matched_tracks = set()
        matched_dets = set()
        results = []

        # Greedy matching (sufficient for non-crowded scenes)
        while True:
            if iou_mat.size == 0:
                break
            idx = np.argmax(iou_mat)
            ti, di = np.unravel_index(idx, iou_mat.shape)
            if iou_mat[ti, di] < self.iou_thresh:
                break
            tid = track_ids[ti]
            self._tracks[tid] = det_boxes[di]
            self._disappeared[tid] = 0
            matched_tracks.add(ti)
            matched_dets.add(di)
            results.append((tid, det_boxes[di], float(det_confs[di])))
            iou_mat[ti, :] = -1
            iou_mat[:, di] = -1

        # Unmatched tracks → increment disappeared / retire
        for ti, tid in enumerate(track_ids):
            if ti not in matched_tracks:
                self._disappeared[tid] += 1
                if self._disappeared[tid] > self.max_disappeared:
                    del self._tracks[tid]
                    del self._disappeared[tid]
                    self.just_retired.append(tid)

        # Unmatched detections → new tracks
        for di in range(len(det_boxes)):
            if di not in matched_dets:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = det_boxes[di]
                self._disappeared[tid] = 0
                results.append((tid, det_boxes[di], float(det_confs[di])))

        return results


# ── Direction classifier ───────────────────────────────────────────────────────

def classify_direction(tp: TrackedPerson,
                       frame_w: int,
                       frame_h: int,
                       threshold: float = DIRECTION_THRESHOLD) -> str:
    """
    Classify a completed track as 'entry', 'exit', or 'unknown'.

    Uses the diagonal displacement heuristic described in the module docstring.
    The threshold is expressed as a fraction of the frame diagonal so it scales
    with resolution.
    """
    if len(tp.centroids) < MIN_TRACK_FRAMES:
        return "unknown"

    # Smooth start/end with a small window to reduce jitter
    window = min(3, len(tp.centroids) // 2)
    cx_start = float(np.mean([c[0] for c in tp.centroids[:window]]))
    cy_start = float(np.mean([c[1] for c in tp.centroids[:window]]))
    cx_end = float(np.mean([c[0] for c in tp.centroids[-window:]]))
    cy_end = float(np.mean([c[1] for c in tp.centroids[-window:]]))

    diag = (frame_w ** 2 + frame_h ** 2) ** 0.5
    dx = (cx_end - cx_start) / frame_w
    dy = (cy_end - cy_start) / frame_h
    net = dx + dy  # positive → UL-to-LR = entry

    if net > threshold:
        return "entry"
    elif net < -threshold:
        return "exit"
    else:
        return "unknown"


# ── Output writer ─────────────────────────────────────────────────────────────

def write_outputs(track_store: TrackStore,
                  video_path: Path,
                  output_dir: Path,
                  frame_sample_rate: int,
                  notes: str = ""):
    entries = sum(1 for t in track_store.completed.values() if t.direction == "entry")
    exits = sum(1 for t in track_store.completed.values() if t.direction == "exit")
    unknown = sum(1 for t in track_store.completed.values() if t.direction == "unknown")

    summary = {
        "video": str(video_path.name),
        "entries": entries,
        "exits": exits,
        "unknown_tracks": unknown,
        "total_tracks": len(track_store.completed),
        "frame_sample_rate": frame_sample_rate,
        "notes": notes,
    }

    summary_path = output_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Output] {summary_path}")

    events_path = output_dir / "events.csv"
    fieldnames = ["track_id", "direction", "start_time_s", "end_time_s",
                  "confidence", "num_frames", "notes"]
    with open(events_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for tp in sorted(track_store.completed.values(), key=lambda x: x.track_id):
            writer.writerow({
                "track_id": tp.track_id,
                "direction": tp.direction,
                "start_time_s": tp.start_time_s,
                "end_time_s": tp.end_time_s,
                "confidence": tp.confidence,
                "num_frames": len(tp.centroids),
                "notes": "",
            })
    print(f"[Output] {events_path}")

    return summary


# ── Pipeline ──────────────────────────────────────────────────────────────────

class EntryCounterPipeline:

    def __init__(
        self,
        video_path: Path,
        sample_rate: int = 2,
        output_dir: Path = Path("results"),
        save_debug: bool = False,
        conf_threshold: float = 0.35,
        device: Optional[str] = None,
    ):
        self.video_path = video_path
        self.sample_rate = sample_rate
        self.output_dir = output_dir
        self.save_debug = save_debug
        self.conf_threshold = conf_threshold
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.track_store = TrackStore()

    # ── Model loading ──────────────────────────────────────────────────────

    def _load_model(self):
        try:
            from ultralytics import YOLO
            model = YOLO("yolov8n.pt")          # downloads ~6 MB on first run
            model.to(self.device)
            print(f"[Model] YOLOv8n loaded on {self.device}")
            return model
        except ImportError:
            raise RuntimeError(
                "ultralytics not installed. Run: pip install ultralytics"
            )

    # ── Frame annotation helper ────────────────────────────────────────────

    def _annotate_frame(self, frame: np.ndarray,
                        active_tracks: List[Tuple[int, np.ndarray, float]],
                        frame_idx: int) -> np.ndarray:
        vis = frame.copy()
        for tid, box, conf in active_tracks:
            x1, y1, x2, y2 = map(int, box)
            color = (0, 220, 100)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            label = f"#{tid} {conf:.2f}"
            cv2.putText(vis, label, (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
            if tid in self.track_store.active:
                pts = self.track_store.active[tid].centroids
                for i in range(1, min(len(pts), 20)):
                    p1 = (int(pts[i - 1][0]), int(pts[i - 1][1]))
                    p2 = (int(pts[i][0]), int(pts[i][1]))
                    cv2.line(vis, p1, p2, (255, 180, 0), 2)
        cv2.putText(vis, f"frame {frame_idx}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        return vis

    # ── Main run ───────────────────────────────────────────────────────────

    def run(self) -> dict:
        model = self._load_model()
        tracker = SimpleTracker()

        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {self.video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"[Video] {self.video_path.name}  "
              f"{frame_w}x{frame_h}  {fps:.1f}fps  {total_frames} frames")
        print(f"[Config] sample_rate={self.sample_rate}  "
              f"conf={self.conf_threshold}  device={self.device}")

        if self.save_debug:
            debug_dir = self.output_dir / "debug"
            debug_dir.mkdir(exist_ok=True)

        processed = 0
        raw_frame_idx = 0
        t0 = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Frame sampling
            if raw_frame_idx % self.sample_rate != 0:
                raw_frame_idx += 1
                continue

            processed += 1

            # ── Detection ──────────────────────────────────────────────
            results = model(
                frame,
                classes=[0],                 # 0 = person in COCO
                conf=self.conf_threshold,
                verbose=False,
                device=self.device,
            )
            boxes_raw = results[0].boxes
            dets = []
            if boxes_raw is not None and len(boxes_raw):
                xyxy = boxes_raw.xyxy.cpu().numpy()   # (N,4)
                confs = boxes_raw.conf.cpu().numpy()   # (N,)
                dets = np.hstack([xyxy, confs[:, None]])  # (N,5)

            # ── Tracking ───────────────────────────────────────────────
            active = tracker.update(
                dets if len(dets) else np.empty((0, 5))
            )

            # Update track store
            for tid, box, conf in active:
                x1, y1, x2, y2 = box
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                # Crop for PPE bonus (only when crop is reasonably sized)
                crop = None
                bw, bh = x2 - x1, y2 - y1
                if bw > 40 and bh > 60:
                    crop = frame[max(0, int(y1)):int(y2),
                                 max(0, int(x1)):int(x2)]
                self.track_store.update(tid, cx, cy, tuple(box), conf,
                                        processed, crop)

            # Retire tracks the tracker dropped this frame
            for tid in tracker.just_retired:
                self.track_store.retire(tid, fps, self.sample_rate)

            # ── Debug frames ───────────────────────────────────────────
            if self.save_debug and (processed % DEBUG_FRAME_INTERVAL == 0):
                vis = self._annotate_frame(frame, active, raw_frame_idx)
                out_path = debug_dir / f"frame_{raw_frame_idx:06d}.jpg"
                # Downscale for storage
                h, w = vis.shape[:2]
                vis_small = cv2.resize(vis, (w // 2, h // 2))
                cv2.imwrite(str(out_path), vis_small)

            # ── Progress ───────────────────────────────────────────────
            if processed % 100 == 0:
                elapsed = time.time() - t0
                pct = 100 * raw_frame_idx / max(total_frames, 1)
                print(f"  [{pct:5.1f}%] processed {processed} frames "
                      f"| active tracks: {len(self.track_store.active)} "
                      f"| elapsed: {elapsed:.1f}s")

            raw_frame_idx += 1

        cap.release()

        # Retire any tracks still active at end of video
        self.track_store.retire_all(fps, self.sample_rate)

        # ── Direction classification ────────────────────────────────────
        for tp in self.track_store.completed.values():
            tp.direction = classify_direction(tp, frame_w, frame_h)

        # ── Write outputs ──────────────────────────────────────────────
        notes = (
            f"Processed {processed}/{total_frames} frames "
            f"(sample_rate={self.sample_rate}). "
            f"Detection conf≥{self.conf_threshold}. "
            "Direction: UL→LR = entry, LR→UL = exit. "
            "Tracks <8 frames marked unknown."
        )
        summary = write_outputs(
            self.track_store, self.video_path,
            self.output_dir, self.sample_rate, notes
        )

        elapsed = time.time() - t0
        print(f"[Done] {elapsed:.1f}s total | "
              f"{len(self.track_store.completed)} tracks classified")
        return summary
