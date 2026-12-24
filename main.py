"""Desktop hand-gesture detector for the Limitless JJK gesture lab.

Uses MediaPipe Tasks Vision (CPU delegate) for hand tracking and OpenCV for
the camera window. The classifier, dropout coasting, and gesture mapping match
the browser app in index.html.

Install:  pip install opencv-python mediapipe
Run:      python main.py
Quit:     q or Esc
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL = Path.home() / ".cache" / "jjk-gesture-lab" / "hand_landmarker.task"

LINKS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
TIPS = (4, 8, 12, 16, 20)

POWER_FOR_GESTURE = {
    "purple": "HOLLOW PURPLE",
    "void": "UNLIMITED VOID",
    "jogo": "DISASTER FLAMES",
    "mahito": "IDLE TRANSMUTATION",
    "hakari": "JACKPOT",
    "todo": "BOOGIE WOOGIE",
    "yuta": "RIKA / COPY",
    "choso": "PIERCING BLOOD",
    "maki": "HEAVENLY RESTRICTION",
    "open": "GOJO: BLUE",
    "pinch": "BLUE: CONDENSED",
    "two": "GOJO: RED",
    "three": "NANAMI: RATIO 7:3",
    "horns": "SUKUNA: MALEVOLENT SHRINE",
    "pinky": "NOBARA: RESONANCE",
    "point": "INUMAKI: CURSED SPEECH",
    "gun": "YUJI: DIVERGENT FIST",
    "thumb": "MEGUMI: TEN SHADOWS",
    "fist": "RELEASE",
    "other": "STANDBY",
    "none": "STANDBY",
}


# --------------------------------------------------------------------------- #
# Geometry and gesture classification (pure Python, no camera dependencies)
# --------------------------------------------------------------------------- #

def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def dist(a: Any, b: Any) -> float:
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (getattr(a, "z", 0) - getattr(b, "z", 0)) ** 2) ** 0.5


def finger_states(landmarks: list[Any]) -> tuple[bool, bool, bool, bool]:
    """Rotation-invariant finger extension from PIP straightness + wrist reach."""
    wrist = landmarks[0]
    states = []
    for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
        v1x, v1y = landmarks[pip].x - landmarks[mcp].x, landmarks[pip].y - landmarks[mcp].y
        v2x, v2y = landmarks[tip].x - landmarks[pip].x, landmarks[tip].y - landmarks[pip].y
        norm = (v1x * v1x + v1y * v1y) ** 0.5 * (v2x * v2x + v2y * v2y) ** 0.5 or 1e-4
        cos = (v1x * v2x + v1y * v2y) / norm
        reach = dist(landmarks[tip], wrist) / max(dist(landmarks[mcp], wrist), 1e-4)
        states.append(cos > 0.35 and reach > 1.25)
    return tuple(states)


def classify(landmarks: list[Any] | None) -> str:
    if not landmarks or len(landmarks) < 21:
        return "none"
    index, middle, ring, pinky = finger_states(landmarks)
    palm = max(dist(landmarks[0], landmarks[9]), 1e-4)
    count = sum((index, middle, ring, pinky))
    pinch = (
        dist(landmarks[4], landmarks[8]) / palm < 0.38
        and not middle and not ring and not pinky
        and dist(landmarks[8], landmarks[0]) / palm > 1.05
    )
    thumb_out = (
        dist(landmarks[4], landmarks[0]) / palm > 1.4
        and dist(landmarks[4], landmarks[5]) / palm > 0.72
    )

    if count >= 4:
        return "open"
    if pinch:
        return "pinch"
    if index and middle and ring and not pinky:
        return "three"
    if index and middle and not ring and not pinky:
        return "two"
    if index and not middle and not ring and pinky:
        return "horns"
    if not index and not middle and not ring and pinky:
        return "pinky"
    if index and not middle and not ring and not pinky:
        return "gun" if thumb_out else "point"
    if count == 0:
        return "thumb" if thumb_out else "fist"
    return "other"


def resolve_gesture(hands: Iterable[list[Any]], per_hand: list[str]) -> str:
    per_hand = list(per_hand)
    n = len(per_hand)
    if n == 0:
        return "none"
    has = lambda g: g in per_hand
    count = lambda g: per_hand.count(g)
    both_open = count("open") >= 2
    both_fists = count("fist") >= 2
    both_pinch = count("pinch") >= 2
    both_thumb = count("thumb") >= 2
    if n >= 2:
        if both_open:
            return "purple"
        if has("open") and has("fist"):
            return "void"
        if has("two") and has("point"):
            return "jogo"
        if both_pinch:
            return "mahito"
        if both_fists:
            return "hakari"
        if has("thumb") and has("fist"):
            return "todo"
        if both_thumb:
            return "yuta"
        if has("point") and has("pinky"):
            return "choso"
        if has("two") and has("fist"):
            return "maki"
    return per_hand[0]


def usable(hand: list[Any] | None) -> bool:
    if not hand or len(hand) < 21:
        return False
    palm = hand[9]
    if not (0.015 <= palm.x <= 0.985 and 0.015 <= palm.y <= 0.985):
        return False
    size = dist(hand[0], palm)
    return 0.022 <= size <= 0.75


@dataclass
class Tracker:
    """Dropout coasting, landmark easing, and time-based gesture hysteresis."""

    coast_ms: float = 350.0
    hold_ms: float = 220.0
    release_ms: float = 650.0
    ease: float = 0.42

    last_good: list[list[Any]] = field(default_factory=list)
    last_good_at: float = 0.0
    smooth: list[list[dict[str, float]]] = field(default_factory=list)
    stable: str = "none"
    stable_since: float = 0.0
    active_power: str = "STANDBY"

    def condition(self, raw: list[list[Any]], now_ms: float) -> list[list[Any]]:
        good = [h for h in raw if usable(h)]
        if good:
            self.last_good = good
            self.last_good_at = now_ms
            return good
        if self.last_good and now_ms - self.last_good_at < self.coast_ms:
            return self.last_good
        self.last_good = []
        return []

    def smooth_hands(self, found: list[list[Any]]) -> list[list[dict[str, float]]]:
        if not found:
            self.smooth = []
            return []
        if len(self.smooth) != len(found):
            self.smooth = [[{"x": p.x, "y": p.y, "z": getattr(p, "z", 0)} for p in h] for h in found]
            return self.smooth
        used: set[int] = set()
        result = []
        for hand in found:
            best, best_dist = -1, float("inf")
            for i, prev in enumerate(self.smooth):
                if i in used:
                    continue
                d = ((hand[9].x - prev[9]["x"]) ** 2 + (hand[9].y - prev[9]["y"]) ** 2) ** 0.5
                if d < best_dist:
                    best, best_dist = i, d
            if best >= 0:
                used.add(best)
            prev = self.smooth[best] if best >= 0 else [{"x": p.x, "y": p.y, "z": getattr(p, "z", 0)} for p in hand]
            result.append([
                {
                    "x": prev[j]["x"] + (p.x - prev[j]["x"]) * self.ease,
                    "y": prev[j]["y"] + (p.y - prev[j]["y"]) * self.ease,
                    "z": prev[j]["z"] + (getattr(p, "z", 0) - prev[j]["z"]) * self.ease,
                }
                for j, p in enumerate(hand)
            ])
        self.smooth = result
        return result

    def update(self, raw: list[list[Any]], now_ms: float) -> tuple[list[list[dict[str, float]]], list[str], str, str]:
        found = self.smooth_hands(self.condition(raw, now_ms))
        per_hand = [classify(h) for h in raw]
        gesture = resolve_gesture(raw, per_hand)

        if gesture != self.stable:
            self.stable = gesture
            self.stable_since = now_ms
        held = now_ms - self.stable_since
        if self.stable != "none" and held >= self.hold_ms:
            self.active_power = POWER_FOR_GESTURE.get(self.stable, "STANDBY")
        elif self.stable == "none" and held >= self.release_ms:
            self.active_power = "STANDBY"
        return found, per_hand, gesture, self.active_power


# --------------------------------------------------------------------------- #
# Camera, MediaPipe backend, and drawing
# --------------------------------------------------------------------------- #

def ensure_model(path: Path, url: str = MODEL_URL) -> Path:
    if path.is_file() and path.stat().st_size > 100_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading hand landmarker model to {path} ...", flush=True)
    tmp = path.with_suffix(".download")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(path)
    return path


def create_landmarker(model_path: Path, min_conf: float):
    try:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
    except ImportError as exc:
        raise SystemExit("MediaPipe is required: pip install mediapipe") from exc

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(ensure_model(model_path))),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=min_conf,
        min_hand_presence_confidence=min_conf,
        min_tracking_confidence=min(0.3, min_conf),
    )
    return vision.HandLandmarker.create_from_options(options)


def detect_hands(landmarker, rgb, timestamp_ms: int) -> list[list[Any]]:
    from mediapipe.tasks import python as mp_python

    image = mp_python.Image(mp_python.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(image, timestamp_ms)
    return list(getattr(result, "landmarks", None) or getattr(result, "hand_landmarks", None) or [])


def open_camera(requested: int | None):
    try:
        import cv2
    except ImportError as exc:
        raise SystemExit("OpenCV is required: pip install opencv-python") from exc

    indices = [requested] if requested is not None else [0, 1, 2]
    for index in indices:
        backend = cv2.CAP_V4L2 if os.name == "posix" and sys.platform.startswith("linux") else 0
        cap = cv2.VideoCapture(index, backend) if backend else cv2.VideoCapture(index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            return cap, index
        cap.release()
    raise SystemExit("No accessible camera found. Pass --camera INDEX to pick one explicitly.")


def draw_overlay(frame, hands, per_hand, gesture, power, mirror: bool, fps: float, conf: float):
    import cv2

    height, width = frame.shape[:2]

    def point(p):
        x = 1.0 - p["x"] if mirror else p["x"]
        return (int(x * width), int(p["y"] * height))

    for hand, kind in zip(hands, per_hand):
        color = (255, 120, 140) if kind in ("two", "horns", "pinky", "fist") else (140, 205, 255)
        for a, b in LINKS:
            cv2.line(frame, point(hand[a]), point(hand[b]), color, 2, cv2.LINE_AA)
        for i, p in enumerate(hand):
            cv2.circle(frame, point(p), 5 if i in TIPS else 3, (240, 248, 255), -1, cv2.LINE_AA)
        cx, cy = point(hand[9])
        cv2.circle(frame, (cx, cy), 44, color, 1, cv2.LINE_AA)

    cv2.rectangle(frame, (10, 10), (min(width - 10, 430), 88), (12, 14, 20), -1)
    cv2.putText(frame, f"POWER: {power}", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 232, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"GESTURE: {gesture.upper()}   HANDS: {len(hands)}/2", (20, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (160, 235, 205), 1, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.0f}   CONF>={conf:.2f}   q: quit", (20, 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 148, 168), 1, cv2.LINE_AA)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="JJK hand-gesture detector (OpenCV + MediaPipe CPU).")
    parser.add_argument("--camera", type=int, default=None, help="Camera index (default: auto-detect 0..2).")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to hand_landmarker.task.")
    parser.add_argument("--min-conf", type=float, default=0.4, help="Minimum detection/presence confidence.")
    parser.add_argument("--no-mirror", action="store_true", help="Show the unmirrored camera image.")
    parser.add_argument("--coast-ms", type=float, default=350.0, help="Keep the last hand through brief dropouts.")
    parser.add_argument("--hold-ms", type=float, default=220.0, help="Hold a gesture this long before activating.")
    parser.add_argument("--release-ms", type=float, default=650.0, help="Grace period before releasing a power.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import cv2
    except ImportError as exc:
        raise SystemExit("OpenCV is required: pip install opencv-python") from exc

    landmarker = create_landmarker(args.model, args.min_conf)
    cap, camera_index = open_camera(args.camera)
    tracker = Tracker(coast_ms=args.coast_ms, hold_ms=args.hold_ms, release_ms=args.release_ms)
    mirror = not args.no_mirror
    last_ts = 0
    fps = 0.0
    print(f"Using camera {camera_index}. Press q or Esc to quit.", flush=True)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera stopped providing frames.", file=sys.stderr)
                break
            now = time.perf_counter() * 1000.0
            fps = fps * 0.9 + (1000.0 / max(now - (last_ts or now - 16.7), 1.0)) * 0.1
            ts = int(max(now, last_ts + 1))
            last_ts = ts

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            try:
                raw = detect_hands(landmarker, rgb, ts)
                hands, per_hand, gesture, power = tracker.update(raw, now)
            except Exception as exc:  # a single bad frame must not kill the loop
                print(f"Tracking error: {exc}", file=sys.stderr)
                hands, per_hand, gesture, power = [], [], "none", "STANDBY"

            view = cv2.flip(frame, 1) if mirror else frame
            draw_overlay(view, hands, per_hand, gesture, power, mirror, fps, args.min_conf)
            cv2.imshow("Limitless - JJK Gesture Lab", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if hasattr(landmarker, "close"):
            landmarker.close()


if __name__ == "__main__":
    main()
