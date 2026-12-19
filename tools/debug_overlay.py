"""Inspect a separate trace recorded with tools/benchmark.py --trace."""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np

MASK_NAMES = ("alpha", "mouth", "eyes", "brows", "cheeks", "model_mask", "glasses_rim", "hand_change")


@dataclass(slots=True)
class Observation:
    index: int
    sequence: int
    raw: np.ndarray
    detection: Any
    mesh: np.ndarray | None
    view: tuple[float, float, float] | None = None
    depth: np.ndarray | None = None
    started_at: float = field(default_factory=time.perf_counter)
    masks: dict[str, np.ndarray] = field(default_factory=dict)

    def place_mask(self, key: str, mask: np.ndarray, left: int, top: int) -> None:
        height, width = mask.shape
        layer = self.masks.setdefault(key, np.zeros(self.raw.shape[:2], np.float32))
        region = layer[top:top + height, left:left + width]
        if left >= 0 and top >= 0 and region.shape == mask.shape:
            np.add(region, mask, out=region)

    def restore_native_masks(self, scale: float) -> None:
        """Follow the compositor's pixel-center mapping for pre-expansion mattes."""
        if not 0.0 < scale < 1.0:
            return
        height, width = self.raw.shape[:2]
        h, w = round(height * scale), round(width * scale)
        shift = (scale - 1.0) * 0.5
        native_to_render = np.float32(((scale, 0, shift), (0, scale, shift)))
        # The final blend alpha is already on the native grid.
        for key in ("mouth", "eyes", "brows", "cheeks"):
            if key in self.masks:
                self.masks[key] = cv2.warpAffine(
                    self.masks[key][:h, :w], native_to_render, (width, height),
                    flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
                )


class TraceRecorder:
    """Record actual mattes and model crops in an untimed replay."""

    def __init__(self, path: Path, *, stride: int = 12, limit: int = 24) -> None:
        self.path = path
        self.stride = stride
        self.limit = limit
        self._lock = threading.Lock()
        self._textures: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._pending: dict[int, dict[str, Any]] = {}
        self._published: list[dict[str, Any]] = []
        self._latest = -stride
        self._last_state: str | None = None
        self._current: Observation | None = None

    def texture(self, sequence: int, frame: np.ndarray, meta: dict[str, Any]) -> None:
        mat = meta.get("crop_mat")
        texture = meta.get("face_crop")
        if mat is None or texture is None:
            return
        crop_h, crop_w = texture.shape[:2]
        aligned = cv2.warpAffine(frame, mat, (crop_w, crop_h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT_101)
        model_stages = dict(meta.get("_benchmark_stage_ms", {}))
        for stage in ("generator_ms", "postprocess_ms", "composite_ms"):
            if meta.get(stage) is not None:
                model_stages[stage] = meta[stage]
        with self._lock:
            self._textures[sequence] = {
                "aligned": aligned, "model_mask": meta.get("crop_mask"),
                "glasses_rim": meta.get("crop_rim"), "model_stages": model_stages,
            }
            if len(self._textures) > 8:
                self._textures.popitem(last=False)

    @contextmanager
    def observe(self, index: int, sequence: int, frame: np.ndarray, detection: Any,
                mesh: np.ndarray | None, *, view: tuple[float, float, float] | None = None,
                depth: np.ndarray | None = None) -> Iterator[None]:
        if index < self._latest or len(self._published) >= self.limit:
            yield
            return
        observation = Observation(index, sequence, frame, detection, mesh,
                                  view=view if mesh is not None else None,
                                  depth=depth if mesh is not None else None)
        self._current = observation
        if index < self._latest + self.stride and self._last_state == "pasted":
            # A hold needs the raw image and decision only. Keep intervening
            # successful renders free of the expensive matte instrumentation.
            try:
                yield
            finally:
                self._current = None
            return
        from imageguard.evaluation import tracker_compositor as comp

        owner_thread = threading.get_ident()
        blend_linear = cv2.blendLinear

        def blend(first: Any, camera: np.ndarray, weights: np.ndarray, *args: Any, **kwargs: Any) -> Any:
            if threading.get_ident() == owner_thread and np.shares_memory(camera, frame):
                offset = camera.ctypes.data - frame.ctypes.data
                top, row_bytes = divmod(offset, frame.strides[0])
                left, remainder = divmod(row_bytes, frame.strides[1])
                if remainder == 0:
                    observation.place_mask("alpha", weights, left, top)
            return blend_linear(first, camera, weights, *args, **kwargs)

        def record(function: Any, key: str, x_at: int, y_at: int) -> Any:
            def region(alpha: np.ndarray, *args: Any, **kwargs: Any) -> Any:
                if threading.get_ident() != owner_thread:
                    return function(alpha, *args, **kwargs)
                before = alpha.copy()
                result = function(alpha, *args, **kwargs)
                observation.place_mask(key, np.maximum(before - alpha, 0), args[x_at], args[y_at])
                return result
            return region

        try:
            with (
                patch.object(cv2, "blendLinear", blend),
                patch.object(comp, "_keep_visible_mouth", record(comp._keep_visible_mouth, "mouth", 1, 2)),
                patch.object(comp, "_preserve_eye", record(comp._preserve_eye, "eyes", 1, 2)),
                patch.object(comp, "_keep_visible_eyes", record(comp._keep_visible_eyes, "brows", 4, 5)),
                patch.object(comp, "_preserve_revealed_cheeks", record(comp._preserve_revealed_cheeks, "cheeks", 3, 4)),
            ):
                yield
        finally:
            self._current = None

    def finish(self, result: Any) -> None:
        observation = self._current
        if observation is None or result is None:
            return
        state = result[1].get("compositor_state")
        if state not in ("held", "pasted"):
            return
        if state == self._last_state and observation.index < self._latest + self.stride:
            return
        gap = result[1].get("seq_gap")
        texture_sequence = observation.sequence - gap if isinstance(gap, int) else None
        masks = observation.masks
        if "eyes" in masks and "brows" in masks:
            masks["brows"] = np.maximum(masks["brows"] - masks["eyes"], 0)
        observation.restore_native_masks(result[1].get("render_scale") or 1.0)
        with self._lock:
            texture = self._textures.get(texture_sequence, {}) if state == "pasted" else {}
            self._pending[observation.index] = {
                "observation": observation, "pose_gap": gap, "texture": texture,
                "paste_ms": (time.perf_counter() - observation.started_at) * 1000,
                "decision": result[1], "state": state,
                "before_hand": result[0][0].copy() if state == "pasted" else None,
            }
            if len(self._pending) > 4:
                self._pending.pop(next(iter(self._pending)))

    def publish(self, index: int, output: np.ndarray, latency_ms: float) -> None:
        with self._lock:
            entry = self._pending.pop(index, None)
            if entry is None or index < self._latest or len(self._published) >= self.limit:
                return
            # The render worker updates this decision in place after composition.
            if not entry["decision"].get("hand_pixels"):
                entry["before_hand"] = None
            self._published.append({**entry, "output": output, "latency_ms": latency_ms})
            self._latest = index
            self._last_state = entry["state"]

    def close(self) -> None:
        self.path.mkdir(parents=True, exist_ok=False)
        index = []
        for entry in self._published:
            observation: Observation = entry["observation"]
            texture = entry["texture"]
            arrays = {"raw": observation.raw, "output": entry["output"]}
            if entry["before_hand"] is not None:
                arrays["before_hand"] = entry["before_hand"]
                changed = np.any(entry["before_hand"] != entry["output"], axis=2)
                arrays["hand_change"] = changed.astype(np.uint8) * 255
            if observation.detection is not None:
                arrays["bbox"] = np.asarray(observation.detection[0])
                arrays["anchors"] = np.asarray(observation.detection[2])
            if observation.mesh is not None:
                arrays["mesh"] = observation.mesh
                if observation.view is not None:
                    arrays["view"] = np.asarray(observation.view, dtype=np.float32)
                if observation.depth is not None:
                    arrays["depth"] = observation.depth
            for key in ("aligned", "model_mask", "glasses_rim"):
                if texture.get(key) is not None:
                    arrays[key] = texture[key]
            for key, mask in observation.masks.items():
                arrays[key] = np.rint(np.clip(mask, 0, 1) * 255).astype(np.uint8)
            name = f"frame-{observation.index:05d}.npz"
            if index and index[-1]["index"] == observation.index:
                # An exact refinement may replace a held preview of the same capture.
                name = f"frame-{observation.index:05d}-update-{len(index)}.npz"
            np.savez_compressed(self.path / name, **arrays)
            decision = entry["decision"]
            index.append({
                "file": name, "index": observation.index, "model_gap": entry["pose_gap"],
                "state": entry["state"], "reason": decision.get("reason"),
                "exact_mesh": observation.mesh is not None,
                "hands": decision.get("hands", 0), "hand_pixels": decision.get("hand_pixels", 0),
                "hand_ms": decision.get("hand_ms"), "hand_timeout": bool(decision.get("hand_timeout")),
                "latency_ms": round(entry["latency_ms"], 2), "paste_ms": round(entry["paste_ms"], 2),
                "model_stages": texture.get("model_stages", {}),
            })
        (self.path / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


def tint(frame: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    strength = mask.astype(np.float32) * (0.60 / 255 if mask.dtype == np.uint8 else 0.60)
    return np.rint(frame * (1 - strength[:, :, None]) + strength[:, :, None] * color).astype(np.uint8)


def _fit_panel(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Center a camera frame or a cropped face without distorting its geometry."""
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    size = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale <= 1 else cv2.INTER_LINEAR)
    if size == (width, height):
        return resized
    x, y = (width - size[0]) // 2, (height - size[1]) // 2
    return cv2.copyMakeBorder(
        resized, y, height - size[1] - y, x, width - size[0] - x, cv2.BORDER_CONSTANT, value=(24, 26, 32),
    )


def render_panel(path: Path, entry: dict[str, Any], mask: str = "alpha", *, overlay: bool = True) -> np.ndarray:
    name = entry["file"]
    if Path(name).name != name or not name.endswith(".npz"):
        raise ValueError("Invalid trace frame file name")
    with np.load(path / name, allow_pickle=False) as frame:
        raw, output = frame["raw"], frame["output"]
        hand_view = mask == "hand_change" and "before_hand" in frame
        aligned = frame["before_hand"] if hand_view else frame.get("aligned")
        if overlay:
            if "bbox" in frame:
                x, y, w, h = (int(x) for x in frame["bbox"])
                cv2.rectangle(raw, (x, y), (x + w, y + h), (60, 210, 90), 2)
            if "mesh" in frame:
                for x, y in np.rint(frame["mesh"]).astype(int):
                    cv2.circle(raw, (x, y), 1, (30, 200, 235), -1)
            if "anchors" in frame:
                for x, y in np.rint(frame["anchors"]).astype(int):
                    cv2.circle(raw, (x, y), 4, (20, 240, 250), 1, cv2.LINE_AA)
            if mask in frame:
                if mask in ("model_mask", "glasses_rim") and aligned is not None:
                    aligned = tint(aligned, frame[mask], (80, 80, 250))
                elif frame[mask].shape == output.shape[:2]:
                    output = tint(output, frame[mask], (60, 85, 250))
        has_mask = mask in frame
        raw = _fit_panel(raw, 512, 288)
        output = _fit_panel(output, 512, 288)
        crop_size = (256, 144) if hand_view else (256, 256)
        crop = _fit_panel(aligned, *crop_size) if aligned is not None else None
    panel = np.full((396, 1320, 3), (24, 26, 32), np.uint8)
    panel[47:335, 14:526] = raw
    panel[47:335, 539:1051] = output
    if crop is not None:
        panel[47:47 + crop.shape[0], 1059:1315] = crop

    def label(content: str, x: int, y: int, size: float = 0.53) -> None:
        cv2.putText(panel, content, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size,
                    (227, 233, 243), 1, cv2.LINE_AA)

    label("CAMERA GOC", 14, 32)
    held = entry.get("state") == "held"
    label("TAM NGUNG GHEP" if held else "MAT GHEP", 539, 32)
    if held:
        label(str(entry.get("reason") or "held"), 1059, 32)
    else:
        label("TRUOC KHI GIU TAY" if hand_view else "CROP SAU CAN", 1059, 32)
    if "exact_mesh" in entry:
        label("Luoi dung khung" if entry["exact_mesh"] else "Thieu luoi dung khung", 1059, 323)
    selected = mask if has_mask else f"{mask} (n/a on this frame)"
    label(f"Frame {entry['index']}    Mask {selected}    Model gap {entry['model_gap']} frames", 14, 357)
    model = entry["model_stages"]
    metrics = "  ".join(f"{name} {model[name]:.1f}" for name in ("align", "generator_ms", "model_mask") if name in model)
    if entry.get("latency_ms"):
        label(f"Trace only (ms)   capture to Qt {entry['latency_ms']:.1f}   paste {entry['paste_ms']:.1f}   {metrics}", 14, 378)
    else:
        label("Anh da luu - khong do thoi gian thuc", 14, 378)
    return panel


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Trace directory containing index.json")
    parser.add_argument("--frame", type=int, default=0, help="Position in the trace index")
    parser.add_argument("--mask", choices=MASK_NAMES, default="alpha")
    parser.add_argument("--export", type=Path, help="Write a PNG instead of opening the viewer")
    args = parser.parse_args()
    entries = json.loads((args.trace / "index.json").read_text(encoding="utf-8"))
    if not 0 <= args.frame < len(entries):
        parser.error("The trace has no frame at that position")
    if args.export:
        panel = render_panel(args.trace, entries[args.frame], args.mask)
        ok, data = cv2.imencode(".png", panel)
        if not ok:
            raise RuntimeError("Could not encode the panel")
        with args.export.open("xb") as out:
            out.write(data.tobytes())
        return 0

    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut
    from PySide6.QtWidgets import QApplication, QDialog, QLabel, QVBoxLayout

    app = QApplication([])
    window = QDialog()
    window.setWindowTitle("ImageGuard | Xem mốc và vùng mặt ghép")
    layout = QVBoxLayout(window)
    headline = QLabel("← → Chuyển ảnh   ·   M Đổi lớp phủ   ·   D Bật/tắt lớp phủ   ·   Space Phát/dừng")
    canvas = QLabel()
    layout.addWidget(headline)
    layout.addWidget(canvas)
    position, selected, overlay = args.frame, MASK_NAMES.index(args.mask), True
    timer = QTimer(window)
    timer.setInterval(400)

    def redraw() -> None:
        panel = render_panel(args.trace, entries[position], MASK_NAMES[selected], overlay=overlay)
        h, w = panel.shape[:2]
        canvas.setPixmap(QPixmap.fromImage(QImage(panel.data, w, h, w * 3, QImage.Format.Format_BGR888).copy()))

    def step(delta: int) -> None:
        nonlocal position
        position = (position + delta) % len(entries)
        redraw()

    def cycle_mask() -> None:
        nonlocal selected
        selected = (selected + 1) % len(MASK_NAMES)
        redraw()

    def toggle() -> None:
        nonlocal overlay
        overlay = not overlay
        redraw()

    def play() -> None:
        if timer.isActive():
            timer.stop()
        else:
            timer.start()

    timer.timeout.connect(lambda: step(1))
    shortcuts = [QShortcut(QKeySequence(key), window) for key in ("Left", "Right", "M", "D", "Space")]
    for shortcut, handler in zip(shortcuts, (lambda: step(-1), lambda: step(1), cycle_mask, toggle, play), strict=True):
        shortcut.activated.connect(handler)
    redraw()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
