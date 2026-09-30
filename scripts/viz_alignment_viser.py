"""Interactive 3D viewer: every series of one study placed in DICOM patient space (Viser).

What it is for: seeing, before any 3D model is built, that the 5-6 series of a knee study
(sagittal / coronal / axial, FS / non-FS / T1) land on the same anatomy when placed by their
headers alone - and that the geometry code the 3D lift will reuse (`src/lift3d/geometry.py`)
does what it claims.

Scene (units: 1 = 100 mm, origin = mean of the series centres, LPS axes: +x patient left,
+y posterior, +z head):
  - one textured plane per series at its current slice, outlined in the plane colour
    (sagittal red, coronal green, axial blue)
  - thin outlines of every slice of every stack; bright = slices the 24-slice cache samples
    (band 0.20-0.80), dim = slices the current model never sees
  - yellow square: the 130 mm pixel-centre crop the model actually encodes
  - white wireframe: the planned 3D grid (32^3 @ 4.5 mm) in the reference series' axes
  - a draggable cursor; with "link slices to cursor" every series jumps to the slice
    through that point, so one anatomical point can be checked in all planes at once

2D registration panel: the reference series' current slice, with a second series resampled
at the SAME patient coordinates through `patient_to_index` (the operation the 3D lift will
use). Checkerboard / magenta-green overlay make a shift visible; "estimate shift" runs an
NMI grid search (+-6 mm, 2 mm then 1 mm) and reports the best translation in the reference
series' axes.

Usage:
  uv run --group viz python scripts/viz_alignment_viser.py [--study UID] [--port 8090]
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "8")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
import thread_guard  # noqa: F401,E402

import monitor_hook  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import viser  # noqa: E402
import viser.transforms as vtf  # noqa: E402
from scipy.ndimage import map_coordinates, zoom  # noqa: E402

from lift3d.geometry import (SeriesGeometry, load_series_geometry,  # noqa: E402
                             load_series_volume, study_laterality)
from rsna_baseline.config import (CROP_MM, LAT_MIN_OFFSET_MM, SLICE_BAND,  # noqa: E402
                                  TARGETS)

SCALE = 0.01                      # scene units per mm
CACHE_SLICES = 24                 # k_cache of cache/dualstage_24sl_336px
GRID_N, GRID_MM = 32, 4.5         # planned 3D grid; 144 mm cube
PLANE_COLOR = {"Sagittal": (235, 80, 80), "Coronal": (80, 205, 110), "Axial": (90, 145, 245)}
DIM = (90, 90, 90)
CROP_COLOR = (250, 210, 40)


@dataclass
class Series:
    uid: str
    plane: str
    fluid: int
    fatsat: int
    geom: SeriesGeometry
    volume: np.ndarray
    window: tuple[float, float]
    label: str
    cached_idx: np.ndarray            # slice indices the 24-slice cache reads
    current: int = 0
    handles: list = field(default_factory=list)


def cached_slice_indices(n: int) -> np.ndarray:
    """Replicates `rsna_baseline.data.dicom_read.read_slot` slice selection (before padding)."""
    lo, hi = int(SLICE_BAND[0] * (n - 1)), int(SLICE_BAND[1] * (n - 1))
    if hi <= lo:
        return np.array([n // 2])
    return np.unique(np.linspace(lo, hi, CACHE_SLICES).astype(int))


def to_scene(points_mm: np.ndarray, origin_mm: np.ndarray) -> np.ndarray:
    return (np.asarray(points_mm) - origin_mm) * SCALE


def frame_wxyz(g: SeriesGeometry) -> np.ndarray:
    # Viser draws an image with column index along local +X and row index along local +Y
    # (its mesh is rotated pi about X after a flipY texture load), so the DICOM axes
    # [r, c, n] are exactly the handle's rotation.
    return vtf.SO3.from_matrix(np.stack([g.row_dir, g.col_dir, g.normal], axis=1)).wxyz


def to_uint8(img: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    lo, hi = window
    return (np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def nmi(a: np.ndarray, b: np.ndarray, bins: int = 32) -> float:
    h, _, _ = np.histogram2d(a, b, bins=bins)
    p = h / h.sum()
    ent = lambda q: float(-np.sum(q[q > 0] * np.log(q[q > 0])))  # noqa: E731
    return (ent(p.sum(1)) + ent(p.sum(0))) / ent(p)


class Viewer:
    def __init__(self, server: viser.ViserServer, series_csv: pd.DataFrame, data_root: Path,
                 labels: pd.DataFrame | None, gold: pd.DataFrame, hard_ids: list[str],
                 max_tex: int):
        self.server, self.series_csv, self.data_root = server, series_csv, data_root
        self.labels, self.gold, self.hard_ids, self.max_tex = labels, gold, hard_ids, max_tex
        self.studies = sorted(series_csv.StudyInstanceUID.unique())
        self.series: list[Series] = []
        self.origin = np.zeros(3)
        self.lock = threading.Lock()
        self.series_gui: list = []
        self.scene_static: list = []
        self._build_static_gui()

    # ------------------------------------------------------------------ GUI
    def _build_static_gui(self) -> None:
        gui = self.server.gui
        with gui.add_folder("Study"):
            self.study_text = gui.add_text("StudyInstanceUID", "")
            load = gui.add_button("Load")
            rand = gui.add_button("Random study")
            rand_hard = gui.add_button("Random hard-cohort study")
            self.info = gui.add_markdown("")
        load.on_click(lambda _: self.load_study(self.study_text.value.strip()))
        rand.on_click(lambda _: self.load_study(random.choice(self.studies)))
        rand_hard.on_click(lambda _: self.load_study(random.choice(self.hard_ids)))

        with gui.add_folder("Display"):
            self.link = gui.add_checkbox("Link slices to cursor", True)
            self.show_outlines = gui.add_checkbox("All-slice outlines", True)
            self.show_crop = gui.add_checkbox("130 mm model crop", True)
            self.show_grid = gui.add_checkbox("Planned 3D grid", True)
            center_btn = gui.add_button("Cursor to centre")
        for cb in (self.show_outlines, self.show_crop, self.show_grid):
            cb.on_update(lambda _: self.refresh_overlays())
        center_btn.on_click(lambda _: self._set_cursor(np.zeros(3)))

        with gui.add_folder("2D registration check"):
            self.ref_dd = gui.add_dropdown("Reference", ["-"])
            self.mov_dd = gui.add_dropdown("Resampled", ["-"])
            self.mode_dd = gui.add_dropdown("Mode", ["checkerboard", "magenta-green", "resampled only"])
            self.checker = gui.add_slider("Checker (mm)", 4, 40, 2, 16)
            est = gui.add_button("Estimate shift (NMI)")
            self.reg_img = gui.add_image(np.zeros((64, 64, 3), np.uint8), label="ref | resampled")
            self.reg_md = gui.add_markdown("")
        for h in (self.ref_dd, self.mov_dd, self.mode_dd, self.checker):
            h.on_update(lambda _: self.render_registration())
        est.on_click(lambda _: self.estimate_shift())

        self.cursor = self.server.scene.add_transform_controls(
            "/cursor", scale=0.35, disable_rotations=True)
        self.cursor.on_update(lambda _: self.on_cursor())
        self.server.scene.add_icosphere("/cursor/dot", radius=0.02, color=(255, 255, 255))
        self.server.scene.set_up_direction("+z")
        self.axes_handles = [self.server.scene.add_frame("/axes", axes_length=0.25, axes_radius=0.006)]
        for text, pos in (("+x patient L", (0.3, 0, 0)), ("+y posterior", (0, 0.3, 0)),
                          ("+z head", (0, 0, 0.3))):
            self.axes_handles.append(self.server.scene.add_label(f"/axes/{text}", text, position=pos))

    # ------------------------------------------------------------------ loading
    def load_study(self, uid: str) -> None:
        if uid not in set(self.studies):
            self.info.content = f"**Unknown study** `{uid}`"
            return
        with self.lock:
            self.info.content = f"Loading `{uid[-12:]}` ..."
            rows = self.series_csv[self.series_csv.StudyInstanceUID == uid]
            loaded, errors = [], []

            def load(row) -> Series:
                path = self.data_root / uid / row.SeriesInstanceUID
                geom = load_series_geometry(str(path))
                vol = load_series_volume(geom)
                cached = cached_slice_indices(geom.n_slices)
                lo, hi = np.percentile(vol[cached], [1, 99])
                tag = f"{row.Anatomical_Plane[:3].upper()} {'FS' if row.Fat_Suppression else 'noFS'}" \
                      f"{' fluid' if row.Fluid_Sensitive else ''} - {geom.description[:28]}"
                return Series(uid=row.SeriesInstanceUID, plane=row.Anatomical_Plane,
                              fluid=int(row.Fluid_Sensitive), fatsat=int(row.Fat_Suppression),
                              geom=geom, volume=vol, window=(float(lo), float(hi)),
                              label=tag, cached_idx=cached, current=geom.n_slices // 2)

            with ThreadPoolExecutor(max_workers=6) as pool:
                futures = {pool.submit(load, r): r for r in rows.itertuples(index=False)}
                for fut, row in futures.items():
                    try:
                        loaded.append(fut.result())
                    except Exception as exc:  # reported in the panel, not swallowed
                        errors.append(f"{row.Anatomical_Plane} `{row.SeriesInstanceUID[-8:]}`: {exc}")
                        print(f"[viewer] series failed: {row.SeriesInstanceUID}: {exc!r}", flush=True)
            loaded.sort(key=lambda s: ({"Sagittal": 0, "Coronal": 1, "Axial": 2}.get(s.plane, 3),
                                       -s.fatsat, -s.fluid))
            self._clear_study()
            self.series = loaded
            self.study_text.value = uid
            if not loaded:
                self.info.content = "**No series could be loaded.**\n\n" + "\n\n".join(errors)
                return
            self.origin = np.mean([s.geom.center() for s in loaded], axis=0)
            self._build_study_scene_and_gui()
            self._write_info(uid, errors)
            self._set_cursor(np.zeros(3))
            self.render_registration()

    def _clear_study(self) -> None:
        for s in self.series:
            for h in s.handles:
                h.remove()
        for h in self.series_gui + self.scene_static:
            h.remove()
        self.series_gui, self.scene_static = [], []

    def _write_info(self, uid: str, errors: list[str]) -> None:
        side, source = study_laterality([s.geom for s in self.series], LAT_MIN_OFFSET_MM)
        lines = [f"`...{uid[-16:]}`", f"**{len(self.series)} series** - laterality **{side}** ({source})"]
        if uid in set(self.hard_ids):
            lines.append("**hard cohort**")
        if self.labels is not None and uid in self.labels.index:
            row = self.labels.loc[uid]
            pos = [t for t in TARGETS if row.get(f"{t}__verdict") == "YES"]
            lines.append("report_labels_v2 YES: " + (", ".join(pos) if pos else "none"))
        if uid in self.gold.index:
            g = self.gold.loc[uid, TARGETS].dropna()
            if len(g):
                lines.append("gold: " + ", ".join(f"{t}={int(v)}" for t, v in g.items()))
        for s in self.series:
            g = s.geom
            lines.append(f"- {s.label}: {g.n_slices} sl, gap {g.slice_gap:.1f} mm, "
                         f"px {g.spacing_rc[0]:.2f} mm, {g.shape_rc[0]}x{g.shape_rc[1]}")
        lines += [f"- **failed** {e}" for e in errors]
        self.info.content = "\n\n".join(lines[:4]) + "\n\n" + "\n".join(lines[4:])

    def _build_study_scene_and_gui(self) -> None:
        gui, scene = self.server.gui, self.server.scene
        labels = [f"{i}: {s.label}" for i, s in enumerate(self.series)]
        self.ref_dd.options = labels
        self.mov_dd.options = labels
        self.ref_dd.value = labels[0]
        self.mov_dd.value = labels[1] if len(labels) > 1 else labels[0]

        for i, s in enumerate(self.series):
            folder = gui.add_folder(f"Series {i}: {s.label}", expand_by_default=False)
            with folder:
                vis = gui.add_checkbox("Visible", True)
                sl = gui.add_slider("Slice", 0, s.geom.n_slices - 1, 1, s.current)
            vis.on_update(lambda e, i=i: self._set_visible(i, e.target.value))
            sl.on_update(lambda e, i=i: self._set_slice(i, int(e.target.value)))
            self.series_gui.append(folder)
            s.handles = [None, None, None, None]   # image, current outline, crop, stack outlines
            s.gui_visible, s.gui_slider = vis, sl
            self._draw_stack_outlines(i)
            self._draw_slice(i)

        ref = self.series[0].geom
        box = scene.add_box("/grid", color=(235, 235, 235),
                            dimensions=(GRID_N * GRID_MM * SCALE,) * 3, wireframe=True,
                            wxyz=frame_wxyz(ref), position=to_scene(ref.center(), self.origin),
                            visible=self.show_grid.value)
        self.scene_static.append(box)

    # ------------------------------------------------------------------ drawing
    def _draw_stack_outlines(self, i: int) -> None:
        s = self.series[i]
        segs, cols = [], []
        cached = set(s.cached_idx.tolist())
        color = PLANE_COLOR.get(s.plane, (200, 200, 200))
        for k in range(s.geom.n_slices):
            c = to_scene(s.geom.slice_corners(k), self.origin)
            for a in range(4):
                segs.append([c[a], c[(a + 1) % 4]])
                cols.append([color if k in cached else DIM] * 2)
        h = self.server.scene.add_line_segments(
            f"/series/{i}/stack", np.asarray(segs, np.float32), np.asarray(cols, np.uint8),
            thickness=1.0, thickness_units="screen", visible=self.show_outlines.value)
        s.handles[3] = h

    def _draw_slice(self, i: int) -> None:
        s, g = self.series[i], self.series[i].geom
        k = s.current
        img = to_uint8(s.volume[k], s.window)
        factor = self.max_tex / max(img.shape)
        if factor < 1:
            img = zoom(img, factor, order=1)
        R, C = g.shape_rc
        dr, dc = g.spacing_rc
        centre = g.pixel_to_patient(k, (R - 1) / 2, (C - 1) / 2)
        visible = s.gui_visible.value
        s.handles[0] = self.server.scene.add_image(
            f"/series/{i}/slice", np.repeat(img[..., None], 3, axis=2),
            render_width=C * dc * SCALE, render_height=R * dr * SCALE, format="jpeg",
            jpeg_quality=90, wxyz=frame_wxyz(g), position=to_scene(centre, self.origin),
            cast_shadow=False, receive_shadow=False, visible=visible)
        color = PLANE_COLOR.get(s.plane, (200, 200, 200))
        c = to_scene(g.slice_corners(k), self.origin)
        s.handles[1] = self.server.scene.add_line_segments(
            f"/series/{i}/current", np.asarray([[c[a], c[(a + 1) % 4]] for a in range(4)], np.float32),
            color, thickness=3.0, thickness_units="screen", visible=visible)
        q = to_scene(g.inplane_square_corners(k, CROP_MM), self.origin)
        s.handles[2] = self.server.scene.add_line_segments(
            f"/series/{i}/crop", np.asarray([[q[a], q[(a + 1) % 4]] for a in range(4)], np.float32),
            CROP_COLOR, thickness=2.0, thickness_units="screen",
            visible=visible and self.show_crop.value)

    def _set_visible(self, i: int, value: bool) -> None:
        s = self.series[i]
        s.handles[0].visible = value
        s.handles[1].visible = value
        s.handles[2].visible = value and self.show_crop.value
        s.handles[3].visible = value and self.show_outlines.value

    def _set_slice(self, i: int, k: int) -> None:
        if not (0 <= i < len(self.series)) or self.series[i].current == k:
            return
        self.series[i].current = k
        self._draw_slice(i)
        if i in (self._ref_index(), self._mov_index()):
            self.render_registration()

    def refresh_overlays(self) -> None:
        for s in self.series:
            on = s.gui_visible.value
            s.handles[2].visible = on and self.show_crop.value
            s.handles[3].visible = on and self.show_outlines.value
        for h in self.scene_static:
            h.visible = self.show_grid.value

    # ------------------------------------------------------------------ cursor
    def _set_cursor(self, scene_pos: np.ndarray) -> None:
        self.cursor.position = tuple(float(x) for x in scene_pos)
        self.on_cursor()

    def on_cursor(self) -> None:
        if not self.series or not self.link.value:
            return
        p_mm = np.asarray(self.cursor.position) / SCALE + self.origin
        for i, s in enumerate(self.series):
            k = int(np.clip(np.rint(s.geom.patient_to_index(p_mm)[0]), 0, s.geom.n_slices - 1))
            s.gui_slider.value = k
            # Called explicitly rather than trusting the slider's on_update to fire for a
            # server-side assignment; _set_slice is a no-op when k is already current.
            self._set_slice(i, k)

    # ------------------------------------------------------------------ 2D registration
    def _ref_index(self) -> int:
        return int(self.ref_dd.value.split(":")[0]) if ":" in self.ref_dd.value else -1

    def _mov_index(self) -> int:
        return int(self.mov_dd.value.split(":")[0]) if ":" in self.mov_dd.value else -1

    def _sample_pair(self, step_mm: float, shift_mm: np.ndarray, ref_i: int | None = None,
                     mov_i: int | None = None):
        ref = self.series[self._ref_index() if ref_i is None else ref_i]
        mov = self.series[self._mov_index() if mov_i is None else mov_i]
        g = ref.geom
        R, C = g.shape_rc
        dr, dc = g.spacing_rc
        rows = np.arange(0, R * dr, step_mm) / dr
        cols = np.arange(0, C * dc, step_mm) / dc
        rr, cc = np.meshgrid(rows, cols, indexing="ij")
        ref_img = map_coordinates(ref.volume[ref.current], [rr.ravel(), cc.ravel()], order=1)
        pts = g.pixel_to_patient(np.full(rr.size, ref.current), rr.ravel(), cc.ravel())
        shift_world = shift_mm @ np.stack([g.row_dir, g.col_dir, g.normal])  # ref axes -> LPS
        idx = mov.geom.patient_to_index(pts + shift_world)
        S, MR, MC = mov.volume.shape
        valid = ((idx[:, 0] >= 0) & (idx[:, 0] <= S - 1) & (idx[:, 1] >= 0)
                 & (idx[:, 1] <= MR - 1) & (idx[:, 2] >= 0) & (idx[:, 2] <= MC - 1))
        mov_img = np.zeros(rr.size, np.float32)
        if valid.any():
            mov_img[valid] = map_coordinates(mov.volume, idx[valid].T, order=1)
        return ref, mov, rr.shape, ref_img, mov_img, valid

    def render_registration(self) -> np.ndarray | None:
        """Update the 2D panel for the dropdown pair; returns the RGB image it shows."""
        if self._ref_index() < 0 or self._mov_index() < 0 or not self.series:
            return None
        ref, mov, shape, a, b, valid = self._sample_pair(1.0, np.zeros(3))
        a8 = to_uint8(a, ref.window).reshape(shape)
        b8 = to_uint8(b, mov.window).reshape(shape)
        v = valid.reshape(shape)
        mode = self.mode_dd.value
        if mode == "checkerboard":
            n = int(self.checker.value)
            yy, xx = np.indices(shape)
            use_b = (((yy // n) + (xx // n)) % 2 == 1) & v
            out = np.where(use_b, b8, a8)
            rgb = np.stack([out] * 3, axis=-1)
        elif mode == "magenta-green":
            rgb = np.stack([a8, np.where(v, b8, 0), a8], axis=-1)
        else:
            rgb = np.stack([np.where(v, b8, 0)] * 3, axis=-1)
        rgb = rgb.astype(np.uint8)
        self.reg_img.image = rgb
        self.reg_md.content = (f"ref slice {ref.current}/{ref.geom.n_slices - 1}, "
                               f"resampled from {mov.label[:20]} - coverage {valid.mean():.0%}; "
                               f"1 px = 1 mm")
        return rgb

    def estimate_shift(self) -> None:
        ref_i, mov_i = self._ref_index(), self._mov_index()
        if ref_i < 0 or ref_i == mov_i:
            self.reg_md.content = "Pick two different series."
            return
        self.reg_md.content = "estimating ..."
        t0 = time.time()
        base, best_val, best_shift = self.compute_shift(ref_i, mov_i)
        self.reg_md.content = (
            f"NMI at header pose **{base:.3f}**; best **{best_val:.3f}** at shift "
            f"(r, c, n) = ({best_shift[0]:+.0f}, {best_shift[1]:+.0f}, {best_shift[2]:+.0f}) mm, "
            f"|shift| {np.linalg.norm(best_shift):.1f} mm ({time.time() - t0:.1f} s). "
            f"Axes are the reference series' column / row / normal directions; the resampled "
            f"series' own slice gap limits accuracy along its normal.")

    def compute_shift(self, ref_i: int, mov_i: int) -> tuple[float, float, np.ndarray]:
        """-> (NMI at header pose, best NMI, best shift in the ref series' (r, c, n) axes, mm).

        Uses the reference series' CURRENT slice. Grid +-6 mm @ 2 mm, then +-1 mm @ 1 mm.
        """

        def score(shift: np.ndarray) -> float:
            _, _, _, a, b, valid = self._sample_pair(2.0, shift, ref_i, mov_i)
            return nmi(a[valid], b[valid]) if valid.sum() > 500 else float("nan")

        base = score(np.zeros(3))
        best_val, best_shift = base, np.zeros(3)
        for d in itertools.product(np.arange(-6, 6.1, 2.0), repeat=3):
            val = score(np.array(d))
            if val == val and val > best_val:
                best_val, best_shift = val, np.array(d)
        centre = best_shift.copy()
        for d in itertools.product((-1.0, 0.0, 1.0), repeat=3):
            val = score(centre + np.array(d))
            if val == val and val > best_val:
                best_val, best_shift = val, centre + np.array(d)
        return base, best_val, best_shift


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", default=None, help="StudyInstanceUID to open (default: random hard-cohort)")
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--data", default=str(REPO / "data"))
    ap.add_argument("--labels", default="/kaggle/input/datasets/rsna-knee-llm-labels/report_labels_v2.csv",
                    help="published report_labels_v2 CSV (shown per study; optional)")
    ap.add_argument("--hard-cohort", default=str(REPO / "cache" / "hard_cohort_ids.json"))
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to view from another machine")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--max-texture", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)

    with socket.socket() as probe:
        try:
            probe.bind((args.host, args.port))
        except OSError as exc:
            raise SystemExit(f"port {args.port} is in use ({exc}); pass --port") from exc

    data = Path(args.data)
    series_csv = pd.read_csv(data / f"{args.split}_series.csv")
    gold = pd.read_csv(data / f"{args.split}.csv").set_index("StudyInstanceUID") \
        if (data / f"{args.split}.csv").exists() else pd.DataFrame(columns=TARGETS)
    labels = None
    if Path(args.labels).exists():
        labels = pd.read_csv(args.labels).set_index("StudyInstanceUID")
    else:
        print(f"[viewer] labels file not found, labels not shown: {args.labels}", flush=True)
    hard_ids = json.loads(Path(args.hard_cohort).read_text())["ids"]

    server = viser.ViserServer(host=args.host, port=args.port, label="knee alignment")
    server.initial_camera.position = (0.0, -3.2, 0.9)   # anterior view, slightly above
    server.initial_camera.look_at = (0.0, 0.0, 0.0)
    server.initial_camera.up = (0.0, 0.0, 1.0)
    viewer = Viewer(server, series_csv, data / f"{args.split}_series", labels, gold, hard_ids,
                    args.max_texture)
    viewer.load_study(args.study or random.choice(hard_ids))
    print(f"[viewer] http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}",
          flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
