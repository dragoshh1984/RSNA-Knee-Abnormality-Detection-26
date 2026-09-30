"""Interactive 3D viewer of the LIFTED DINOv2 tokens of one study (Viser).

What it is for: seeing what the 3D-lift arms (tamaraw / anoa / markhor / bongo) actually read, and how
it relates to the per-slice token maps it was sampled from.

Scene (1 scene unit = 100 mm, origin = the study's canonical-grid centre, LPS axes: +x patient left,
+y posterior, +z head):
  - Native (before the lift): one plane per present slot-series at its current slice, placed over the
    130 mm crop the encoder saw, textured with the frozen DINOv2-B PCA tokens as RGB (components 1-3 of
    the 128 cached; 24x24 cells of 14 px), the preprocessed MRI slice, or both blended.
  - Lifted 32^3 @ 4.5 mm canonical grid (U ~ patient left, V ~ posterior, W ~ head): three orthogonal
    cut planes and/or a point cloud of covered voxels. Colour modes: one slot's PCA-RGB, coverage (how
    many slots reach each voxel) and agreement (cosine of two slots' 128-d lifted tokens).
  - "All slots side by side": the same cuts for every present slot in a row above the knee.

Colours: PCA-RGB is normalised per study (1st-99th percentile of the native tokens of all its slots), so
native planes and lifted voxels share one colour scale. Uncovered voxels are dark grey.

Right knees: the trainer mirrors the lifted grid along U AFTER sampling (lift.lift). This viewer undoes
that flip so voxels sit on the anatomy they were sampled from, and un-flips the cached coronal/axial
token maps and slices for the native planes. Frame, slot presence (mixed-position rule) and sampling are
the trainer's own code (`lift.study_frame`, `lift.lift_study`), run on CPU.

Usage:
  uv run --group viz python scripts/viz_lift3d_tokens_viser.py [--study UID] [--port 8091]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import socket
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "8")
os.environ["CUDA_VISIBLE_DEVICES"] = ""      # CPU only: the GPU belongs to the training jobs
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
import thread_guard  # noqa: F401,E402

import monitor_hook  # noqa: F401,E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import viser  # noqa: E402
import viser.transforms as vtf  # noqa: E402

from lift3d import manifest as M  # noqa: E402
from lift3d.lift import (GRID_N, SLOT_NAMES, VOXEL_MM, CanonicalFrame, SlotSeries,  # noqa: E402
                         lift_study, study_frame, voxel_centres)

SCALE = 0.01                                   # scene units per mm
TOKEN_CACHE = REPO / "cache" / "lift3d_tokens_dinob_pca128"
SLICE_CACHE = REPO / "cache" / "lift3d_slices_336"
MANIFEST = REPO / "cache" / "lift3d_manifest"
PLANE_COLOR = {"Sagittal": (235, 80, 80), "Coronal": (80, 205, 110), "Axial": (90, 145, 245)}
EMPTY = np.array([38, 38, 38], np.uint8)
CUBE_MM = GRID_N * VOXEL_MM
HALF = (GRID_N - 1) / 2
CUT_UP = 8                                     # nearest-neighbour upsampling of 32x32 cut textures
ROW_GAP_MM = 30.0
EXAMPLES = {
    "left knee, 6 slots": "1.2.826.0.1.3680043.8.498.10009639203170750274174707434356622764",
    "right knee, 6 slots": "1.2.826.0.1.3680043.8.498.10081117556977868957150377234052259018",
    "hard-cohort study, 6 slots": "1.2.826.0.1.3680043.8.498.10170898615867673028696505248839028269",
}
COLOR_MODES = ("slot PCA-RGB", "coverage (# slots)", "agreement cos(A, B)")
NATIVE_MODES = ("PCA tokens (RGB)", "MRI slice", "tokens over MRI")
# 0..6 slots covering a voxel (0 = uncovered grey, then viridis steps).
COVERAGE_LUT = np.array([[38, 38, 38], [68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98],
                         [190, 225, 50], [253, 231, 37]], np.uint8)


def rot_wxyz(cols: list[np.ndarray]) -> np.ndarray:
    return vtf.SO3.from_matrix(np.stack(cols, axis=1)).wxyz


def pca_rgb(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """[..., C >= 3] tokens -> [..., 3] uint8 from channels 0-2 (PCA components 1-3)."""
    return (np.clip((x[..., :3] - lo) / np.maximum(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def cosine_rgb(cos: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """cosine in [-1, 1] -> blue (-1) / near-black (0) / yellow (+1); invalid voxels grey."""
    pos = np.clip(cos, 0, 1)[..., None]
    neg = np.clip(-cos, 0, 1)[..., None]
    rgb = pos * np.array([255, 215, 40]) + neg * np.array([60, 130, 255]) + (1 - pos - neg) * 22
    rgb = rgb.astype(np.uint8)
    rgb[~valid] = EMPTY
    return rgb


@dataclass
class StudyData:
    uid: str
    series: dict[str, SlotSeries]
    frame: CanonicalFrame
    dropped: tuple[str, ...]
    tokens: dict[str, np.ndarray]      # slot -> (S, 24, 24, 128) float32, as cached (R cor/ax mirrored)
    slices: dict[str, np.ndarray]      # slot -> (S, 336, 336) uint8 memmap view, as cached
    lo: np.ndarray
    hi: np.ndarray
    feat: np.ndarray                   # [6, 128, 32, 32, 32] float32, U index in PATIENT orientation
    mask: np.ndarray                   # [6, 32, 32, 32] bool
    rgb: np.ndarray                    # [6, 32, 32, 32, 3] uint8
    centres: np.ndarray                # [32, 32, 32, 3] voxel centres, patient mm
    seconds: float


def load_study_data(man: M.Manifest, tok_mm: np.memmap, sl_mm: np.memmap, uid: str) -> StudyData:
    t0 = time.time()
    series, frame, dropped = study_frame(man, uid)
    tokens = {k: np.asarray(tok_mm[s.offset:s.offset + s.n_slices], dtype=np.float32) for k, s in series.items()}
    slices = {k: sl_mm[s.offset:s.offset + s.n_slices] for k, s in series.items()}
    first3 = np.concatenate([t[..., :3].reshape(-1, 3) for t in tokens.values()])
    lo, hi = np.percentile(first3, 1, axis=0), np.percentile(first3, 99, axis=0)
    vols = {k: torch.from_numpy(t).permute(3, 0, 1, 2).contiguous() for k, t in tokens.items()}
    with torch.no_grad():
        feat_t, mask_t, _ = lift_study(series, vols, frame=frame)
    feat, mask = feat_t.numpy(), mask_t.numpy()
    if frame.side == "R":
        feat, mask = feat[:, :, ::-1].copy(), mask[:, ::-1].copy()
    rgb = pca_rgb(np.moveaxis(feat, 1, -1), lo, hi)
    rgb[~mask] = EMPTY
    return StudyData(uid=uid, series=series, frame=frame, dropped=dropped, tokens=tokens, slices=slices,
                     lo=lo, hi=hi, feat=feat, mask=mask, rgb=rgb, centres=voxel_centres(frame),
                     seconds=time.time() - t0)


class Viewer:
    def __init__(self, server: viser.ViserServer, man: M.Manifest, tok_mm: np.memmap, sl_mm: np.memmap,
                 six_slot: list[str], hard_ids: set[str]):
        self.server, self.man, self.tok_mm, self.sl_mm = server, man, tok_mm, sl_mm
        self.six_slot, self.hard_ids = six_slot, hard_ids
        self.d: StudyData | None = None
        self.lock = threading.RLock()
        self.native_handles: dict[str, list] = {}
        self.native_gui: dict[str, tuple] = {}
        self.native_folders: list = []
        self.lifted_handles: list = []
        self._agree_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        self._suspend = False
        self._build_gui()

    # ------------------------------------------------------------------ GUI
    def _build_gui(self) -> None:
        gui, scene = self.server.gui, self.server.scene
        with gui.add_folder("Study"):
            self.example_dd = gui.add_dropdown("Example", list(EXAMPLES))
            self.uid_text = gui.add_text("StudyInstanceUID", "")
            load_btn = gui.add_button("Load UID")
            rand_btn = gui.add_button("Random 6-slot study")
            self.info = gui.add_markdown("")
        self.example_dd.on_update(lambda _: self.load(EXAMPLES[self.example_dd.value]))
        load_btn.on_click(lambda _: self.load(self.uid_text.value.strip()))
        rand_btn.on_click(lambda _: self.load(random.choice(self.six_slot)))

        with gui.add_folder("Native slices (before lift)"):
            self.native_on = gui.add_checkbox("Show native planes", True)
            self.native_mode = gui.add_dropdown("Texture", NATIVE_MODES)
            self.link = gui.add_checkbox("Link slices to cursor", True)
        for h in (self.native_on, self.native_mode):
            h.on_update(lambda _: self.redraw_native())

        with gui.add_folder("Lifted 32³ grid"):
            self.color_dd = gui.add_dropdown("Colour", COLOR_MODES)
            self.slot_a = gui.add_dropdown("Slot (A)", ["-"])
            self.slot_b = gui.add_dropdown("Slot B (agreement)", ["-"])
            self.show_u = gui.add_checkbox("U cut (left-right)", True)
            self.cut_u = gui.add_slider("U index", 0, GRID_N - 1, 1, GRID_N // 2)
            self.show_v = gui.add_checkbox("V cut (front-back)", True)
            self.cut_v = gui.add_slider("V index", 0, GRID_N - 1, 1, GRID_N // 2)
            self.show_w = gui.add_checkbox("W cut (foot-head)", True)
            self.cut_w = gui.add_slider("W index", 0, GRID_N - 1, 1, GRID_N // 2)
            self.cuts_follow = gui.add_checkbox("Cuts follow cursor", True)
            self.points_on = gui.add_checkbox("Point cloud of covered voxels", False)
            self.point_mm = gui.add_slider("Point size (mm)", 1.0, 6.0, 0.5, 3.0)
            self.overlay = gui.add_checkbox("Selected cube over the anatomy", False)
            self.side_by_side = gui.add_checkbox("All slots side by side", True)
            self.show_box = gui.add_checkbox("Grid box", True)
        for h in (self.color_dd, self.slot_a, self.slot_b, self.show_u, self.cut_u, self.show_v, self.cut_v,
                  self.show_w, self.cut_w, self.points_on, self.point_mm, self.overlay, self.side_by_side,
                  self.show_box):
            h.on_update(lambda _: self.redraw_lifted())

        self.cursor = scene.add_transform_controls("/cursor", scale=0.35, disable_rotations=True)
        self.cursor.on_update(lambda _: self.on_cursor())
        scene.add_icosphere("/cursor/dot", radius=0.02, color=(255, 255, 255))
        scene.set_up_direction("+z")
        scene.add_frame("/axes", axes_length=0.25, axes_radius=0.006)
        for text, pos in (("+x patient L", (0.3, 0, 0)), ("+y posterior", (0, 0.3, 0)), ("+z head", (0, 0, 0.3))):
            scene.add_label(f"/axes/{text}", text, position=pos)

    # ------------------------------------------------------------------ loading
    def load(self, uid: str) -> None:
        if not uid:
            return
        with self.lock:
            self.info.content = f"Loading `...{uid[-12:]}` ..."
            try:
                d = load_study_data(self.man, self.tok_mm, self.sl_mm, uid)
            except Exception as exc:   # shown in the panel, and printed; not swallowed
                self.info.content = f"**Could not load** `{uid}`: {exc}"
                print(f"[viewer] load failed {uid}: {exc!r}", flush=True)
                return
            self._clear()
            self.d, self._agree_cache = d, {}
            self.uid_text.value = uid
            present = [s for s in SLOT_NAMES if s in d.series]
            self._suspend = True
            self.slot_a.options, self.slot_b.options = present, present
            self.slot_a.value = present[0]
            self.slot_b.value = present[3] if len(present) > 3 else present[-1]
            self._suspend = False
            self._build_native_gui()
            self._write_info()
            self.cursor.position = (0.0, 0.0, 0.0)
            self.on_cursor()
            self.redraw_native()
            self.redraw_lifted()

    def _clear(self) -> None:
        for hs in self.native_handles.values():
            for h in hs:
                h.remove()
        for h in self.lifted_handles + self.native_folders:
            h.remove()
        self.native_handles, self.native_gui, self.native_folders, self.lifted_handles = {}, {}, [], []

    def _build_native_gui(self) -> None:
        for slot in SLOT_NAMES:
            ss = self.d.series.get(slot)
            if ss is None:
                continue
            folder = self.server.gui.add_folder(f"{slot} ({ss.plane[:3]}, {ss.n_slices} sl)", expand_by_default=False)
            with folder:
                vis = self.server.gui.add_checkbox("Visible", True)
                sl = self.server.gui.add_slider("Slice", 0, ss.n_slices - 1, 1, ss.n_slices // 2)
            vis.on_update(lambda _, s=slot: self.draw_native(s))
            sl.on_update(lambda _, s=slot: self.draw_native(s))
            self.native_gui[slot] = (vis, sl)
            self.native_folders.append(folder)

    def _write_info(self) -> None:
        d = self.d
        lines = [f"`...{d.uid[-20:]}`",
                 f"side **{d.frame.side}** · reference slot **{d.frame.ref_slot}** · loaded in {d.seconds:.1f} s"
                 + (" · **hard cohort**" if d.uid in self.hard_ids else "")]
        if d.dropped:
            lines.append(f"dropped (mixed-position rule): {', '.join(d.dropped)}")
        cov = d.mask.sum(0)
        lines.append(f"grid voxels covered by ≥1 slot {np.mean(cov > 0):.0%}, by ≥3 slots {np.mean(cov >= 3):.0%}")
        body = []
        for k, slot in enumerate(SLOT_NAMES):
            ss = d.series.get(slot)
            if ss is None:
                body.append(f"- {slot}: absent")
                continue
            dr, dc = ss.geom.spacing_rc
            body.append(f"- {slot}: {ss.n_slices} sl, gap {ss.geom.slice_gap:.1f} mm, crop "
                        f"{ss.h * dr:.0f}×{ss.w * dc:.0f} mm, grid covered {d.mask[k].mean():.0%}")
        self.info.content = "\n\n".join(lines) + "\n\n" + "\n".join(body) + (
            "\n\nColour = PCA components 1-3 of the frozen DINOv2-B tokens, per-study 1-99 % scale.")

    # ------------------------------------------------------------------ native planes
    def redraw_native(self) -> None:
        if self.d is None:
            return
        for slot in self.native_gui:
            self.draw_native(slot)

    def draw_native(self, slot: str) -> None:
        with self.lock:
            d = self.d
            for h in self.native_handles.pop(slot, []):
                h.remove()
            vis, sl = self.native_gui[slot]
            if not (self.native_on.value and vis.value):
                return
            ss, g, k = d.series[slot], d.series[slot].geom, int(sl.value)
            mode = self.native_mode.value
            tok = np.repeat(np.repeat(pca_rgb(d.tokens[slot][k], d.lo, d.hi), 14, 0), 14, 1)
            mri = np.repeat(np.asarray(d.slices[slot][k])[..., None], 3, axis=2)
            img = tok if mode == NATIVE_MODES[0] else mri if mode == NATIVE_MODES[1] else \
                (0.55 * tok + 0.45 * mri).astype(np.uint8)
            if ss.side == "R" and ss.plane in ("Coronal", "Axial"):   # cache mirrored these; undo for patient space
                img = img[:, ::-1]
            dr, dc = g.spacing_rc
            centre = g.pixel_to_patient(k, ss.r0 + (ss.h - 1) / 2, ss.c0 + (ss.w - 1) / 2)
            rot = rot_wxyz([g.row_dir, g.col_dir, g.normal])
            h_img = self.server.scene.add_image(
                f"/native/{slot}/image", np.ascontiguousarray(img), render_width=ss.w * dc * SCALE,
                render_height=ss.h * dr * SCALE, format="jpeg", jpeg_quality=92, wxyz=rot,
                position=(centre - d.frame.centre) * SCALE, cast_shadow=False, receive_shadow=False)
            rows = np.array([ss.r0 - 0.5, ss.r0 - 0.5, ss.r0 + ss.h - 0.5, ss.r0 + ss.h - 0.5])
            cols = np.array([ss.c0 - 0.5, ss.c0 + ss.w - 0.5, ss.c0 + ss.w - 0.5, ss.c0 - 0.5])
            c = (g.pixel_to_patient(np.full(4, k), rows, cols) - d.frame.centre) * SCALE
            h_line = self.server.scene.add_line_segments(
                f"/native/{slot}/outline", np.asarray([[c[a], c[(a + 1) % 4]] for a in range(4)], np.float32),
                PLANE_COLOR.get(ss.plane, (200, 200, 200)), thickness=3.0, thickness_units="screen")
            self.native_handles[slot] = [h_img, h_line]

    # ------------------------------------------------------------------ lifted grid
    def _agreement(self, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
        if (a, b) not in self._agree_cache:
            fa, fb = self.d.feat[a], self.d.feat[b]
            cos = (fa * fb).sum(0) / (np.linalg.norm(fa, axis=0) * np.linalg.norm(fb, axis=0) + 1e-6)
            valid = self.d.mask[a] & self.d.mask[b]
            self._agree_cache[(a, b)] = (cosine_rgb(cos, valid), valid)
        return self._agree_cache[(a, b)]

    def _volume(self) -> tuple[np.ndarray, np.ndarray, str]:
        """-> (rgb [32,32,32,3], valid [32,32,32], title) for the in-place cube."""
        d, mode = self.d, self.color_dd.value
        a = SLOT_NAMES.index(self.slot_a.value)
        if mode == COLOR_MODES[0]:
            return d.rgb[a], d.mask[a], self.slot_a.value
        if mode == COLOR_MODES[1]:
            cov = d.mask.sum(0)
            return COVERAGE_LUT[cov], cov > 0, "coverage"
        b = SLOT_NAMES.index(self.slot_b.value)
        rgb, valid = self._agreement(a, b)
        return rgb, valid, f"cos({self.slot_a.value}, {self.slot_b.value})"

    def _add_cube(self, name: str, rgb: np.ndarray, valid: np.ndarray, offset_mm: np.ndarray, title: str,
                  points: bool) -> None:
        scene, d = self.server.scene, self.d
        U, V, W = d.frame.axes
        i, j, k = int(self.cut_u.value), int(self.cut_v.value), int(self.cut_w.value)
        off = offset_mm * SCALE
        cuts = []
        if self.show_w.value:
            cuts.append(("w", rgb[:, :, k].transpose(1, 0, 2), [U, V, W], (k - HALF) * VOXEL_MM * W))
        if self.show_v.value:
            cuts.append(("v", rgb[:, j, :].transpose(1, 0, 2), [U, W, -V], (j - HALF) * VOXEL_MM * V))
        if self.show_u.value:
            cuts.append(("u", rgb[i, :, :].transpose(1, 0, 2), [V, W, U], (i - HALF) * VOXEL_MM * U))
        for axis, img, cols, shift in cuts:
            tex = np.ascontiguousarray(np.repeat(np.repeat(img, CUT_UP, 0), CUT_UP, 1))
            self.lifted_handles.append(scene.add_image(
                f"/lifted/{name}/cut_{axis}", tex, render_width=CUBE_MM * SCALE, render_height=CUBE_MM * SCALE,
                format="png", wxyz=rot_wxyz(cols), position=off + shift * SCALE,
                cast_shadow=False, receive_shadow=False))
        if self.show_box.value:
            self.lifted_handles.append(scene.add_box(
                f"/lifted/{name}/box", color=(230, 230, 230), dimensions=(CUBE_MM * SCALE,) * 3, wireframe=True,
                wxyz=rot_wxyz([U, V, W]), position=off))
        if points and valid.any():
            pts = (d.centres[valid] - d.frame.centre) * SCALE + off
            self.lifted_handles.append(scene.add_point_cloud(
                f"/lifted/{name}/points", pts.astype(np.float32), rgb[valid], point_size=self.point_mm.value * SCALE))
        if title:
            self.lifted_handles.append(scene.add_label(
                f"/lifted/{name}/label", title, position=off + (CUBE_MM / 2 + 12) * SCALE * W))

    def redraw_lifted(self) -> None:
        if self.d is None or self._suspend:
            return
        with self.lock:
            for h in self.lifted_handles:
                h.remove()
            self.lifted_handles = []
            rgb, valid, title = self._volume()
            beside = np.zeros(3) if self.overlay.value else np.array([CUBE_MM + 60.0, 0.0, 0.0])
            self._add_cube("inplace", rgb, valid, beside, "" if self.overlay.value else f"selected: {title}",
                           self.points_on.value)
            if self.side_by_side.value:
                present = [s for s in SLOT_NAMES if s in self.d.series]
                n = len(present)
                for idx, slot in enumerate(present):
                    a = SLOT_NAMES.index(slot)
                    off = np.array([(idx - (n - 1) / 2) * (CUBE_MM + ROW_GAP_MM), 0.0, CUBE_MM + 90.0])
                    self._add_cube(f"row_{slot}", self.d.rgb[a], self.d.mask[a], off,
                                   f"{slot} (lifted)", self.points_on.value)

    # ------------------------------------------------------------------ cursor
    def on_cursor(self) -> None:
        d = self.d
        if d is None:
            return
        p_mm = np.asarray(self.cursor.position) / SCALE + d.frame.centre
        if self.link.value:
            for slot, (_, sl) in self.native_gui.items():
                g = d.series[slot].geom
                sl.value = int(np.clip(np.rint(g.patient_to_index(p_mm)[0]), 0, g.n_slices - 1))
            self.redraw_native()
        if self.cuts_follow.value:
            q = np.clip(np.rint((p_mm - d.frame.centre) @ d.frame.axes.T / VOXEL_MM + HALF), 0, GRID_N - 1)
            self._suspend = True
            self.cut_u.value, self.cut_v.value, self.cut_w.value = (int(x) for x in q)
            self._suspend = False
            self.redraw_lifted()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", default=None, help="StudyInstanceUID to open (default: the left-knee example)")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to view from another machine")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)

    with socket.socket() as probe:
        try:
            probe.bind((args.host, args.port))
        except OSError as exc:
            raise SystemExit(f"port {args.port} is in use ({exc}); pass --port") from exc

    man = M.load(MANIFEST)
    tok_meta = json.loads((TOKEN_CACHE / "meta.json").read_text())
    sl_meta = json.loads((SLICE_CACHE / "meta.json").read_text())
    if tok_meta["shape"][0] != sl_meta["shape"][0] or tok_meta["shape"][0] != int(man.meta["n_slices_total"]):
        raise SystemExit("token cache, slice cache and manifest disagree on the slice count")
    tok_mm = np.memmap(TOKEN_CACHE / "tokens.f16", dtype=np.float16, mode="r", shape=tuple(tok_meta["shape"]))
    sl_mm = np.memmap(SLICE_CACHE / "slices.u8", dtype=np.uint8, mode="r", shape=tuple(sl_meta["shape"]))
    ok = man.series[man.series["geom_ok"].astype(bool)]
    counts = ok.groupby("study")["slot"].nunique()
    six_slot = sorted(counts[counts == len(SLOT_NAMES)].index)
    hard_ids = set(json.loads((REPO / "cache" / "hard_cohort_ids.json").read_text())["ids"])

    server = viser.ViserServer(host=args.host, port=args.port, label="lifted DINOv2 tokens")
    server.initial_camera.position = (0.8, -7.0, 2.4)    # anterior view, above: knee, selected cube and slot row
    server.initial_camera.look_at = (0.8, 0.0, 1.0)
    server.initial_camera.up = (0.0, 0.0, 1.0)
    viewer = Viewer(server, man, tok_mm, sl_mm, six_slot, hard_ids)
    viewer.load(args.study or EXAMPLES["left knee, 6 slots"])
    print(f"[viewer] http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}",
          flush=True)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
