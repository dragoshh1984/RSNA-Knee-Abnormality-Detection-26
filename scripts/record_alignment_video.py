"""Record an MP4 of the alignment viewer sweeping every plane of one study.

Runs its OWN viewer instance on a separate port with a headless Chrome as the only client, so
a live viewer session is not disturbed. Each frame is the viser client's WebGL render
(`camera.get_render`) composited with a caption panel and the 2D registration checkerboard,
piped straight into ffmpeg (no frame files on disk).

Storyboard - only the fat-suppressed fluid series of each plane is shown (the FS and non-FS
series of a plane share slice positions and would z-fight):
  1. orbit with the three planes at the study centre
  2. sagittal sweep, every slice   (panel: SAG slice vs COR resampled at the same mm)
  3. coronal sweep                 (COR vs AX)
  4. axial sweep                   (AX vs SAG)
  5. closing orbit with the header-pose vs best-shift NMI of each pair

Usage:
  uv run --group viz python scripts/record_alignment_video.py --study UID [--fps 20]
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

os.environ.setdefault("RSNA_KNEE_MAX_THREADS", "8")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
import thread_guard  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import viser  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import viz_alignment_viser as vav  # noqa: E402  (registers this process with monitor.py)
from lift3d.geometry import study_laterality  # noqa: E402

FRAME_W, FRAME_H = 1920, 1080
RENDER_W = 1180
PANEL_W = FRAME_W - RENDER_W
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
PAIRS = {"Sagittal": "Coronal", "Coronal": "Axial", "Axial": "Sagittal"}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    path = FONT_DIR / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    if not path.exists():
        raise SystemExit(f"font not found: {path}")
    return ImageFont.truetype(str(path), size)


class Recorder:
    def __init__(self, viewer: vav.Viewer, client: viser.ClientHandle, ffmpeg: subprocess.Popen,
                 fps: int, texture_wait: float, study: str, labels: pd.DataFrame | None):
        self.v, self.client, self.ffmpeg, self.fps = viewer, client, ffmpeg, fps
        self.texture_wait, self.study, self.labels = texture_wait, study, labels
        self.f_title, self.f_h, self.f_b, self.f_s = font(30, True), font(26, True), font(20), font(17)
        self.n_frames, self.t_render = 0, 0.0
        self.shifts: dict[str, tuple[float, float, np.ndarray]] = {}
        self.chosen = self._choose_series()

    # ------------------------------------------------------------------ setup
    def _choose_series(self) -> dict[str, int]:
        chosen: dict[str, int] = {}
        for i, s in enumerate(self.v.series):     # viewer sorts FS, fluid first within a plane
            chosen.setdefault(s.plane, i)
        missing = {"Sagittal", "Coronal", "Axial"} - set(chosen)
        if missing:
            raise SystemExit(f"study lacks planes {missing}; pick a study with all three")
        for i, s in enumerate(self.v.series):
            on = i in chosen.values()
            s.gui_visible.value = on
            self.v._set_visible(i, on)
        return chosen

    def precompute_shifts(self) -> None:
        for plane, other in PAIRS.items():
            ref_i, mov_i = self.chosen[plane], self.chosen[other]
            s = self.v.series[ref_i]
            self.v._set_slice(ref_i, s.geom.n_slices // 2)
            t0 = time.time()
            self.shifts[plane] = self.v.compute_shift(ref_i, mov_i)
            base, best, shift = self.shifts[plane]
            print(f"[rec] {plane[:3]} vs {other[:3]}: NMI header {base:.3f}, best {best:.3f} "
                  f"at |shift| {np.linalg.norm(shift):.1f} mm ({time.time() - t0:.1f} s)", flush=True)

    # ------------------------------------------------------------------ camera / cursor
    def camera(self, eye: np.ndarray, target: np.ndarray = np.zeros(3)) -> None:
        # Order matters: viser's position setter TRANSLATES look_at by the same offset, while
        # the look_at setter keeps the position and re-aims. Position first, then look_at.
        with self.client.atomic():
            self.client.camera.up_direction = (0.0, 0.0, 1.0)
            self.client.camera.position = tuple(float(x) for x in eye)
            self.client.camera.look_at = tuple(float(x) for x in target)

    def cursor_on_slice(self, i: int, k: int) -> None:
        """Cursor to the study centre, moved along series i's normal onto its slice k."""
        g = self.v.series[i].geom
        along = g.slice_k[k] - float(self.v.origin @ g.normal)
        self.v._set_cursor(along * g.normal * vav.SCALE)

    def view_direction(self, i: int) -> np.ndarray:
        """Oblique viewing direction for watching series i's slice sweep past."""
        s = self.v.series[i]
        n = s.geom.normal
        up = np.array([0.0, 0.0, 1.0])
        if s.plane == "Axial":
            d = 0.9 * np.sign(n[2] or 1) * n + 0.75 * np.array([0, -1.0, 0]) + 0.35 * np.array([1.0, 0, 0])
        else:
            n = n if n @ np.array([1.0, -1.0, 0.0]) >= 0 else -n
            side = np.cross(up, n)
            side /= np.linalg.norm(side)
            d = n + 0.75 * side + 0.45 * up
        return d / np.linalg.norm(d)

    # ------------------------------------------------------------------ frames
    def emit(self, state: dict, settle: float = 0.0) -> None:
        self.client.flush()
        time.sleep(max(settle, 0.02))
        t0 = time.time()
        render = self.client.camera.get_render(height=FRAME_H, width=RENDER_W, transport_format="jpeg")
        self.t_render += time.time() - t0
        if render.ndim != 3 or render.shape[:2] != (FRAME_H, RENDER_W):
            raise RuntimeError(f"unexpected render shape {render.shape}")
        frame = self.compose(render[..., :3], state)
        self.ffmpeg.stdin.write(frame.tobytes())
        self.n_frames += 1
        if self.n_frames % 50 == 0:
            print(f"[rec] {self.n_frames} frames, {self.t_render / self.n_frames:.2f} s/render", flush=True)

    def compose(self, render: np.ndarray, state: dict) -> np.ndarray:
        canvas = Image.new("RGB", (FRAME_W, FRAME_H), (246, 246, 243))
        canvas.paste(Image.fromarray(render), (0, 0))
        d = ImageDraw.Draw(canvas)
        x0, x1 = RENDER_W + 36, FRAME_W - 36
        d.line([(RENDER_W, 0), (RENDER_W, FRAME_H)], fill=(210, 210, 205), width=2)
        y = 34
        d.text((x0, y), "Knee MRI series in DICOM patient space", font=self.f_title, fill=(20, 20, 20))
        y += 46
        side, source = study_laterality([s.geom for s in self.v.series], vav.LAT_MIN_OFFSET_MM)
        d.text((x0, y), f"hard-cohort study ...{self.study[-11:]}  -  {len(self.v.series)} series  -  "
                        f"{'right' if side == 'R' else 'left' if side == 'L' else '?'} knee ({source.split(' ')[0]})",
               font=self.f_s, fill=(90, 90, 90))
        y += 30
        if self.labels is not None and self.study in self.labels.index:
            row = self.labels.loc[self.study]
            yes = [t for t in vav.TARGETS if row.get(f"{t}__verdict") == "YES"]
            for line in textwrap.wrap("report_labels_v2 YES: " + ", ".join(yes), 70):
                d.text((x0, y), line, font=self.f_s, fill=(90, 90, 90))
                y += 23
        y += 18
        plane = state.get("plane")
        color = vav.PLANE_COLOR.get(plane, (40, 40, 40))
        d.text((x0, y), state["title"], font=self.f_h, fill=color)
        y += 40
        for line in state.get("lines", []):
            d.text((x0, y), line, font=self.f_b, fill=(35, 35, 35))
            y += 29

        if "series" in state:                 # stack bar: every slice, cached band, current
            s = self.v.series[state["series"]]
            n, cached = s.geom.n_slices, set(s.cached_idx.tolist())
            bar_w, bar_h = x1 - x0, 26
            cell = bar_w / n
            for k in range(n):
                fill = color if k in cached else (200, 200, 196)
                d.rectangle([x0 + k * cell + 1, y, x0 + (k + 1) * cell - 1, y + bar_h], fill=fill)
            k = s.current
            d.rectangle([x0 + k * cell - 2, y - 5, x0 + (k + 1) * cell + 2, y + bar_h + 5],
                        outline=(20, 20, 20), width=3)
            y += bar_h + 12
            d.text((x0, y), "coloured = slices the 24-slice cache reads (band 0.20-0.80); "
                            "grey = never seen", font=self.f_s, fill=(90, 90, 90))
            y += 34

        if state.get("panel") is not None:
            side_px = min(x1 - x0, FRAME_H - y - 110)
            img = Image.fromarray(state["panel"]).resize((side_px, side_px), Image.BILINEAR)
            canvas.paste(img, (x0, y))
            y += side_px + 8
            d.text((x0, y), state.get("panel_caption", ""), font=self.f_s, fill=(60, 60, 60))
            y += 24
        for line in state.get("footer", []):
            d.text((x0, y), line, font=self.f_s, fill=(60, 60, 60))
            y += 24
        d.text((x0, FRAME_H - 58), "red = sagittal  ·  green = coronal  ·  blue = axial  ·  thin outlines = "
                                   "every slice", font=self.f_s, fill=(110, 110, 110))
        d.text((x0, FRAME_H - 34), "yellow = 130 mm model crop  ·  wireframe = planned 32³ grid @ 4.5 mm",
               font=self.f_s, fill=(110, 110, 110))
        return np.asarray(canvas, dtype=np.uint8)

    # ------------------------------------------------------------------ storyboard
    def orbit(self, seconds: float, title: str, lines: list[str], radius: float = 2.4,
              elevation_deg: float = 22.0, start_deg: float = -90.0) -> None:
        n = int(seconds * self.fps)
        for j in range(n):
            th = math.radians(start_deg + 360.0 * j / n)
            el = math.radians(elevation_deg)
            self.camera(radius * np.array([math.cos(th) * math.cos(el), math.sin(th) * math.cos(el), math.sin(el)]))
            self.emit({"title": title, "lines": lines, "footer": self._shift_lines()})

    def sweep(self, plane: str, seconds: float, radius: float = 2.3) -> None:
        i, other = self.chosen[plane], PAIRS[plane]
        mov_i = self.chosen[other]
        s = self.v.series[i]
        self.v.ref_dd.value = self.v.ref_dd.options[i]
        self.v.mov_dd.value = self.v.mov_dd.options[mov_i]
        d0 = self.view_direction(i)
        n = s.geom.n_slices
        per_slice = max(1, round(seconds * self.fps / n))
        total = per_slice * n
        base, best, shift = self.shifts[plane]
        for k in range(n):
            self.cursor_on_slice(i, k)
            panel = self.v.render_registration()
            for j in range(per_slice):
                t = (k * per_slice + j) / max(total - 1, 1)
                ang = math.radians(-25 + 50 * t)
                rot = np.array([[math.cos(ang), -math.sin(ang), 0], [math.sin(ang), math.cos(ang), 0], [0, 0, 1]])
                self.camera(radius * (rot @ d0))
                in_band = "read by the model" if k in set(s.cached_idx.tolist()) else "outside the cached band"
                self.emit({
                    "title": f"{plane} sweep", "plane": plane, "series": i,
                    "lines": [f"{s.label[:52]}",
                              f"slice {k + 1} / {n}   (gap {s.geom.slice_gap:.1f} mm)  -  {in_band}"],
                    "panel": panel,
                    "panel_caption": f"checkerboard: {plane[:3].upper()} slice | {other[:3].upper()} FS "
                                     f"resampled at the same mm (1 px = 1 mm)",
                    "footer": [f"NMI at header pose {base:.3f}  -  best {best:.3f} at |shift| "
                               f"{np.linalg.norm(shift):.1f} mm (mid slice)"],
                }, settle=self.texture_wait if j == 0 else 0.0)
        self.cursor_on_slice(i, n // 2)

    def _shift_lines(self) -> list[str]:
        out = []
        for plane, (base, best, shift) in self.shifts.items():
            out.append(f"{plane[:3].upper()} vs {PAIRS[plane][:3].upper()}: NMI header {base:.3f}, "
                       f"best {best:.3f} at |shift| {np.linalg.norm(shift):.1f} mm")
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--study", required=True)
    ap.add_argument("--out", default=None, help="default outputs/viz/alignment_<uid tail>.mp4")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--sweep-seconds", type=float, default=9.0)
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--texture-wait", type=float, default=0.35,
                    help="seconds for the client to decode a new slice texture before rendering")
    ap.add_argument("--data", default=str(REPO / "data"))
    ap.add_argument("--labels", default="/kaggle/input/datasets/rsna-knee-llm-labels/report_labels_v2.csv")
    args = ap.parse_args()

    chrome = shutil.which("google-chrome") or shutil.which("google-chrome-stable")
    if chrome is None:
        raise SystemExit("google-chrome not found; the renderer needs a browser client")
    out = Path(args.out or REPO / "outputs" / "viz" / f"alignment_{args.study[-8:]}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)

    data = Path(args.data)
    series_csv = pd.read_csv(data / "train_series.csv")
    gold = pd.read_csv(data / "train.csv").set_index("StudyInstanceUID")
    labels = pd.read_csv(args.labels).set_index("StudyInstanceUID") if Path(args.labels).exists() else None
    hard = __import__("json").loads((REPO / "cache" / "hard_cohort_ids.json").read_text())["ids"]

    server = viser.ViserServer(host="127.0.0.1", port=args.port, label="knee alignment (recording)",
                               verbose=False)
    viewer = vav.Viewer(server, series_csv, data / "train_series", labels, gold, hard, 512)
    viewer.load_study(args.study)
    if not viewer.series:
        raise SystemExit(f"study did not load: {viewer.info.content}")
    for handle in viewer.axes_handles:          # labels sit on top of the anatomy in a render
        handle.visible = False

    profile = tempfile.mkdtemp(prefix="viser_rec_chrome_")
    browser = subprocess.Popen(
        [chrome, "--headless=new", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
         "--disable-gpu-sandbox", "--no-first-run", f"--window-size={RENDER_W},{FRAME_H}",
         f"--user-data-dir={profile}", f"http://127.0.0.1:{args.port}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ffmpeg = None
    try:
        t0 = time.time()
        while not server.get_clients():
            if browser.poll() is not None or time.time() - t0 > 60:
                raise SystemExit("headless Chrome did not connect to the viewer within 60 s")
            time.sleep(0.5)
        client = next(iter(server.get_clients().values()))
        time.sleep(4.0)                        # initial scene + textures
        ffmpeg = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{FRAME_W}x{FRAME_H}", "-r", str(args.fps), "-i", "-",
             "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
        rec = Recorder(viewer, client, ffmpeg, args.fps, args.texture_wait, args.study, labels)
        rec.precompute_shifts()
        for plane, i in rec.chosen.items():
            rec.cursor_on_slice(i, viewer.series[i].geom.n_slices // 2)
        viewer._set_cursor(np.zeros(3))
        rec.emit({"title": "Overview", "lines": ["warm-up"]}, settle=1.5)   # texture warm-up
        rec.n_frames = 0
        rec.ffmpeg.stdin.flush()

        rec.orbit(6.0, "Overview", ["Sagittal, coronal and axial fat-suppressed fluid series,",
                                    "each placed only by its DICOM header (no registration)."])
        for plane in ("Sagittal", "Coronal", "Axial"):
            rec.sweep(plane, args.sweep_seconds)
        viewer._set_cursor(np.zeros(3))
        rec.orbit(5.0, "Header alignment, all three pairs", ["NMI grid search +-6 mm at each pair's mid slice:"],
                  elevation_deg=35.0, start_deg=-60.0)
        ffmpeg.stdin.close()
        if ffmpeg.wait() != 0:
            raise RuntimeError(f"ffmpeg exited with {ffmpeg.returncode}")
        print(f"[rec] wrote {out} - {rec.n_frames} frames @ {args.fps} fps "
              f"({rec.n_frames / args.fps:.0f} s), {time.time() - t0:.0f} s wall", flush=True)
    finally:
        if ffmpeg is not None and ffmpeg.poll() is None:
            ffmpeg.kill()
        browser.terminate()
        try:
            browser.wait(timeout=10)
        except subprocess.TimeoutExpired:
            browser.kill()
        shutil.rmtree(profile, ignore_errors=True)
        server.stop()


if __name__ == "__main__":
    main()
