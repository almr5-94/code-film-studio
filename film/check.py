"""Everything about a film that a machine can judge.  What it cannot judge is in docs/JUDGING.md."""
import glob, importlib, json, os, subprocess, wave
import numpy as np
from film.core import HOME


def check(name):
    M = importlib.import_module(f"films.{name}.film"); bad, ok, later = [], [], []
    def rule(good, yes, no): (ok if good else bad).append(yes if good else no)
    # the parts and their code
    from compose.reel import source, wide_of, W, M as EDGE
    T = [c[0] for c in M.CHAPTERS] + [M.LENGTH]; gaps = np.diff(T); rule(T[0] == 0 and (gaps > 0).all(), f"{len(M.CHAPTERS)} parts in order", "parts must start at 0 and run in order"); rule(gaps.min() >= 1.5 and gaps.max() <= 9, f"parts last {gaps.min():.1f} to {gaps.max():.1f} s", f"a part lasts {gaps.min():.1f} s or {gaps.max():.1f} s: keep each between 1.5 and 9, long enough to see and short enough to stay awake")
    rule(len(M.NOTES) == len(M.CHAPTERS), "one sentence for each part", "NOTES needs one sentence for each part")
    for _, title, path, fn in M.CHAPTERS:
        try: n = len(source(path, fn)[0]); rule(n > 5, f"{path} {fn}: {n} lines", f"{path} {fn} is too short to show")
        except (StopIteration, FileNotFoundError): bad.append(f"{title}: no function {fn} in {path}")
    room = W - 2 * EDGE; wide = [n for n in M.NOTES if wide_of("text", 29, n) > room] + [c[1] for c in M.CHAPTERS if wide_of("bold", 56, c[1]) > room] + [M.TAGLINE] * (wide_of("text", 29, M.TAGLINE) > room); rule(not wide, "every line fits the vertical layout", f"too long for the vertical layout: {wide}")
    rule(all(0 <= a < b <= M.LENGTH and b - a > 1 for a, b, _, _ in M.LABELS), "captions stay long enough to read", "a caption is shorter than a second or outside the film")
    # the camera
    cam = M.Film.__new__(M.Film).camera(); S = np.arange(0, M.LENGTH, 1 / M.FPS); q = [cam.at(t) for t in S]; step = np.array([np.linalg.norm((b[0] - b[1]) / b[2] - (a[0] - a[1]) / a[2]) + abs(np.log(b[2] / a[2])) for a, b in zip(q, q[1:])]); rule(step.max() < .25, f"camera is smooth (largest step {step.max():.2f} at {S[step.argmax()]:.1f} s)", f"camera snaps at {S[step.argmax()]:.1f} s ({step.max():.2f})")
    a, b = cam.at(0), cam.at(M.LENGTH); gap = np.linalg.norm((a[0] - a[1]) / a[2] - (b[0] - b[1]) / b[2]) + abs(a[3] - b[3]) / 40; rule(gap < .2, "ends on the angle it began with, so it loops", f"the end is framed differently from the start ({gap:.2f}): the loop will show")
    # what has been made so far
    for tag in (name, name + "-draft"):
        d = f"{HOME}/out/{tag}"; f = sorted(glob.glob(f"{d}/frames/f_*.png"))
        if not f: later.append(f"{tag}: no frames yet"); continue
        if tag != name and len(glob.glob(f"{HOME}/out/{name}/frames/f_*.png")) == int(round(M.LENGTH * M.FPS)) + 14: continue      # the finished film replaces its draft
        need = int(round(M.LENGTH * M.FPS)) + 14; rule(len(f) == need, f"{tag}: all {need} frames", f"{tag}: {len(f)} of {need} frames")
        if len(f) == need: from film.pops import scan; found = sorted((int(p[-9:-4]) - 1000) / M.FPS for p, _ in scan(f"{d}/frames")); (later if found else ok).append(f"{tag}: look at {', '.join(f'{x:.2f}' for x in found)} s, where something changes suddenly" if found else f"{tag}: nothing pops in or out")
        if os.path.exists(f"{d}/sound.wav"):
            with wave.open(f"{d}/sound.wav") as w: rule(abs(w.getnframes() / w.getframerate() - M.LENGTH) < .05, f"{tag}: sound is as long as the film", f"{tag}: sound and film differ in length")
        for v in sorted(glob.glob(f"{d}/{tag}-wide.mp4") + glob.glob(f"{d}/{tag}-vertical.mp4")):
            p = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height:format=duration", "-of", "json", v], capture_output=True, text=True).stdout); e = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", v, "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr.split("Summary:")[-1]; num = lambda k: float(e.split(k)[1].split()[0]); size = next(s for s in p["streams"] if s["codec_type"] == "video"); n = os.path.basename(v)
            rule(len(p["streams"]) == 2 and abs(float(p["format"]["duration"]) - M.LENGTH) < .1, f"{n}: {size['width']}x{size['height']}, {float(p['format']['duration']):.1f} s, with sound", f"{n}: wrong length or no sound"); rule(-17 < num("I:") < -11 and num("Peak:") < 0, f"{n}: loudness {num('I:'):.1f} LUFS, peak {num('Peak:'):.1f} dB", f"{n}: loudness {num('I:'):.1f} LUFS, peak {num('Peak:'):.1f} dB (aim for -14, below 0)")
    for m in ok: print("  ok    ", m)
    for m in later: print("  look  ", m)
    for m in bad: print("  WRONG ", m)
    print(f"{len(bad)} to fix"); return 1 if bad else 0
