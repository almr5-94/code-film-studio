"""The vertical edit: film on top, and under it the real source of the part that is making the picture right now."""
import ast
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pygments.lexers import PythonLexer
from pygments.token import Token
from compose.cut import frame, encoder, DISSOLVE
from film.core import place
from film.timeline import ease

W, H, M = 1080, 1920, 56; FILM_Y, FILM_H = 262, 608; CODE_Y, LINE = 1112, 34
BG, INK, DIM, FAINT, WARM = (9, 17, 24), (236, 238, 233), (139, 156, 166), (34, 50, 61), (240, 184, 114)
COL = {Token.Keyword: (240, 184, 114), Token.Comment: (104, 126, 138), Token.Literal.String: (150, 196, 158), Token.Literal.Number: (126, 200, 214), Token.Name.Function: (246, 226, 190), Token.Name.Builtin: (164, 190, 226), Token.Operator: (150, 168, 178), Token.Name.Decorator: (208, 160, 190)}
def arabic(words): return any("\u0600" <= c <= "\u06ff" for c in words)
def font(kind, s, words=""):
    import subprocess; q = dict(bold="Lato:bold", medium="Lato:medium", text="Lato:regular", italic="Lato:italic", mono="Ubuntu Sans Mono:regular")[kind]
    if arabic(words): q = "Noto Sans Arabic:" + ("bold" if kind == "bold" else "regular")
    return ImageFont.truetype(subprocess.run(["fc-match", "-f", "%{file}", q], capture_output=True, text=True).stdout, s)
def wide_of(kind, s, words): return font(kind, s, words).getlength(words)
def write(d, x, y, words, kind, s, fill):
    """a line of text from the left edge, or from the right edge when it is Arabic"""
    if arabic(words): d.text((W - x, y), words, font=font(kind, s, words), fill=fill, anchor="ra", direction="rtl")
    else: d.text((x, y), words, font=font(kind, s), fill=fill)


def source(path, name):
    """the lines of one function exactly as they are in the repository, with their real line numbers"""
    s = open(place(path)).read(); f = next(n for n in ast.walk(ast.parse(s)) if isinstance(n, ast.FunctionDef) and n.name == name); a = min([f.lineno] + [d.lineno for d in f.decorator_list]); return s.split("\n")[a - 1:f.end_lineno], a


def colour(tok):
    while tok is not None:
        if tok in COL: return COL[tok]
        tok = tok.parent
    return (206, 216, 220)


def sheet(path, name, f, cols):
    """draw a function as one tall picture; long lines are folded and keep a single number"""
    lines, first = source(path, name); cw = f.getlength("0"); rows = []
    for k, l in enumerate(lines):
        ind = len(l) - len(l.lstrip()); toks = [(colour(t), v) for t, v in PythonLexer(stripnl=False, ensurenl=False).get_tokens(l)]; row, x = [], 0; rows.append([first + k, row])
        for c, v in toks:
            while v:
                if x >= cols - 1 or (x + len(v) > cols and len(v) < 22 and x > ind + 6): row = []; x = min(ind, 12) + 4; rows.append([None, row]); v = v.lstrip() or v[:0]
                part, v = v[:cols - x], v[cols - x:]
                if part: row.append((x, c, part)); x += len(part)
    im = Image.new("RGB", (W, len(rows) * LINE + 8), BG); d = ImageDraw.Draw(im); gut = M + int(cw * 4.4)
    for r, (no, row) in enumerate(rows):
        if no: d.text((M + cw * 3 - f.getlength(str(no)), r * LINE + 3), str(no), font=f, fill=(72, 92, 104))
        for x, c, s in row: d.text((gut + x * cw, r * LINE + 3), s, font=f, fill=c)
    return np.asarray(im), len(rows)


def nice(px_per_m, want=190):
    """a round length whose bar is close to the wanted width"""
    L = want / px_per_m; e = 10.0 ** np.floor(np.log10(L)); v = min((1, 2, 5, 10), key=lambda q: abs(np.log(q * e / L))) * e; u, n = next((u, n) for u, n in ((1, "m"), (1e-2, "cm"), (1e-3, "mm"), (1e-6, "µm")) if v >= u * .999); return v * px_per_m, f"{v / u:.0f} {n}"


def render(mod, folder, path, sound, only=None):
    cam = mod.Film.__new__(mod.Film).camera(); n = int(round(mod.LENGTH * mod.FPS)); F = dict(mono=font("mono", 23), lab=font("bold", 27)); names = {w: font(k, s, w) for l in mod.LABELS for w, k, s in ((l[2], "bold", 27), (l[3], "italic", 24))}; cols = int((W - 2 * M) / F["mono"].getlength("0") - 4.4)
    C = mod.CHAPTERS; T = [c[0] for c in C] + [mod.LENGTH]; code = [sheet(c[2], c[3], F["mono"], cols) for c in C]; base = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(base)
    write(d, M, 92, mod.TITLE, "bold", 66, INK); write(d, M + 2, 182, mod.TAGLINE, "text", 29, DIM)
    heads = []
    for k, c in enumerate(C): im = base.crop((0, FILM_Y + FILM_H, W, CODE_Y)); q = ImageDraw.Draw(im); o = FILM_Y + FILM_H; write(q, M, 962 - o, c[1], "bold", 56, INK); write(q, M, 1036 - o, mod.NOTES[k], "text", 29, DIM); heads.append(np.asarray(im).astype(np.float32))
    shade = 1 - .42 * np.clip((np.arange(FILM_H) - FILM_H + 170) / 170, 0, 1)[:, None, None] ** 1.5; base = np.asarray(base); fade = np.ones(H - CODE_Y, np.float32); fade[:40] = np.linspace(0, 1, 40); fade[-150:] = np.linspace(1, 0, 150); fade = fade[:, None, None]; e = encoder(path, W, H, mod.FPS, sound) if only is None else None
    for i in (range(n) if only is None else only):
        t = i / mod.FPS; k = max(j for j in range(len(C)) if T[j] <= t); a = base.copy(); p = np.asarray(Image.fromarray(frame(folder, i, n)).resize((W, FILM_H), Image.LANCZOS)) * shade; p = Image.fromarray(p.astype(np.uint8)); q = ImageDraw.Draw(p, "RGBA"); _, _, dist, fov = cam.at(t if i < n - DISSOLVE // 2 else (i - n) / mod.FPS); w, s = nice(FILM_H / (2 * dist * np.tan(np.radians(fov / 2)))); y = FILM_H - 40
        q.line([(M, y), (M + w, y)], fill=(255, 255, 255, 235), width=3); [q.line([(x, y - 7), (x, y + 7)], fill=(255, 255, 255, 235), width=3) for x in (M, M + w)]; q.text((M, y - 42), s, font=F["lab"], fill=(255, 255, 255, 240), stroke_width=1, stroke_fill=(0, 0, 0, 70))
        for t0, t1, nm, la in mod.LABELS:
            v = float(ease(t0, t0 + .35, t) * (1 - ease(t1 - .35, t1, t)))
            if v > .01: z = int(240 * v); q.text((W - M, y - 40), nm, font=names[nm], fill=(255, 255, 255, z), anchor="ra", stroke_width=1, stroke_fill=(0, 0, 0, int(70 * v))); q.text((W - M, y - 6), la, font=names[la], fill=(255, 255, 255, int(z * .85)), anchor="ra")
        a[FILM_Y:FILM_Y + FILM_H] = np.asarray(p); v = float(ease(T[k], T[k] + .30, t)); hd = heads[k] * v + (heads[k - 1] if k else heads[k]) * (1 - v); a[FILM_Y + FILM_H:CODE_Y] = hd
        g = (W - 2 * M + 8) / len(C)      # one segment per technique
        for j in range(len(C)):
            x0, x1 = int(M + j * g), int(M + (j + 1) * g - 8); a[910:916, x0:x1] = FAINT; f = np.clip((t - T[j]) / (T[j + 1] - T[j]), 0, 1); a[910:916, x0:x0 + int((x1 - x0) * f)] = WARM if j == k else (120, 104, 84)
        im, rows = code[k]; u = np.clip((t - T[k] - .15) / (T[k + 1] - T[k] - .3), 0, 1); at = u * (min(rows, 60) - 1); hi = int(at); hs = hi + ease(.7, 1, at - hi); off = max(0.0, (hs - 7) * LINE); h = H - CODE_Y; pane = np.zeros((h, W, 3), np.float32) + BG; o = int(off); part = im[o:o + h]; pane[:len(part)] = part
        r = int(hs * LINE - off); bar = pane[max(r, 0):r + LINE]; bar[:] = np.minimum(bar + np.array([26, 27, 24], np.float32), 255); bar[:, :8] = WARM; a[CODE_Y:] = (np.array(BG, np.float32) * (1 - fade * v) + pane * fade * v)
        if only is not None: Image.fromarray(a).save(f"{path}_{i:05d}.jpg", quality=92)
        else: e.stdin.write(a.tobytes())
    if e: e.stdin.close(); assert e.wait() == 0
