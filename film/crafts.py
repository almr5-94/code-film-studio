"""The catalogue: read from the code itself, so it is never out of date."""
import ast, glob, re, textwrap
from film.core import ROOT, KIND
SURFACES = dict(plain="paint, clay, skin of simple things, metal when metal=1", fish="scales, silver flank, dark back", sand="wet or under-water sand", wood="planed wood", rope="twisted rope", cloth="woven cloth, optional check", skin="human skin, meat, roots", plankton="glass-shelled living things", nacre="pearl and mother of pearl", shell="rough shell with growth rings", rock="stone with lichen", sea="the sea surface (use SEA in the film)", hull="planked hull, limed below the water line", foam="spray and foam", weed="sea grass", glass="glass, water, ice, bubbles (trans=1, ior)", snow="drifting specks", bark="fibrous trunk", leaf="blades with veins; drier as `part` rises", fruit="creased, glossy, slightly see-through skin", dune="dry wind-rippled sand down to the grain")


def show(word=""):
    word = word.lower(); hit = lambda *s: not word or any(word in (x or "").lower() for x in s)
    for title, where in (("SIMULATIONS", "sims"), ("MODELS", "models"), ("SOUND", "audio"), ("TIME, CAMERA AND LIGHT", "film")):
        out = []
        for p in sorted(glob.glob(f"{ROOT}/{where}/*.py")):
            if where == "film" and not p.endswith(("timeline.py", "looks.py", "stage.py")): continue
            t = ast.parse(open(p).read()); doc = (ast.get_docstring(t) or "").strip(); rows = []
            for n in t.body:
                if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_"):
                    init = next((m for m in getattr(n, "body", []) if isinstance(m, ast.FunctionDef) and m.name == "__init__"), n if isinstance(n, ast.FunctionDef) else None); args = re.sub(r"^self,? ?", "", ast.unparse(init.args)) if init else ""; rows.append((n.name, args, (ast.get_docstring(n) or "").split("\n")[0]))
            if hit(p, doc, *[x for r in rows for x in r]): out.append((p[len(ROOT) + 1:], doc.split("\n\n")[0].replace("\n", " "), rows))
        if out: print(f"\n{title}")
        for p, doc, rows in out:
            print(f"\n  {p}\n" + textwrap.fill(doc, 108, initial_indent="    ", subsequent_indent="    "))
            for n, a, d in rows: print(f"      {n}({textwrap.shorten(a, 90, placeholder=' ...')})" + (f"  {textwrap.shorten(d, 110, placeholder=' ...')}" if d else ""))
    s = [(k, v) for k, v in SURFACES.items() if hit(k, v)]
    if s: print("\nSURFACES  (Renderer.material(name, kind, ...))\n" + "\n".join(f"  {k:9} {v}" for k, v in s))
    missing = [k for k in KIND if k not in SURFACES and k != "eye"]
    if missing: print("  not described yet:", ", ".join(missing))
