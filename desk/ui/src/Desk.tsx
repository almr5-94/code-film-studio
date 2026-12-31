/**
 * Code Films desk: say what a film is about, follow it being written and drawn, watch it, ask for changes.
 * The work happens in desk/films.py.
 */
import React, { useCallback, useEffect, useRef, useState } from "react";
import { ArrowLeft, Check, Clapperboard, Download, Loader2, Play, Plus, RotateCcw, Send, Square, Trash2, X } from "lucide-react";
import { codeFilms, type CodeFilm, type FilmJob, type Version, type View } from "./client";
import { formatDate, formatNumber, type StudioLocale } from "./formatters";
import { Hint } from "./Hint";

type Say = (en: string, ar: string) => string;
const LAST = "codefilm.last";
const field = "w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] px-3 py-2 text-sm text-[var(--text)] placeholder:text-[var(--text-2)] focus:border-[var(--amber)] focus:outline-none";
const plain = "inline-flex items-center justify-center gap-1.5 rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 py-2 text-xs text-[var(--text)] transition-colors hover:border-[var(--amber)] disabled:cursor-not-allowed disabled:opacity-40";
const strong = "inline-flex items-center justify-center gap-1.5 rounded-lg bg-[var(--amber)] px-4 py-2 text-sm font-semibold text-[var(--bg)] disabled:cursor-not-allowed disabled:opacity-50";
const text = (e: unknown) => (e instanceof Error ? e.message : String(e));
const working = (f: CodeFilm) => f.job?.state === "working";

const IDEAS: Array<[string, string, string, string]> = [
  ["Salt", "Start inside a grain of salt, rise through a wave and end high over the sea at sunset.", "الملح", "ابدأ من داخل حبة ملح، ثم اصعد عبر موجة، وانتهِ عاليًا فوق البحر وقت الغروب."],
  ["Coffee", "A coffee flower becomes a cherry, a roasted bean, a grind, and the steam over a cup.", "القهوة", "زهرة بن تصير ثمرة، ثم حبة محمّصة، ثم طحينًا، ثم بخارًا فوق فنجان."],
  ["Rain", "Follow one raindrop from a storm cloud over the desert to the flower it wakes.", "المطر", "اتبع قطرة مطر واحدة من سحابة فوق الصحراء إلى الزهرة التي توقظها."],
];

function minutes(seconds: number, l: StudioLocale, say: Say): string {
  if (seconds < 60) return say("less than a minute left", "بقي أقل من دقيقة");
  const m = formatNumber(Math.round(seconds / 60), l);
  return say(`about ${m} min left`, `بقي نحو ${m} د`);
}

function since(at: number, l: StudioLocale, say: Say): string {
  const m = Math.floor((Date.now() / 1000 - at) / 60);
  if (m < 1) return say("Started just now", "بدأ الآن");
  const n = formatNumber(m, l);
  return say(`Started ${n} min ago`, `بدأ قبل ${n} د`);
}

function doing(job: FilmJob, say: Say): string {
  if (job.step === "waiting") return say("Waiting for another film to finish with the graphics card", "بانتظار انتهاء فيلم آخر من بطاقة الرسومات");
  if (job.step === "sound") return say("Making the sound", "إعداد الصوت");
  if (job.step === "videos") return say("Putting the wide video together", "تجميع الفيديو العريض");
  if (job.step === "vertical") return say("Putting the vertical video together", "تجميع الفيديو العمودي");
  if (job.said) return job.said;
  if (job.kind === "finished") return job.drawn ? say("Drawing the film at full quality", "رسم الفيلم بالجودة الكاملة") : say("Setting up the scenes", "تجهيز المشاهد");
  return say("Reading what you asked for", "قراءة ما طلبته");
}

function badge(f: CodeFilm, say: Say): { words: string; tone: string } {
  if (working(f)) return { words: f.job?.kind === "finished" ? say("Being drawn", "قيد الرسم") : say("Being written", "قيد الكتابة"), tone: "var(--amber)" };
  if (f.job?.state === "failed") return { words: say("Needs you", "بحاجة إليك"), tone: "var(--red)" };
  if (f.versions.finished?.current) return { words: say("Finished", "مكتمل"), tone: "var(--green)" };
  if (f.versions.draft) return { words: say("Draft to watch", "مسودة للمشاهدة"), tone: "var(--amber)" };
  if (f.example) return { words: say("Not made yet", "لم يُنجز بعد"), tone: "var(--text-2)" };
  return { words: say("Stopped", "متوقف"), tone: "var(--text-2)" };
}

/* ---------- a new film ---------- */

function NewFilm({ say, onMade, onClose }: { say: Say; onMade: (f: CodeFilm) => void; onClose: () => void }) {
  const [title, setTitle] = useState("");
  const [wish, setWish] = useState("");
  const [seconds, setSeconds] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const go = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!title.trim() || !wish.trim() || busy) return;
    setBusy(true);
    setError("");
    try {
      onMade(await codeFilms.create(title, wish, seconds ? Number(seconds) : null));
    } catch (err) {
      setError(text(err));
      setBusy(false);
    }
  };
  return (
    <form onSubmit={go} aria-label={say("New film", "فيلم جديد")} className="studio-panel space-y-4 rounded-xl p-5">
      <div className="flex items-center justify-between gap-3">
        <h2 className="text-lg font-semibold">{say("New film", "فيلم جديد")}</h2>
        <button type="button" onClick={onClose} aria-label={say("Close", "إغلاق")} className={plain}><X className="h-4 w-4" /></button>
      </div>
      <div className="flex flex-wrap gap-3">
        <label className="min-w-[220px] flex-1 text-sm">
          <span className="mb-1 block text-[var(--text-2)]">{say("Name of the film", "اسم الفيلم")}</span>
          <input autoFocus className={field} value={title} maxLength={80} onChange={(e) => setTitle(e.target.value)} />
        </label>
        <label className="text-sm">
          <span className="mb-1 block text-[var(--text-2)]">{say("Length", "المدة")}</span>
          <select className={field} value={seconds} onChange={(e) => setSeconds(e.target.value)}>
            <option value="">{say("Whatever suits the story", "ما يناسب القصة")}</option>
            {[15, 20, 30, 45].map((s) => <option key={s} value={s}>{say(`${s} seconds`, `${s} ثانية`)}</option>)}
          </select>
        </label>
      </div>
      <label className="block text-sm">
        <span className="mb-1 block text-[var(--text-2)]">{say("What is it about? Say what it starts on, what it passes through and where it ends.", "عمّ يتحدث؟ اذكر بدايته وما يمر به ونهايته.")}</span>
        <textarea className={`${field} min-h-[120px]`} value={wish} maxLength={8000} onChange={(e) => setWish(e.target.value)} />
      </label>
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <span className="text-[var(--text-2)]">{say("Or start from an idea:", "أو ابدأ من فكرة:")}</span>
        {IDEAS.map(([en, about, a, aboutAr]) => (
          <button key={en} type="button" className={plain} onClick={() => { setTitle(say(en, a)); setWish(say(about, aboutAr)); }}>{say(en, a)}</button>
        ))}
      </div>
      {error && <p role="alert" className="text-sm text-[var(--red)]">{error}</p>}
      <div className="flex flex-wrap items-center gap-3">
        <button type="submit" className={strong} disabled={!title.trim() || !wish.trim() || busy}>{busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Clapperboard className="h-4 w-4" />}{say("Write the film", "اكتب الفيلم")}</button>
        <p className="max-w-[62ch] text-xs text-[var(--text-2)]">{say("Claude writes it on your subscription and shows you a small draft first. This usually takes half an hour to an hour and a half; you can close this page meanwhile.", "يكتبه Claude ضمن اشتراكك ويعرض عليك مسودة صغيرة أولًا. يستغرق ذلك عادة من نصف ساعة إلى ساعة ونصف، ويمكنك إغلاق الصفحة في الأثناء.")}</p>
      </div>
    </form>
  );
}

/* ---------- one film ---------- */

function Screen({ film, say, locale }: { film: CodeFilm; say: Say; locale: StudioLocale }) {
  const has = (v: Version) => Boolean(film.versions[v]);
  const best: Version = has("finished") && (film.versions.finished!.current || !has("draft")) ? "finished" : "draft";
  const [picked, setPicked] = useState<Version | null>(null);
  const [view, setView] = useState<View>("wide");
  const [at, setAt] = useState(0);
  const video = useRef<HTMLVideoElement>(null);
  const version = picked && has(picked) ? picked : best;
  const choice = (on: boolean) => `${plain} ${on ? "!border-[var(--amber)] !text-[var(--amber)]" : ""}`;

  if (!has(version)) {
    return (
      <div className="studio-panel flex aspect-video items-center justify-center overflow-hidden rounded-xl bg-[var(--surface-2)]">
        {film.example && !working(film) ? <img src={codeFilms.poster(film)} alt="" className="h-full w-full object-cover" /> : film.sheet
          ? <img src={codeFilms.sheet(film)} alt={say("The moments of the film so far", "لحظات الفيلم حتى الآن")} className="h-full w-full object-contain" />
          : <p className="max-w-[40ch] px-6 text-center text-sm text-[var(--text-2)]">{say("The first pictures appear here as soon as they are drawn.", "تظهر أولى الصور هنا فور رسمها.")}</p>}
      </div>
    );
  }
  const now = film.parts.reduce((k, p, i) => (at >= p.at - 0.02 ? i : k), 0);
  return (
    <>
    <div className="order-1 min-w-0 space-y-3">
      <div className="flex justify-center overflow-hidden rounded-xl border border-[var(--border)] bg-black">
        <video ref={video} key={`${version}-${view}`} controls loop playsInline preload="metadata" poster={view === "wide" ? codeFilms.poster(film) : undefined} src={codeFilms.video(film, version, view)}
          aria-label={film.title} onTimeUpdate={(e) => setAt(e.currentTarget.currentTime)} className={view === "wide" ? "aspect-video w-full" : "aspect-[9/16] h-[72vh] max-h-[860px]"} />
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <button type="button" aria-pressed={view === "wide"} className={choice(view === "wide")} onClick={() => setView("wide")}>{say("Wide", "عريض")}</button>
        <Hint text={say("For phones. The code that draws each moment runs under the picture.", "للهواتف. يظهر تحت الصورة الكود الذي يرسم كل لحظة.")}>
          <button type="button" aria-pressed={view === "vertical"} className={choice(view === "vertical")} onClick={() => setView("vertical")}>{say("Vertical, with its code", "عمودي مع الكود")}</button>
        </Hint>
        {has("finished") && has("draft") && !film.example && (
          <>
            <span className="mx-1 h-5 w-px bg-[var(--border)]" />
            <button type="button" aria-pressed={version === "finished"} className={choice(version === "finished")} onClick={() => setPicked("finished")}>{say("Finished film", "الفيلم المكتمل")}</button>
            <button type="button" aria-pressed={version === "draft"} className={choice(version === "draft")} onClick={() => setPicked("draft")}>{say("Draft", "المسودة")}</button>
          </>
        )}
        <a className={`${plain} ms-auto`} href={`${codeFilms.video(film, version, view)}&download=true`}><Download className="h-3.5 w-3.5" />{say("Download", "تنزيل")}</a>
      </div>
    </div>
      {film.parts.length > 0 && (
        <ol className="order-3 grid min-w-0 content-start gap-2 sm:grid-cols-2 lg:col-start-1" aria-label={say("The parts of the film", "أجزاء الفيلم")}>
          {film.parts.map((p, i) => (
            <li key={`${p.at}-${p.title}`}>
              <button type="button" aria-current={i === now} className={`w-full rounded-lg border p-3 text-start transition-colors hover:border-[var(--amber)] ${i === now ? "border-[var(--amber)] bg-[var(--amber-dim)]" : "border-[var(--border)]"}`}
                onClick={() => { const v = video.current; if (v) { v.currentTime = p.at + 0.05; void v.play().catch(() => undefined); } }}>
                <span className="flex items-baseline justify-between gap-2"><bdi className="text-sm font-medium">{p.title}</bdi><span className="tnum text-xs text-[var(--text-2)]">{say(`${formatNumber(p.at, locale)} s`, `${formatNumber(p.at, locale)} ث`)}</span></span>
                <span className="mt-0.5 block text-xs text-[var(--text-2)]"><bdi>{p.note}</bdi></span>
              </button>
            </li>
          ))}
        </ol>
      )}
    </>
  );
}

function OneFilm({ first, say, locale, onBack }: { first: CodeFilm; say: Say; locale: StudioLocale; onBack: () => void }) {
  const [film, setFilm] = useState(first);
  const [wish, setWish] = useState("");
  const [busy, setBusy] = useState(false);
  const [sure, setSure] = useState(false);
  const [error, setError] = useState("");
  const active = working(film);

  useEffect(() => {
    let alive = true;
    const t = window.setInterval(async () => {
      try {
        const now = await codeFilms.get(first.id);
        if (alive) setFilm(now);
      } catch { /* the next look may work */ }
    }, active ? 2500 : 15000);
    return () => { alive = false; window.clearInterval(t); };
  }, [first.id, active]);

  const act = async (what: () => Promise<CodeFilm>) => {
    setBusy(true);
    setError("");
    try {
      setFilm(await what());
      return true;
    } catch (e) {
      setError(text(e));
      return false;
    } finally {
      setBusy(false);
    }
  };
  const job = film.job;
  const share = job?.need ? Math.min(100, Math.round(((job.drawn ?? 0) / job.need) * 100)) : null;
  const { words, tone } = badge(film, say);
  const canMake = film.versions.draft && !film.versions.finished?.current;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-3">
        <button type="button" className={plain} onClick={onBack}><ArrowLeft className="h-4 w-4 rtl:rotate-180" />{say("All films", "كل الأفلام")}</button>
        <h1 className="text-xl font-semibold"><bdi>{film.title}</bdi></h1>
        <span className="rounded-full border px-2.5 py-0.5 text-xs" style={{ color: tone, borderColor: tone }}>{words}</span>
        {film.seconds ? <span className="tnum text-xs text-[var(--text-2)]">{say(`${formatNumber(film.seconds, locale)} seconds`, `${formatNumber(film.seconds, locale)} ثانية`)}</span> : null}
      </div>
      <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_360px] lg:grid-rows-[auto_1fr]">
        <Screen film={film} say={say} locale={locale} />
        <aside className="order-2 min-w-0 space-y-4 lg:col-start-2 lg:row-span-2 lg:row-start-1">
          {active && job && (
            <section className="studio-panel space-y-3 rounded-xl p-4" aria-live="polite" aria-label={say("What is happening now", "ما يجري الآن")}>
              <p className="flex items-start gap-2 text-sm"><Loader2 className="mt-0.5 h-4 w-4 shrink-0 animate-spin text-[var(--amber)]" /><bdi className="min-w-0 break-words">{doing(job, say)}</bdi></p>
              {share !== null && job.drawn !== undefined && (
                <div>
                  <div role="progressbar" aria-label={say("Pictures drawn", "الصور المرسومة")} aria-valuenow={share} aria-valuemin={0} aria-valuemax={100} className="h-1.5 overflow-hidden rounded-full bg-[var(--surface-3)]"><div className="h-full rounded-full bg-[var(--amber)] transition-[width] duration-700" style={{ width: `${share}%` }} /></div>
                  <p className="tnum mt-1.5 text-xs text-[var(--text-2)]">{say(`${formatNumber(job.drawn, locale)} of ${formatNumber(job.need!, locale)} pictures drawn`, `رُسمت ${formatNumber(job.drawn, locale)} من ${formatNumber(job.need!, locale)} صورة`)}{job.left ? ` · ${minutes(job.left, locale, say)}` : ""}</p>
                </div>
              )}
              <p className="tnum text-xs text-[var(--text-2)]">{since(job.at, locale, say)}</p>
              <button type="button" className={plain} disabled={busy} onClick={() => void act(() => codeFilms.stop(film.id))}><Square className="h-3.5 w-3.5" />{say("Stop", "إيقاف")}</button>
            </section>
          )}
          {!active && (job?.state === "failed" || job?.state === "stopped") && (
            <section className="studio-panel space-y-3 rounded-xl p-4">
              <p role="alert" className="break-words text-sm">{job.state === "stopped" ? say("The work was stopped. What is already done is kept.", "أُوقف العمل. ما أُنجز محفوظ.") : <bdi>{job.error}</bdi>}</p>
              <button type="button" className={strong} disabled={busy} onClick={() => void act(() => (job.kind === "finished" ? codeFilms.make(film.id) : codeFilms.carryOn(film.id)))}><RotateCcw className="h-4 w-4" />{say("Carry on", "متابعة")}</button>
            </section>
          )}
          {!active && !film.example && canMake && !(job?.kind === "finished" && job.state !== "done") && (
            <section className="studio-panel space-y-3 rounded-xl p-4">
              <h2 className="text-sm font-semibold">{say("Happy with the draft?", "هل أعجبتك المسودة؟")}</h2>
              <p className="text-xs text-[var(--text-2)]">{say("The finished film is drawn again in full size and detail. It usually takes 15 to 40 minutes.", "يُرسم الفيلم المكتمل من جديد بالحجم والتفاصيل الكاملة، ويستغرق عادة من 15 إلى 40 دقيقة.")}</p>
              <button type="button" className={strong} disabled={busy} onClick={() => void act(() => codeFilms.make(film.id))}><Play className="h-4 w-4" />{say("Make the finished film", "أنجز الفيلم المكتمل")}</button>
            </section>
          )}
          {film.example && film.versions.finished && <section className="studio-panel rounded-xl p-4 text-sm text-[var(--text-2)]">{say("This film came with the studio. Press a part to jump to it.", "هذا الفيلم مرفق مع الاستوديو. اضغط على أي جزء للانتقال إليه.")}</section>}
          {film.example && !film.versions.finished && !job && (
            <section className="studio-panel space-y-3 rounded-xl p-4">
              <p className="text-sm">{say("The code of this film came with the studio, and it has not been made on this computer yet. Your graphics card draws it, usually in 15 to 40 minutes.", "كود هذا الفيلم مرفق مع الاستوديو، ولم يُنجز على هذا الحاسوب بعد. ترسمه بطاقة الرسومات عادة خلال 15 إلى 40 دقيقة.")}</p>
              <button type="button" className={strong} disabled={busy} onClick={() => void act(() => codeFilms.make(film.id))}><Play className="h-4 w-4" />{say("Make this film", "أنجز هذا الفيلم")}</button>
            </section>
          )}
          {!active && !film.example && film.versions.draft && (
            <form className="studio-panel space-y-3 rounded-xl p-4" onSubmit={async (e) => { e.preventDefault(); if (wish.trim() && (await act(() => codeFilms.change(film.id, wish)))) setWish(""); }}>
              <label className="block text-sm font-semibold" htmlFor="film-change">{say("Ask for a change", "اطلب تعديلًا")}</label>
              <textarea id="film-change" className={`${field} min-h-[90px]`} value={wish} maxLength={8000} onChange={(e) => setWish(e.target.value)} placeholder={say("Stay longer on the flower and end at night", "أطل اللقطة على الزهرة وانتهِ ليلًا")} />
              <button type="submit" className={plain} disabled={!wish.trim() || busy}><Send className="h-3.5 w-3.5 rtl:-scale-x-100" />{say("Change the film", "عدّل الفيلم")}</button>
            </form>
          )}
          {error && <p role="alert" className="text-sm text-[var(--red)]">{error}</p>}
          {(film.wish || film.notes.length > 0) && (
            <section className="studio-panel space-y-3 rounded-xl p-4" aria-label={say("What was said", "ما قيل")}>
              {[...(film.wish ? [{ who: "person" as const, text: film.wish, at: 0 }] : []), ...film.notes].map((n, i) => (
                <div key={i} className="text-sm">
                  <p className="text-xs text-[var(--text-2)]">{n.who === "person" ? say("You asked", "طلبت") : say("The studio", "الاستوديو")}</p>
                  <p className="mt-0.5 whitespace-pre-wrap break-words"><bdi>{n.text}</bdi></p>
                </div>
              ))}
            </section>
          )}
          {!film.example && (sure
            ? <div className="flex flex-wrap items-center gap-2 text-xs"><span className="text-[var(--text-2)]">{say("Take it off the desk? Its files are kept.", "إزالته من القائمة؟ تبقى ملفاته محفوظة.")}</span>
                <button type="button" className={`${plain} !border-[var(--red)] !text-[var(--red)]`} onClick={async () => { try { await codeFilms.remove(film.id); onBack(); } catch (e) { setError(text(e)); setSure(false); } }}><Check className="h-3.5 w-3.5" />{say("Take it off", "أزله")}</button>
                <button type="button" className={plain} onClick={() => setSure(false)}>{say("Keep it", "أبقه")}</button></div>
            : <button type="button" className={plain} onClick={() => setSure(true)}><Trash2 className="h-3.5 w-3.5" />{say("Take this film off the desk", "أزل هذا الفيلم من القائمة")}</button>)}
        </aside>
      </div>
    </div>
  );
}

/* ---------- all films ---------- */

function Card({ film, say, locale, onOpen }: { film: CodeFilm; say: Say; locale: StudioLocale; onOpen: () => void }) {
  const { words, tone } = badge(film, say);
  const picture = film.versions.finished || film.versions.draft || film.sheet || film.example;
  return (
    <article className="studio-panel overflow-hidden rounded-xl">
      <button type="button" onClick={onOpen} aria-label={say(`Open ${film.title}`, `افتح ${film.title}`)} className="block w-full text-start focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--amber)]">
        <span className="flex aspect-video items-center justify-center overflow-hidden bg-[var(--surface-3)]">
          {picture ? <img src={codeFilms.poster(film)} alt="" loading="lazy" className="h-full w-full object-cover" /> : <Clapperboard className="h-8 w-8 text-[var(--text-2)]" />}
        </span>
        <span className="flex items-center justify-between gap-3 p-3">
          <span className="min-w-0"><bdi className="block truncate text-sm font-semibold">{film.title}</bdi>
            <span className="tnum block text-xs text-[var(--text-2)]">{film.example ? say("Came with the studio", "مرفق مع الاستوديو") : formatDate(film.changed * 1000, locale)}</span></span>
          <span className="shrink-0 text-xs" style={{ color: tone }}>{words}</span>
        </span>
      </button>
    </article>
  );
}

export function Desk({ locale }: { locale: StudioLocale }) {
  const say = useCallback<Say>((en, a) => (locale === "ar" ? a : en), [locale]);
  const [films, setFilms] = useState<CodeFilm[] | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [open, setOpen] = useState<CodeFilm | null>(null);
  const [making, setMaking] = useState(false);
  const [error, setError] = useState("");

  const enter = useCallback((f: CodeFilm | null) => {
    try { if (f) localStorage.setItem(LAST, f.id); else localStorage.removeItem(LAST); } catch { /* private window */ }
    setMaking(false);
    setOpen(f);
  }, []);
  const refresh = useCallback(async () => {
    try {
      const d = await codeFilms.list();
      setFilms(d.films);
      setProblem(d.problem);
      setError("");
    } catch (e) {
      setError(text(e));
      setFilms((old) => old ?? []);
    }
  }, []);
  useEffect(() => {
    let last: string | null = null;
    try { last = localStorage.getItem(LAST); } catch { /* private window */ }
    if (last) codeFilms.get(last).then(enter).catch(() => enter(null));
  }, [enter]);
  useEffect(() => {
    if (open) return;
    void refresh();
    const t = window.setInterval(() => void refresh(), 5000);
    return () => window.clearInterval(t);
  }, [open, refresh]);

  if (open) return <OneFilm key={open.id} first={open} say={say} locale={locale} onBack={() => enter(null)} />;
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold">{say("Code Films", "أفلام برمجية")}</h1>
          <p className="mt-1 max-w-[64ch] text-sm text-[var(--text-2)]">{say("Say what a film is about. Claude writes it as code: one unbroken shot, with everything in it modelled, moved, lit and scored from nothing.", "صف موضوع الفيلم، فيكتبه Claude بالكود: لقطة واحدة متصلة، كل ما فيها من أشكال وحركة وضوء وصوت مصنوع من الصفر.")}</p>
        </div>
        {!making && <button type="button" className={strong} disabled={Boolean(problem)} onClick={() => setMaking(true)}><Plus className="h-4 w-4" />{say("New film", "فيلم جديد")}</button>}
      </div>
      {problem && <p role="status" className="studio-panel rounded-xl p-4 text-sm">{problem}</p>}
      {error && <p role="alert" className="text-sm text-[var(--red)]">{error}</p>}
      {making && <NewFilm say={say} onClose={() => setMaking(false)} onMade={enter} />}
      {films === null ? <Loader2 className="h-5 w-5 animate-spin text-[var(--text-2)]" /> : (
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">{films.map((f) => <Card key={f.id} film={f} say={say} locale={locale} onOpen={() => enter(f)} />)}</div>
      )}
    </div>
  );
}
