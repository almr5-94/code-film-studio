import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { Clapperboard, Languages, Moon, Sun } from "lucide-react";
import { Desk } from "./Desk";
import type { StudioLocale } from "./formatters";
import "./index.css";

const keep = (key: string, value: string) => { try { localStorage.setItem(key, value); } catch { /* private window */ } };
const round = "inline-flex h-9 items-center gap-1.5 rounded-lg border border-[var(--border)] bg-[var(--surface-2)] px-3 text-xs hover:border-[var(--amber)]";

function App() {
  const page = document.documentElement;
  const [dark, setDark] = useState(page.dataset.theme !== "light");
  const [locale, setLocale] = useState<StudioLocale>(page.dir === "rtl" ? "ar" : "en");
  const ar = locale === "ar";
  useEffect(() => { page.dataset.theme = dark ? "dark" : "light"; keep("codefilm.theme", page.dataset.theme); }, [page, dark]);
  useEffect(() => { page.lang = ar ? "ar-KW" : "en"; page.dir = ar ? "rtl" : "ltr"; keep("codefilm.locale", locale); }, [page, ar, locale]);
  return (
    <>
      <header className="border-b border-[var(--border)] bg-[var(--surface)]">
        <div className="mx-auto flex max-w-[1400px] items-center justify-between gap-3 px-5 py-3">
          <span className="flex items-center gap-2 text-sm font-semibold"><Clapperboard className="h-5 w-5 text-[var(--amber)]" />Code Film Studio</span>
          <span className="flex gap-2">
            <button type="button" className={round} onClick={() => setLocale(ar ? "en" : "ar")}><Languages className="h-4 w-4" />{ar ? "English" : "العربية"}</button>
            <button type="button" className={round} aria-label={dark ? (ar ? "الوضع النهاري" : "Day view") : (ar ? "الوضع الليلي" : "Night view")} onClick={() => setDark(!dark)}>{dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}</button>
          </span>
        </div>
      </header>
      <main className="mx-auto max-w-[1400px] px-5 py-7"><Desk locale={locale} /></main>
    </>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
