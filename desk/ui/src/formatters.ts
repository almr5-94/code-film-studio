/**
 * Centralized locale-aware formatting utilities.
 *
 * Strictly pins Arabic rendering to `ar-KW-u-nu-latn` and English to `en-US`,
 * normalizing any Eastern/Western Arabic-Indic numerals so 100% of rendered
 * digits are ASCII `0-9` (never `٠-٩`).
 */

export type StudioLocale = "en" | "ar";

export const LOCALE_TAGS: Record<StudioLocale, string> = {
  en: "en-US",
  ar: "ar-KW-u-nu-latn",
};

const ARABIC_INDIC_MAP: Record<string, string> = {
  "\u0660": "0",
  "\u0661": "1",
  "\u0662": "2",
  "\u0663": "3",
  "\u0664": "4",
  "\u0665": "5",
  "\u0666": "6",
  "\u0667": "7",
  "\u0668": "8",
  "\u0669": "9",
  "\u06F0": "0",
  "\u06F1": "1",
  "\u06F2": "2",
  "\u06F3": "3",
  "\u06F4": "4",
  "\u06F5": "5",
  "\u06F6": "6",
  "\u06F7": "7",
  "\u06F8": "8",
  "\u06F9": "9",
};

/** Guarantee every digit in a formatted string is ASCII `0-9`. */
export function toAsciiDigits(value: string): string {
  return value.replace(/[\u0660-\u0669\u06F0-\u06F9]/g, (ch) => ARABIC_INDIC_MAP[ch] ?? ch);
}

function resolveTag(locale: StudioLocale): string {
  return locale === "ar" ? LOCALE_TAGS.ar : LOCALE_TAGS.en;
}

/**
 * Format a numeric value using `ar-KW-u-nu-latn` or `en-US` with ASCII `0-9` digits.
 */
export function formatNumber(
  value: number | string | null | undefined,
  locale: StudioLocale = "en",
  options?: Intl.NumberFormatOptions
): string {
  if (value === null || value === undefined || value === "") return "—";
  const num = typeof value === "number" ? value : Number(value);
  if (!Number.isFinite(num)) return "—";
  const formatted = new Intl.NumberFormat(resolveTag(locale), {
    numberingSystem: "latn",
    ...options,
  }).format(num);
  return toAsciiDigits(formatted);
}

/**
 * Format a Date, ISO string, or epoch timestamp (seconds or ms) pinned to
 * `ar-KW-u-nu-latn` or `en-US` with ASCII `0-9` digits.
 */
export function formatDate(
  value: Date | number | string | null | undefined,
  locale: StudioLocale = "en",
  options: Intl.DateTimeFormatOptions = {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  }
): string {
  if (value === null || value === undefined || value === "") return "—";
  let date: Date;
  if (value instanceof Date) {
    date = value;
  } else if (typeof value === "number") {
    if (!Number.isFinite(value) || value <= 0) return "—";
    // Support Unix epoch in seconds (10 digits) or milliseconds (13 digits).
    const ms = value < 1e12 ? value * 1000 : value;
    date = new Date(ms);
  } else {
    date = new Date(value);
  }
  if (Number.isNaN(date.getTime())) return "—";
  const formatted = new Intl.DateTimeFormat(resolveTag(locale), {
    numberingSystem: "latn",
    ...options,
  }).format(date);
  return toAsciiDigits(formatted);
}
