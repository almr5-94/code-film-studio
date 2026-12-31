/** Calls to the desk's server (desk/server.py). */

export type Version = "finished" | "draft";
export type View = "wide" | "vertical";

export interface FilmJob {
  kind: Version;
  state: "working" | "done" | "failed" | "stopped";
  at: number;
  said: string;
  error: string;
  step?: "waiting" | "drawing" | "sound" | "videos" | "vertical";
  drawn?: number;
  need?: number;
  left?: number | null;
}

export interface CodeFilm {
  id: string;
  title: string;
  tagline: string;
  seconds: number | null;
  parts: Array<{ at: number; title: string; note: string }>;
  example: boolean;
  wish: string;
  notes: Array<{ who: "person" | "studio"; text: string; at: number }>;
  versions: Partial<Record<Version, { at: number; current: boolean }>>;
  sheet: number | null;
  job: FilmJob | null;
  changed: number;
}

async function call<T>(path: string, method = "GET", body?: unknown): Promise<T> {
  const res = await fetch(`/api/films${path}`, {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await res.json().catch(() => null);
  if (!res.ok) throw new Error(typeof data?.detail === "string" ? data.detail : `The desk did not answer (${res.status}).`);
  return data as T;
}

export const codeFilms = {
  list: () => call<{ films: CodeFilm[]; problem: string | null }>(""),
  get: (id: string) => call<CodeFilm>(`/${id}`),
  create: (title: string, wish: string, seconds: number | null) => call<CodeFilm>("", "POST", { title, wish, seconds }),
  change: (id: string, wish: string) => call<CodeFilm>(`/${id}/change`, "POST", { wish }),
  carryOn: (id: string) => call<CodeFilm>(`/${id}/carry-on`, "POST"),
  make: (id: string) => call<CodeFilm>(`/${id}/make`, "POST"),
  stop: (id: string) => call<CodeFilm>(`/${id}/stop`, "POST"),
  remove: (id: string) => call(`/${id}`, "DELETE"),
  poster: (f: CodeFilm) => `/api/films/${f.id}/poster?v=${f.versions.finished?.at ?? f.versions.draft?.at ?? f.sheet}`,
  video: (f: CodeFilm, version: Version, view: View) => `/api/films/${f.id}/files/${version}-${view}?v=${f.versions[version]?.at}`,
  sheet: (f: CodeFilm) => `/api/films/${f.id}/files/sheet?v=${f.sheet}`,
};
