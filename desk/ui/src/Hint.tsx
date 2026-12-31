import React, { useEffect, useId, useRef, useState } from "react";
import { createPortal } from "react-dom";

/**
 * A friendly help bubble. It opens when the pointer rests on its child for a moment and at once
 * when the child gets keyboard focus; Escape, scrolling or leaving closes it. It is drawn on the
 * page itself, so a panel that clips its contents never cuts it off.
 */
export function Hint({
  text,
  children,
  block = false,
  className = "",
}: {
  text: React.ReactNode;
  children: React.ReactElement;
  block?: boolean;
  className?: string;
}) {
  const wrap = useRef<HTMLSpanElement>(null);
  const timer = useRef<number | undefined>(undefined);
  const id = useId();
  const [at, setAt] = useState<{ x: number; y: number; below: boolean } | null>(null);

  const clear = () => {
    if (timer.current !== undefined) window.clearTimeout(timer.current);
    timer.current = undefined;
  };
  /** Places the bubble above the item (below it near the top of the window); closes it once the item scrolls away. */
  const place = () => {
    const r = wrap.current?.getBoundingClientRect();
    if (!r || r.bottom < 0 || r.top > window.innerHeight) {
      setAt(null);
      return;
    }
    const below = r.top < 96;
    const x = Math.min(Math.max(r.left + r.width / 2, 160), window.innerWidth - 160);
    setAt({ x, y: below ? r.bottom + 10 : r.top - 10, below });
  };
  const show = (delay: number) => {
    clear();
    timer.current = window.setTimeout(place, delay);
  };
  const hide = () => {
    clear();
    setAt(null);
  };

  const open = at !== null;
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") hide();
    };
    // Tabbing onto an item scrolls the page; the bubble follows the item instead of vanishing.
    window.addEventListener("keydown", onKey);
    window.addEventListener("scroll", place, true);
    window.addEventListener("resize", place);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("scroll", place, true);
      window.removeEventListener("resize", place);
    };
  }, [open]);
  useEffect(() => () => clear(), []);

  const dir = typeof document !== "undefined" ? document.documentElement.dir || "ltr" : "ltr";
  return (
    <span
      ref={wrap}
      className={`${block ? "block" : "inline-flex"} ${className}`}
      onMouseEnter={() => show(250)}
      onMouseLeave={hide}
      onFocus={() => show(0)}
      onBlur={hide}
    >
      {React.cloneElement(children as React.ReactElement<Record<string, unknown>>, { "aria-describedby": at ? id : undefined })}
      {at &&
        typeof document !== "undefined" &&
        createPortal(
          <span
            id={id}
            role="tooltip"
            dir={dir}
            className="pointer-events-none fixed z-[1000] block max-w-[300px] rounded-lg border border-[var(--amber)] bg-[var(--surface-3)] px-3 py-2 text-start text-[12.5px] leading-snug text-[var(--text)] shadow-xl"
            style={{ left: at.x, top: at.y, transform: at.below ? "translate(-50%, 0)" : "translate(-50%, -100%)" }}
          >
            {text}
          </span>,
          document.body,
        )}
    </span>
  );
}
