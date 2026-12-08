// Light and dark themes (D-067). The choice is kept in localStorage; with no choice the system setting is followed.
// index.html sets data-theme before first paint; this hook keeps it in step and lets canvas code read the tokens.
import { useEffect, useState } from "react";

export type Theme = "light" | "dark";
const KEY = "vs.theme";

function systemTheme(): Theme {
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function current(): Theme {
  const t = document.documentElement.dataset.theme;
  return t === "dark" || t === "light" ? t : systemTheme();
}

export function useTheme(): [Theme, (t: Theme) => void] {
  const [theme, setTheme] = useState<Theme>(current);
  useEffect(() => { document.documentElement.dataset.theme = theme; }, [theme]);
  useEffect(() => {
    // Follow the system only while the user has not chosen.
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const on = () => { if (!localStorage.getItem(KEY)) setTheme(systemTheme()); };
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, []);
  return [theme, (t) => { localStorage.setItem(KEY, t); setTheme(t); }];
}

/** Resolved token values for <canvas> drawing; re-read whenever data-theme changes. */
export function useThemeColors<K extends string>(names: readonly K[]): Record<K, string> {
  const read = () => {
    const cs = getComputedStyle(document.documentElement);
    return Object.fromEntries(names.map((n) => [n, cs.getPropertyValue(`--${n}`).trim()])) as Record<K, string>;
  };
  const [colors, setColors] = useState(read);
  useEffect(() => {
    const mo = new MutationObserver(() => setColors(read()));
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "class"] });
    return () => mo.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [names.join(",")]);
  return colors;
}

// One on-video colour per detector class (D-065 vocabulary); any other label (older COCO runs) uses "other".
const CLASS_TOKEN: Record<string, string> = {
  person: "video-person", "stack of boxes": "video-stack", pallet: "video-pallet", forklift: "video-forklift", "mobile robot": "video-robot",
};
export const classToken = (label: string) => CLASS_TOKEN[label] ?? "video-other";
