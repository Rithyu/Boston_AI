import type { Num } from "./api";

export const NOT_MEASURED = "not measured";

/** A measured number, or null kept visible as null (the caller renders the "not measured" chip). */
export function fmt(v: Num | undefined, digits = 0): string | null {
  if (v === null || v === undefined || Number.isNaN(v)) return null;
  return v.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

export const sec = (v: Num | undefined, digits = 1) => (v === null || v === undefined ? null : `${v.toFixed(digits)} s`);
export const cam = (id: string) => id.replace("Camera_", "cam ");
export const typeName = (t: string) => t.replace("object_", "").replace(/_/g, " ");
export const shortId = (id: string) => id.slice(0, 8);
export const frameUrl = (camera: string, frame: number) => `/frames/${camera}/${String(frame).padStart(3, "0")}.jpg`;
export const stamp = (file: string) => file.replace(/\.json$/, "").split("_").slice(-1)[0];

export function outcome(e: { verdict: string | null; route: string | null }): string {
  if (e.verdict) return e.verdict;
  return e.route === "local" || e.route === "cloud" ? "sent, no verdict" : "not sent to a model";
}

export const VERDICT_COLOR: Record<string, string> = {
  supported: "var(--verified)", unsupported: "var(--alert)", uncertain: "var(--tentative)",
  "sent, no verdict": "var(--series-4)", "not sent to a model": "var(--line-strong)",
};
export const DEVICE_COLOR: Record<string, string> = { cpu: "var(--series-1)", mps: "var(--series-4)" };
