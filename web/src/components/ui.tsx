import { Component, useEffect, useRef, useState, type ErrorInfo, type ReactNode } from "react";
import type { Num } from "../lib/api";
import { fmt, frameUrl, NOT_MEASURED } from "../lib/format";
import { slideIn } from "../lib/motion";

type Kind = "" | "accent" | "ok" | "bad" | "warn" | "tentative" | "nm" | "mono" | "p1" | "p3" | "p5";

export function Chip({ children, kind = "", title }: { children: ReactNode; kind?: Kind; title?: string }) {
  return <span className={`chip ${kind}`} title={title}>{children}</span>;
}

export function NM({ text = NOT_MEASURED }: { text?: string }) {
  return <Chip kind="nm">{text}</Chip>;
}

/** A measured value with its unit, or the "not measured" chip. Never a 0 for a missing value. */
export function Val({ v, unit = "", digits = 0, nm }: { v: Num | undefined; unit?: string; digits?: number; nm?: string }) {
  const s = fmt(v, digits);
  if (s === null) return <NM text={nm} />;
  return <span className="mono">{s}{unit && <span className="faint"> {unit}</span>}</span>;
}

export function Verdict({ v }: { v: string | null | undefined }) {
  if (!v) return <Chip>no verdict</Chip>;
  const kind: Kind = v === "supported" ? "ok" : v === "unsupported" ? "bad" : "warn";
  const icon = v === "supported" ? "✓" : v === "unsupported" ? "✕" : "?";
  return <Chip kind={kind}><span aria-hidden>{icon}</span> {v}</Chip>;
}

export function Tentative() {
  return <Chip kind="tentative" title="Cross-camera identity is never confirmed: no appearance re-identification">TENTATIVE identity</Chip>;
}

/** Page header: an optional eyebrow (the section), the title, one line of description, actions on the right. */
export function Hero({ eyebrow, title, children, actions, aside }: {
  eyebrow?: string; title: ReactNode; children?: ReactNode; actions?: ReactNode; aside?: ReactNode;
}) {
  return (
    <header className={`hero ${aside ? "with-aside" : ""}`} data-reveal>
      <div>
        {eyebrow && <div className="stage">{eyebrow}</div>}
        <h1>{title}</h1>
        {children && <p>{children}</p>}
        {actions && <div className="actions">{actions}</div>}
      </div>
      {aside && <div className="hero-aside">{aside}</div>}
    </header>
  );
}

export function SectionTitle({ children }: { children: ReactNode }) {
  return <h2 className="section-title">{children}</h2>;
}

export function Tabs<T extends string>({ tabs, value, onChange, label }: {
  tabs: { id: T; label: string }[]; value: T; onChange: (t: T) => void; label: string;
}) {
  return (
    <div className="tabs" role="tablist" aria-label={label}>
      {tabs.map((t) => (
        <button key={t.id} role="tab" aria-selected={t.id === value} onClick={() => onChange(t.id)}>{t.label}</button>
      ))}
    </div>
  );
}

export function Drawer({ open, title, onClose, children }: { open: boolean; title: string; onClose: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    slideIn(ref.current);
    const esc = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", esc);
    ref.current?.focus();
    return () => window.removeEventListener("keydown", esc);
  }, [open, onClose]);
  if (!open) return null;
  return (
    <>
      <div className="scrim" onClick={onClose} />
      <aside className="drawer" role="dialog" aria-modal="true" aria-label={title} ref={ref} tabIndex={-1}>
        <header><h2>{title}</h2><button className="btn" onClick={onClose}>Close</button></header>
        {children}
      </aside>
    </>
  );
}

/** "SOURCE" link under a figure: opens a drawer with the files and conditions behind it. */
export function Source({ summary, children }: { summary: ReactNode; children?: ReactNode }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="source">
      {summary}{children && <> · <button onClick={() => setOpen(true)}>View source</button></>}
      {children && <Drawer open={open} title="Source" onClose={() => setOpen(false)}>{children}</Drawer>}
    </div>
  );
}

export function Loading({ what = "Loading" }: { what?: string }) {
  return <div className="loading" role="status"><span className="cursor" />{what}…</div>;
}

export function ErrorPanel({ error, what, hint }: { error: Error; what?: string; hint?: string }) {
  return (
    <div className="card panel-error" role="alert">
      <div className="pixel">Something went wrong · {what ?? "this part could not be drawn"}</div>
      <p><span className="mono">{error.message}</span></p>
      <p className="muted mb-0">Details are in the terminal running <span className="mono">main.py app</span>.
        Nothing here is replaced by a placeholder.{hint ? ` ${hint}` : ""}</p>
    </div>
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return <div className="empty"><span className="pixel">{title}</span>{children}</div>;
}

export function Thumb({ camera, frame, have, label }: { camera: string; frame: number | null; have?: number; label?: string }) {
  const ok = frame !== null && have !== undefined && frame < have;
  return (
    <div className="thumb">
      {ok ? <img src={frameUrl(camera, frame!)} alt={`${camera} frame ${frame}`} loading="lazy" />
          : <div className="missing">Frame not extracted<br />(main.py precompute)</div>}
      <span className="tag">{label ?? camera}</span>
    </div>
  );
}

export function Stat({ k, v, unit, digits = 0, accent }: { k: string; v: Num | undefined; unit?: string; digits?: number; accent?: boolean }) {
  const s = fmt(v, digits);
  return (
    <div className="stat">
      <div className="k">{k}</div>
      {s === null ? <div className="nmwrap"><NM /></div>
                  : <div className={`v ${accent ? "accent" : ""}`}>{s}{unit && <span className="u">{unit}</span>}</div>}
    </div>
  );
}

export class ErrorBoundary extends Component<{ children: ReactNode; resetKey?: unknown }, { error: Error | null }> {
  state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) { return { error }; }
  componentDidCatch(error: Error, info: ErrorInfo) { console.error("screen failed", error, info.componentStack); }
  componentDidUpdate(prev: { resetKey?: unknown }) {
    if (prev.resetKey !== this.props.resetKey && this.state.error) this.setState({ error: null });
  }
  render() {
    return this.state.error ? <ErrorPanel error={this.state.error} what="this screen could not be drawn" /> : this.props.children;
  }
}
