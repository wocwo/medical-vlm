import type { ButtonHTMLAttributes, ReactNode } from "react";

export function Card({
  title,
  description,
  actions,
  children,
  padded = true,
  className = "",
}: {
  title?: ReactNode;
  description?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  padded?: boolean;
  className?: string;
}) {
  return (
    <section className={`card ${className}`}>
      {(title || actions) && (
        <header className="card-head">
          <div>
            {title && <h2>{title}</h2>}
            {description && <p className="muted">{description}</p>}
          </div>
          {actions && <div className="row gap">{actions}</div>}
        </header>
      )}
      <div className={padded ? "card-body" : ""}>{children}</div>
    </section>
  );
}

type ButtonProps = ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "primary" | "ghost" | "danger";
  loading?: boolean;
};

export function Button({ variant = "primary", loading, children, ...rest }: ButtonProps) {
  return (
    <button className={`btn ${variant}`} disabled={loading || rest.disabled} {...rest}>
      {loading && <span className="spin" aria-hidden />}
      {children}
    </button>
  );
}

export function Field({
  label,
  hint,
  children,
}: {
  label: string;
  hint?: string;
  children: ReactNode;
}) {
  return (
    <label className="field">
      <span className="field-label">
        {label}
        {hint && <em>{hint}</em>}
      </span>
      {children}
    </label>
  );
}

export function Pill({
  tone = "info",
  children,
}: {
  tone?: "ok" | "warn" | "bad" | "info";
  children: ReactNode;
}) {
  return <span className={`pill ${tone}`}>{children}</span>;
}

export function statusTone(status: string): "ok" | "warn" | "bad" | "info" {
  if (["completed", "approved", "ok", "finished"].includes(status)) return "ok";
  if (["refused", "awaiting_review", "stalled", "running"].includes(status)) return "warn";
  if (["rejected", "failed", "error", "budget_exceeded"].includes(status)) return "bad";
  return "info";
}

export function Spinner({ label = "加载中…" }: { label?: string }) {
  return (
    <div className="loading">
      <span className="spin" aria-hidden />
      {label}
    </div>
  );
}

export function ErrorBox({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const message = error instanceof Error ? error.message : String(error);
  return (
    <div className="error">
      <strong>请求失败</strong>
      <span>{message}</span>
      {onRetry && (
        <Button variant="ghost" onClick={onRetry}>
          重试
        </Button>
      )}
    </div>
  );
}

export function Empty({ title, hint }: { title: string; hint?: string }) {
  return (
    <div className="empty">
      <strong>{title}</strong>
      {hint && <span>{hint}</span>}
    </div>
  );
}

export function KeyValue({ rows }: { rows: Array<[string, ReactNode]> }) {
  return (
    <dl className="kv">
      {rows.map(([key, value]) => (
        <div key={key}>
          <dt>{key}</dt>
          <dd>{value ?? "—"}</dd>
        </div>
      ))}
    </dl>
  );
}

export function Meter({ value, tone = "ok" }: { value: number; tone?: "ok" | "warn" | "bad" }) {
  const width = Math.max(0, Math.min(1, value)) * 100;
  return (
    <div className="meter">
      <div className={`meter-fill ${tone}`} style={{ width: `${width}%` }} />
    </div>
  );
}

export function formatMs(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  return value >= 1000 ? `${(value / 1000).toFixed(1)} s` : `${Math.round(value)} ms`;
}

export function formatTime(value: string | null | undefined): string {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return date.toLocaleString("zh-CN", { hour12: false });
}
