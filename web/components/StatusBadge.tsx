"use client";
import { useEffect, useState } from "react";
import { getHealth } from "@/lib/api";
import { ApiError, Health } from "@/lib/types";

export default function StatusBadge({ refreshKey }: { refreshKey: number }) {
  const [health, setHealth] = useState<Health | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    let alive = true;
    const load = () =>
      getHealth()
        .then((h) => alive && (setHealth(h), setErr(null)))
        .catch((e: ApiError) => alive && (setHealth(null), setErr(e.message)));
    load();
    const t = setInterval(load, 30000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [refreshKey]);

  const state = err ? "down" : health?.status ?? "loading";
  const label = { healthy: "Healthy", degraded: "Degraded", down: "API unreachable", loading: "Checking…" }[state];

  return (
    <div className="status">
      <button className={`badge badge-${state}`} onClick={() => setOpen((o) => !o)} aria-expanded={open}>
        <span className="dot" /> {label}
        {health && (
          <span className="badge-meta">
            {health.calls_today}/{health.daily_call_cap} calls today
          </span>
        )}
      </button>
      {open && (
        <div className="status-pop" role="dialog">
          {err && <p className="problem">{err}</p>}
          {health && health.problems.length === 0 && <p>All checks pass. Models, index and vector store are ready.</p>}
          {health?.problems.map((p, i) => (
            <div key={i} className="problem">
              <strong>{p.reason}</strong>
              <div className="fix">Fix: {p.fix}</div>
            </div>
          ))}
          {health && (
            <dl className="kv">
              <dt>Vector store</dt>
              <dd>{health.vector_store}</dd>
              <dt>Index</dt>
              <dd>
                {health.index.embed_model ?? "none"}
                {health.index.units && ` · ${Object.entries(health.index.units).map(([k, v]) => `${v} ${k}`).join(", ")}`}
              </dd>
              {Object.entries(health.models).map(([role, slug]) => (
                <div key={role} className="kv-row">
                  <dt>{role}</dt>
                  <dd>
                    <code>{slug}</code>
                  </dd>
                </div>
              ))}
            </dl>
          )}
        </div>
      )}
    </div>
  );
}
