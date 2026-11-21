"use client";
import { useState } from "react";
import AnswerPanel from "@/components/AnswerPanel";
import QueryBox from "@/components/QueryBox";
import SourcesPanel from "@/components/SourcesPanel";
import StatusBadge from "@/components/StatusBadge";
import { postQuery } from "@/lib/api";
import { ApiError, QueryResponse, UnitType } from "@/lib/types";

export default function Home() {
  const [busy, setBusy] = useState(false);
  const [resp, setResp] = useState<QueryResponse | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [lastMs, setLastMs] = useState<number | null>(null);
  const [healthKey, setHealthKey] = useState(0);

  const ask = async (q: string, filter: UnitType | null) => {
    setBusy(true);
    setError(null);
    const t0 = performance.now();
    try {
      setResp(await postQuery(q, filter));
    } catch (e) {
      setResp(null);
      setError(e instanceof ApiError ? e : new ApiError(0, "error", String(e)));
    } finally {
      setLastMs(performance.now() - t0);
      setBusy(false);
      setHealthKey((k) => k + 1);
    }
  };

  return (
    <main>
      <header className="top">
        <div>
          <h1>Manual Finder</h1>
          <p className="muted">Ask a question. Get the real figure or table rows back, with the page it came from.</p>
        </div>
        <StatusBadge refreshKey={healthKey} />
      </header>

      <QueryBox busy={busy} onAsk={ask} />

      {busy && (
        <div className="card loading" role="status">
          <span className="spinner" /> Retrieving and grounding the answer… free-tier models can take 5 to 30 seconds.
        </div>
      )}

      {error && !busy && (
        <div className={`card error error-${error.errorType}`} role="alert">
          <h2>
            {error.errorType === "configuration" && "Configuration problem"}
            {error.errorType === "upstream" && "Model provider problem"}
            {error.errorType === "budget" && "Free-tier budget reached"}
            {error.errorType === "network" && "Service unreachable"}
            {!["configuration", "upstream", "budget", "network"].includes(error.errorType) && "Request failed"}
          </h2>
          <p>{error.message}</p>
          {error.model && (
            <p className="small">
              Model: <code>{error.model}</code>
            </p>
          )}
        </div>
      )}

      {resp && !busy && (
        <div className="results">
          <AnswerPanel resp={resp} />
          <SourcesPanel sources={resp.sources} />
        </div>
      )}

      <footer className="foot muted small">
        {lastMs !== null && <>Last answer in {(lastMs / 1000).toFixed(1)}s · </>}
        Free OpenRouter models on public datasets only. Never send confidential manuals to a free endpoint.
      </footer>
    </main>
  );
}
