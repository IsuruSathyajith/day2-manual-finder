"use client";
import { useState } from "react";
import { artefactSrc } from "@/lib/api";
import { Artefact, QueryResponse } from "@/lib/types";

function TableArtefact({ a }: { a: Artefact }) {
  const [showAll, setShowAll] = useState(false);
  const rows = a.rows ?? [];
  const cols = a.columns ?? [];
  const hl = new Set(a.highlight_rows);
  const visible = showAll || hl.size === 0 ? rows.map((r, i) => [r, i] as const) : rows.map((r, i) => [r, i] as const).filter(([, i]) => hl.has(i));
  return (
    <div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>#</th>
              {cols.map((c, i) => (
                <th key={i}>{c}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {visible.map(([r, i]) => (
              <tr key={i} className={hl.has(i) ? "hl" : ""}>
                <td className="muted">R{i + 1}</td>
                {cols.map((_, j) => (
                  <td key={j}>{r[j] ?? ""}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="row-actions">
        {hl.size > 0 && (
          <button className="link" onClick={() => setShowAll((s) => !s)}>
            {showAll ? `Show only the ${hl.size} cited row(s)` : `Show all ${rows.length} rows`}
          </button>
        )}
        {a.image_url && (
          <a className="link" href={artefactSrc(a.image_url)} target="_blank" rel="noreferrer">
            Open the original table image ↗
          </a>
        )}
      </div>
    </div>
  );
}

export default function AnswerPanel({ resp }: { resp: QueryResponse }) {
  const a = resp.artefact;
  const statusLabel: Record<QueryResponse["status"], string> = {
    answered: "Answer",
    abstained: "No sourced answer",
    retrieval_only: "Top sourced match",
    generation_failed: "Answer model unavailable",
  };
  return (
    <section className={`card answer status-${resp.status}`} aria-live="polite">
      <header className="answer-head">
        <h2>{statusLabel[resp.status]}</h2>
        {resp.answer_type && resp.status !== "abstained" && <span className={`tag tag-${resp.answer_type}`}>{resp.answer_type}</span>}
      </header>

      {resp.status === "abstained" && (
        <div className="abstain">
          <p>{resp.answer}</p>
          <p className="muted">The system refuses rather than cite nothing. Check the sources panel for what was retrieved.</p>
        </div>
      )}
      {resp.status === "generation_failed" && (
        <div className="warn">
          <p>{resp.answer}</p>
          {resp.error?.message && <p className="mono small">{resp.error.message}</p>}
        </div>
      )}
      {resp.status === "answered" && <p className="answer-text">{resp.answer}</p>}

      {a && (
        <div className="artefact">
          {a.type === "figure" && a.url && (
            <a href={artefactSrc(a.url)} target="_blank" rel="noreferrer" title="Open full size">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={artefactSrc(a.url)} alt={`Figure ${a.unit_id}`} className="figure" />
            </a>
          )}
          {a.type === "table" && <TableArtefact a={a} />}
          {a.type === "text" && <blockquote className="span">{a.text}</blockquote>}
        </div>
      )}

      {resp.citation && (
        <p className="citation">
          <span className="muted">Source:</span> <code>{resp.citation}</code>
        </p>
      )}
      <footer className="timings muted small">
        {Object.entries(resp.timings_ms)
          .map(([k, v]) => `${k} ${(v / 1000).toFixed(2)}s`)
          .join(" · ")}
        {Object.keys(resp.calls).length > 0 && ` · model calls ${Object.values(resp.calls).reduce((x, y) => x + y, 0)}`}
        {resp.models.generation && ` · ${resp.models.generation}`}
      </footer>
    </section>
  );
}
