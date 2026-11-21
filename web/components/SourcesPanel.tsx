"use client";
import { artefactSrc } from "@/lib/api";
import { Source } from "@/lib/types";

// Visible by default: this panel is the trust mechanism.
export default function SourcesPanel({ sources }: { sources: Source[] }) {
  return (
    <aside className="card sources">
      <h2>Sources retrieved ({sources.length})</h2>
      {sources.length === 0 && <p className="muted">Nothing was retrieved.</p>}
      <ol>
        {sources.map((s) => (
          <li key={s.unit_id} className={`${s.cited ? "cited" : ""} ${s.sourced ? "" : "unsourced"}`}>
            <div className="src-head">
              <span className="rank">#{s.rank}</span>
              <span className={`tag tag-${s.type}`}>{s.type}</span>
              <span className="score" title="similarity score">{s.score.toFixed(3)}</span>
              {s.cited && <span className="cited-badge">cited</span>}
              {!s.sourced && <span className="unsourced-badge">no page: excluded</span>}
            </div>
            <div className="src-cite mono small">{s.citation ?? `${s.document || "?"} › page unknown › ${s.unit_id}`}</div>
            <div className="src-body">
              {s.artefact_url && (
                <a href={artefactSrc(s.type === "figure" ? s.artefact_url : `${s.artefact_url}?format=image`)} target="_blank" rel="noreferrer">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img className="thumb" src={artefactSrc(s.type === "figure" ? s.artefact_url : `${s.artefact_url}?format=image`)} alt="" loading="lazy" />
                </a>
              )}
              <p className="snippet small">{s.snippet}</p>
            </div>
          </li>
        ))}
      </ol>
    </aside>
  );
}
