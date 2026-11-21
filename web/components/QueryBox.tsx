"use client";
import { FormEvent, useEffect, useState } from "react";
import { getExamples } from "@/lib/api";
import { Example, UnitType } from "@/lib/types";

interface Props {
  busy: boolean;
  onAsk: (q: string, filter: UnitType | null) => void;
}

export default function QueryBox({ busy, onAsk }: Props) {
  const [q, setQ] = useState("");
  const [filter, setFilter] = useState<UnitType | "">("");
  const [examples, setExamples] = useState<Example[]>([]);

  useEffect(() => {
    getExamples().then(setExamples).catch(() => setExamples([]));
  }, []);

  const submit = (e?: FormEvent, text?: string) => {
    e?.preventDefault();
    const question = (text ?? q).trim();
    if (!question || busy) return;
    if (text) setQ(text);
    onAsk(question, filter || null);
  };

  return (
    <section className="card query">
      <form onSubmit={submit} className="query-form">
        <label htmlFor="q" className="sr-only">
          Question
        </label>
        <input
          id="q"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder="Ask about a part, a diagram, a procedure…  e.g. show the oil filter assembly"
          autoComplete="off"
        />
        <select value={filter} onChange={(e) => setFilter(e.target.value as UnitType | "")} aria-label="Content type">
          <option value="">Any type</option>
          <option value="figure">Figures only</option>
          <option value="table">Tables only</option>
          <option value="text">Text only</option>
        </select>
        <button type="submit" disabled={busy || !q.trim()}>
          {busy ? "Searching…" : "Ask"}
        </button>
      </form>
      {examples.length > 0 && (
        <div className="examples">
          <span className="muted">Try:</span>
          {examples.map((ex) => (
            <button key={ex.question} className="chip" disabled={busy} onClick={() => submit(undefined, ex.question)} title={ex.question}>
              <span className={`tag tag-${ex.expect.split("/")[0]}`}>{ex.expect}</span>
              {ex.question.length > 70 ? ex.question.slice(0, 68) + "…" : ex.question}
            </button>
          ))}
        </div>
      )}
    </section>
  );
}
