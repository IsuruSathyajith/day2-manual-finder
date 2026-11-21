// Shared types mirroring rag/app/schemas.py
export type UnitType = "text" | "figure" | "table";

export interface Source {
  rank: number;
  unit_id: string;
  type: UnitType;
  score: number;
  document: string;
  page: number | null;
  citation: string | null;
  sourced: boolean;
  cited: boolean;
  snippet: string;
  artefact_url: string | null;
}

export interface Artefact {
  type: UnitType;
  unit_id: string;
  url?: string | null;
  text?: string | null;
  columns?: string[] | null;
  rows?: string[][] | null;
  highlight_rows: number[];
  image_url?: string | null;
}

export interface QueryResponse {
  question: string;
  status: "answered" | "abstained" | "retrieval_only" | "generation_failed";
  answer: string;
  answer_type: UnitType | null;
  artefact: Artefact | null;
  citation: string | null;
  sources: Source[];
  abstain_reason: string | null;
  error: { error_type?: string; model?: string; kind?: string; message?: string } | null;
  timings_ms: Record<string, number>;
  calls: Record<string, number>;
  models: Record<string, string>;
}

export interface Health {
  status: "healthy" | "degraded";
  problems: { reason: string; fix: string }[];
  key_present: boolean;
  vector_store: string;
  index: { embed_model?: string; built_at?: string; units?: Record<string, number> };
  models: Record<string, string>;
  calls_today: number;
  daily_call_cap: number;
}

export interface Example {
  question: string;
  expect: string;
}

export class ApiError extends Error {
  constructor(public status: number, public errorType: string, message: string, public model?: string) {
    super(message);
  }
}
