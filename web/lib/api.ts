// Thin API client. No business logic lives in the UI.
import { ApiError, Example, Health, QueryResponse, UnitType } from "./types";

export const API_BASE = (process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000").replace(/\/$/, "");

export const artefactSrc = (path: string) => `${API_BASE}${path}`;

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, { ...init, headers: { "Content-Type": "application/json" } });
  } catch {
    throw new ApiError(0, "network", `Cannot reach the API at ${API_BASE}. Is the service running (uvicorn app.server:app)?`);
  }
  if (!res.ok) {
    let body: Record<string, string> = {};
    try {
      body = await res.json();
    } catch {
      /* not json */
    }
    const type = body.error_type || (res.status === 503 ? "configuration" : res.status === 502 ? "upstream" : "error");
    throw new ApiError(res.status, type, body.message || body.detail || res.statusText, body.model);
  }
  return res.json() as Promise<T>;
}

export const getHealth = () => call<Health>("/health");
export const getExamples = () => call<Example[]>("/examples");
export const postQuery = (question: string, type_filter: UnitType | null, k = 5) =>
  call<QueryResponse>("/query", { method: "POST", body: JSON.stringify({ question, type_filter, k }) });
