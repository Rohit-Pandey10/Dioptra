import type { EmailPayload, HealthResponse, Verdict } from '../types/api';

const VERDICT_STATUSES = new Set(['pass', 'flag', 'block', 'ambiguous', 'no_evidence']);

export class ApiError extends Error {
  readonly status?: number;
  readonly detail?: string;

  constructor(message: string, status?: number, detail?: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

export async function checkHealth(signal?: AbortSignal): Promise<HealthResponse> {
  let response: Response;
  try {
    response = await fetch('/api/v1/health', { method: 'GET', signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw err;
    }
    throw new ApiError(
      'Cannot reach gateway via Vite proxy (/api/v1/health). Ensure the gateway is running on port 8000.'
    );
  }

  if (!response.ok) {
    throw new ApiError(`Gateway health check failed with HTTP ${response.status}.`, response.status);
  }

  const data: unknown = await response.json();
  if (!data || typeof data !== 'object' || typeof (data as HealthResponse).status !== 'string') {
    throw new ApiError('Gateway health endpoint returned an unexpected response shape.');
  }
  return data as HealthResponse;
}

function isVerdictLike(data: unknown): data is Verdict {
  if (!data || typeof data !== 'object') return false;
  const candidate = data as Record<string, unknown>;
  const validPFused = candidate.p_fused === null || typeof candidate.p_fused === 'number';
  return (
    typeof candidate.status === 'string' &&
    VERDICT_STATUSES.has(candidate.status) &&
    validPFused &&
    Array.isArray(candidate.reasons) &&
    typeof candidate.tier === 'number' &&
    typeof candidate.queued_for_tier2 === 'boolean'
  );
}

export async function scanInline(rawEml: string, signal?: AbortSignal): Promise<Verdict> {
  const payload: EmailPayload = { raw_eml: rawEml };

  let response: Response;
  try {
    response = await fetch('/api/v1/scan/inline', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw err;
    }
    throw new ApiError(
      'Network error reaching POST /api/v1/scan/inline via Vite proxy. Verify the FastAPI gateway is running on http://127.0.0.1:8000.'
    );
  }

  const text = await response.text();
  if (!response.ok) {
    throw new ApiError(
      `POST /api/v1/scan/inline returned HTTP ${response.status}.`,
      response.status,
      text.slice(0, 600) || undefined
    );
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new ApiError('Gateway returned invalid JSON.', response.status, text.slice(0, 400));
  }

  if (!isVerdictLike(parsed)) {
    throw new ApiError(
      'Gateway response did not match the expected Verdict schema from core/schemas.py.',
      response.status,
      text.slice(0, 600)
    );
  }

  return parsed;
}

export async function getScanVerdict(scanId: string, signal?: AbortSignal): Promise<Verdict> {
  const response = await fetch(`/api/v1/scan/${encodeURIComponent(scanId)}`, {
    method: 'GET',
    signal,
  });
  const text = await response.text();
  if (!response.ok) {
    throw new ApiError(
      `GET /api/v1/scan/${scanId} returned HTTP ${response.status}.`,
      response.status,
      text.slice(0, 400) || undefined
    );
  }
  const parsed: unknown = JSON.parse(text);
  if (!isVerdictLike(parsed)) {
    throw new ApiError('Gateway returned an unexpected Verdict schema.', response.status);
  }
  return parsed;
}
