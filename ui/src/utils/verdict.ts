import type { ModelMode, Verdict } from '../types/api';

export type DisplayTone = 'unassessed' | 'pass' | 'ambiguous' | 'flag' | 'block';

export const STUB_BANNER_TEXT = 'Test build: stub scores, not real detection';
export const STUB_SCORE_LABEL = 'STUB - not a trained model';
export const NOT_AVAILABLE_TEXT = 'not available';
export const NO_EVIDENCE_TEXT = 'No evidence - not assessed';

export function resolveModelMode(
  engineStatus?: Record<string, string> | null,
  explicitMode?: ModelMode | null
): ModelMode {
  if (explicitMode) return explicitMode;
  if (!engineStatus || Object.keys(engineStatus).length === 0) return 'stub';
  const textLive = engineStatus.text === 'onnx_int8';
  const urlLive = engineStatus.url === 'lgbm';
  if (textLive && urlLive) return 'live';
  if (textLive || urlLive) return 'partial_stub';
  return 'stub';
}

export function formatScoreTag(
  key: 'p_fused' | 'p_email' | 'p_url' | 'p_dom',
  engineStatus?: Record<string, string> | null
): string {
  if (!engineStatus || Object.keys(engineStatus).length === 0) {
    return STUB_SCORE_LABEL;
  }
  if (key === 'p_email') {
    return engineStatus.text === 'onnx_int8' ? 'DistilBERT INT8 ONNX' : STUB_SCORE_LABEL;
  }
  if (key === 'p_url') {
    return engineStatus.url === 'lgbm' ? 'LightGBM (23-feat)' : STUB_SCORE_LABEL;
  }
  if (key === 'p_dom') {
    return engineStatus.dom === 'lgbm' ? 'LightGBM (24-feat) · Tier-2' : `${STUB_SCORE_LABEL} · Tier-2`;
  }
  const fusion = engineStatus.fusion ?? 'noisy_or_default';
  if (fusion.startsWith('meta_stacker:')) {
    return `Meta-stacker (${fusion.slice('meta_stacker:'.length)})`;
  }
  return fusion === 'noisy_or_default' ? 'Probabilistic-OR (uncalibrated)' : fusion;
}

/**
 * Returns true when modality_mask is explicitly [0, 0, 0] (all zeros).
 * In that case the UI must never display "Low risk" or a safe/green tone.
 */
export function hasNoEvidence(verdict: Verdict): boolean {
  if (verdict.status === 'no_evidence') return true;
  const mask = verdict.modality_scores?.modality_mask;
  if (!mask || mask.length === 0) return false;
  return mask.every((bit) => bit === 0);
}

export interface RiskDisplay {
  tone: DisplayTone;
  headline: string;
  riskLabel: string;
  summary: string;
  isNoEvidence: boolean;
}

/**
 * Maps Verdict.status (and modality_mask=[0,0,0] override) to UI display copy.
 */
export function deriveRiskDisplay(verdict: Verdict): RiskDisplay {
  const mode = resolveModelMode(verdict.engine_status);
  const isStub = mode !== 'live';

  if (hasNoEvidence(verdict)) {
    return {
      tone: 'unassessed',
      headline: NO_EVIDENCE_TEXT,
      riskLabel: NO_EVIDENCE_TEXT,
      summary:
        'All modality presence flags are 0 (modality_mask = [0, 0, 0]). No email, URL, or DOM evidence was available to assess this message. Do not treat it as safe.',
      isNoEvidence: true,
    };
  }

  switch (verdict.status) {
    case 'pass':
      return {
        tone: 'pass',
        headline: isStub ? 'Low risk indicator (stub)' : 'Low risk — no phishing signals triggered',
        riskLabel: 'Low risk',
        summary: isStub
          ? 'This inline scan scored below the pass threshold. Because fallback stub models are active, do not rely on this verdict for real mail safety.'
          : 'The fused inline score landed below the pass threshold (0.35). Confirm unexpected payment or credential requests independently.',
        isNoEvidence: false,
      };
    case 'ambiguous':
      return {
        tone: 'ambiguous',
        headline: 'Needs deeper review — ambiguous risk',
        riskLabel: 'Ambiguous risk',
        summary:
          'The inline score landed in the ambiguous band (0.35–0.85) and includes a URL queued for Tier-2 webpage inspection.',
        isNoEvidence: false,
      };
    case 'flag':
      return {
        tone: 'flag',
        headline: 'Suspicious message — review carefully',
        riskLabel: 'Suspicious',
        summary:
          'The inline score landed in the suspicious band without an extracted URL for Tier-2 inspection. Verify the sender through a trusted channel.',
        isNoEvidence: false,
      };
    case 'no_evidence':
      return {
        tone: 'unassessed',
        headline: NO_EVIDENCE_TEXT,
        riskLabel: NO_EVIDENCE_TEXT,
        summary:
          'The gateway returned status no_evidence with no available modality scores. Do not treat this message as safe.',
        isNoEvidence: true,
      };
    case 'block':
      return {
        tone: 'block',
        headline: 'High risk — treat as malicious',
        riskLabel: 'High risk',
        summary:
          'The inline score exceeded the block threshold (0.85). Do not click links, reply with sensitive details, or open attachments.',
        isNoEvidence: false,
      };
  }
}

export function formatScore(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return NOT_AVAILABLE_TEXT;
  }
  return value.toFixed(4);
}

export function formatMaskBit(bit: number | undefined): string {
  if (bit === 1) return '1 (present)';
  if (bit === 0) return '0 (absent)';
  return NOT_AVAILABLE_TEXT;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}
