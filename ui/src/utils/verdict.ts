import type { Verdict } from '../types/api';

export type DisplayTone = 'unassessed' | 'pass' | 'ambiguous' | 'flag' | 'block';

export const STUB_BANNER_TEXT = 'Test build: stub scores, not real detection';
export const STUB_SCORE_LABEL = 'STUB - not a trained model';
export const NOT_AVAILABLE_TEXT = 'not available';
export const NO_EVIDENCE_TEXT = 'No evidence - not assessed';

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
 * Note: core/schemas.py does not include a risk_level field; this label is
 * strictly derived from verdict.status (or modality_mask when all zeros).
 */
export function deriveRiskDisplay(verdict: Verdict): RiskDisplay {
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
        headline: 'Low risk indicator (stub)',
        riskLabel: 'Low risk',
        summary:
          'This inline scan scored below the pass threshold. Because stub models are active, do not rely on this verdict for real mail safety.',
        isNoEvidence: false,
      };
    case 'ambiguous':
      return {
        tone: 'ambiguous',
        headline: 'Needs deeper review — ambiguous risk',
        riskLabel: 'Ambiguous risk',
        summary:
          'The inline score landed in the ambiguous band and includes a URL. Proceed with caution; Tier-2 webpage inspection cannot be retrieved by this API.',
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
          'The inline score exceeded the block threshold. Do not click links, reply with sensitive details, or open attachments.',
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
