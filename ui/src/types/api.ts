/**
 * TypeScript mirrors of core/schemas.py and services/gateway/router.py.
 * Do not add fields that the real gateway API does not define.
 */

export type VerdictStatus = 'pass' | 'flag' | 'block' | 'ambiguous' | 'no_evidence';

export interface EmailPayload {
  raw_eml?: string | null;
  message_id?: string | null;
  sender?: string | null;
  recipient?: string | null;
  subject?: string | null;
  body_plain?: string | null;
  body_html?: string | null;
  headers?: Record<string, string>;
}

export interface ModalityScores {
  p_email: number | null;
  p_url: number | null;
  p_dom: number | null;
  modality_mask: number[];
}

export interface XAIExplanation {
  summary: string;
  token_attentions: Array<Record<string, unknown>>;
  tabular_shap_values: Record<string, number>;
  top_risk_factors: string[];
  banner_message: string | null;
  soc_narrative: string | null;
}

export interface ForensicReport {
  originating_ip: string | null;
  hops: Array<Record<string, unknown>>;
  geoip: Record<string, unknown> | null;
  campaign_cluster_id: string | null;
  related_campaign_urls: string[];
  notes: string[];
}

export interface Verdict {
  status: VerdictStatus;
  p_fused: number | null;
  reasons: string[];
  tier: number;
  queued_for_tier2: boolean;
  modality_scores: ModalityScores | null;
  xai_explanation: XAIExplanation | null;
  forensic_report: ForensicReport | null;
  scan_id?: string | null;
  engine_status?: Record<string, string>;
}

export type ModelMode = 'live' | 'partial_stub' | 'stub';

export interface HealthResponse {
  status: string;
  service?: string;
  model_mode?: ModelMode;
  engine_status?: Record<string, string>;
}
