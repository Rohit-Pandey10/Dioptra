import { useState } from 'react';
import {
  deriveRiskDisplay,
  formatMaskBit,
  formatScore,
  formatScoreTag,
  hasNoEvidence,
  NO_EVIDENCE_TEXT,
  NOT_AVAILABLE_TEXT,
} from '../utils/verdict';
import type { Verdict } from '../types/api';
import { ClockIcon, HelpCircleIcon } from './Icons';

interface AnalystViewProps {
  verdict: Verdict;
  onRefreshScan?: () => void;
  isRefreshing?: boolean;
}

export function AnalystView({ verdict, onRefreshScan, isRefreshing = false }: AnalystViewProps) {
  const [copied, setCopied] = useState(false);
  const noEvidence = hasNoEvidence(verdict);
  const display = deriveRiskDisplay(verdict);
  const scores = verdict.modality_scores;
  const mask = scores?.modality_mask ?? null;
  const rawJson = JSON.stringify(verdict, null, 2);

  const handleCopyJson = async () => {
    try {
      await navigator.clipboard.writeText(rawJson);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const kpis = [
    { key: 'p_fused', value: verdict.p_fused, note: formatScoreTag('p_fused', verdict.engine_status) },
    { key: 'p_email', value: scores?.p_email ?? null, note: formatScoreTag('p_email', verdict.engine_status) },
    { key: 'p_url', value: scores?.p_url ?? null, note: formatScoreTag('p_url', verdict.engine_status) },
    { key: 'p_dom', value: scores?.p_dom ?? null, note: formatScoreTag('p_dom', verdict.engine_status) },
  ];

  const canPlotRuler = !noEvidence && verdict.p_fused !== null && !Number.isNaN(verdict.p_fused);
  const markerPct = canPlotRuler ? Math.max(0, Math.min(100, (verdict.p_fused as number) * 100)) : 0;

  return (
    <div className="tabpanel" role="tabpanel" id="panel-analyst" aria-labelledby="tab-analyst">
      {noEvidence ? (
        <div className="verdict-band verdict-band--unassessed" role="status">
          <div className="verdict-band__eyebrow">
            <span className="badge badge--unassessed">
              <HelpCircleIcon />
              {NO_EVIDENCE_TEXT}
            </span>
            <span className="badge badge--mono badge--unassessed">
              modality_mask: [{mask ? mask.join(', ') : '0, 0, 0'}]
            </span>
          </div>
          <p className="verdict-band__summary">
            No modality evidence was present. Treat this response as unassessed — never as low risk or safe.
          </p>
        </div>
      ) : null}

      {/* Flush KPI Strip */}
      <div className="kpi-strip" aria-label="Model scores">
        {kpis.map((kpi) => {
          const isMissing = kpi.value === null || kpi.value === undefined;
          const pct = !isMissing ? Math.max(0, Math.min(100, (kpi.value as number) * 100)) : 0;
          return (
            <div className="kpi-cell" key={kpi.key}>
              <span className="kpi-cell__key">{kpi.key}</span>
              <span
                className={`kpi-cell__value${isMissing ? ' kpi-cell__value--missing' : ''}`}
              >
                {formatScore(kpi.value)}
              </span>
              {!isMissing ? (
                <div className="kpi-bar" aria-hidden="true">
                  <div
                    className={`kpi-bar__fill kpi-bar__fill--${
                      kpi.key === 'p_fused' ? display.tone : 'unassessed'
                    }`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
              ) : null}
              <span className="kpi-cell__tag">{kpi.note}</span>
            </div>
          );
        })}
      </div>

      {/* Real Threshold Ruler (core/config.py: P_PASS=0.35, P_BLOCK=0.85) */}
      <section className="band-section" aria-labelledby="ruler-heading">
        <div className="band-section__header">
          <h3 id="ruler-heading" className="band-section__title">
            Routing thresholds
          </h3>
          <span className="band-section__ref">
            {canPlotRuler ? `p_fused = ${formatScore(verdict.p_fused)}` : NO_EVIDENCE_TEXT}
          </span>
        </div>
        <div className="ruler">
          <div className="ruler-track" aria-hidden="true">
            <div className="ruler-seg--pass" />
            <div className="ruler-seg--mid" />
            <div className="ruler-seg--block" />
            {canPlotRuler ? (
              <div className="ruler-marker" style={{ insetInlineStart: `${markerPct}%` }} />
            ) : null}
          </div>
          <div className="ruler-labels">
            <span>0.00</span>
            <span>0.35 pass</span>
            <span>0.85 block</span>
            <span>1.00</span>
          </div>
        </div>
      </section>

      {/* Modality Presence Mask & Routing */}
      <section className="band-section" aria-labelledby="routing-heading">
        <div className="band-section__header">
          <h3 id="routing-heading" className="band-section__title">
            Presence mask &amp; routing
          </h3>
          <span className="band-section__ref">
            modality_mask = {mask ? `[${mask.join(', ')}]` : NOT_AVAILABLE_TEXT}
          </span>
        </div>

        <div className="mask-grid">
          {[
            { label: 'm_email', bit: mask?.[0] },
            { label: 'm_url', bit: mask?.[1] },
            { label: 'm_dom', bit: mask?.[2] },
          ].map((m) => (
            <span
              className={`mask-chip${m.bit === 1 ? ' mask-chip--on' : ''}`}
              key={m.label}
            >
              <span className="mask-chip__bit">{m.bit ?? '–'}</span>
              <span>
                {m.label}: {formatMaskBit(m.bit)}
              </span>
            </span>
          ))}
        </div>

        <dl className="ledger">
          <div className="ledger-row">
            <dt>status</dt>
            <dd className="mono">
              {noEvidence
                ? `${verdict.status} (${NO_EVIDENCE_TEXT})`
                : verdict.status}
            </dd>
          </div>
          <div className="ledger-row">
            <dt>tier</dt>
            <dd className="mono tabular">{verdict.tier}</dd>
          </div>
          <div className="ledger-row">
            <dt>queued_for_tier2</dt>
            <dd className="mono">{String(verdict.queued_for_tier2)}</dd>
          </div>
          <div className="ledger-row">
            <dt>scan_id</dt>
            <dd className="mono">{verdict.scan_id ?? NOT_AVAILABLE_TEXT}</dd>
          </div>
          <div className="ledger-row">
            <dt>engine_status</dt>
            <dd className="mono">
              {verdict.engine_status && Object.keys(verdict.engine_status).length > 0
                ? Object.entries(verdict.engine_status)
                    .map(([k, v]) => `${k}=${v}`)
                    .join(' · ')
                : NOT_AVAILABLE_TEXT}
            </dd>
          </div>
        </dl>
      </section>

      {verdict.queued_for_tier2 ? (
        <div className="tier2-band" role="note">
          <ClockIcon />
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 'var(--space-3)', flex: 1 }}>
            <p>
              <strong>Queued for Tier-2 sandbox:</strong> poll{' '}
              <code className="mono">GET /api/v1/scan/{verdict.scan_id ?? '{scan_id}'}</code> for the re-fused DOM verdict once the Celery worker completes.
            </p>
            {onRefreshScan ? (
              <button
                type="button"
                className="btn btn--ghost btn--sm"
                onClick={onRefreshScan}
                disabled={isRefreshing}
              >
                {isRefreshing ? 'Refreshing…' : 'Check Tier-2 result'}
              </button>
            ) : null}
          </div>
        </div>
      ) : null}

      {/* Unreturned / Optional Contract Fields */}
      <section className="band-section" aria-labelledby="contract-heading">
        <div className="band-section__header">
          <h3 id="contract-heading" className="band-section__title">
            Authentication, forensics &amp; XAI
          </h3>
          <span className="band-section__ref">Verdict schema</span>
        </div>

        <dl className="ledger">
          <div className="ledger-row">
            <dt>AuthResult</dt>
            <dd className="muted">
              {NOT_AVAILABLE_TEXT} — not returned by <code className="mono">POST /api/v1/scan/inline</code> (lives on <code className="mono">ParsedEmail</code>, not <code className="mono">Verdict</code>).
            </dd>
          </div>
          <div className="ledger-row">
            <dt>forensic_report</dt>
            <dd className={verdict.forensic_report ? '' : 'muted'}>
              {verdict.forensic_report ? (
                <dl className="ledger" style={{ borderBlockStart: 0 }}>
                  <div className="ledger-row">
                    <dt>originating_ip</dt>
                    <dd className="mono">{verdict.forensic_report.originating_ip ?? NOT_AVAILABLE_TEXT}</dd>
                  </div>
                  <div className="ledger-row">
                    <dt>campaign_cluster_id</dt>
                    <dd className="mono">{verdict.forensic_report.campaign_cluster_id ?? NOT_AVAILABLE_TEXT}</dd>
                  </div>
                  <div className="ledger-row">
                    <dt>hops</dt>
                    <dd className="mono tabular">{verdict.forensic_report.hops.length}</dd>
                  </div>
                  <div className="ledger-row">
                    <dt>geoip</dt>
                    <dd className="mono">
                      {verdict.forensic_report.geoip
                        ? JSON.stringify(verdict.forensic_report.geoip)
                        : NOT_AVAILABLE_TEXT}
                    </dd>
                  </div>
                  <div className="ledger-row">
                    <dt>related_campaign_urls</dt>
                    <dd className="mono">
                      {verdict.forensic_report.related_campaign_urls.length > 0
                        ? verdict.forensic_report.related_campaign_urls.join('\n')
                        : NOT_AVAILABLE_TEXT}
                    </dd>
                  </div>
                  <div className="ledger-row">
                    <dt>notes</dt>
                    <dd>
                      {verdict.forensic_report.notes.length > 0
                        ? verdict.forensic_report.notes.join('; ')
                        : NOT_AVAILABLE_TEXT}
                    </dd>
                  </div>
                </dl>
              ) : (
                `${NOT_AVAILABLE_TEXT} (null from POST /api/v1/scan/inline)`
              )}
            </dd>
          </div>
          <div className="ledger-row">
            <dt>xai_explanation</dt>
            <dd className={verdict.xai_explanation ? '' : 'muted'}>
              {verdict.xai_explanation ? (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-2)' }}>
                  <div>{verdict.xai_explanation.summary}</div>
                  {verdict.xai_explanation.soc_narrative ? (
                    <pre className="json-pre" style={{ padding: 'var(--space-2)', maxHeight: '220px' }}>
                      {verdict.xai_explanation.soc_narrative}
                    </pre>
                  ) : null}
                </div>
              ) : (
                `${NOT_AVAILABLE_TEXT} (null from POST /api/v1/scan/inline)`
              )}
            </dd>
          </div>
        </dl>
      </section>

      {/* Raw JSON Response */}
      <section className="band-section" aria-labelledby="json-heading">
        <div className="band-section__header">
          <h3 id="json-heading" className="band-section__title">
            Raw JSON response
          </h3>
          <span className="band-section__ref">application/json</span>
        </div>
        <div className="json-frame">
          <div className="json-frame__bar">
            <span>verdict.json</span>
            <button type="button" className="btn btn--ghost btn--sm" onClick={handleCopyJson}>
              {copied ? 'Copied' : 'Copy JSON'}
            </button>
          </div>
          <pre className="json-pre">{rawJson}</pre>
        </div>
      </section>
    </div>
  );
}
