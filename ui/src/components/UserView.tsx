import { deriveRiskDisplay, NOT_AVAILABLE_TEXT } from '../utils/verdict';
import type { Verdict } from '../types/api';
import {
  AlertTriangleIcon,
  CheckCircleIcon,
  ClockIcon,
  HelpCircleIcon,
} from './Icons';

interface UserViewProps {
  verdict: Verdict;
}

export function UserView({ verdict }: UserViewProps) {
  const display = deriveRiskDisplay(verdict);

  const BannerIcon = display.isNoEvidence
    ? HelpCircleIcon
    : display.tone === 'pass'
      ? CheckCircleIcon
      : AlertTriangleIcon;

  return (
    <div className="tabpanel" role="tabpanel" id="panel-user" aria-labelledby="tab-user">
      <div className={`verdict-band verdict-band--${display.tone}`} role="status">
        <div className="verdict-band__eyebrow">
          <span className={`badge badge--mono badge--${display.tone}`}>
            <BannerIcon />
            verdict: {verdict.status === 'no_evidence' ? 'no_evidence' : display.isNoEvidence ? 'unassessed' : verdict.status}
          </span>
          <span className={`badge badge--${display.tone}`}>{display.riskLabel}</span>
          {!display.isNoEvidence ? (
            <span style={{ fontSize: 'var(--text-xs)', opacity: 0.8 }}>
              risk label derived from status
            </span>
          ) : null}
        </div>
        <h2 className="verdict-band__headline">{display.headline}</h2>
        <p className="verdict-band__summary">{display.summary}</p>
      </div>

      {verdict.queued_for_tier2 ? (
        <div className="tier2-band" role="note">
          <ClockIcon />
          <p>
            <strong>Tier-2 sandbox queued — later result unavailable here.</strong> The gateway set{' '}
            <code className="mono">queued_for_tier2: true</code> (dispatch may be deferred if Redis/Celery is offline). This API does not expose a lookup or polling endpoint to retrieve a later Tier-2 result, so none is fetched or simulated.
          </p>
        </div>
      ) : null}

      <section className="band-section" aria-labelledby="reasons-heading">
        <div className="band-section__header">
          <h3 id="reasons-heading" className="band-section__title">
            Decision reasons
          </h3>
          <span className="band-section__ref">verdict.reasons</span>
        </div>

        {verdict.reasons.length > 0 ? (
          <ol className="reasons-ledger">
            {verdict.reasons.map((reason, idx) => (
              <li key={idx}>
                <span className="reason-index">{String(idx + 1).padStart(2, '0')}</span>
                <span>{reason}</span>
              </li>
            ))}
          </ol>
        ) : (
          <p className="muted" style={{ margin: 0, fontSize: 'var(--text-sm)' }}>
            {NOT_AVAILABLE_TEXT} (gateway returned an empty reasons list).
          </p>
        )}
      </section>
    </div>
  );
}
