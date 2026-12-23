import type { ModelMode } from '../types/api';
import { resolveModelMode, STUB_BANNER_TEXT } from '../utils/verdict';
import { CheckCircleIcon, FlaskIcon } from './Icons';

interface StubNoticeProps {
  modelMode?: ModelMode | null;
  engineStatus?: Record<string, string> | null;
}

export function StubNotice({ modelMode, engineStatus }: StubNoticeProps) {
  const mode = resolveModelMode(engineStatus, modelMode);
  const details = engineStatus
    ? Object.entries(engineStatus)
        .map(([k, v]) => `${k}=${v}`)
        .join(' · ')
    : null;

  if (mode === 'live') {
    return (
      <div className="stub-strip stub-strip--live" role="status">
        <CheckCircleIcon />
        <span>
          Live models active{details ? ` (${details})` : ''}
        </span>
      </div>
    );
  }

  return (
    <div className="stub-strip" role="note">
      <FlaskIcon />
      <span>
        {mode === 'partial_stub'
          ? `Fallback stub active for one or more engines${details ? ` (${details})` : ''}`
          : STUB_BANNER_TEXT}
      </span>
    </div>
  );
}
