import { useEffect, useRef, useState } from 'react';
import type { KeyboardEvent } from 'react';
import { AnalystView } from './components/AnalystView';
import { DioptraMark } from './components/Icons';
import { InputPanel } from './components/InputPanel';
import { StubNotice } from './components/StubNotice';
import { UserView } from './components/UserView';
import { ApiError, checkHealth, getScanVerdict, scanInline } from './utils/api';
import { SAMPLE_EMLS } from './samples';
import type { SampleEml } from './samples';
import type { ModelMode, Verdict } from './types/api';

type ActiveTab = 'user' | 'analyst';
type HealthState = 'checking' | 'ok' | 'offline';

export function App() {
  const [health, setHealth] = useState<HealthState>('checking');
  const [healthDetail, setHealthDetail] = useState<string>('Checking gateway...');
  const [modelMode, setModelMode] = useState<ModelMode | null>(null);
  const [engineStatus, setEngineStatus] = useState<Record<string, string> | null>(null);
  const [isPollingTier2, setIsPollingTier2] = useState(false);
  const [rawEml, setRawEml] = useState('');
  const [sourceLabel, setSourceLabel] = useState<string | null>(null);
  const [sourceBytes, setSourceBytes] = useState<number | null>(null);
  const [activeSampleId, setActiveSampleId] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<ActiveTab>('user');

  const [isScanning, setIsScanning] = useState(false);
  const [verdict, setVerdict] = useState<Verdict | null>(null);
  const [scannedAt, setScannedAt] = useState<string | null>(null);
  const [scannedSource, setScannedSource] = useState<string | null>(null);
  const [scanError, setScanError] = useState<{ message: string; detail?: string } | null>(null);

  const scanAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    checkHealth(controller.signal)
      .then((res) => {
        setHealth('ok');
        setHealthDetail(res.service ? `Gateway online` : 'Gateway online');
        setModelMode(res.model_mode ?? null);
        setEngineStatus(res.engine_status ?? null);
      })
      .catch((err) => {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setHealth('offline');
        setHealthDetail('Gateway offline');
      });
    return () => controller.abort();
  }, []);

  const handleSelectSample = (sample: SampleEml) => {
    setRawEml(sample.content);
    setSourceLabel(sample.filename);
    setSourceBytes(new Blob([sample.content]).size);
    setActiveSampleId(sample.id);
    setScanError(null);
  };

  const handleFileLoaded = (filename: string, size: number, content: string) => {
    setRawEml(content);
    setSourceLabel(filename);
    setSourceBytes(size);
    setActiveSampleId(null);
    setScanError(null);
  };

  const handleChangeRaw = (value: string) => {
    setRawEml(value);
    setActiveSampleId(null);
    if (value.length === 0) {
      setSourceLabel(null);
      setSourceBytes(null);
    } else if (!sourceLabel || SAMPLE_EMLS.some((s) => s.filename === sourceLabel)) {
      setSourceLabel('Pasted raw text');
      setSourceBytes(new Blob([value]).size);
    } else {
      setSourceBytes(new Blob([value]).size);
    }
  };

  const handleClear = () => {
    scanAbortRef.current?.abort();
    setIsScanning(false);
    setRawEml('');
    setSourceLabel(null);
    setSourceBytes(null);
    setActiveSampleId(null);
    setVerdict(null);
    setScannedAt(null);
    setScannedSource(null);
    setScanError(null);
  };

  const handleSubmit = async () => {
    scanAbortRef.current?.abort();
    const controller = new AbortController();
    scanAbortRef.current = controller;

    setIsScanning(true);
    setScanError(null);
    const labelSnapshot = sourceLabel ?? 'Pasted raw text';

    try {
      const result = await scanInline(rawEml, controller.signal);
      setVerdict(result);
      if (result.engine_status) {
        setEngineStatus(result.engine_status);
      }
      setScannedSource(labelSnapshot);
      setScannedAt(new Date().toLocaleTimeString());
      setHealth('ok');
      setHealthDetail('Gateway online');
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') return;
      setVerdict(null);
      setScannedAt(null);
      setScannedSource(null);
      if (err instanceof ApiError) {
        setScanError({ message: err.message, detail: err.detail });
        if (!err.status) {
          setHealth('offline');
          setHealthDetail('Gateway offline');
        }
      } else {
        setScanError({ message: 'Unexpected error while calling POST /api/v1/scan/inline.' });
      }
    } finally {
      if (scanAbortRef.current === controller) {
        setIsScanning(false);
      }
    }
  };

  const handlePollTier2 = async () => {
    if (!verdict?.scan_id) return;
    setIsPollingTier2(true);
    try {
      const updated = await getScanVerdict(verdict.scan_id);
      setVerdict(updated);
      setScannedAt(new Date().toLocaleTimeString());
    } catch {
      // Keep current verdict if polling fails
    } finally {
      setIsPollingTier2(false);
    }
  };

  const handleTabKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
      event.preventDefault();
      setActiveTab((current) => (current === 'user' ? 'analyst' : 'user'));
    } else if (event.key === 'Home') {
      event.preventDefault();
      setActiveTab('user');
    } else if (event.key === 'End') {
      event.preventDefault();
      setActiveTab('analyst');
    }
  };

  return (
    <div className="shell">
      <header className="topbar">
        <div className="topbar__left">
          <div className="brand-mark" aria-hidden="true">
            <DioptraMark />
          </div>
          <h1 className="brand-name">Dioptra</h1>
          <span className="breadcrumb-sep" aria-hidden="true">
            /
          </span>
          <span className="breadcrumb-page">Inline Scan Test</span>
        </div>

        <div className="topbar__right">
          <span className="topbar__endpoint">POST /api/v1/scan/inline</span>
          <span
            className={`gateway-status${
              health === 'ok'
                ? ' gateway-status--ok'
                : health === 'offline'
                  ? ' gateway-status--offline'
                  : ''
            }`}
            role="status"
          >
            <span className="gateway-status__dot" aria-hidden="true" />
            <span>{healthDetail}</span>
          </span>
        </div>
      </header>

      <main className="workbench">
        <InputPanel
          rawEml={rawEml}
          sourceLabel={sourceLabel}
          sourceBytes={sourceBytes}
          activeSampleId={activeSampleId}
          isScanning={isScanning}
          onChangeRaw={handleChangeRaw}
          onSelectSample={handleSelectSample}
          onFileLoaded={handleFileLoaded}
          onClear={handleClear}
          onSubmit={handleSubmit}
        />

        <section className="inspect-pane" aria-label="Scan result">
          <div className="pane-tabs">
            <div
              className="tablist"
              role="tablist"
              aria-label="Result view"
              onKeyDown={handleTabKeyDown}
            >
              <button
                type="button"
                role="tab"
                id="tab-user"
                className="tab"
                aria-selected={activeTab === 'user'}
                aria-controls="panel-user"
                tabIndex={activeTab === 'user' ? 0 : -1}
                onClick={() => setActiveTab('user')}
              >
                User view
              </button>
              <button
                type="button"
                role="tab"
                id="tab-analyst"
                className="tab"
                aria-selected={activeTab === 'analyst'}
                aria-controls="panel-analyst"
                tabIndex={activeTab === 'analyst' ? 0 : -1}
                onClick={() => setActiveTab('analyst')}
              >
                Analyst view
              </button>
            </div>

            {scannedAt && scannedSource ? (
              <span className="scan-meta">
                {scannedSource} · {scannedAt}
              </span>
            ) : (
              <span className="scan-meta">Awaiting scan</span>
            )}
          </div>

          <StubNotice
            modelMode={modelMode}
            engineStatus={verdict?.engine_status ?? engineStatus}
          />

          <div className="inspect-scroll">
            {isScanning ? (
              <div className="status-canvas" role="status" aria-live="polite">
                <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
                  <span className="spinner" aria-hidden="true" />
                  <strong style={{ fontSize: 'var(--text-base)' }}>
                    Calling POST /api/v1/scan/inline
                  </strong>
                </div>
                <p className="muted" style={{ margin: 0, fontSize: 'var(--text-sm)' }}>
                  Waiting for Tier-1 inline Verdict JSON from the gateway proxy. (Ambiguous URLs take longer when Redis is offline.)
                </p>
              </div>
            ) : scanError ? (
              <div className="status-canvas" role="alert">
                <div className="error-band">
                  <p className="error-band__title">Scan failed</p>
                  <p className="error-band__body">{scanError.message}</p>
                  {scanError.detail ? (
                    <pre className="json-pre" style={{ marginTop: '4px', padding: 0 }}>
                      {scanError.detail}
                    </pre>
                  ) : null}
                </div>
              </div>
            ) : verdict ? (
              activeTab === 'user' ? (
                <UserView verdict={verdict} />
              ) : (
                <AnalystView
                  verdict={verdict}
                  onRefreshScan={verdict.queued_for_tier2 && verdict.scan_id ? handlePollTier2 : undefined}
                  isRefreshing={isPollingTier2}
                />
              )
            ) : (
              <div className="empty-canvas">
                <div>
                  <h2 className="empty-canvas__title">Ready to inspect an email</h2>
                  <p className="empty-canvas__lead">
                    Pick a harmless <code className="mono">example.com</code> sample on the left, drop an <code className="mono">.eml</code> file, or paste raw RFC 5322 text, then run the inline scan. Content is handled strictly as plain text.
                  </p>
                </div>

                <div className="pipeline-table" aria-label="Gateway coverage summary">
                  <div className="pipeline-row">
                    <span className="pipeline-row__name">Tier-1 text &amp; URL</span>
                    <span className="pipeline-row__desc">
                      DistilBERT INT8 ONNX + 23-feature LightGBM URL scorer (with stub fallback)
                    </span>
                    <span className="pipeline-row__state">
                      {engineStatus
                        ? `${engineStatus.text ?? 'stub'} / ${engineStatus.url ?? 'stub'}`
                        : 'checking'}
                    </span>
                  </div>
                  <div className="pipeline-row">
                    <span className="pipeline-row__name">Tier-2 DOM sandbox</span>
                    <span className="pipeline-row__desc">
                      24-feature LightGBM DOMScorer · async callback + GET /api/v1/scan/&#123;scan_id&#125;
                    </span>
                    <span className="pipeline-row__state">
                      {engineStatus?.dom ?? 'checking'}
                    </span>
                  </div>
                  <div className="pipeline-row">
                    <span className="pipeline-row__name">Fusion &amp; routing</span>
                    <span className="pipeline-row__desc">
                      Calibrated mask-aware late fusion · <code className="mono">[0,0,0]</code> returns <code className="mono">no_evidence</code>
                    </span>
                    <span className="pipeline-row__state">
                      {engineStatus?.fusion ?? 'checking'}
                    </span>
                  </div>
                  <div className="pipeline-row">
                    <span className="pipeline-row__name">Single-pass XAI</span>
                    <span className="pipeline-row__desc">
                      TreeSHAP feature attributions + user banner &amp; SOC Markdown triage card
                    </span>
                    <span className="pipeline-row__state">
                      {engineStatus?.xai ?? 'checking'}
                    </span>
                  </div>
                </div>

                <div className="quick-actions">
                  {SAMPLE_EMLS.map((sample) => (
                    <button
                      key={sample.id}
                      type="button"
                      className="btn btn--ghost btn--sm"
                      onClick={() => handleSelectSample(sample)}
                    >
                      <span
                        className={`sample-dot sample-dot--${sample.expectedStatus}`}
                        aria-hidden="true"
                      />
                      <span>Load {sample.expectedStatus} sample</span>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        </section>
      </main>
    </div>
  );
}

export default App;
