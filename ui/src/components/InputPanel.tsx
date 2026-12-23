import { useRef, useState } from 'react';
import type { ChangeEvent, DragEvent, FormEvent, KeyboardEvent } from 'react';
import { formatBytes } from '../utils/verdict';
import { SAMPLE_EMLS } from '../samples';
import type { SampleEml } from '../samples';
import { LockIcon, UploadIcon } from './Icons';

interface InputPanelProps {
  rawEml: string;
  sourceLabel: string | null;
  sourceBytes: number | null;
  activeSampleId: string | null;
  isScanning: boolean;
  onChangeRaw: (value: string) => void;
  onSelectSample: (sample: SampleEml) => void;
  onFileLoaded: (filename: string, size: number, content: string) => void;
  onClear: () => void;
  onSubmit: () => void;
}

export function InputPanel({
  rawEml,
  sourceLabel,
  sourceBytes,
  activeSampleId,
  isScanning,
  onChangeRaw,
  onSelectSample,
  onFileLoaded,
  onClear,
  onSubmit,
}: InputPanelProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [fileError, setFileError] = useState<string | null>(null);

  const readFileAsPlainText = (file: File) => {
    setFileError(null);
    if (file.size > 2 * 1024 * 1024) {
      setFileError('File exceeds 2 MB local test limit.');
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      const text = typeof reader.result === 'string' ? reader.result : '';
      onFileLoaded(file.name, file.size, text);
    };
    reader.onerror = () => {
      setFileError('Could not read the selected file as plain text.');
    };
    reader.readAsText(file);
  };

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) readFileAsPlainText(file);
    event.target.value = '';
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(true);
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) readFileAsPlainText(file);
  };

  const handleFormSubmit = (event: FormEvent) => {
    event.preventDefault();
    if (!isScanning && rawEml.trim().length > 0) onSubmit();
  };

  const handleEditorKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if ((event.metaKey || event.ctrlKey) && event.key === 'Enter') {
      event.preventDefault();
      if (!isScanning && rawEml.trim().length > 0) onSubmit();
    }
  };

  return (
    <aside className="intake-rail" aria-label="Message input">
      <form
        onSubmit={handleFormSubmit}
        style={{ display: 'flex', flexDirection: 'column', flex: 1, minHeight: 0 }}
      >
        <div className="intake-scroll">
          {/* Samples list */}
          <div className="rail-section">
            <div className="rail-heading">
              <p className="micro-label">Samples · example.com</p>
              <span className="muted mono" style={{ fontSize: 'var(--text-2xs)' }}>
                4 files
              </span>
            </div>
            <div className="sample-list">
              {SAMPLE_EMLS.map((sample) => (
                <button
                  key={sample.id}
                  type="button"
                  className={`sample-row${activeSampleId === sample.id ? ' sample-row--active' : ''}`}
                  onClick={() => {
                    setFileError(null);
                    onSelectSample(sample);
                  }}
                  disabled={isScanning}
                >
                  <span className="sample-row__lead">
                    <span
                      className={`sample-dot sample-dot--${sample.expectedStatus}`}
                      aria-hidden="true"
                    />
                    <span className="sample-row__text">
                      <span className="sample-row__title">{sample.title}</span>
                      <span className="sample-row__file">{sample.filename}</span>
                    </span>
                  </span>
                  <span className="sample-row__expect">{sample.expectedStatus}</span>
                </button>
              ))}
            </div>
          </div>

          {/* Compact .eml upload */}
          <div className="rail-section">
            <div className="rail-heading">
              <label htmlFor="eml-file-input" className="micro-label">
                Upload .eml
              </label>
              {sourceBytes !== null ? (
                <span className="muted mono tabular" style={{ fontSize: 'var(--text-2xs)' }}>
                  {formatBytes(sourceBytes)}
                </span>
              ) : null}
            </div>
            <div
              className={`dropbar${isDragging ? ' dropbar--dragging' : ''}`}
              role="button"
              tabIndex={0}
              onClick={() => fileInputRef.current?.click()}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  fileInputRef.current?.click();
                }
              }}
              onDragOver={handleDragOver}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
            >
              <span className="dropbar__lead">
                <UploadIcon />
                <span>
                  {sourceLabel && sourceLabel !== 'Pasted raw text' && !activeSampleId
                    ? sourceLabel
                    : 'Drop .eml file or click to browse'}
                </span>
              </span>
              <span className="dropbar__meta">max 2 MB</span>
              <input
                ref={fileInputRef}
                id="eml-file-input"
                type="file"
                accept=".eml,message/rfc822,text/plain"
                className="sr-only"
                onChange={handleFileChange}
                disabled={isScanning}
              />
            </div>
            {fileError ? (
              <p className="file-error" role="alert">
                {fileError}
              </p>
            ) : null}
          </div>

          {/* Raw RFC 5322 editor */}
          <div className="rail-section rail-section--grow">
            <div className="rail-heading" style={{ marginBlockEnd: 0 }}>
              <label htmlFor="raw-eml-textarea" className="micro-label">
                Raw RFC 5322 text
              </label>
              <span className="hostile-pill" title="Email content is treated as hostile: plain text only, no HTML rendering, no clickable links, no remote images.">
                <LockIcon />
                Plain text only
              </span>
            </div>
            <textarea
              id="raw-eml-textarea"
              className="raw-editor"
              placeholder="Paste raw .eml headers and body here, or pick a sample above..."
              value={rawEml}
              onChange={(e) => {
                setFileError(null);
                onChangeRaw(e.target.value);
              }}
              onKeyDown={handleEditorKeyDown}
              spellCheck={false}
              disabled={isScanning}
            />
            <div className="editor-footer-meta">
              <span>Hostile-safe: no HTML rendered, no clickable links, no remote images.</span>
            </div>
          </div>
        </div>

        {/* Pinned above-the-fold action bar */}
        <div className="intake-actions">
          <button
            type="submit"
            className="btn btn--primary"
            disabled={isScanning || rawEml.trim().length === 0}
          >
            {isScanning ? (
              <>
                <span className="spinner" aria-hidden="true" />
                <span>Scanning...</span>
              </>
            ) : (
              <>
                <span>Run inline scan</span>
                <kbd className="kbd">⌘↵</kbd>
              </>
            )}
          </button>
          <button
            type="button"
            className="btn btn--ghost"
            onClick={() => {
              setFileError(null);
              onClear();
            }}
            disabled={isScanning || (rawEml.length === 0 && !sourceLabel)}
          >
            Clear
          </button>
        </div>
      </form>
    </aside>
  );
}
