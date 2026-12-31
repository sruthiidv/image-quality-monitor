import { useEffect, useState } from 'react';
import { getAnalysis, getHistory, uploadImage } from './api';
import type { Analysis, HistoryPage } from './types';

const labelText: Record<string, string> = {
  blur: 'Blur', noise: 'Noise', underexposure: 'Underexposure',
  overexposure: 'Overexposure', severe_degradation: 'Severe degradation',
};

export default function App() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [result, setResult] = useState<Analysis | null>(null);
  const [history, setHistory] = useState<HistoryPage | null>(null);
  const [offset, setOffset] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!file) { setPreview(null); return; }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  useEffect(() => {
    getHistory(20, offset).then(setHistory).catch((e: Error) => setError(e.message));
  }, [offset]);

  async function submit() {
    if (!file) return;
    setBusy(true); setError('');
    try {
      const analysis = await uploadImage(file);
      setResult(analysis);
      setOffset(0);
      setHistory(await getHistory());
    } catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  }

  async function openSaved(id: string) {
    setBusy(true); setError('');
    try { setResult(await getAnalysis(id)); setFile(null); }
    catch (e) { setError((e as Error).message); }
    finally { setBusy(false); }
  }

  return <main className="shell">
    <header><p className="eyebrow">LOCAL IMAGE ANALYSIS</p><h1>Image Quality Monitor</h1>
      <p>Check visual quality and possible defects. Results are saved locally for review.</p></header>
    <section className="layout">
      <div className="stack">
        <section className="card">
          <h2>Analyze an image</h2>
          <p>JPEG, PNG, or WebP. Maximum upload: 10 MiB.</p>
          <label className="picker">Choose image<input type="file" accept="image/jpeg,image/png,image/webp" onChange={e => { setFile(e.target.files?.[0] || null); setResult(null); setError(''); }} /></label>
          {preview && <img className="preview" src={preview} alt="Selected image preview" />}
          {file && <p className="filename">{file.name}</p>}
          <button disabled={!file || busy} onClick={submit}>{busy ? 'Working…' : 'Analyze image'}</button>
          {error && <p className="error" role="alert">{error}</p>}
        </section>
        <section className="card">
          <h2>Recent analyses</h2>
          {!history ? <p>Loading history…</p> : history.items.length === 0 ? <p>No saved analyses yet.</p> :
            <ul className="history">{history.items.map(item => <li key={item.id}>
              <button className="history-item" onClick={() => openSaved(item.id)} disabled={busy}>
                <span><strong>{item.original_filename}</strong><small>{new Date(item.created_at).toLocaleString()}</small></span>
                <span>{item.quality_score.toFixed(1)} · {item.quality_label.replaceAll('_', ' ')}</span>
              </button></li>)}</ul>}
          {history && history.total > 20 && <div className="pager">
            <button disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - 20))}>Previous</button>
            <span>{offset + 1}–{Math.min(offset + 20, history.total)} of {history.total}</span>
            <button disabled={offset + 20 >= history.total} onClick={() => setOffset(offset + 20)}>Next</button>
          </div>}
        </section>
      </div>
      <section className="card result">
        <h2>Result</h2>
        {!result ? <p className="muted">Upload an image to see its assessment.</p> : <>
          <div className="score"><span>{result.quality_score.toFixed(1)}<small> / 100</small></span><strong>{result.quality_label.replaceAll('_', ' ')}</strong></div>
          <h3>Quality issues</h3>
          {result.issues.length === 0 ? <p>No supported quality issue crossed its threshold.</p> :
            <ul className="issues">{result.issues.map(issue => <li key={issue.type}>
              <strong>{labelText[issue.type] || issue.type.replaceAll('_', ' ')}</strong><span>{issue.severity} · score {issue.confidence.toFixed(2)}</span>
            </li>)}</ul>}
          <h3>Potential visual defect</h3>
          <p>{result.defect.status === 'detected' ? 'Potential defect detected' : 'No defect detected'} · model score {result.defect.confidence.toFixed(2)}</p>
          <img className="heatmap" src={result.defect.heatmap} alt="Defect score heatmap; stronger red indicates higher model score" />
          <h3>Image measurements</h3>
          <dl className="stats">{Object.entries(result.image_stats).map(([key, value]) => <div key={key}><dt>{key.replaceAll('_', ' ')}</dt><dd>{Number.isInteger(value) ? value : value.toFixed(4)}</dd></div>)}</dl>
          <p className="muted foot">Quality learns from synthetic damage on DIV2K. Defect detection learns from 12 VisA object types and may be unreliable on other images. Model scores are not calibrated probabilities.</p>
          <p className="muted foot">Saved {new Date(result.created_at).toLocaleString()} · Quality model {result.model_version} · Defect model {result.defect_model_version}</p>
        </>}
      </section>
    </section>
  </main>;
}
