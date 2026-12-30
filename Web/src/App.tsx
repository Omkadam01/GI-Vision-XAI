import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  BarChart3,
  BookOpen,
  Download,
  Eye,
  FileJson,
  FileText,
  Home,
  Moon,
  ShieldCheck,
  Sparkles,
  Sun,
  Upload,
} from 'lucide-react';
import {
  AUDIT_DISCREPANCIES,
  BENCHMARK_ROWS,
  CLASS_META,
  CLASS_NAMES,
  CONFUSION_MATRIX,
  PER_CLASS_ROWS,
  VERIFIED_METRICS,
} from './lib/constants';
import {
  makeSyntheticDemoDataUrl,
  ModelPrecision,
  PredictionOutput,
  renderHeatmapCanvas,
  runOcclusionSensitivity,
  runPrediction,
} from './lib/onnxEngine';
import { assessImageQuality, QualityAssessment } from './lib/quality';
import { buildReportPayload, downloadJson, openPrintablePdfReport } from './lib/reports';
import { analyzeUncertainty, UncertaintyResult } from './lib/uncertainty';

const BASE = import.meta.env.BASE_URL;

type Tab = 'overview' | 'analysis' | 'xai' | 'performance' | 'research' | 'report';

const NAV_ITEMS: { id: Tab; label: string; icon: React.ReactNode }[] = [
  { id: 'overview', label: 'Overview', icon: <Home size={16} /> },
  { id: 'analysis', label: 'AI Analysis', icon: <Activity size={16} /> },
  { id: 'xai', label: 'Explainability Studio', icon: <Eye size={16} /> },
  { id: 'performance', label: 'Model Performance', icon: <BarChart3 size={16} /> },
  { id: 'research', label: 'Methodology', icon: <BookOpen size={16} /> },
  { id: 'report', label: 'Report Export', icon: <FileText size={16} /> },
];

export default function App() {
  const [tab, setTab] = useState<Tab>('overview');
  const [theme, setTheme] = useState<'light' | 'dark'>('light');
  const [caseId, setCaseId] = useState('');
  const [fileName, setFileName] = useState('');
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [drag, setDrag] = useState(false);

  const [quality, setQuality] = useState<QualityAssessment | null>(null);
  const [precision, setPrecision] = useState<ModelPrecision>('fp32');
  const [prediction, setPrediction] = useState<PredictionOutput | null>(null);
  const [uncertainty, setUncertainty] = useState<UncertaintyResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadMsg, setLoadMsg] = useState('');
  const [error, setError] = useState<string | null>(null);

  // Explainability Studio state
  const [xaiClass, setXaiClass] = useState(0);
  const [colormap, setColormap] = useState<'jet' | 'turbo' | 'inferno' | 'viridis'>('jet');
  const [opacity, setOpacity] = useState(0.45);
  const [xaiCam, setXaiCam] = useState<{ cam: Float32Array; gridSize: number; latencyMs: number } | null>(null);
  const [xaiHeatmapUrl, setXaiHeatmapUrl] = useState<string | null>(null);
  const [xaiOverlayUrl, setXaiOverlayUrl] = useState<string | null>(null);
  const [xaiRunning, setXaiRunning] = useState(false);
  const [xaiPct, setXaiPct] = useState(0);

  const imgRef = useRef<HTMLImageElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  useEffect(() => {
    if (xaiCam && imgRef.current) {
      setXaiHeatmapUrl(renderHeatmapCanvas(imgRef.current, xaiCam.cam, xaiCam.gridSize, opacity, colormap, 'heatmap'));
      setXaiOverlayUrl(renderHeatmapCanvas(imgRef.current, xaiCam.cam, xaiCam.gridSize, opacity, colormap, 'overlay'));
    }
  }, [xaiCam, opacity, colormap]);

  function loadImageFromUrl(url: string, name: string) {
    setError(null);
    setFileName(name);
    setImageUrl(url);
    setPrediction(null);
    setUncertainty(null);
    setXaiCam(null);
    setXaiHeatmapUrl(null);
    setXaiOverlayUrl(null);
    const im = new Image();
    im.onload = () => {
      imgRef.current = im;
      setQuality(assessImageQuality(im));
    };
    im.onerror = () => setError('Could not decode the selected image.');
    im.src = url;
  }

  function handleFile(file: File | undefined) {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      setError('Please upload a valid image file (JPG, PNG, BMP, or WebP).');
      return;
    }
    const reader = new FileReader();
    reader.onload = () => loadImageFromUrl(String(reader.result), file.name);
    reader.readAsDataURL(file);
  }

  async function handleAnalyze() {
    if (!imgRef.current) return;
    setLoading(true);
    setError(null);
    try {
      const q = assessImageQuality(imgRef.current);
      setQuality(q);
      const pred = await runPrediction(imgRef.current, precision, (msg) => setLoadMsg(msg));
      setPrediction(pred);
      setXaiClass(pred.predictedIndex);
      setUncertainty(analyzeUncertainty(pred.probabilities, q.status));
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Browser inference failed.');
    } finally {
      setLoading(false);
      setLoadMsg('');
    }
  }

  async function handleRunXai() {
    if (!imgRef.current) return;
    setXaiRunning(true);
    setXaiPct(0);
    setError(null);
    try {
      const out = await runOcclusionSensitivity(imgRef.current, xaiClass, 6, precision, setXaiPct);
      setXaiCam(out);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Explainability computation failed.');
    } finally {
      setXaiRunning(false);
    }
  }

  const badgeClass = (status?: string) =>
    status === 'pass' || status === 'standard'
      ? 'badge badge-pass'
      : status === 'warning' || status === 'review_recommended'
      ? 'badge badge-warn'
      : status === 'reject' || status === 'abstain'
      ? 'badge badge-err'
      : 'badge badge-neutral';

  const currentPayload =
    prediction && quality && uncertainty
      ? buildReportPayload(caseId, fileName, prediction, quality, uncertainty, Boolean(xaiCam))
      : null;

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand-row">
          <img src={`${BASE}logo.png`} alt="GI-Vision XAI logo" />
          <div>
            <div className="brand-title">GI-Vision XAI</div>
            <div className="brand-sub">Research Workstation v2.0</div>
          </div>
        </div>
        <nav className="nav-list">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              className={`nav-btn ${tab === item.id ? 'active' : ''}`}
              onClick={() => setTab(item.id)}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          ))}
        </nav>
        <div className="sidebar-footer">
          <div className="privacy-chip">
            <ShieldCheck size={15} />
            <span>100% browser-side inference. Images never leave your device.</span>
          </div>
          <button
            className="btn btn-ghost"
            onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')}
            style={{ width: '100%', justifyContent: 'center' }}
          >
            {theme === 'light' ? <Moon size={15} /> : <Sun size={15} />}
            <span>{theme === 'light' ? 'Dark theme' : 'Light theme'}</span>
          </button>
        </div>
      </aside>

      <div className="main">
        <div className="mobile-nav">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              className={`nav-btn ${tab === item.id ? 'active' : ''}`}
              onClick={() => setTab(item.id)}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          ))}
        </div>

        <header className="topbar">
          <h1>{NAV_ITEMS.find((n) => n.id === tab)?.label}</h1>
          <div className="topbar-right">
            <span className="badge badge-pass">
              <ShieldCheck size={13} /> Local ONNX Runtime Web
            </span>
            <button className="btn" onClick={() => setTheme(theme === 'light' ? 'dark' : 'light')}>
              {theme === 'light' ? <Moon size={15} /> : <Sun size={15} />}
            </button>
          </div>
        </header>

        <main className="content">
          <div className="disclaimer">
            <AlertTriangle size={17} style={{ flexShrink: 0, marginTop: 1 }} />
            <div>
              <b>RESEARCH / DECISION-SUPPORT PROTOTYPE:</b> Four-class GI endoscopy image assessment with
              heuristic quality gating and uncertainty diagnostics. <b>Not a validated cancer detection or diagnostic
              system.</b> Softmax confidence is uncalibrated; default browser model is FP32 ONNX (42.63 MB) with an
              experimental INT8 option (10.71 MB).
            </div>
          </div>

          {error && (
            <div className="badge badge-err" style={{ display: 'flex', padding: '10px 14px', marginBottom: 16 }}>
              {error}
            </div>
          )}

          {tab === 'overview' && (
            <>
              <div className="hero">
                <div>
                  <h2>Uncertainty-Aware &amp; Quality-Gated Endoscopy Assessment</h2>
                  <p>
                    GI-Vision XAI v2.0 runs real ResNet-18 ONNX inference directly inside your browser using
                    WebAssembly (with WebGPU fallback probing), paired with heuristic image-quality gating,
                    entropy-based abstention flags, and gradient-free occlusion explainability.
                  </p>
                  <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
                    <button className="btn btn-primary" onClick={() => setTab('analysis')}>
                      <Upload size={15} /> Start Image Analysis
                    </button>
                    <button className="btn btn-ghost" onClick={() => setTab('performance')}>
                      <BarChart3 size={15} /> View Verified Metrics
                    </button>
                  </div>
                </div>
                <img src={`${BASE}logo.png`} alt="GI-Vision XAI emblem" />
              </div>

              <div className="grid-4" style={{ marginBottom: 20 }}>
                {[
                  { label: 'v1.0 Test Accuracy', value: '97.06%' },
                  { label: 'Macro F1-Score', value: '96.98%' },
                  { label: 'Macro Specificity', value: '99.03%' },
                  { label: 'Macro OVR AUC', value: '99.87%' },
                ].map((s) => (
                  <div className="card" key={s.label}>
                    <div className="stat-label">{s.label}</div>
                    <div className="stat-value">{s.value}</div>
                  </div>
                ))}
              </div>

              <h3 style={{ margin: '0 0 12px' }}>Supported Four-Class Research Taxonomy</h3>
              <div className="grid-4">
                {CLASS_NAMES.map((name) => (
                  <div className="card" key={name}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
                      <span
                        style={{
                          width: 10,
                          height: 10,
                          borderRadius: 99,
                          background: CLASS_META[name].color,
                          display: 'inline-block',
                        }}
                      />
                      <strong>{name}</strong>
                    </div>
                    <p className="muted" style={{ margin: 0 }}>
                      {CLASS_META[name].desc}
                    </p>
                  </div>
                ))}
              </div>
            </>
          )}

          {tab === 'analysis' && (
            <div className="analysis-grid">
              <div className="card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
                  <h2>Endoscopy Image Input</h2>
                  <input
                    className="input"
                    placeholder="Optional case ID"
                    value={caseId}
                    onChange={(e) => setCaseId(e.target.value)}
                    style={{ maxWidth: 180 }}
                  />
                </div>
                <div
                  className={`dropzone ${drag ? 'drag' : ''}`}
                  onClick={() => fileInputRef.current?.click()}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDrag(true);
                  }}
                  onDragLeave={() => setDrag(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDrag(false);
                    handleFile(e.dataTransfer.files?.[0]);
                  }}
                >
                  {imageUrl ? (
                    <img src={imageUrl} alt="Selected endoscopy input" />
                  ) : (
                    <>
                      <Upload size={34} style={{ color: 'var(--brand)', marginBottom: 10 }} />
                      <strong>Drop an endoscopy image here or click to browse</strong>
                      <span className="muted" style={{ marginTop: 4 }}>
                        JPG, PNG, BMP, WebP • Processed 100% locally in your browser
                      </span>
                    </>
                  )}
                </div>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  hidden
                  onChange={(e) => handleFile(e.target.files?.[0])}
                />

                <div style={{ display: 'flex', gap: 8, marginTop: 14, flexWrap: 'wrap', alignItems: 'center' }}>
                  <span className="muted" style={{ fontSize: 12 }}>Try synthetic demo (zero patient data):</span>
                  <button className="btn" onClick={() => loadImageFromUrl(makeSyntheticDemoDataUrl('mucosal'), 'synthetic_mucosal.png')}>
                    <Sparkles size={13} /> Mucosal
                  </button>
                  <button className="btn" onClick={() => loadImageFromUrl(makeSyntheticDemoDataUrl('blurry'), 'synthetic_blurry.png')}>
                    Blurry
                  </button>
                  <button className="btn" onClick={() => loadImageFromUrl(makeSyntheticDemoDataUrl('dark'), 'synthetic_dark.png')}>
                    Dark frame
                  </button>
                </div>

                <div style={{ display: 'flex', gap: 10, marginTop: 16, flexWrap: 'wrap', alignItems: 'center' }}>
                  <select
                    className="input"
                    aria-label="Model precision"
                    value={precision}
                    onChange={(e) => setPrecision(e.target.value as ModelPrecision)}
                  >
                    <option value="fp32">FP32 ONNX (42.63 MB, default exact-parity)</option>
                    <option value="int8">INT8 ONNX (10.71 MB, experimental)</option>
                  </select>
                  <button className="btn btn-primary" disabled={!imageUrl || loading} onClick={handleAnalyze}>
                    <Activity size={15} /> {loading ? loadMsg || 'Analyzing…' : 'Run Browser Inference'}
                  </button>
                  {prediction && (
                    <button className="btn" onClick={() => setTab('xai')}>
                      <Eye size={15} /> Open Explainability Studio
                    </button>
                  )}
                </div>
              </div>

              <div className="card">
                <h2>Assessment Output</h2>
                {!quality && <p className="muted">Upload an image or choose a synthetic demo to run quality gating and inference.</p>}

                {quality && (
                  <div style={{ marginTop: 10, marginBottom: 14 }}>
                    <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center', marginBottom: 8 }}>
                      <span className={badgeClass(quality.status)}>
                        Quality: {quality.status.toUpperCase()} ({quality.overallScore}/100)
                      </span>
                      {uncertainty && (
                        <span className={badgeClass(uncertainty.decisionStatus)}>
                          Heuristic Gate: {uncertainty.decisionStatus.replace('_', ' ')}
                        </span>
                      )}
                    </div>
                    {quality.flags.length > 0 && (
                      <ul className="muted" style={{ margin: '4px 0', paddingLeft: 18, fontSize: 12 }}>
                        {quality.flags.map((f) => (
                          <li key={f}>{f}</li>
                        ))}
                      </ul>
                    )}
                  </div>
                )}

                {prediction && uncertainty && (
                  <>
                    <div style={{ padding: '12px 14px', borderRadius: 12, background: 'var(--brand-soft)', marginBottom: 14 }}>
                      <div className="stat-label">Predicted Class</div>
                      <div style={{ fontSize: 24, fontWeight: 800, color: 'var(--brand)' }}>{prediction.predictedClass}</div>
                      <div className="muted" style={{ fontSize: 12.5 }}>
                        Raw softmax confidence: <b>{(prediction.confidence * 100).toFixed(2)}%</b> (uncalibrated) •{' '}
                        {prediction.backend.toUpperCase()} in <b>{prediction.latencyMs} ms</b>
                      </div>
                    </div>

                    <div className="grid-2" style={{ gap: 10, marginBottom: 14 }}>
                      <div style={{ background: 'var(--surface-alt)', padding: 10, borderRadius: 10 }}>
                        <div className="stat-label">Norm. Entropy</div>
                        <div className="mono" style={{ fontWeight: 700, fontSize: 16 }}>
                          {uncertainty.normalizedEntropy.toFixed(3)}
                        </div>
                      </div>
                      <div style={{ background: 'var(--surface-alt)', padding: 10, borderRadius: 10 }}>
                        <div className="stat-label">Top-2 Margin</div>
                        <div className="mono" style={{ fontWeight: 700, fontSize: 16 }}>
                          {(uncertainty.top2Margin * 100).toFixed(1)}%
                        </div>
                      </div>
                    </div>

                    <h3 style={{ marginTop: 6 }}>Class Probabilities</h3>
                    {CLASS_NAMES.map((name, i) => (
                      <div className="prob-row" key={name}>
                        <span>{name}</span>
                        <div className="prob-track">
                          <div
                            className="prob-fill"
                            style={{
                              width: `${(prediction.probabilities[i] * 100).toFixed(1)}%`,
                              background: CLASS_META[name].color,
                            }}
                          />
                        </div>
                        <span className="mono" style={{ textAlign: 'right', fontSize: 12.5 }}>
                          {(prediction.probabilities[i] * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                    <p className="muted" style={{ fontSize: 11.5, marginTop: 10 }}>
                      Model: <span className="mono">{prediction.precision === 'int8' ? 'resnet18_int8.onnx (10.71 MB, experimental)' : 'resnet18.onnx (42.63 MB, FP32 default)'}</span>{' '}
                      • Download: <b>{prediction.downloadMs} ms</b> • Init: <b>{prediction.initMs} ms</b> • Infer: <b>{prediction.latencyMs} ms</b>.{' '}
                      Uncertainty thresholds (55% / 75% / 0.70 entropy) are heuristic, not clinically validated.
                    </p>
                  </>
                )}
              </div>
            </div>
          )}

          {tab === 'xai' && (
            <div className="card">
              <h2>Explainability Studio — Real Browser-Side Occlusion Sensitivity</h2>
              <p className="muted" style={{ marginTop: 0 }}>
                Computes genuine gradient-free occlusion sensitivity directly in your browser by masking a 6×6 patch
                grid and measuring probability drop across 36 actual ONNX forward passes. (Native Grad-CAM &amp; Grad-CAM++
                are available in the PySide6 desktop app.)
              </p>

              <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', alignItems: 'center', margin: '14px 0 18px' }}>
                <label className="muted">
                  Target class:{' '}
                  <select className="input" value={xaiClass} onChange={(e) => setXaiClass(Number(e.target.value))}>
                    {CLASS_NAMES.map((name, i) => (
                      <option key={name} value={i}>
                        {name}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="muted">
                  Colormap:{' '}
                  <select
                    className="input"
                    value={colormap}
                    onChange={(e) => setColormap(e.target.value as typeof colormap)}
                  >
                    <option value="jet">Jet</option>
                    <option value="turbo">Turbo</option>
                    <option value="inferno">Inferno</option>
                    <option value="viridis">Viridis</option>
                  </select>
                </label>
                <label className="muted" style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  Opacity:
                  <input
                    type="range"
                    min={0}
                    max={100}
                    value={Math.round(opacity * 100)}
                    onChange={(e) => setOpacity(Number(e.target.value) / 100)}
                  />
                  <span className="mono">{Math.round(opacity * 100)}%</span>
                </label>
                <button className="btn btn-primary" disabled={!imageUrl || xaiRunning} onClick={handleRunXai}>
                  <Eye size={15} /> {xaiRunning ? `Computing… ${xaiPct}%` : 'Compute Occlusion Map'}
                </button>
                {xaiCam && <span className="badge badge-pass">Computed in {xaiCam.latencyMs} ms</span>}
              </div>

              {!imageUrl ? (
                <p className="muted">Upload an image or load a synthetic demo in AI Analysis first.</p>
              ) : (
                <div className="grid-3">
                  <div>
                    <div className="stat-label" style={{ marginBottom: 6 }}>Original Input</div>
                    <img src={imageUrl} className="xai-img" alt="Original input" />
                  </div>
                  <div>
                    <div className="stat-label" style={{ marginBottom: 6 }}>Occlusion Heatmap</div>
                    {xaiHeatmapUrl ? (
                      <img src={xaiHeatmapUrl} className="xai-img" alt="Occlusion heatmap" />
                    ) : (
                      <div className="xai-img" style={{ display: 'grid', placeItems: 'center', color: 'var(--muted)' }}>
                        Click “Compute Occlusion Map”
                      </div>
                    )}
                  </div>
                  <div>
                    <div className="stat-label" style={{ marginBottom: 6 }}>Influence Overlay</div>
                    {xaiOverlayUrl ? (
                      <img src={xaiOverlayUrl} className="xai-img" alt="Influence overlay" />
                    ) : (
                      <div className="xai-img" style={{ display: 'grid', placeItems: 'center', color: 'var(--muted)' }}>
                        Awaiting computation
                      </div>
                    )}
                  </div>
                </div>
              )}
              <p className="muted" style={{ fontSize: 12, marginTop: 14 }}>
                Disclosure: Highlighted regions reflect model input sensitivity and are <b>not</b> validated clinical lesion localization.
              </p>
            </div>
          )}

          {tab === 'performance' && (
            <>
              <div className="card" style={{ marginBottom: 18 }}>
                <h2>Verified Duplicate-Grouped Test Results (n = {VERIFIED_METRICS.testSize.toLocaleString()})</h2>
                <p className="muted" style={{ marginTop: 0 }}>
                  Historical v1.0 ResNet-18 baseline evaluated on connected-component grouped split (Train 2,391 | Val 1,804 | Test 1,805).
                </p>
                <div style={{ overflowX: 'auto' }}>
                  <table className="table">
                    <thead>
                      <tr>
                        <th>Class</th>
                        <th className="num">Precision</th>
                        <th className="num">Sensitivity</th>
                        <th className="num">Specificity</th>
                        <th className="num">F1</th>
                        <th className="num">ROC-AUC</th>
                        <th className="num">Support</th>
                        <th className="num">FP</th>
                        <th className="num">FN</th>
                      </tr>
                    </thead>
                    <tbody>
                      {PER_CLASS_ROWS.map((r) => (
                        <tr key={r.name}>
                          <td><strong>{r.name}</strong></td>
                          <td className="num mono">{r.precision.toFixed(2)}%</td>
                          <td className="num mono">{r.sensitivity.toFixed(2)}%</td>
                          <td className="num mono">{r.specificity.toFixed(2)}%</td>
                          <td className="num mono">{r.f1.toFixed(2)}%</td>
                          <td className="num mono">{r.auc.toFixed(2)}%</td>
                          <td className="num mono">{r.support}</td>
                          <td className="num mono">{r.fp}</td>
                          <td className="num mono">{r.fn}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="grid-2" style={{ marginBottom: 18 }}>
                <div className="card">
                  <h2>Interactive Confusion Matrix (Counts)</h2>
                  <p className="muted" style={{ marginTop: 0 }}>Rows = Actual, Columns = Predicted</p>
                  <div className="cm-grid">
                    <div />
                    {CLASS_NAMES.map((c) => (
                      <div key={c} style={{ fontSize: 11, fontWeight: 700, textAlign: 'center', color: 'var(--muted)' }}>
                        {CLASS_META[c].short}
                      </div>
                    ))}
                    {CONFUSION_MATRIX.map((row, r) => (
                      <React.Fragment key={r}>
                        <div style={{ fontSize: 12, fontWeight: 600, display: 'flex', alignItems: 'center' }}>
                          {CLASS_META[CLASS_NAMES[r]].short}
                        </div>
                        {row.map((val, c) => {
                          const intensity = Math.min(1, val / 487);
                          const isDiag = r === c;
                          return (
                            <div
                              key={c}
                              className="cm-cell mono"
                              style={{
                                background: isDiag
                                  ? `rgba(8, 125, 120, ${0.22 + intensity * 0.72})`
                                  : val > 0
                                  ? `rgba(217, 119, 6, ${0.15 + Math.min(0.65, val / 40)})`
                                  : 'var(--surface-alt)',
                                color: isDiag && intensity > 0.5 ? '#fff' : 'var(--text)',
                              }}
                            >
                              {val}
                            </div>
                          );
                        })}
                      </React.Fragment>
                    ))}
                  </div>
                </div>

                <div className="card">
                  <h2>Verified ROC &amp; Precision-Recall Curves</h2>
                  <img src={`${BASE}charts/roc_pr_curves.png`} className="chart-img" alt="Verified ROC and PR curves" />
                </div>
              </div>

              <div className="card">
                <h2>Phase 1 Audit Disclosures &amp; Corrections</h2>
                <div className="grid-3" style={{ marginTop: 10 }}>
                  {AUDIT_DISCREPANCIES.map((d) => (
                    <div key={d.title} style={{ background: 'var(--surface-alt)', borderRadius: 10, padding: 14 }}>
                      <strong style={{ fontSize: 13.5 }}>{d.title}</strong>
                      <p className="muted" style={{ fontSize: 12.5, margin: '6px 0 0' }}>{d.detail}</p>
                    </div>
                  ))}
                </div>
              </div>
            </>
          )}

          {tab === 'research' && (
            <div className="grid-2">
              <div className="card">
                <h2>Dataset Provenance &amp; Split Methodology</h2>
                <p className="muted">
                  The hospital-derived research collection contains <b>6,000 images</b> (1,500 per class). Access is
                  restricted and raw images are excluded from this repository. Duplicate analysis identified 1,276
                  exact-duplicate rows and 7,350 near-duplicate candidate pairs; connected-component grouped splitting
                  produced <b>Train = 2,391</b>, <b>Validation = 1,804</b>, and <b>Test = 1,805</b>.
                </p>
                <p className="muted">
                  <b>Critical limitation:</b> Patient identifiers were unavailable, so patient-level leakage cannot be
                  ruled out. No external, multi-center, or prospective clinical validation has been performed.
                </p>
                <h3 style={{ marginTop: 16 }}>Validation Curves</h3>
                <div className="grid-2" style={{ gap: 10 }}>
                  <img src={`${BASE}charts/validation_macro_f1.png`} className="chart-img" alt="Validation macro F1 curve" />
                  <img src={`${BASE}charts/validation_loss.png`} className="chart-img" alt="Validation loss curve" />
                </div>
              </div>
              <div className="card">
                <h2>Measured Optimization &amp; Security</h2>
                <table className="table">
                  <thead>
                    <tr>
                      <th>Artifact / Benchmark</th>
                      <th className="num">Value</th>
                      <th>Note</th>
                    </tr>
                  </thead>
                  <tbody>
                    {BENCHMARK_ROWS.map((b) => (
                      <tr key={b.metric}>
                        <td>{b.metric}</td>
                        <td className="num mono" style={{ fontWeight: 600 }}>{b.value}</td>
                        <td className="muted" style={{ fontSize: 12 }}>{b.note}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="muted" style={{ fontSize: 12, marginTop: 12 }}>
                  <b>Calibration status:</b> Temperature scaling helpers are implemented in Python
                  (<span className="mono">Evaluation/uncertainty.py</span>), but calibration parameters remain unfitted
                  (<span className="mono">T = 1.0</span>) until an authorized held-out calibration split is available.
                </p>
              </div>
            </div>
          )}

          {tab === 'report' && (
            <div className="card">
              <h2>Export Research Analysis Report (v2.0)</h2>
              {!currentPayload ? (
                <p className="muted">Complete an image analysis first to generate downloadable PDF and JSON reports.</p>
              ) : (
                <>
                  <p className="muted">
                    Ready to export report for <b>{currentPayload.prediction}</b> ({(currentPayload.model_confidence * 100).toFixed(2)}%) —
                    Quality: <b>{currentPayload.image_quality.status.toUpperCase()}</b>, Heuristic Gate:{' '}
                    <b>{currentPayload.uncertainty.decisionStatus}</b>.
                  </p>
                  <div style={{ display: 'flex', gap: 12, marginBottom: 16, flexWrap: 'wrap' }}>
                    <button
                      className="btn btn-primary"
                      onClick={() => openPrintablePdfReport(currentPayload, imageUrl, xaiOverlayUrl)}
                    >
                      <Download size={15} /> Print / Save as PDF
                    </button>
                    <button className="btn" onClick={() => downloadJson(currentPayload)}>
                      <FileJson size={15} /> Download JSON v2.0
                    </button>
                  </div>
                  <pre
                    className="mono"
                    style={{
                      background: 'var(--surface-alt)',
                      border: '1px solid var(--border)',
                      borderRadius: 10,
                      padding: 14,
                      fontSize: 11.5,
                      overflowX: 'auto',
                      maxHeight: 360,
                    }}
                  >
                    {JSON.stringify(currentPayload, null, 2)}
                  </pre>
                </>
              )}
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
