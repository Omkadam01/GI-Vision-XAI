import * as ort from 'onnxruntime-web/wasm';
import { CLASS_NAMES, VERIFIED_METRICS } from './constants';
import { softmax } from './uncertainty';

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const SIZE = 224;

let cachedSession: ort.InferenceSession | null = null;
let cachedModelKey: 'fp32' | 'int8' | null = null;
let cachedBackend: 'webgpu' | 'wasm' = 'wasm';
let lastDownloadMs = 0;
let lastInitMs = 0;
let firstInferenceDone = false;

export type ModelPrecision = 'fp32' | 'int8';

export interface ModelLoadTelemetry {
  backend: 'webgpu' | 'wasm';
  precision: ModelPrecision;
  downloadMs: number;
  initMs: number;
  modelBytes: number;
}

export interface PredictionOutput {
  predictedClass: string;
  predictedIndex: number;
  confidence: number;
  probabilities: number[];
  logits: number[];
  latencyMs: number;
  downloadMs: number;
  initMs: number;
  isFirstInference: boolean;
  backend: 'webgpu' | 'wasm';
  precision: ModelPrecision;
}

async function fetchWithCacheAndProgress(
  url: string,
  label: string,
  onProgress?: (label: string, pct: number) => void
): Promise<{ buffer: ArrayBuffer; fromCache: boolean }> {
  const cacheName = 'gi-vision-xai-models-v2';
  try {
    if (typeof caches !== 'undefined') {
      const cache = await caches.open(cacheName);
      const cached = await cache.match(url);
      if (cached) {
        onProgress?.(`Loaded ${label} from browser cache`, 65);
        return { buffer: await cached.arrayBuffer(), fromCache: true };
      }
    }
  } catch {
    // Ignore Cache API errors in restricted private browsing modes
  }

  let lastErr: unknown;
  for (let attempt = 1; attempt <= 2; attempt++) {
    try {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const total = Number(res.headers.get('content-length') || 0);
      if (res.body && total > 0) {
        const reader = res.body.getReader();
        const chunks: Uint8Array[] = [];
        let received = 0;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          chunks.push(value);
          received += value.length;
          const pct = Math.min(68, Math.round((received / total) * 65));
          const mb = (received / (1024 * 1024)).toFixed(1);
          const tmb = (total / (1024 * 1024)).toFixed(1);
          onProgress?.(`Downloading ${label} (${mb}/${tmb} MB)…`, pct);
        }
        const merged = new Uint8Array(received);
        let offset = 0;
        for (const ch of chunks) {
          merged.set(ch, offset);
          offset += ch.length;
        }
        try {
          if (typeof caches !== 'undefined') {
            const cache = await caches.open(cacheName);
            await cache.put(url, new Response(merged, { headers: { 'Content-Type': 'application/octet-stream' } }));
          }
        } catch {
          // Non-fatal cache write error
        }
        return { buffer: merged.buffer, fromCache: false };
      }
      const buf = await res.arrayBuffer();
      return { buffer: buf, fromCache: false };
    } catch (e) {
      lastErr = e;
      if (attempt < 2) {
        onProgress?.(`Retrying ${label} download (attempt ${attempt + 1}/2)…`, 10);
        await new Promise((r) => setTimeout(r, 1000));
      }
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error(`Failed to fetch model: ${url}`);
}

export async function getSession(
  precision: ModelPrecision = 'fp32',
  onProgress?: (label: string, pct: number) => void
): Promise<{ session: ort.InferenceSession; telemetry: ModelLoadTelemetry }> {
  if (cachedSession && cachedModelKey === precision) {
    return {
      session: cachedSession,
      telemetry: {
        backend: cachedBackend,
        precision,
        downloadMs: lastDownloadMs,
        initMs: lastInitMs,
        modelBytes: 0,
      },
    };
  }

  const url = precision === 'int8' ? VERIFIED_METRICS.modelUrlInt8 : VERIFIED_METRICS.modelUrl;
  const labelSize = precision === 'int8' ? 'INT8 (10.71 MB)' : 'FP32 (42.63 MB)';
  const tFetch0 = performance.now();
  const { buffer } = await fetchWithCacheAndProgress(url, labelSize, onProgress);
  lastDownloadMs = Math.round(performance.now() - tFetch0);

  // Same-origin pure WASM runtime (zero CORS/COEP hang, no external CDN dependency)
  ort.env.wasm.wasmPaths = `${import.meta.env.BASE_URL}ort/`;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;

  onProgress?.('Initializing ONNX Runtime Web (WASM)…', 70);
  const tInit0 = performance.now();
  cachedSession = await ort.InferenceSession.create(buffer, {
    executionProviders: ['wasm'],
  });
  cachedBackend = 'wasm';
  cachedModelKey = precision;
  lastInitMs = Math.round(performance.now() - tInit0);
  onProgress?.('Ready', 100);

  return {
    session: cachedSession,
    telemetry: {
      backend: cachedBackend,
      precision,
      downloadMs: lastDownloadMs,
      initMs: lastInitMs,
      modelBytes: buffer.byteLength,
    },
  };
}

export function imageToTensorData(img: HTMLImageElement): Float32Array {
  const canvas = document.createElement('canvas');
  canvas.width = SIZE;
  canvas.height = SIZE;
  const ctx = canvas.getContext('2d')!;
  ctx.drawImage(img, 0, 0, SIZE, SIZE);
  const rgba = ctx.getImageData(0, 0, SIZE, SIZE).data;
  const plane = SIZE * SIZE;
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    const r = rgba[i * 4] / 255;
    const g = rgba[i * 4 + 1] / 255;
    const b = rgba[i * 4 + 2] / 255;
    out[i] = (r - MEAN[0]) / STD[0];
    out[plane + i] = (g - MEAN[1]) / STD[1];
    out[2 * plane + i] = (b - MEAN[2]) / STD[2];
  }
  return out;
}

export async function runPrediction(
  img: HTMLImageElement,
  precision: ModelPrecision = 'fp32',
  onProgress?: (label: string, pct: number) => void
): Promise<PredictionOutput> {
  const { session, telemetry } = await getSession(precision, onProgress);
  const inputData = imageToTensorData(img);
  const tensor = new ort.Tensor('float32', inputData, [1, 3, SIZE, SIZE]);
  const t0 = performance.now();
  const outputs = await session.run({ [session.inputNames[0]]: tensor });
  const latencyMs = Math.round((performance.now() - t0) * 10) / 10;
  const isFirst = !firstInferenceDone;
  firstInferenceDone = true;

  const rawLogits = outputs[session.outputNames[0]].data as Float32Array;
  const logits = Array.from(rawLogits);
  const probabilities = softmax(logits);
  let idx = 0;
  for (let i = 1; i < probabilities.length; i++) {
    if (probabilities[i] > probabilities[idx]) idx = i;
  }

  return {
    predictedClass: CLASS_NAMES[idx],
    predictedIndex: idx,
    confidence: probabilities[idx],
    probabilities,
    logits,
    latencyMs,
    downloadMs: telemetry.downloadMs,
    initMs: telemetry.initMs,
    isFirstInference: isFirst,
    backend: telemetry.backend,
    precision,
  };
}

export async function runOcclusionSensitivity(
  img: HTMLImageElement,
  targetClassIndex: number,
  gridSize = 6,
  precision: ModelPrecision = 'fp32',
  onProgress?: (pct: number) => void
): Promise<{ cam: Float32Array; gridSize: number; latencyMs: number }> {
  const { session } = await getSession(precision);
  const baseData = imageToTensorData(img);
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const t0 = performance.now();

  const baseRes = await session.run({ [inputName]: new ort.Tensor('float32', baseData, [1, 3, SIZE, SIZE]) });
  const baseProb = softmax(baseRes[outputName].data as Float32Array)[targetClassIndex];

  const drops = new Float32Array(gridSize * gridSize);
  const patch = Math.floor(SIZE / gridSize);
  const plane = SIZE * SIZE;
  const total = gridSize * gridSize;

  for (let r = 0; r < gridSize; r++) {
    for (let c = 0; c < gridSize; c++) {
      const copy = new Float32Array(baseData);
      const y0 = r * patch;
      const y1 = Math.min(SIZE, (r + 1) * patch);
      const x0 = c * patch;
      const x1 = Math.min(SIZE, (c + 1) * patch);
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const idx = y * SIZE + x;
          copy[idx] = 0;
          copy[plane + idx] = 0;
          copy[2 * plane + idx] = 0;
        }
      }
      const out = await session.run({ [inputName]: new ort.Tensor('float32', copy, [1, 3, SIZE, SIZE]) });
      const prob = softmax(out[outputName].data as Float32Array)[targetClassIndex];
      drops[r * gridSize + c] = Math.max(0, baseProb - prob);
      onProgress?.(Math.round(((r * gridSize + c + 1) / total) * 100));
    }
  }

  let minV = Infinity;
  let maxV = -Infinity;
  for (let i = 0; i < drops.length; i++) {
    if (drops[i] < minV) minV = drops[i];
    if (drops[i] > maxV) maxV = drops[i];
  }
  const denom = maxV - minV + 1e-8;
  for (let i = 0; i < drops.length; i++) {
    drops[i] = (drops[i] - minV) / denom;
  }

  return {
    cam: drops,
    gridSize,
    latencyMs: Math.round(performance.now() - t0),
  };
}

function colormapRgb(v: number, name: 'jet' | 'turbo' | 'inferno' | 'viridis'): [number, number, number] {
  const x = Math.max(0, Math.min(1, v));
  if (name === 'inferno') {
    const r = Math.round(255 * Math.min(1, Math.max(0, 1.5 * x - 0.15)));
    const g = Math.round(255 * Math.min(1, Math.max(0, 1.8 * x * x - 0.2 * x)));
    const b = Math.round(255 * Math.min(1, Math.max(0, Math.sin(Math.PI * x * 0.9))));
    return [r, g, b];
  }
  if (name === 'viridis') {
    const r = Math.round(255 * (0.267 + 0.72 * x * x));
    const g = Math.round(255 * (0.005 + 0.9 * x));
    const b = Math.round(255 * (0.329 + 0.35 * Math.sin(Math.PI * x) - 0.2 * x));
    return [Math.max(0, Math.min(255, r)), Math.max(0, Math.min(255, g)), Math.max(0, Math.min(255, b))];
  }
  // Jet / Turbo-like smooth clinical spectrum
  const shift = name === 'turbo' ? 0.08 : 0.0;
  const t = Math.max(0, Math.min(1, x + shift * Math.sin(Math.PI * x)));
  const r = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * t - 3))));
  const g = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * t - 2))));
  const b = Math.round(255 * Math.max(0, Math.min(1, 1.5 - Math.abs(4 * t - 1))));
  return [r, g, b];
}

export function renderHeatmapCanvas(
  img: HTMLImageElement,
  cam: Float32Array,
  gridSize: number,
  alpha: number,
  colormap: 'jet' | 'turbo' | 'inferno' | 'viridis',
  mode: 'heatmap' | 'overlay'
): string {
  const S = 320;
  const gridCanvas = document.createElement('canvas');
  gridCanvas.width = gridSize;
  gridCanvas.height = gridSize;
  const gctx = gridCanvas.getContext('2d')!;
  const imgData = gctx.createImageData(gridSize, gridSize);
  for (let i = 0; i < gridSize * gridSize; i++) {
    const [r, g, b] = colormapRgb(cam[i], colormap);
    imgData.data[i * 4] = r;
    imgData.data[i * 4 + 1] = g;
    imgData.data[i * 4 + 2] = b;
    imgData.data[i * 4 + 3] = 255;
  }
  gctx.putImageData(imgData, 0, 0);

  const out = document.createElement('canvas');
  out.width = S;
  out.height = S;
  const octx = out.getContext('2d')!;
  octx.imageSmoothingEnabled = true;
  octx.imageSmoothingQuality = 'high';

  if (mode === 'heatmap') {
    octx.drawImage(gridCanvas, 0, 0, S, S);
  } else {
    octx.drawImage(img, 0, 0, S, S);
    octx.globalAlpha = Math.max(0, Math.min(1, alpha));
    octx.drawImage(gridCanvas, 0, 0, S, S);
    octx.globalAlpha = 1;
  }
  return out.toDataURL('image/png');
}

export function makeSyntheticDemoDataUrl(variant: 'mucosal' | 'dark' | 'blurry'): string {
  const S = 256;
  const c = document.createElement('canvas');
  c.width = S;
  c.height = S;
  const ctx = c.getContext('2d')!;
  if (variant === 'dark') {
    ctx.fillStyle = '#070709';
    ctx.fillRect(0, 0, S, S);
    return c.toDataURL('image/png');
  }
  const grad = ctx.createRadialGradient(S * 0.48, S * 0.48, 12, S * 0.5, S * 0.5, S * 0.62);
  if (variant === 'blurry') {
    grad.addColorStop(0, '#c27b73');
    grad.addColorStop(0.6, '#9c5a53');
    grad.addColorStop(1, '#2d1c1b');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, S, S);
  } else {
    grad.addColorStop(0, '#e3968a');
    grad.addColorStop(0.45, '#b85c54');
    grad.addColorStop(0.85, '#6b2a29');
    grad.addColorStop(1, '#120b0c');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, S, S);
    // Crisp mucosal texture rings (100% synthetic — zero hospital data)
    for (let i = 0; i < 18; i++) {
      ctx.strokeStyle = `rgba(255, 200, 190, ${0.08 + (i % 3) * 0.05})`;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(S * 0.5 + Math.sin(i) * 14, S * 0.5 + Math.cos(i) * 14, 18 + i * 6, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.fillStyle = 'rgba(255, 248, 240, 0.55)';
    ctx.beginPath();
    ctx.ellipse(S * 0.62, S * 0.36, 16, 8, -0.5, 0, Math.PI * 2);
    ctx.fill();
  }
  return c.toDataURL('image/png');
}
