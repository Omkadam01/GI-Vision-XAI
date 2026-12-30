export const CLASS_NAMES = [
  'Normal',
  'Ulcerative Colitis',
  'Polyps',
  'Esophagitis',
] as const;

export type ClassName = (typeof CLASS_NAMES)[number];

export const CLASS_META: Record<ClassName, { short: string; color: string; desc: string }> = {
  Normal: {
    short: 'Normal',
    color: '#0d9488',
    desc: 'Unremarkable gastrointestinal mucosal appearance within the four-class research taxonomy.',
  },
  'Ulcerative Colitis': {
    short: 'UC',
    color: '#d97706',
    desc: 'Inflammatory mucosal changes associated with ulcerative colitis; lowest v1.0 baseline sensitivity (89.95%).',
  },
  Polyps: {
    short: 'Polyps',
    color: '#2563eb',
    desc: 'Protruding mucosal lesion pattern; lowest v1.0 baseline precision (92.06%) due to UC→Polyps confusion.',
  },
  Esophagitis: {
    short: 'Esoph.',
    color: '#dc2626',
    desc: 'Esophageal mucosal inflammation pattern; highest v1.0 baseline F1-score (99.44%).',
  },
};

export const VERIFIED_METRICS = {
  testSize: 1805,
  correct: 1752,
  accuracy: 0.970637,
  macroPrecision: 0.971423,
  macroSensitivity: 0.969764,
  macroF1: 0.969751,
  weightedF1: 0.970442,
  macroSpecificity: 0.990258,
  macroOvrAuc: 0.998659,
  checkpointSha256: 'A2E7F15294537BD5463A7DD457AB297242EAD5BCD1867A6DD8454B9851299733',
  modelUrl: `${import.meta.env.BASE_URL}models/resnet18.onnx`,
  modelUrlInt8: `${import.meta.env.BASE_URL}models/resnet18_int8.onnx`,
  modelFormat: 'ONNX FP32 (42.63 MB, default exact-parity)',
  modelFormatInt8: 'ONNX Dynamic QUInt8 (10.71 MB, experimental)',
};

export const PER_CLASS_ROWS = [
  { name: 'Normal', precision: 97.99, sensitivity: 100.0, specificity: 99.24, f1: 98.98, support: 487, fp: 10, fn: 0, auc: 99.95 },
  { name: 'Ulcerative Colitis', precision: 98.75, sensitivity: 89.95, specificity: 99.63, f1: 94.15, support: 438, fp: 5, fn: 44, auc: 99.72 },
  { name: 'Polyps', precision: 92.06, sensitivity: 98.85, specificity: 97.3, f1: 95.33, support: 434, fp: 37, fn: 5, auc: 99.79 },
  { name: 'Esophagitis', precision: 99.77, sensitivity: 99.1, specificity: 99.93, f1: 99.44, support: 446, fp: 1, fn: 4, auc: 100.0 },
];

export const CONFUSION_MATRIX = [
  [487, 0, 0, 0],
  [9, 394, 34, 1],
  [0, 5, 429, 0],
  [1, 0, 3, 442],
];

export const AUDIT_DISCREPANCIES = [
  {
    title: 'Saved Checkpoint Epoch (5 vs. 6)',
    detail:
      'resnet18_best.pth stores epoch 5 (val macro F1 = 0.9682), while training_history.csv shows epoch 6 reached 0.9690 with lower val loss (0.1409 vs 0.1768). Preserved untouched as the v1.0 baseline.',
  },
  {
    title: 'UC → Polyps Confusion Count (34 vs. 44)',
    detail:
      'The v1.0 PDF narrative stated 44 UC images were predicted as Polyps. The verified confusion matrix shows 34 UC→Polyps, 9 UC→Normal, and 1 UC→Esophagitis (44 total UC false negatives).',
  },
  {
    title: 'Dynamic INT8 Web Quantization Parity',
    detail:
      'Browser inference uses resnet18_int8.onnx (10.71 MB, 74.9% smaller than FP32 42.63 MB). On 10 synthetic probes: 9/10 top-1 agreement vs FP32/PyTorch (max logit diff 0.105). Clinical accuracy on authorized data is NOT yet verified.',
  },
];

export const BENCHMARK_ROWS = [
  { metric: 'PyTorch checkpoint (.pth)', value: '42.72 MB', note: 'SHA-256 verified before load' },
  { metric: 'Safetensors (.safetensors)', value: '42.69 MB', note: 'Zero-pickle safe format' },
  { metric: 'ONNX FP32 (.onnx)', value: '42.63 MB', note: 'Max logit diff 2.03 × 10⁻⁶ vs PyTorch' },
  { metric: 'ONNX INT8 (.onnx)', value: '10.71 MB', note: '74.9% smaller for browser delivery' },
  { metric: 'PyTorch CPU load / infer', value: '2,130 ms / 112.8 ms', note: 'Windows 11, Intel64 CPU, 10 runs' },
  { metric: 'ONNX FP32 CPU load / infer', value: '666 ms / 41.5 ms', note: '3.20× load, 2.72× inference speedup' },
];
