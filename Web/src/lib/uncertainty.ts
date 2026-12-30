export interface UncertaintyResult {
  entropyNats: number;
  normalizedEntropy: number;
  top2Margin: number;
  decisionStatus: 'standard' | 'review_recommended' | 'abstain';
  reasons: string[];
  calibrated: false;
}

export function softmax(logits: Float32Array | number[]): number[] {
  const arr = Array.from(logits);
  const maxL = Math.max(...arr);
  const exps = arr.map((v) => Math.exp(v - maxL));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

export function analyzeUncertainty(
  probs: number[],
  qualityStatus: 'pass' | 'warning' | 'reject'
): UncertaintyResult {
  const eps = 1e-12;
  const maxP = Math.max(...probs);
  const sorted = [...probs].sort((a, b) => b - a);
  const margin = sorted.length >= 2 ? sorted[0] - sorted[1] : sorted[0] ?? 0;
  const entropy = -probs.reduce((acc, p) => {
    const c = Math.max(eps, p);
    return acc + c * Math.log(c);
  }, 0);
  const normEnt = Math.min(1, Math.max(0, entropy / Math.log(probs.length)));

  const reasons: string[] = [];
  let decisionStatus: UncertaintyResult['decisionStatus'] = 'standard';

  if (qualityStatus === 'reject') {
    decisionStatus = 'abstain';
    reasons.push('Input failed heuristic image-quality gating.');
  } else if (maxP < 0.55 || normEnt > 0.7) {
    decisionStatus = 'abstain';
    if (maxP < 0.55) {
      reasons.push(`Top-1 probability (${(maxP * 100).toFixed(1)}%) below heuristic abstention threshold (55%).`);
    }
    if (normEnt > 0.7) {
      reasons.push(`Normalized entropy (${normEnt.toFixed(2)}) above heuristic threshold (0.70).`);
    }
  } else if (maxP < 0.75 || qualityStatus === 'warning' || margin < 0.25) {
    decisionStatus = 'review_recommended';
    if (maxP < 0.75) {
      reasons.push(`Top-1 probability (${(maxP * 100).toFixed(1)}%) below heuristic review threshold (75%).`);
    }
    if (margin < 0.25) {
      reasons.push(`Narrow top-1 vs top-2 margin (${(margin * 100).toFixed(1)}%).`);
    }
    if (qualityStatus === 'warning') {
      reasons.push('Image-quality gate raised a warning.');
    }
  }

  return {
    entropyNats: Math.round(entropy * 1000) / 1000,
    normalizedEntropy: Math.round(normEnt * 1000) / 1000,
    top2Margin: Math.round(margin * 1000) / 1000,
    decisionStatus,
    reasons,
    calibrated: false,
  };
}
