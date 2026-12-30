export interface QualityAssessment {
  status: 'pass' | 'warning' | 'reject';
  overallScore: number;
  flags: string[];
  metrics: {
    width: number;
    height: number;
    meanLuminance: number;
    contrastStd: number;
    darkFraction: number;
    brightFraction: number;
    blurLaplacianVar: number;
    meanSaturation: number;
    mucosalColorRatio: number;
  };
}

export function assessImageQuality(img: HTMLImageElement): QualityAssessment {
  const width = img.naturalWidth || img.width;
  const height = img.naturalHeight || img.height;
  const S = 256;
  const canvas = document.createElement('canvas');
  canvas.width = S;
  canvas.height = S;
  const ctx = canvas.getContext('2d')!;
  ctx.drawImage(img, 0, 0, S, S);
  const data = ctx.getImageData(0, 0, S, S).data;
  const n = S * S;

  const gray = new Float32Array(n);
  let sumL = 0;
  let dark = 0;
  let bright = 0;
  let sumSat = 0;
  let validWarm = 0;
  let warm = 0;

  for (let i = 0; i < n; i++) {
    const r = data[i * 4];
    const g = data[i * 4 + 1];
    const b = data[i * 4 + 2];
    const l = 0.299 * r + 0.587 * g + 0.114 * b;
    gray[i] = l;
    sumL += l;
    if (l < 15) dark++;
    if (l > 245) bright++;

    const maxc = Math.max(r, g, b);
    const minc = Math.min(r, g, b);
    const sat = maxc > 1e-6 ? (maxc - minc) / (maxc + 1e-6) : 0;
    sumSat += sat;

    const maxf = maxc / 255;
    if (maxf > 0.12 && maxf < 0.98) {
      validWarm++;
      if (r >= g * 0.95 && r >= b * 1.05 && sat > 0.12) warm++;
    }
  }

  const meanL = sumL / n;
  let varL = 0;
  for (let i = 0; i < n; i++) {
    const d = gray[i] - meanL;
    varL += d * d;
  }
  const contrastStd = Math.sqrt(varL / n);
  const darkFrac = dark / n;
  const brightFrac = bright / n;
  const meanSat = sumSat / n;
  const mucosalRatio = validWarm > 0 ? warm / validWarm : 0;

  // Laplacian variance (3x3 finite-difference kernel)
  let lapSum = 0;
  let lapSqSum = 0;
  let lapCount = 0;
  for (let y = 1; y < S - 1; y++) {
    for (let x = 1; x < S - 1; x++) {
      const idx = y * S + x;
      const lap =
        gray[idx - S] + gray[idx + S] + gray[idx - 1] + gray[idx + 1] - 4 * gray[idx];
      lapSum += lap;
      lapSqSum += lap * lap;
      lapCount++;
    }
  }
  const lapMean = lapSum / lapCount;
  const blurVar = Math.max(0, lapSqSum / lapCount - lapMean * lapMean);

  const flags: string[] = [];
  let penalties = 0;
  let reject = false;

  if (Math.min(width, height) < 32) {
    flags.push(`Resolution too low (${width}×${height} px; minimum 32×32 px).`);
    reject = true;
    penalties += 60;
  } else if (Math.min(width, height) < 128) {
    flags.push(`Low resolution (${width}×${height} px); upsampling may reduce visual detail.`);
    penalties += 20;
  }

  if (contrastStd < 6) {
    flags.push('Image is nearly uniform or blank (extremely low contrast).');
    reject = true;
    penalties += 55;
  } else if (contrastStd < 18) {
    flags.push('Low contrast detected; subtle mucosal patterns may be obscured.');
    penalties += 18;
  }

  if (darkFrac > 0.9 || meanL < 18) {
    flags.push('Image is excessively dark or mostly black frame.');
    reject = true;
    penalties += 50;
  } else if (darkFrac > 0.65 || meanL < 45) {
    flags.push('Underexposed image (large dark region).');
    penalties += 16;
  }

  if (brightFrac > 0.85 || meanL > 235) {
    flags.push('Image is excessively bright / washed out.');
    reject = true;
    penalties += 50;
  } else if (brightFrac > 0.35 || meanL > 205) {
    flags.push('Overexposed highlights detected.');
    penalties += 14;
  }

  if (blurVar < 20) {
    flags.push('Severe blur or motion degradation detected.');
    penalties += 28;
  } else if (blurVar < 60) {
    flags.push('Moderate softness/blur detected.');
    penalties += 12;
  }

  if (meanSat < 0.06) {
    flags.push('Image appears grayscale/desaturated; possible non-endoscopy input.');
    penalties += 22;
  } else if (mucosalRatio < 0.12) {
    flags.push('Low warm mucosal color ratio; verify that the input is a valid GI endoscopy image.');
    penalties += 18;
  }

  const overallScore = Math.max(0, Math.min(100, Math.round((100 - penalties) * 10) / 10));
  const status: 'pass' | 'warning' | 'reject' =
    reject || overallScore < 35 ? 'reject' : flags.length > 0 || overallScore < 75 ? 'warning' : 'pass';

  return {
    status,
    overallScore,
    flags,
    metrics: {
      width,
      height,
      meanLuminance: Math.round(meanL * 10) / 10,
      contrastStd: Math.round(contrastStd * 10) / 10,
      darkFraction: Math.round(darkFrac * 1000) / 1000,
      brightFraction: Math.round(brightFrac * 1000) / 1000,
      blurLaplacianVar: Math.round(blurVar * 10) / 10,
      meanSaturation: Math.round(meanSat * 1000) / 1000,
      mucosalColorRatio: Math.round(mucosalRatio * 1000) / 1000,
    },
  };
}
