/**
 * Pitch-preserving WSOLA (Waveform Similarity Overlap-Add) speech time-stretcher.
 * Allows models whose backend ignores the `speed` parameter (such as Orpheus 3B
 * on mlx-audio) to honor exact per-persona Speaking Tempo settings (e.g. 0.80x
 * to 1.25x) without shifting vocal pitch or introducing metallic artifacts.
 */
export function timeStretchSpeechPcm(
  pcm: Float32Array,
  sampleRate: number,
  speed: number,
): Float32Array {
  const clampedSpeed = Math.min(1.5, Math.max(0.6, speed));
  if (Math.abs(clampedSpeed - 1.0) < 0.015 || pcm.length < 512) {
    return pcm;
  }

  // ~32ms window with exact 50% overlap (unity-gain raised cosine crossfade)
  const halfWin = Math.max(128, Math.round(sampleRate * 0.016));
  const winLen = halfWin * 2;
  if (pcm.length <= winLen + halfWin) {
    return pcm;
  }

  // +-12ms pitch-period search radius covers fundamental frequencies down to ~83 Hz
  const searchRadius = Math.max(64, Math.round(sampleRate * 0.012));
  const analysisHop = halfWin * clampedSpeed;

  const fadeIn = new Float32Array(halfWin);
  const fadeOut = new Float32Array(halfWin);
  for (let i = 0; i < halfWin; i += 1) {
    const w = 0.5 * (1 - Math.cos((Math.PI * i) / halfWin));
    fadeIn[i] = w;
    fadeOut[i] = 1 - w;
  }

  const maxStart = pcm.length - winLen;
  const approxFrames = Math.ceil(maxStart / analysisHop) + 2;
  const output = new Float32Array((approxFrames + 2) * halfWin);

  // Frame 0: preserve exact speech attack on first half, fade out second half
  for (let i = 0; i < halfWin; i += 1) {
    output[i] = pcm[i];
    output[halfWin + i] = pcm[halfWin + i] * fadeOut[i];
  }

  let prevBestIn = 0;
  let outPos = halfWin;
  let frameIdx = 1;
  const corrStep = sampleRate >= 20000 ? 2 : 1;

  while (true) {
    const nominalIn = Math.round(frameIdx * analysisHop);
    if (nominalIn >= maxStart) {
      break;
    }

    const refStart = Math.min(pcm.length - halfWin, prevBestIn + halfWin);
    const searchMin = Math.max(0, nominalIn - searchRadius);
    const searchMax = Math.min(maxStart, nominalIn + searchRadius);

    // Coarse-to-fine normalized cross-correlation against natural continuation `refStart`
    let bestIn = nominalIn;
    let bestScore = -Infinity;

    for (let cand = searchMin; cand <= searchMax; cand += 2) {
      let dot = 0;
      let energy = 1e-9;
      for (let j = 0; j < halfWin; j += corrStep) {
        const c = pcm[cand + j];
        dot += pcm[refStart + j] * c;
        energy += c * c;
      }
      const score = dot / Math.sqrt(energy);
      if (score > bestScore) {
        bestScore = score;
        bestIn = cand;
      }
    }

    // Fine 1-sample refinement around coarse winner
    const fineMin = Math.max(searchMin, bestIn - 2);
    const fineMax = Math.min(searchMax, bestIn + 2);
    for (let cand = fineMin; cand <= fineMax; cand += 1) {
      let dot = 0;
      let energy = 1e-9;
      for (let j = 0; j < halfWin; j += 1) {
        const c = pcm[cand + j];
        dot += pcm[refStart + j] * c;
        energy += c * c;
      }
      const score = dot / Math.sqrt(energy);
      if (score > bestScore) {
        bestScore = score;
        bestIn = cand;
      }
    }

    // Overlap-add first half and prime second half
    for (let j = 0; j < halfWin; j += 1) {
      output[outPos + j] += pcm[bestIn + j] * fadeIn[j];
      output[outPos + halfWin + j] = pcm[bestIn + halfWin + j] * fadeOut[j];
    }

    prevBestIn = bestIn;
    outPos += halfWin;
    frameIdx += 1;
  }

  // Append natural tail cleanly from the final phase-locked position
  const tailStart = Math.min(pcm.length, prevBestIn + halfWin);
  const remaining = Math.min(halfWin, pcm.length - tailStart);
  for (let j = 0; j < remaining; j += 1) {
    output[outPos + j] += pcm[tailStart + j] * fadeIn[j];
  }
  const finalLength = Math.min(output.length, outPos + remaining);
  return output.slice(0, Math.max(1, finalLength));
}

/**
 * Smoothly tightens unnaturally long internal silences (such as 0.8s to 2.0s dead pauses
 * that autoregressive neural TTS models can insert after periods) down to a natural
 * conversational breath (~0.20s to 0.22s), leaving normal short pauses (< maxPauseSec)
 * completely untouched with zero clicks.
 */
export function compressLongSpeechPauses(
  pcm: Float32Array,
  sampleRate: number,
  maxPauseSec = 0.22,
): Float32Array {
  const frameSamples = Math.max(80, Math.round(sampleRate * 0.01)); // 10ms frames
  const frameCount = Math.floor(pcm.length / frameSamples);
  if (frameCount < 30) {
    return pcm;
  }

  const rms = new Float32Array(frameCount);
  let peakRms = 0;
  for (let f = 0; f < frameCount; f += 1) {
    const base = f * frameSamples;
    let sumSq = 0;
    for (let i = 0; i < frameSamples; i += 1) {
      const s = pcm[base + i];
      sumSq += s * s;
    }
    const r = Math.sqrt(sumSq / frameSamples);
    rms[f] = r;
    if (r > peakRms) peakRms = r;
  }
  if (peakRms < 0.008) {
    return pcm;
  }

  // Adaptive quiet-floor threshold so soft breaths and room noise are detected reliably
  const sorted = Float32Array.from(rms).sort();
  const noiseFloor = sorted[Math.floor(frameCount * 0.12)] ?? 0;
  const silenceThreshold = Math.max(0.012, noiseFloor * 2.4, peakRms * 0.042);

  // Locate first and last voiced frames (only compress internal pauses between words/sentences)
  let firstVoiced = -1;
  let lastVoiced = -1;
  for (let f = 0; f < frameCount; f += 1) {
    if (rms[f] > silenceThreshold) {
      if (firstVoiced === -1) firstVoiced = f;
      lastVoiced = f;
    }
  }
  if (firstVoiced === -1 || lastVoiced <= firstVoiced) {
    return pcm;
  }

  const maxPauseFrames = Math.max(12, Math.round(maxPauseSec / 0.01));
  const keepLeadFrames = Math.floor(maxPauseFrames * 0.55);
  const keepTailFrames = Math.max(4, maxPauseFrames - keepLeadFrames);
  const xfadeSamples = Math.min(
    Math.round(sampleRate * 0.022),
    Math.floor(keepTailFrames * frameSamples * 0.8),
  );

  // Build list of sample slices to keep, cutting out excess middle silence
  const segments: Array<{ start: number; end: number }> = [];
  let segStart = 0;
  let f = firstVoiced;
  let compressedAny = false;

  while (f <= lastVoiced) {
    if (rms[f] <= silenceThreshold) {
      const runStart = f;
      while (f <= lastVoiced && rms[f] <= silenceThreshold) {
        f += 1;
      }
      const runLen = f - runStart;
      if (runLen > maxPauseFrames + 4) {
        const cutStart = (runStart + keepLeadFrames) * frameSamples;
        const cutEnd = (f - keepTailFrames) * frameSamples;
        if (cutEnd > cutStart + xfadeSamples * 2) {
          segments.push({ start: segStart, end: cutStart + xfadeSamples });
          segStart = cutEnd;
          compressedAny = true;
        }
      }
    } else {
      f += 1;
    }
  }

  if (!compressedAny) {
    return pcm;
  }

  segments.push({ start: segStart, end: pcm.length });

  // Calculate total output length accounting for crossfade overlaps between adjacent segments
  let totalLen = segments[0].end - segments[0].start;
  for (let s = 1; s < segments.length; s += 1) {
    totalLen += Math.max(0, segments[s].end - segments[s].start - xfadeSamples);
  }

  const out = new Float32Array(Math.max(1, totalLen));
  let writePos = 0;

  for (let s = 0; s < segments.length; s += 1) {
    const { start, end } = segments[s];
    const len = end - start;
    if (s === 0) {
      out.set(pcm.subarray(start, end), 0);
      writePos = len;
    } else {
      const overlap = Math.min(xfadeSamples, writePos, len);
      const blendBase = writePos - overlap;
      for (let i = 0; i < overlap; i += 1) {
        const w = 0.5 * (1 - Math.cos((Math.PI * i) / overlap));
        out[blendBase + i] = out[blendBase + i] * (1 - w) + pcm[start + i] * w;
      }
      const rem = len - overlap;
      if (rem > 0) {
        out.set(pcm.subarray(start + overlap, end), writePos);
        writePos += rem;
      }
    }
  }

  return out.subarray(0, Math.max(1, writePos));
}
