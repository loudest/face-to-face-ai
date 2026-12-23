import type { FaceLandmarker } from '@mediapipe/tasks-vision';
import type { IVisionPresenceProvider } from '../../core/interfaces';
import type {
  DeceptionCueLevel,
  DeceptionCueReading,
  DetectedUserEmotion,
  ModelLoadProgress,
  NormalizedBox,
  NormalizedPoint,
  VisualPresenceData,
  WebcamTrackingDebugBoxes,
} from '../../core/types';
import { importWithChunkRecovery } from '../../core/ChunkRecovery';

// Canonical MediaPipe Face Mesh contour landmark indices for each eye
const RIGHT_EYE_LANDMARKS = [
  33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
] as const;
const LEFT_EYE_LANDMARKS = [
  263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
] as const;

// Canonical MediaPipe Face Mesh outer and inner lip contour loops (ordered around the mouth)
const OUTER_LIP_LANDMARKS = [
  61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
] as const;
const INNER_LIP_LANDMARKS = [
  78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
] as const;

interface LandmarkLike {
  x: number;
  y: number;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function computePaddedBox(
  points: LandmarkLike[],
  padLeft: number,
  padRight: number,
  padTop: number,
  padBottom: number,
  minWidth = 0,
  minHeight = 0,
): NormalizedBox | null {
  if (points.length === 0) return null;
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const pt of points) {
    if (!Number.isFinite(pt.x) || !Number.isFinite(pt.y)) continue;
    if (pt.x < minX) minX = pt.x;
    if (pt.x > maxX) maxX = pt.x;
    if (pt.y < minY) minY = pt.y;
    if (pt.y > maxY) maxY = pt.y;
  }
  if (!Number.isFinite(minX) || !Number.isFinite(minY)) return null;

  const rawW = Math.max(0.001, maxX - minX);
  const rawH = Math.max(0.001, maxY - minY);
  let x1 = minX - rawW * padLeft;
  let x2 = maxX + rawW * padRight;
  let y1 = minY - rawH * padTop;
  let y2 = maxY + rawH * padBottom;

  if (x2 - x1 < minWidth) {
    const cx = (x1 + x2) * 0.5;
    x1 = cx - minWidth * 0.5;
    x2 = cx + minWidth * 0.5;
  }
  if (y2 - y1 < minHeight) {
    const cy = (y1 + y2) * 0.5;
    y1 = cy - minHeight * 0.5;
    y2 = cy + minHeight * 0.5;
  }

  const cx1 = clamp01(x1);
  const cy1 = clamp01(y1);
  const cx2 = clamp01(x2);
  const cy2 = clamp01(y2);
  return {
    x: cx1,
    y: cy1,
    width: Math.max(0.01, cx2 - cx1),
    height: Math.max(0.01, cy2 - cy1),
  };
}

/**
 * Extracts normalized head, eye (+ iris centers), and lip/mouth bounding boxes from MediaPipe
 * Face Landmarker points for the optional camera debug overlay (brown head box, small green
 * eye boxes, and yellow/orange lip and mouth tracking box).
 */
export function extractTrackingDebugBoxes(
  landmarks: readonly LandmarkLike[] | undefined | null,
): WebcamTrackingDebugBoxes | null {
  if (!landmarks || landmarks.length < 10) return null;

  const facePoints = landmarks.slice(0, Math.min(468, landmarks.length));
  // Expand upward for forehead/crown and slightly laterally/downward to frame the full head naturally
  const headBox = computePaddedBox(facePoints, 0.12, 0.12, 0.24, 0.08, 0.1, 0.12);
  if (!headBox) return null;

  const pickPoints = (indices: readonly number[]): LandmarkLike[] => {
    const out: LandmarkLike[] = [];
    for (const idx of indices) {
      const pt = landmarks[idx];
      if (pt) out.push(pt);
    }
    return out;
  };

  const rightEyePts = pickPoints(RIGHT_EYE_LANDMARKS);
  const leftEyePts = pickPoints(LEFT_EYE_LANDMARKS);
  if (landmarks[468]) rightEyePts.push(landmarks[468]);
  if (landmarks[473]) leftEyePts.push(landmarks[473]);

  const fallbackEyeW = Math.max(0.045, headBox.width * 0.22);
  const fallbackEyeH = Math.max(0.04, headBox.height * 0.14);

  const rightEyeBox =
    computePaddedBox(rightEyePts, 0.24, 0.24, 0.48, 0.48, 0.04, 0.036) ?? {
      x: clamp01(headBox.x + headBox.width * 0.22),
      y: clamp01(headBox.y + headBox.height * 0.36),
      width: fallbackEyeW,
      height: fallbackEyeH,
    };

  const leftEyeBox =
    computePaddedBox(leftEyePts, 0.24, 0.24, 0.48, 0.48, 0.04, 0.036) ?? {
      x: clamp01(headBox.x + headBox.width * 0.56),
      y: clamp01(headBox.y + headBox.height * 0.36),
      width: fallbackEyeW,
      height: fallbackEyeH,
    };

  const outerLipPts = pickPoints(OUTER_LIP_LANDMARKS);
  const innerLipPts = pickPoints(INNER_LIP_LANDMARKS);
  const mouthPts = [...outerLipPts, ...innerLipPts];
  const mouthBox =
    computePaddedBox(mouthPts, 0.16, 0.16, 0.26, 0.26, 0.055, 0.036) ?? {
      x: clamp01(headBox.x + headBox.width * 0.3),
      y: clamp01(headBox.y + headBox.height * 0.68),
      width: Math.max(0.055, headBox.width * 0.4),
      height: Math.max(0.036, headBox.height * 0.14),
    };

  const toNormalizedContour = (pts: LandmarkLike[]): NormalizedPoint[] | undefined =>
    pts.length >= 6
      ? pts.map((pt) => ({ x: clamp01(pt.x), y: clamp01(pt.y) }))
      : undefined;

  const lipOuterContour = toNormalizedContour(outerLipPts);
  const lipInnerContour = toNormalizedContour(innerLipPts);

  const rightIris: NormalizedPoint | undefined = landmarks[468]
    ? { x: clamp01(landmarks[468].x), y: clamp01(landmarks[468].y) }
    : undefined;
  const leftIris: NormalizedPoint | undefined = landmarks[473]
    ? { x: clamp01(landmarks[473].x), y: clamp01(landmarks[473].y) }
    : undefined;

  return {
    headBox,
    leftEyeBox,
    rightEyeBox,
    mouthBox,
    leftIris,
    rightIris,
    lipOuterContour,
    lipInnerContour,
  };
}

function lerpBox(prev: NormalizedBox, next: NormalizedBox, alpha: number): NormalizedBox {
  return {
    x: prev.x + (next.x - prev.x) * alpha,
    y: prev.y + (next.y - prev.y) * alpha,
    width: prev.width + (next.width - prev.width) * alpha,
    height: prev.height + (next.height - prev.height) * alpha,
  };
}

function lerpPoint(
  prev: NormalizedPoint | undefined,
  next: NormalizedPoint | undefined,
  alpha: number,
): NormalizedPoint | undefined {
  if (!next) return undefined;
  if (!prev) return next;
  return {
    x: prev.x + (next.x - prev.x) * alpha,
    y: prev.y + (next.y - prev.y) * alpha,
  };
}

function lerpPoints(
  prev: NormalizedPoint[] | undefined,
  next: NormalizedPoint[] | undefined,
  alpha: number,
): NormalizedPoint[] | undefined {
  if (!next || next.length === 0) return undefined;
  if (!prev || prev.length !== next.length) return next;
  return next.map((pt, idx) => ({
    x: prev[idx].x + (pt.x - prev[idx].x) * alpha,
    y: prev[idx].y + (pt.y - prev[idx].y) * alpha,
  }));
}

export interface FacialExpressionScores {
  smileScore: number;
  frownScore: number;
  browLiftScore: number;
  browFurrowScore: number;
  squintScore: number;
  surpriseScore: number;
  lipCompressionScore?: number;
  gazeAversionScore?: number;
  asymmetryScore?: number;
  noseSneerScore?: number;
  tensionScore?: number;
  blinkScore?: number;
  smirkScore?: number;
  browAsymmetryScore?: number;
  mouthPuckerScore?: number;
  cheekPuffScore?: number;
  jawOpenScore?: number;
}

export function extractFacialExpressionScores(
  categories?: ReadonlyArray<{ categoryName: string; score: number }>,
): FacialExpressionScores {
  if (!categories || categories.length === 0) {
    return {
      smileScore: 0,
      frownScore: 0,
      browLiftScore: 0,
      browFurrowScore: 0,
      squintScore: 0,
      surpriseScore: 0,
      lipCompressionScore: 0,
      gazeAversionScore: 0,
      asymmetryScore: 0,
      noseSneerScore: 0,
      tensionScore: 0,
      blinkScore: 0,
      smirkScore: 0,
      browAsymmetryScore: 0,
      mouthPuckerScore: 0,
      cheekPuffScore: 0,
      jawOpenScore: 0,
    };
  }
  const map = new Map<string, number>();
  for (const cat of categories) {
    map.set(cat.categoryName, cat.score);
  }
  const get = (name: string) => map.get(name) ?? 0;

  const mouthSmileLeft = get('mouthSmileLeft');
  const mouthSmileRight = get('mouthSmileRight');
  const mouthSmile = (mouthSmileLeft + mouthSmileRight) * 0.5;
  const cheekSquint = (get('cheekSquintLeft') + get('cheekSquintRight')) * 0.5;
  const eyeSquint = (get('eyeSquintLeft') + get('eyeSquintRight')) * 0.5;
  const mouthFrownLeft = get('mouthFrownLeft');
  const mouthFrownRight = get('mouthFrownRight');
  const mouthFrown = (mouthFrownLeft + mouthFrownRight) * 0.5;
  const mouthPress = (get('mouthPressLeft') + get('mouthPressRight')) * 0.5;
  const mouthRoll = (get('mouthRollLower') + get('mouthRollUpper')) * 0.5;
  const mouthShrug = (get('mouthShrugLower') + get('mouthShrugUpper')) * 0.5;
  const mouthStretch = (get('mouthStretchLeft') + get('mouthStretchRight')) * 0.5;
  const mouthClose = get('mouthClose');
  const mouthLateral = Math.max(get('mouthLeft'), get('mouthRight'));
  const browDownLeft = get('browDownLeft');
  const browDownRight = get('browDownRight');
  const browDown = (browDownLeft + browDownRight) * 0.5;
  const browInnerUp = get('browInnerUp');
  const browOuterUpLeft = get('browOuterUpLeft');
  const browOuterUpRight = get('browOuterUpRight');
  const browOuterUp = (browOuterUpLeft + browOuterUpRight) * 0.5;
  const eyeWide = (get('eyeWideLeft') + get('eyeWideRight')) * 0.5;
  const eyeBlink = (get('eyeBlinkLeft') + get('eyeBlinkRight')) * 0.5;
  const jawOpen = get('jawOpen');
  const noseSneer = (get('noseSneerLeft') + get('noseSneerRight')) * 0.5;
  const mouthPucker = get('mouthPucker');
  const cheekPuff = get('cheekPuff');

  // Eye gaze deviation derived from ARKit eyeLook* blendshapes (both horizontal and vertical)
  const lookLeft = (get('eyeLookOutLeft') + get('eyeLookInRight')) * 0.5;
  const lookRight = (get('eyeLookOutRight') + get('eyeLookInLeft')) * 0.5;
  const lookUp = (get('eyeLookUpLeft') + get('eyeLookUpRight')) * 0.5;
  const lookDown = (get('eyeLookDownLeft') + get('eyeLookDownRight')) * 0.5;
  const gazeAversionScore = clamp01(Math.max(lookLeft, lookRight, lookUp * 0.92, lookDown * 0.92));

  // Unilateral smirk and eyebrow asymmetry
  const smileAsym = Math.abs(mouthSmileLeft - mouthSmileRight);
  const frownAsym = Math.abs(mouthFrownLeft - mouthFrownRight);
  const browOuterAsym = Math.abs(browOuterUpLeft - browOuterUpRight);
  const browDownAsym = Math.abs(browDownLeft - browDownRight);
  const smirkScore = clamp01(smileAsym * 1.35 + (mouthSmile > 0.08 ? mouthLateral * 0.25 : 0));
  const browAsymmetryScore = clamp01(Math.max(browOuterAsym, browDownAsym) * 1.35);
  const asymmetryScore = clamp01(
    Math.max(smirkScore, browAsymmetryScore, frownAsym * 1.2, mouthLateral * 0.75),
  );

  const smileScore = clamp01(mouthSmile + cheekSquint * 0.22);
  const frownScore = clamp01(mouthFrown + mouthPress * 0.22 + browDown * 0.14);
  const browLiftScore = clamp01(Math.max(browInnerUp, browOuterUp));
  const browFurrowScore = clamp01(browDown);
  const squintScore = clamp01(Math.max(eyeSquint, cheekSquint * 0.9));
  const surpriseScore = clamp01(browInnerUp * 0.42 + eyeWide * 0.4 + jawOpen * 0.18);
  const lipCompressionScore = clamp01(mouthPress * 0.58 + mouthRoll * 0.52 + mouthShrug * 0.24);
  const noseSneerScore = clamp01(noseSneer);
  const tensionScore = clamp01(
    lipCompressionScore * 0.45 + mouthStretch * 0.3 + browFurrowScore * 0.35 + mouthClose * 0.15,
  );

  return {
    smileScore,
    frownScore,
    browLiftScore,
    browFurrowScore,
    squintScore,
    surpriseScore,
    lipCompressionScore,
    gazeAversionScore,
    asymmetryScore,
    noseSneerScore,
    tensionScore,
    blinkScore: clamp01(eyeBlink),
    smirkScore,
    browAsymmetryScore,
    mouthPuckerScore: clamp01(mouthPucker),
    cheekPuffScore: clamp01(cheekPuff),
    jawOpenScore: clamp01(jawOpen),
  };
}

export function classifyUserFacialEmotion(
  scores: FacialExpressionScores,
): DetectedUserEmotion {
  const {
    smileScore,
    frownScore,
    browLiftScore,
    browFurrowScore,
    squintScore,
    surpriseScore,
    lipCompressionScore = 0,
    noseSneerScore = 0,
    tensionScore = 0,
    smirkScore = 0,
    browAsymmetryScore = 0,
  } = scores;

  if (noseSneerScore >= 0.36 && smileScore < 0.28) {
    return 'disgusted';
  }
  if (
    browFurrowScore >= 0.44 &&
    (lipCompressionScore >= 0.34 || noseSneerScore >= 0.24 || tensionScore >= 0.52) &&
    smileScore < 0.2
  ) {
    return 'angry';
  }
  if (smileScore >= 0.46 && squintScore >= 0.26 && smirkScore < 0.42) {
    return 'amused';
  }
  if (
    (browAsymmetryScore >= 0.32 && smileScore < 0.36) ||
    (smirkScore >= 0.34 && smileScore < 0.42)
  ) {
    return 'skeptical';
  }
  if (smileScore >= 0.24 && smileScore >= frownScore + 0.08) {
    return 'happy';
  }
  if (surpriseScore >= 0.34 && browLiftScore >= 0.28 && smileScore < 0.35) {
    return 'surprised';
  }
  if (lipCompressionScore >= 0.38 && tensionScore >= 0.34 && smileScore < 0.2) {
    return 'stressed';
  }
  if (frownScore >= 0.26 && browLiftScore >= 0.3 && browFurrowScore < 0.22 && smileScore < 0.16) {
    return 'sad';
  }
  if (frownScore >= 0.24 && (browFurrowScore >= 0.22 || frownScore >= 0.36)) {
    return 'frowning';
  }
  if (
    frownScore >= 0.19 ||
    (browFurrowScore >= 0.32 && smileScore < 0.16)
  ) {
    return 'concerned';
  }
  if (browFurrowScore >= 0.2 && squintScore >= 0.2 && smileScore < 0.16) {
    return 'focused';
  }
  return 'neutral';
}

/**
 * Estimates a normalized confidence [0.45, 0.99] for the classified facial emotion
 * based on the strength of its primary supporting blendshapes.
 */
export function estimateEmotionConfidence(
  emotion: DetectedUserEmotion,
  scores: FacialExpressionScores,
): number {
  const {
    smileScore,
    frownScore,
    browLiftScore,
    browFurrowScore,
    squintScore,
    surpriseScore,
    lipCompressionScore = 0,
    noseSneerScore = 0,
    tensionScore = 0,
    smirkScore = 0,
    browAsymmetryScore = 0,
  } = scores;

  let signal = 0.5;
  switch (emotion) {
    case 'amused':
      signal = Math.min(1, smileScore * 0.65 + squintScore * 0.55);
      break;
    case 'happy':
      signal = Math.min(1, smileScore * 1.15);
      break;
    case 'surprised':
      signal = Math.min(1, surpriseScore * 0.75 + browLiftScore * 0.45);
      break;
    case 'disgusted':
      signal = Math.min(1, noseSneerScore * 1.35);
      break;
    case 'angry':
      signal = Math.min(1, browFurrowScore * 0.65 + Math.max(lipCompressionScore, tensionScore) * 0.6);
      break;
    case 'skeptical':
      signal = Math.min(1, Math.max(browAsymmetryScore, smirkScore) * 1.25);
      break;
    case 'stressed':
      signal = Math.min(1, lipCompressionScore * 0.7 + tensionScore * 0.6);
      break;
    case 'sad':
      signal = Math.min(1, frownScore * 0.7 + browLiftScore * 0.55);
      break;
    case 'frowning':
      signal = Math.min(1, frownScore * 0.8 + browFurrowScore * 0.45);
      break;
    case 'concerned':
      signal = Math.min(1, Math.max(frownScore, browFurrowScore) * 1.1);
      break;
    case 'focused':
      signal = Math.min(1, browFurrowScore * 0.65 + squintScore * 0.6);
      break;
    case 'neutral': {
      const peakOther = Math.max(
        smileScore,
        frownScore,
        surpriseScore,
        noseSneerScore,
        lipCompressionScore,
        smirkScore,
        browAsymmetryScore,
      );
      signal = clamp01(1 - peakOther * 1.6);
      break;
    }
  }
  return Math.round((0.45 + clamp01(signal) * 0.54) * 100) / 100;
}

/**
 * Extracts ranked human-readable facial expressions and micro-expressions from
 * MediaPipe ARKit blendshape scores and behavioral telemetry.
 */
export function extractActiveFacialExpressions(
  scores: FacialExpressionScores,
  options?: { blinkRatePerMin?: number; headYaw?: number },
): string[] {
  const {
    smileScore,
    frownScore,
    browLiftScore,
    browFurrowScore,
    squintScore,
    surpriseScore,
    lipCompressionScore = 0,
    gazeAversionScore = 0,
    noseSneerScore = 0,
    smirkScore = 0,
    browAsymmetryScore = 0,
    mouthPuckerScore = 0,
    cheekPuffScore = 0,
    jawOpenScore = 0,
  } = scores;
  const blinkRatePerMin = options?.blinkRatePerMin ?? 0;
  const absYaw = Math.abs(options?.headYaw ?? 0);

  const candidates: Array<{ label: string; strength: number }> = [];

  if (smileScore >= 0.38 && squintScore >= 0.24 && smirkScore < 0.34) {
    candidates.push({ label: 'Genuine Smile', strength: smileScore + squintScore * 0.4 });
  } else if (smileScore >= 0.24 && smirkScore < 0.34) {
    candidates.push({
      label: squintScore < 0.14 ? 'Polite Smile' : 'Smile',
      strength: smileScore,
    });
  }
  if (smirkScore >= 0.28) {
    candidates.push({ label: 'Asymmetric Smirk', strength: smirkScore + 0.12 });
  }
  if (browAsymmetryScore >= 0.28) {
    candidates.push({ label: 'Raised Eyebrow', strength: browAsymmetryScore + 0.1 });
  }
  if (surpriseScore >= 0.32) {
    candidates.push({ label: 'Wide Eyes', strength: surpriseScore + 0.08 });
  }
  if (jawOpenScore >= 0.38) {
    candidates.push({ label: 'Jaw Drop', strength: jawOpenScore });
  }
  if (noseSneerScore >= 0.3) {
    candidates.push({ label: 'Nose Wrinkle', strength: noseSneerScore + 0.1 });
  }
  if (lipCompressionScore >= 0.3) {
    candidates.push({ label: 'Lip Press', strength: lipCompressionScore + 0.06 });
  }
  if (mouthPuckerScore >= 0.35) {
    candidates.push({ label: 'Lip Pucker', strength: mouthPuckerScore });
  }
  if (cheekPuffScore >= 0.35) {
    candidates.push({ label: 'Puffed Cheeks', strength: cheekPuffScore });
  }
  if (frownScore >= 0.26) {
    candidates.push({ label: 'Frown', strength: frownScore });
  }
  if (browFurrowScore >= 0.28) {
    candidates.push({ label: 'Brow Furrow', strength: browFurrowScore });
  }
  if (browLiftScore >= 0.3 && browAsymmetryScore < 0.28) {
    candidates.push({ label: 'Brow Lift', strength: browLiftScore });
  }
  if (squintScore >= 0.3 && smileScore < 0.35) {
    candidates.push({ label: 'Eye Squint', strength: squintScore });
  }
  if (gazeAversionScore >= 0.36 || absYaw >= 0.34) {
    candidates.push({
      label: 'Gaze Aversion',
      strength: Math.max(gazeAversionScore, absYaw),
    });
  }
  if (blinkRatePerMin >= 28) {
    candidates.push({
      label: 'Rapid Blinking',
      strength: clamp01((blinkRatePerMin - 20) / 24),
    });
  }

  candidates.sort((a, b) => b.strength - a.strength);
  const top = candidates.slice(0, 4).map((item) => item.label);
  if (top.length > 0) {
    return top;
  }
  return gazeAversionScore >= 0.26 || absYaw >= 0.28 ? ['Looking Away'] : ['Eye Contact'];
}

export interface DeceptionCueOptions {
  blinkRatePerMin?: number;
  baselineBlinkRate?: number;
  headYaw?: number;
  headPitch?: number;
  calibrated?: boolean;
}

/**
 * Computes an experimental, on-device behavioral deception/stress micro-cue reading
 * by combining multiple facial cues (gaze aversion, lip compression/roll, blink-rate spike,
 * asymmetric smirk/duping delight, masked smile, micro-tension, and nose sneer).
 *
 * This is a local interactive behavioral-cue heuristic, not a scientific or clinical polygraph.
 */
export function evaluateDeceptionCues(
  scores: FacialExpressionScores,
  options?: DeceptionCueOptions,
): DeceptionCueReading {
  const {
    smileScore,
    squintScore,
    lipCompressionScore = 0,
    gazeAversionScore = 0,
    asymmetryScore = 0,
    noseSneerScore = 0,
    tensionScore = 0,
    smirkScore = 0,
  } = scores;

  const blinkRatePerMin = Math.max(0, Math.round(options?.blinkRatePerMin ?? 16));
  const baselineBlinkRate = Math.max(8, Math.min(24, options?.baselineBlinkRate ?? 16));
  const absYaw = Math.abs(options?.headYaw ?? 0);
  const absPitch = Math.abs(options?.headPitch ?? 0);
  const calibrated = options?.calibrated ?? true;

  // Individual normalized cue strengths in [0, 1]
  const gazeCue = clamp01(
    Math.max(
      (gazeAversionScore - 0.22) * 1.45,
      (absYaw - 0.26) * 1.35,
      (absPitch - 0.28) * 1.1,
    ),
  );
  const lipCue = clamp01((lipCompressionScore - 0.2) * 1.5);
  const blinkDelta = Math.max(0, blinkRatePerMin - Math.max(20, baselineBlinkRate + 6));
  const blinkCue = clamp01(blinkDelta / 18);
  const asymCue = clamp01(
    Math.max((smirkScore - 0.22) * 1.45, (asymmetryScore - 0.26) * 1.25),
  );
  const forcedSmileCue =
    smileScore >= 0.26 && squintScore < 0.1
      ? clamp01((smileScore - 0.2) * 0.9 + lipCompressionScore * 0.5)
      : 0;
  const tensionCue = clamp01(Math.max((tensionScore - 0.24) * 1.35, forcedSmileCue));
  const contemptCue = clamp01((noseSneerScore - 0.24) * 1.35);

  const signalEntries: Array<{ label: string; strength: number }> = [];
  if (gazeCue >= 0.28) {
    signalEntries.push({ label: 'Gaze Aversion', strength: gazeCue });
  }
  if (lipCue >= 0.28) {
    signalEntries.push({ label: 'Lip Press', strength: lipCue });
  }
  if (blinkCue >= 0.28) {
    signalEntries.push({ label: 'Blink Spike', strength: blinkCue });
  }
  if (asymCue >= 0.28) {
    signalEntries.push({
      label: smirkScore >= 0.24 ? 'Asymmetric Smirk' : 'Facial Asymmetry',
      strength: asymCue,
    });
  }
  if (forcedSmileCue >= 0.3) {
    signalEntries.push({ label: 'Masked Smile', strength: forcedSmileCue });
  } else if (tensionCue >= 0.32) {
    signalEntries.push({ label: 'Micro-Tension', strength: tensionCue });
  }
  if (contemptCue >= 0.32) {
    signalEntries.push({ label: 'Nose Sneer', strength: contemptCue });
  }

  signalEntries.sort((a, b) => b.strength - a.strength);
  const signals = signalEntries.slice(0, 4).map((entry) => entry.label);

  const weighted =
    gazeCue * 0.27 +
    lipCue * 0.25 +
    blinkCue * 0.2 +
    asymCue * 0.22 +
    tensionCue * 0.18 +
    contemptCue * 0.14;

  // Multi-cue synergy ensures isolated innocent movements stay calm while
  // concurrent micro-cues push clearly into Guarded / Lie Cues.
  const multiCueSynergy =
    signals.length >= 3 ? 0.18 : signals.length === 2 ? 0.09 : 0;

  // Genuine Duchenne smile with steady eye contact discounts residual noise
  const genuineCalmDiscount =
    smileScore >= 0.4 && squintScore >= 0.24 && gazeCue < 0.2 && lipCue < 0.2 ? 0.18 : 0;

  const score = Math.round(clamp01(weighted + multiCueSynergy - genuineCalmDiscount) * 100);
  let level: DeceptionCueLevel = 'low';
  let label: DeceptionCueReading['label'] = 'Steady';
  if (score >= 62) {
    level = 'high';
    label = 'Lie Cues';
  } else if (score >= 34) {
    level = 'elevated';
    label = 'Guarded';
  }

  return {
    score,
    level,
    label,
    signals,
    blinkRatePerMin,
    calibrated,
  };
}

const FACE_LANDMARKER_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
const FACE_LANDMARKER_MODEL_SHA256 =
  '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff';
const MEDIAPIPE_CACHE_NAME = 'face-to-face-mediapipe-models-v1';

async function verifySha256Hex(bytes: Uint8Array, expectedHex: string): Promise<boolean> {
  if (typeof crypto === 'undefined' || !crypto.subtle) {
    return false;
  }
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  const digest = await crypto.subtle.digest('SHA-256', copy.buffer);
  const actualHex = Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
  return actualHex === expectedHex;
}

/**
 * Strictly local webcam face presence tracker built on @mediapipe/tasks-vision.
 * Extracts normalized user head position + smile score at ~14 FPS to drive subtle
 * avatar eye contact and warm expression mirroring without ever transmitting frames.
 */
export class MediaPipePresenceProvider implements IVisionPresenceProvider {
  private landmarker: FaceLandmarker | null = null;
  private landmarkerMode: 'VIDEO' | 'IMAGE' = 'VIDEO';
  private landmarkerDelegate: 'GPU' | 'CPU' = 'GPU';
  private isRecoveringLandmarker = false;
  private stream: MediaStream | null = null;
  private videoEl: HTMLVideoElement | null = null;
  private captureCanvas: HTMLCanvasElement | null = null;
  private captureCtx: CanvasRenderingContext2D | null = null;
  private rafId: number | null = null;
  private lastInferMs = 0;
  private lastTimestampMs = 0;
  private lastVideoTime = -1;
  private consecutiveInferErrors = 0;
  private lastDebugNote: string | null = null;
  private _isRunning = false;

  // Exponential smoothing state
  private smoothX = 0;
  private smoothY = 0;
  private smoothEyeX = 0;
  private smoothEyeY = 0;
  private smoothYaw = 0;
  private smoothPitch = 0;
  private smoothSmile = 0;
  private smoothFrown = 0;
  private smoothBrowLift = 0;
  private smoothBrowFurrow = 0;
  private smoothSquint = 0;
  private smoothSurprise = 0;
  private smoothLipCompression = 0;
  private smoothGazeAversion = 0;
  private smoothAsymmetry = 0;
  private smoothNoseSneer = 0;
  private smoothTension = 0;
  private smoothSmirk = 0;
  private smoothBrowAsymmetry = 0;
  private smoothMouthPucker = 0;
  private smoothCheekPuff = 0;
  private smoothJawOpen = 0;
  private smoothDeceptionScore = 0;
  private smoothDebugBoxes: WebcamTrackingDebugBoxes | null = null;

  // Rolling on-device blink-rate & behavioral baseline tracker
  private isEyeClosed = false;
  private lastBlinkRecordedMs = 0;
  private blinkTimestamps: number[] = [];
  private trackingStartedAtMs = 0;
  private baselineBlinkRate = 16;

  public get isRunning(): boolean {
    return this._isRunning;
  }

  private async loadModelBytes(
    onProgress?: (progress: ModelLoadProgress) => void,
  ): Promise<Uint8Array> {
    if (typeof caches !== 'undefined') {
      try {
        const cache = await caches.open(MEDIAPIPE_CACHE_NAME);
        const cached = await cache.match(FACE_LANDMARKER_MODEL_URL);
        if (cached) {
          const cachedBytes = new Uint8Array(await cached.arrayBuffer());
          if (await verifySha256Hex(cachedBytes, FACE_LANDMARKER_MODEL_SHA256)) {
            onProgress?.({
              modelKey: 'vision',
              label: 'MediaPipe Face Landmarker',
              modelId: 'face_landmarker.task',
              status: 'initializing',
              progress: 0.75,
              message: 'Loaded verified face_landmarker.task from local cache',
              cached: true,
              device: 'wasm',
            });
            return cachedBytes;
          }
          // Evict corrupted or tampered cache entry and re-fetch cleanly
          await cache.delete(FACE_LANDMARKER_MODEL_URL);
        }
      } catch {
        // Proceed with network fetch
      }
    }

    onProgress?.({
      modelKey: 'vision',
      label: 'MediaPipe Face Landmarker',
      modelId: 'face_landmarker.task',
      status: 'downloading',
      progress: 0.35,
      message: 'Downloading local face_landmarker.task (~3.7 MB)...',
      device: 'wasm',
    });

    const resp = await fetch(FACE_LANDMARKER_MODEL_URL, { mode: 'cors' });
    if (!resp.ok) {
      throw new Error(`Failed to fetch Face Landmarker model (${resp.status})`);
    }

    const fetchedBytes = new Uint8Array(await resp.clone().arrayBuffer());
    if (!(await verifySha256Hex(fetchedBytes, FACE_LANDMARKER_MODEL_SHA256))) {
      throw new Error('Integrity check failed for face_landmarker.task (SHA-256 mismatch).');
    }

    if (typeof caches !== 'undefined') {
      try {
        const cache = await caches.open(MEDIAPIPE_CACHE_NAME);
        await cache.put(FACE_LANDMARKER_MODEL_URL, resp);
      } catch {
        // Cache write is optional
      }
    }

    return fetchedBytes;
  }

  private async createLandmarkerWithDelegate(
    delegate: 'GPU' | 'CPU',
    runningMode: 'VIDEO' | 'IMAGE',
    onProgress?: (progress: ModelLoadProgress) => void,
  ): Promise<FaceLandmarker> {
    const { FilesetResolver, FaceLandmarker: FaceLandmarkerClass } =
      await importWithChunkRecovery(() => import('@mediapipe/tasks-vision'));
    const vision = await FilesetResolver.forVisionTasks('/mediapipe/wasm');
    const modelBytes = await this.loadModelBytes(onProgress);
    const glCanvas =
      typeof document !== 'undefined' ? document.createElement('canvas') : undefined;

    return FaceLandmarkerClass.createFromOptions(vision, {
      baseOptions: {
        // Pass a fresh Uint8Array copy so delegate retries never see a detached buffer
        modelAssetBuffer: new Uint8Array(modelBytes),
        delegate,
      },
      ...(glCanvas ? { canvas: glCanvas } : {}),
      runningMode,
      numFaces: 1,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
      minFaceDetectionConfidence: 0.25,
      minFacePresenceConfidence: 0.25,
      minTrackingConfidence: 0.25,
    });
  }

  private async ensureLandmarker(
    onProgress?: (progress: ModelLoadProgress) => void,
  ): Promise<FaceLandmarker> {
    if (this.landmarker) return this.landmarker;

    onProgress?.({
      modelKey: 'vision',
      label: 'MediaPipe Face Landmarker',
      modelId: 'face_landmarker.task',
      status: 'initializing',
      progress: 0.15,
      message: 'Loading local MediaPipe WASM runtime...',
      device: 'wasm',
    });

    try {
      this.landmarker = await this.createLandmarkerWithDelegate('GPU', 'VIDEO', onProgress);
      this.landmarkerDelegate = 'GPU';
      this.landmarkerMode = 'VIDEO';
    } catch (gpuErr) {
      console.warn('[MediaPipePresence] GPU delegate unavailable, falling back to CPU:', gpuErr);
      this.landmarker = await this.createLandmarkerWithDelegate('CPU', 'VIDEO', onProgress);
      this.landmarkerDelegate = 'CPU';
      this.landmarkerMode = 'VIDEO';
    }

    return this.landmarker;
  }

  private captureVideoFrame(video: HTMLVideoElement): HTMLCanvasElement | HTMLVideoElement {
    if (typeof document === 'undefined') return video;
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (vw <= 0 || vh <= 0) return video;

    if (!this.captureCanvas) {
      this.captureCanvas = document.createElement('canvas');
      this.captureCtx = this.captureCanvas.getContext('2d', { willReadFrequently: false });
    }
    if (!this.captureCtx) return video;

    if (this.captureCanvas.width !== vw || this.captureCanvas.height !== vh) {
      this.captureCanvas.width = vw;
      this.captureCanvas.height = vh;
    }
    this.captureCtx.drawImage(video, 0, 0, vw, vh);
    return this.captureCanvas;
  }

  public async start(
    videoElement: HTMLVideoElement,
    onPresence: (data: VisualPresenceData) => void,
    onProgress?: (progress: ModelLoadProgress) => void,
  ): Promise<void> {
    this.stop();

    try {
      const landmarker = await this.ensureLandmarker(onProgress);

      this.stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          frameRate: { ideal: 15, max: 30 },
          facingMode: 'user',
        },
        audio: false,
      });

      this.videoEl = videoElement;
      videoElement.srcObject = this.stream;
      videoElement.muted = true;
      videoElement.playsInline = true;
      await videoElement.play();

      this._isRunning = true;
      this.lastInferMs = 0;
      this.lastVideoTime = -1;
      this.consecutiveInferErrors = 0;
      this.lastDebugNote = null;
      this.isEyeClosed = false;
      this.lastBlinkRecordedMs = 0;
      this.blinkTimestamps = [];
      this.trackingStartedAtMs = performance.now();
      this.baselineBlinkRate = 16;
      this.smoothDeceptionScore = 0;

      onProgress?.({
        modelKey: 'vision',
        label: 'MediaPipe Face Landmarker',
        modelId: 'face_landmarker.task',
        status: 'ready',
        progress: 1,
        message: 'Local webcam eye-contact active (frames stay on device)',
        device: 'wasm',
      });

      const minIntervalMs = 66; // ~15 FPS keeps 3D avatar render loop smoothly at 60 FPS

      let activeLandmarker = landmarker;

      const loop = (nowMs: number) => {
        if (!this._isRunning || !this.videoEl) {
          this.rafId = null;
          return;
        }

        const video = this.videoEl;
        const elapsedSinceLast = nowMs - this.lastInferMs;
        const hasNewFrame =
          video.currentTime !== this.lastVideoTime || elapsedSinceLast >= 180;

        if (
          !this.isRecoveringLandmarker &&
          elapsedSinceLast >= minIntervalMs &&
          hasNewFrame &&
          video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
          video.videoWidth > 0 &&
          video.videoHeight > 0
        ) {
          this.lastInferMs = nowMs;
          this.lastVideoTime = video.currentTime;
          const monotonicTs = Math.max(
            this.lastTimestampMs + 1,
            Math.floor(performance.now()),
          );
          this.lastTimestampMs = monotonicTs;

          try {
            const frameSource = this.captureVideoFrame(video);
            const result =
              this.landmarkerMode === 'VIDEO'
                ? activeLandmarker.detectForVideo(frameSource, monotonicTs)
                : activeLandmarker.detect(frameSource);
            this.consecutiveInferErrors = 0;
            this.lastDebugNote = null;
            const presence = this.extractPresence(result, monotonicTs);
            onPresence(presence);
          } catch (inferErr) {
            this.consecutiveInferErrors += 1;
            const errMsg = (inferErr instanceof Error ? inferErr.message : String(inferErr)).slice(
              0,
              160,
            );
            this.lastDebugNote = errMsg;
            if (this.consecutiveInferErrors === 1 || this.consecutiveInferErrors % 30 === 0) {
              console.warn('[MediaPipePresence] Frame inference error:', errMsg);
            }
            // Self-heal: first switch VIDEO -> IMAGE mode, then GPU -> CPU delegate if needed
            if (this.consecutiveInferErrors === 2 && this.landmarkerMode === 'VIDEO') {
              this.isRecoveringLandmarker = true;
              void activeLandmarker
                .setOptions({ runningMode: 'IMAGE' })
                .then(() => {
                  this.landmarkerMode = 'IMAGE';
                })
                .catch((optErr) => {
                  console.warn('[MediaPipePresence] Failed switching to IMAGE mode:', optErr);
                })
                .finally(() => {
                  this.isRecoveringLandmarker = false;
                });
            } else if (this.consecutiveInferErrors === 4 && this.landmarkerDelegate === 'GPU') {
              this.isRecoveringLandmarker = true;
              void this.createLandmarkerWithDelegate('CPU', 'IMAGE')
                .then((cpuLandmarker) => {
                  try {
                    activeLandmarker.close();
                  } catch {
                    // Ignore close error on failed GPU landmarker
                  }
                  this.landmarker = cpuLandmarker;
                  activeLandmarker = cpuLandmarker;
                  this.landmarkerDelegate = 'CPU';
                  this.landmarkerMode = 'IMAGE';
                  this.consecutiveInferErrors = 0;
                })
                .catch((cpuErr) => {
                  console.warn('[MediaPipePresence] CPU fallback failed:', cpuErr);
                })
                .finally(() => {
                  this.isRecoveringLandmarker = false;
                });
            }
            onPresence({
              faceDetected: false,
              headX: this.smoothX,
              headY: this.smoothY,
              eyeX: this.smoothEyeX,
              eyeY: this.smoothEyeY,
              headYaw: this.smoothYaw,
              headPitch: this.smoothPitch,
              smileScore: this.smoothSmile,
              frownScore: this.smoothFrown,
              browLiftScore: this.smoothBrowLift,
              browFurrowScore: this.smoothBrowFurrow,
              squintScore: this.smoothSquint,
              surpriseScore: this.smoothSurprise,
              lipCompressionScore: this.smoothLipCompression,
              gazeAversionScore: this.smoothGazeAversion,
              asymmetryScore: this.smoothAsymmetry,
              noseSneerScore: this.smoothNoseSneer,
              tensionScore: this.smoothTension,
              smirkScore: this.smoothSmirk,
              browAsymmetryScore: this.smoothBrowAsymmetry,
              mouthPuckerScore: this.smoothMouthPucker,
              cheekPuffScore: this.smoothCheekPuff,
              jawOpenScore: this.smoothJawOpen,
              blinkRatePerMin: 0,
              emotionConfidence: 0,
              activeExpressions: [],
              detectedEmotion: 'neutral',
              deceptionCues: null,
              debugBoxes: null,
              debugNote: this.lastDebugNote,
              timestamp: monotonicTs,
            });
          }
        }

        this.rafId = requestAnimationFrame(loop);
      };

      this.rafId = requestAnimationFrame(loop);
    } catch (err) {
      this.stop();
      const message = err instanceof Error ? err.message : String(err);
      onProgress?.({
        modelKey: 'vision',
        label: 'MediaPipe Face Landmarker',
        modelId: 'face_landmarker.task',
        status: 'error',
        progress: 0,
        message,
        error: message,
        device: 'wasm',
      });
      throw err;
    }
  }

  private extractPresence(
    result: ReturnType<FaceLandmarker['detectForVideo']>,
    timestamp: number,
  ): VisualPresenceData {
    const landmarks = result.faceLandmarks?.[0];
    if (!landmarks || landmarks.length < 10) {
      // Gently decay toward neutral center when face leaves frame
      this.smoothX *= 0.9;
      this.smoothY *= 0.9;
      this.smoothEyeX *= 0.88;
      this.smoothEyeY *= 0.88;
      this.smoothYaw *= 0.9;
      this.smoothPitch *= 0.9;
      this.smoothSmile *= 0.85;
      this.smoothFrown *= 0.85;
      this.smoothBrowLift *= 0.85;
      this.smoothBrowFurrow *= 0.85;
      this.smoothSquint *= 0.85;
      this.smoothSurprise *= 0.85;
      this.smoothLipCompression *= 0.85;
      this.smoothGazeAversion *= 0.85;
      this.smoothAsymmetry *= 0.85;
      this.smoothNoseSneer *= 0.85;
      this.smoothTension *= 0.85;
      this.smoothSmirk *= 0.85;
      this.smoothBrowAsymmetry *= 0.85;
      this.smoothMouthPucker *= 0.85;
      this.smoothCheekPuff *= 0.85;
      this.smoothJawOpen *= 0.85;
      this.smoothDeceptionScore *= 0.82;
      this.isEyeClosed = false;
      this.smoothDebugBoxes = null;
      return {
        faceDetected: false,
        headX: this.smoothX,
        headY: this.smoothY,
        eyeX: this.smoothEyeX,
        eyeY: this.smoothEyeY,
        headYaw: this.smoothYaw,
        headPitch: this.smoothPitch,
        smileScore: this.smoothSmile,
        frownScore: this.smoothFrown,
        browLiftScore: this.smoothBrowLift,
        browFurrowScore: this.smoothBrowFurrow,
        squintScore: this.smoothSquint,
        surpriseScore: this.smoothSurprise,
        lipCompressionScore: this.smoothLipCompression,
        gazeAversionScore: this.smoothGazeAversion,
        asymmetryScore: this.smoothAsymmetry,
        noseSneerScore: this.smoothNoseSneer,
        tensionScore: this.smoothTension,
        smirkScore: this.smoothSmirk,
        browAsymmetryScore: this.smoothBrowAsymmetry,
        mouthPuckerScore: this.smoothMouthPucker,
        cheekPuffScore: this.smoothCheekPuff,
        jawOpenScore: this.smoothJawOpen,
        blinkRatePerMin: 0,
        emotionConfidence: 0,
        activeExpressions: [],
        detectedEmotion: 'neutral',
        deceptionCues: null,
        debugBoxes: null,
        timestamp,
      };
    }

    // Landmark #1 is the nose tip; mirror X because front cameras are horizontally mirrored
    const nose = landmarks[1];
    const rawX = Math.max(-1, Math.min(1, (0.5 - nose.x) * 2.2));
    const rawY = Math.max(-1, Math.min(1, (0.5 - nose.y) * 2.2));

    // Track user's eye/iris midpoint directly (MediaPipe iris landmarks #468 & #473,
    // falling back to eye-corner landmarks #33/#133/#362/#263 when <478 landmarks).
    let rawEyeX = rawX;
    let rawEyeY = rawY;
    if (landmarks.length >= 474 && landmarks[468] && landmarks[473]) {
      const midX = (landmarks[468].x + landmarks[473].x) * 0.5;
      const midY = (landmarks[468].y + landmarks[473].y) * 0.5;
      rawEyeX = Math.max(-1, Math.min(1, (0.5 - midX) * 2.4));
      rawEyeY = Math.max(-1, Math.min(1, (0.46 - midY) * 2.4));
    } else if (landmarks.length >= 363 && landmarks[33] && landmarks[133] && landmarks[362] && landmarks[263]) {
      const midX = (landmarks[33].x + landmarks[133].x + landmarks[362].x + landmarks[263].x) * 0.25;
      const midY = (landmarks[33].y + landmarks[133].y + landmarks[362].y + landmarks[263].y) * 0.25;
      rawEyeX = Math.max(-1, Math.min(1, (0.5 - midX) * 2.4));
      rawEyeY = Math.max(-1, Math.min(1, (0.46 - midY) * 2.4));
    }

    let rawYaw = rawX * 0.35;
    let rawPitch = rawY * 0.28;

    const matrix = result.facialTransformationMatrixes?.[0]?.data;
    if (matrix && matrix.length >= 16) {
      // Extract approximate yaw and pitch from 4x4 column-major face transform
      const m02 = matrix[8];
      const m12 = matrix[9];
      const m22 = matrix[10];
      rawYaw = Math.atan2(m02, m22);
      rawPitch = Math.atan2(-m12, Math.sqrt(m02 * m02 + m22 * m22));
    }

    const categories = result.faceBlendshapes?.[0]?.categories;
    const expr = extractFacialExpressionScores(categories);

    const headAlpha = 0.25;
    const eyeAlpha = 0.38;
    const exprAlpha = 0.26;
    this.smoothX += (rawX - this.smoothX) * headAlpha;
    this.smoothY += (rawY - this.smoothY) * headAlpha;
    this.smoothEyeX += (rawEyeX - this.smoothEyeX) * eyeAlpha;
    this.smoothEyeY += (rawEyeY - this.smoothEyeY) * eyeAlpha;
    this.smoothYaw += (rawYaw - this.smoothYaw) * headAlpha;
    this.smoothPitch += (rawPitch - this.smoothPitch) * headAlpha;
    this.smoothSmile += (expr.smileScore - this.smoothSmile) * exprAlpha;
    this.smoothFrown += (expr.frownScore - this.smoothFrown) * exprAlpha;
    this.smoothBrowLift += (expr.browLiftScore - this.smoothBrowLift) * exprAlpha;
    this.smoothBrowFurrow += (expr.browFurrowScore - this.smoothBrowFurrow) * exprAlpha;
    this.smoothSquint += (expr.squintScore - this.smoothSquint) * exprAlpha;
    this.smoothSurprise += (expr.surpriseScore - this.smoothSurprise) * exprAlpha;
    this.smoothLipCompression +=
      ((expr.lipCompressionScore ?? 0) - this.smoothLipCompression) * exprAlpha;
    this.smoothGazeAversion +=
      ((expr.gazeAversionScore ?? 0) - this.smoothGazeAversion) * 0.32;
    this.smoothAsymmetry += ((expr.asymmetryScore ?? 0) - this.smoothAsymmetry) * exprAlpha;
    this.smoothNoseSneer += ((expr.noseSneerScore ?? 0) - this.smoothNoseSneer) * exprAlpha;
    this.smoothTension += ((expr.tensionScore ?? 0) - this.smoothTension) * exprAlpha;
    this.smoothSmirk += ((expr.smirkScore ?? 0) - this.smoothSmirk) * exprAlpha;
    this.smoothBrowAsymmetry +=
      ((expr.browAsymmetryScore ?? 0) - this.smoothBrowAsymmetry) * exprAlpha;
    this.smoothMouthPucker += ((expr.mouthPuckerScore ?? 0) - this.smoothMouthPucker) * exprAlpha;
    this.smoothCheekPuff += ((expr.cheekPuffScore ?? 0) - this.smoothCheekPuff) * exprAlpha;
    this.smoothJawOpen += ((expr.jawOpenScore ?? 0) - this.smoothJawOpen) * exprAlpha;

    // Rolling blink-rate detector with hysteresis (prevents double-counting frame jitter)
    if (this.trackingStartedAtMs <= 0) {
      this.trackingStartedAtMs = timestamp;
    }
    const rawBlink = expr.blinkScore ?? 0;
    if (!this.isEyeClosed && rawBlink >= 0.48) {
      this.isEyeClosed = true;
    } else if (this.isEyeClosed && rawBlink <= 0.25) {
      this.isEyeClosed = false;
      if (timestamp - this.lastBlinkRecordedMs >= 140) {
        this.lastBlinkRecordedMs = timestamp;
        this.blinkTimestamps.push(timestamp);
      }
    }
    const blinkWindowCutoff = timestamp - 20_000;
    while (this.blinkTimestamps.length > 0 && this.blinkTimestamps[0] < blinkWindowCutoff) {
      this.blinkTimestamps.shift();
    }
    const elapsedSec = Math.max(0.001, (timestamp - this.trackingStartedAtMs) / 1000);
    const calibrated = elapsedSec >= 6;
    const effectiveWindowSec = Math.min(20, Math.max(6, elapsedSec));
    const blinkRatePerMin = Math.min(
      65,
      Math.round((this.blinkTimestamps.length / effectiveWindowSec) * 60),
    );

    const smoothedScores: FacialExpressionScores = {
      smileScore: this.smoothSmile,
      frownScore: this.smoothFrown,
      browLiftScore: this.smoothBrowLift,
      browFurrowScore: this.smoothBrowFurrow,
      squintScore: this.smoothSquint,
      surpriseScore: this.smoothSurprise,
      lipCompressionScore: this.smoothLipCompression,
      gazeAversionScore: this.smoothGazeAversion,
      asymmetryScore: this.smoothAsymmetry,
      noseSneerScore: this.smoothNoseSneer,
      tensionScore: this.smoothTension,
      blinkScore: rawBlink,
      smirkScore: this.smoothSmirk,
      browAsymmetryScore: this.smoothBrowAsymmetry,
      mouthPuckerScore: this.smoothMouthPucker,
      cheekPuffScore: this.smoothCheekPuff,
      jawOpenScore: this.smoothJawOpen,
    };

    const detectedEmotion = classifyUserFacialEmotion(smoothedScores);
    const emotionConfidence = estimateEmotionConfidence(detectedEmotion, smoothedScores);
    const activeExpressions = extractActiveFacialExpressions(smoothedScores, {
      blinkRatePerMin,
      headYaw: this.smoothYaw,
    });

    const rawDeception = evaluateDeceptionCues(smoothedScores, {
      blinkRatePerMin,
      baselineBlinkRate: this.baselineBlinkRate,
      headYaw: this.smoothYaw,
      headPitch: this.smoothPitch,
      calibrated,
    });
    // Smooth deception score: rises briskly on multi-cue bursts, decays gently so cues stay legible
    const deceptionAlpha = rawDeception.score > this.smoothDeceptionScore ? 0.3 : 0.14;
    this.smoothDeceptionScore +=
      (rawDeception.score - this.smoothDeceptionScore) * deceptionAlpha;
    const smoothedDeceptionInt = Math.round(
      Math.max(0, Math.min(100, this.smoothDeceptionScore)),
    );
    const smoothedLevel: DeceptionCueLevel =
      smoothedDeceptionInt >= 62
        ? 'high'
        : smoothedDeceptionInt >= 34
          ? 'elevated'
          : 'low';
    const smoothedLabel: DeceptionCueReading['label'] =
      smoothedLevel === 'high'
        ? 'Lie Cues'
        : smoothedLevel === 'elevated'
          ? 'Guarded'
          : 'Steady';

    // Gently adapt calm resting blink baseline when user is steady
    if (calibrated && smoothedLevel === 'low' && blinkRatePerMin >= 8 && blinkRatePerMin <= 24) {
      this.baselineBlinkRate += (blinkRatePerMin - this.baselineBlinkRate) * 0.015;
    }

    const deceptionCues: DeceptionCueReading = {
      ...rawDeception,
      score: smoothedDeceptionInt,
      level: smoothedLevel,
      label: smoothedLabel,
    };

    const rawBoxes = extractTrackingDebugBoxes(landmarks);
    if (rawBoxes) {
      const boxAlpha = 0.45;
      this.smoothDebugBoxes = this.smoothDebugBoxes
        ? {
            headBox: lerpBox(this.smoothDebugBoxes.headBox, rawBoxes.headBox, boxAlpha),
            leftEyeBox: lerpBox(this.smoothDebugBoxes.leftEyeBox, rawBoxes.leftEyeBox, boxAlpha),
            rightEyeBox: lerpBox(this.smoothDebugBoxes.rightEyeBox, rawBoxes.rightEyeBox, boxAlpha),
            mouthBox:
              this.smoothDebugBoxes.mouthBox && rawBoxes.mouthBox
                ? lerpBox(this.smoothDebugBoxes.mouthBox, rawBoxes.mouthBox, boxAlpha)
                : rawBoxes.mouthBox,
            leftIris: lerpPoint(this.smoothDebugBoxes.leftIris, rawBoxes.leftIris, 0.55),
            rightIris: lerpPoint(this.smoothDebugBoxes.rightIris, rawBoxes.rightIris, 0.55),
            lipOuterContour: lerpPoints(
              this.smoothDebugBoxes.lipOuterContour,
              rawBoxes.lipOuterContour,
              0.55,
            ),
            lipInnerContour: lerpPoints(
              this.smoothDebugBoxes.lipInnerContour,
              rawBoxes.lipInnerContour,
              0.55,
            ),
          }
        : rawBoxes;
    } else {
      this.smoothDebugBoxes = null;
    }

    return {
      faceDetected: true,
      headX: this.smoothX,
      headY: this.smoothY,
      eyeX: this.smoothEyeX,
      eyeY: this.smoothEyeY,
      headYaw: this.smoothYaw,
      headPitch: this.smoothPitch,
      smileScore: this.smoothSmile,
      frownScore: this.smoothFrown,
      browLiftScore: this.smoothBrowLift,
      browFurrowScore: this.smoothBrowFurrow,
      squintScore: this.smoothSquint,
      surpriseScore: this.smoothSurprise,
      lipCompressionScore: this.smoothLipCompression,
      gazeAversionScore: this.smoothGazeAversion,
      asymmetryScore: this.smoothAsymmetry,
      noseSneerScore: this.smoothNoseSneer,
      tensionScore: this.smoothTension,
      smirkScore: this.smoothSmirk,
      browAsymmetryScore: this.smoothBrowAsymmetry,
      mouthPuckerScore: this.smoothMouthPucker,
      cheekPuffScore: this.smoothCheekPuff,
      jawOpenScore: this.smoothJawOpen,
      blinkRatePerMin,
      emotionConfidence,
      activeExpressions,
      detectedEmotion,
      deceptionCues,
      debugBoxes: this.smoothDebugBoxes,
      timestamp,
    };
  }

  public stop(): void {
    this._isRunning = false;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.videoEl) {
      this.videoEl.pause();
      this.videoEl.srcObject = null;
      this.videoEl = null;
    }
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
      this.stream = null;
    }
    this.smoothDebugBoxes = null;
    this.lastVideoTime = -1;
    this.isEyeClosed = false;
    this.lastBlinkRecordedMs = 0;
    this.blinkTimestamps = [];
    this.trackingStartedAtMs = 0;
    this.smoothDeceptionScore = 0;
  }

  public async dispose(): Promise<void> {
    this.stop();
    this.captureCanvas = null;
    this.captureCtx = null;
    if (this.landmarker) {
      this.landmarker.close();
      this.landmarker = null;
    }
  }
}
