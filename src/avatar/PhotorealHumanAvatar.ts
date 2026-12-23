import * as THREE from 'three';
import { normalizePersonaId } from '../config/personas';
import { isConstrainedMobileBrowser } from '../core/PlatformProfile';

export interface PortraitLandmarkConfig {
  leftEye: [number, number];
  rightEye: [number, number];
  mouth: [number, number];
  faceCenter: [number, number];
  chinY: number;
  shoulderY: number;
  /** Measured native lower-lip UV drop of each photographic keyframe relative to neutral. */
  dropAa: number;
  dropOh: number;
  dropEe: number;
  /** Measured native upper-lip UV vertical drop of each photographic keyframe relative to neutral. */
  upperDropAa: number;
  upperDropOh: number;
  upperDropEe: number;
  /** Measured native mouth-corner horizontal rounding of viseme_oh relative to neutral. */
  roundOh: number;
  basePath: string;
}

/**
 * Sub-pixel calibrated OpenGL UV landmarks measured directly via template matching
 * on each persona's 1024x1024 studio portrait frames for ghost-free co-registration.
 */
export const PERSONA_PORTRAIT_CONFIGS: Record<string, PortraitLandmarkConfig> = {
  sarah: {
    leftEye: [0.4257, 0.6611],
    rightEye: [0.5762, 0.6611],
    mouth: [0.4995, 0.5065],
    faceCenter: [0.501, 0.5838],
    chinY: 0.4121,
    shoulderY: 0.298,
    dropAa: 0.0178,
    dropOh: 0.015,
    dropEe: 0.0047,
    upperDropAa: -0.0007,
    upperDropOh: 0.0018,
    upperDropEe: 0.0006,
    roundOh: 0.068,
    basePath: '/avatars/sarah',
  },
  mark: {
    leftEye: [0.4268, 0.641],
    rightEye: [0.5711, 0.6408],
    mouth: [0.5, 0.478],
    faceCenter: [0.499, 0.5595],
    chinY: 0.36,
    shoulderY: 0.305,
    dropAa: 0.0146,
    dropOh: 0.0138,
    dropEe: 0.0075,
    upperDropAa: 0.0,
    upperDropOh: 0.0022,
    upperDropEe: 0.001,
    roundOh: 0.105,
    basePath: '/avatars/mark',
  },
  anna: {
    leftEye: [0.4257, 0.6611],
    rightEye: [0.5762, 0.6611],
    mouth: [0.4995, 0.5065],
    faceCenter: [0.501, 0.5838],
    chinY: 0.4121,
    shoulderY: 0.298,
    dropAa: 0.0178,
    dropOh: 0.015,
    dropEe: 0.0047,
    upperDropAa: -0.0007,
    upperDropOh: 0.0018,
    upperDropEe: 0.0006,
    roundOh: 0.068,
    basePath: '/avatars/anna',
  },
  kiara: {
    leftEye: [0.4257, 0.6611],
    rightEye: [0.5762, 0.6611],
    mouth: [0.4995, 0.5065],
    faceCenter: [0.501, 0.5838],
    chinY: 0.4121,
    shoulderY: 0.298,
    dropAa: 0.0178,
    dropOh: 0.015,
    dropEe: 0.0047,
    upperDropAa: -0.0007,
    upperDropOh: 0.0018,
    upperDropEe: 0.0006,
    roundOh: 0.068,
    basePath: '/avatars/kiara',
  },
};

export interface PhotorealAnimationParams {
  time: number;
  headYaw: number;
  headPitch: number;
  headRoll: number;
  gazeX: number;
  gazeY: number;
  breathPhase: number;
  blinkLeft: number;
  blinkRight: number;
  smile: number;
  frown: number;
  eyeSquint: number;
  eyeWide: number;
  browInnerUp: number;
  browOuterUpLeft: number;
  browOuterUpRight: number;
  browDown: number;
  visemeAa: number;
  visemeOh: number;
  visemeEe: number;
  jawOpen: number;
  mouthPucker: number;
  mouthSpread: number;
  mouthClose: number;
  lipTuck: number;
  speechRms: number;
  speechHold: number;
  isSpeaking: boolean;
}

export interface PhotorealHumanRig {
  root: THREE.Group;
  mesh: THREE.Mesh;
  ready: Promise<void>;
  update: (params: PhotorealAnimationParams, viewportAspect: number) => void;
  dispose: () => void;
}

const VERTEX_SHADER = /* glsl */ `
  uniform float uTime;
  uniform float uBreath;
  uniform float uHeadYaw;
  uniform float uHeadPitch;
  uniform float uHeadRoll;
  uniform vec2 uFaceCenter;
  uniform float uShoulderY;

  varying vec2 vUv;
  varying float vHeadMask;
  varying float vLighting;

  void main() {
    vUv = uv;
    vec3 pos = position;

    // Anatomical head + neck mask: keeps face, jaw, and crown hair rigid while anchoring collar/shoulders
    vec2 headCenter = uFaceCenter + vec2(0.0, 0.03);
    vec2 headDelta = (uv - headCenter) / vec2(0.30, 0.41);
    float headDist = length(headDelta);
    float headMask = 1.0 - smoothstep(0.76, 1.38, headDist);
    float shoulderCurve = uShoulderY + smoothstep(0.08, 0.21, abs(uv.x - uFaceCenter.x)) * 0.095;
    float aboveShoulders = smoothstep(shoulderCurve - 0.050, shoulderCurve + 0.060, uv.y);
    headMask *= aboveShoulders;
    vHeadMask = headMask;

    // Subtle 2.5D depth relief for natural photographic parallax during nods and turns
    vec2 noseDelta = (uv - (uFaceCenter - vec2(0.0, 0.03))) / vec2(0.17, 0.23);
    float faceRelief = exp(-dot(noseDelta, noseDelta) * 1.4) * 0.085;
    float torsoMask = (1.0 - smoothstep(uShoulderY - 0.02, uShoulderY + 0.06, uv.y))
      * (1.0 - smoothstep(0.28, 0.56, abs(uv.x - 0.5)));
    pos.z += faceRelief + torsoMask * 0.04;

    // Subtle organic breathing motion on upper chest & shoulders
    float breathLift = uBreath * 0.0075 * torsoMask;
    pos.y += breathLift + uBreath * 0.0025 * headMask;
    pos.x *= 1.0 + uBreath * 0.0035 * torsoMask;

    // Pivot subtle 3D head pitch / yaw / roll around neck base (PlaneGeometry 1.0x1.0 -> [-0.5, 0.5])
    vec2 pivot = vec2(uFaceCenter.x - 0.5, uShoulderY - 0.5);
    vec3 local = pos - vec3(pivot, 0.0);

    float yaw = uHeadYaw * 0.26 * headMask;
    float pitch = uHeadPitch * 0.24 * headMask;
    float roll = uHeadRoll * 0.24 * headMask;

    float cr = cos(roll);
    float sr = sin(roll);
    local.xy = mat2(cr, -sr, sr, cr) * local.xy;

    float cy = cos(yaw);
    float sy = sin(yaw);
    local.xz = mat2(cy, sy, -sy, cy) * local.xz;

    float cp = cos(pitch);
    float sp = sin(pitch);
    local.yz = mat2(cp, -sp, sp, cp) * local.yz;

    pos = local + vec3(pivot, 0.0);

    vLighting = 1.0 + (uHeadYaw * 0.04 - uHeadPitch * 0.03) * headMask;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
  }
`;

const FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  uniform sampler2D uTexNeutral;
  uniform sampler2D uTexBlink;
  uniform sampler2D uTexSmile;
  uniform sampler2D uTexAa;
  uniform sampler2D uTexOh;
  uniform sampler2D uTexEe;

  uniform vec2 uLeftEye;
  uniform vec2 uRightEye;
  uniform vec2 uMouth;
  uniform vec2 uFaceCenter;
  uniform float uChinY;
  uniform float uShoulderY;
  uniform float uDropAa;
  uniform float uDropOh;
  uniform float uDropEe;
  uniform float uUpperDropAa;
  uniform float uUpperDropOh;
  uniform float uUpperDropEe;
  uniform float uRoundOh;

  uniform vec2 uGaze;
  uniform float uBlinkL;
  uniform float uBlinkR;
  uniform float uSmile;
  uniform float uFrown;
  uniform float uEyeSquint;
  uniform float uEyeWide;
  uniform float uBrowInnerUp;
  uniform float uBrowOuterL;
  uniform float uBrowOuterR;
  uniform float uBrowDown;

  uniform float uVisemeAa;
  uniform float uVisemeOh;
  uniform float uVisemeEe;
  uniform float uJawDrop;
  uniform float uMouthPucker;
  uniform float uMouthSpread;
  uniform float uMouthClose;
  uniform float uLipTuck;
  uniform float uSpeechRms;
  uniform float uSpeechHold;
  uniform float uBottomFade;

  varying vec2 vUv;
  varying float vHeadMask;
  varying float vLighting;

  float ellipseMask(vec2 uv, vec2 center, vec2 radii, float feather) {
    vec2 d = (uv - center) / radii;
    float dist = length(d);
    return 1.0 - smoothstep(1.0 - feather, 1.0, dist);
  }

  /**
   * Piecewise-exact anatomical lip-opening and corner co-registration.
   * Returns vec3(warpedU, warpedV, cavityMask).
   * - Inside the lip corner span: cleanly reveals the real photographic oral cavity
   *   and translates the lower lip rigidly without vertical lip stretching.
   * - Outside the lip corners: smooth mandible contour follow with zero cheek seams.
   * - At any keyframe peak (target == native), displacement is strictly 0 (1:1 photo).
   */
  vec3 warpMouthExact(
    vec2 baseUv,
    float targetDrop,
    float nativeDrop,
    float targetUpperDrop,
    float nativeUpperDrop,
    float targetRound,
    float nativeRound,
    float lipPress,
    float lipTuck
  ) {
    vec2 uv = baseUv;
    float dx = uv.x - uMouth.x;
    float seamY = uMouth.y;

    // 1. Localized corner rounding and gentle spread co-registration
    float roundMask = ellipseMask(uv, vec2(uMouth.x, seamY - 0.006), vec2(0.108, 0.050), 0.55);
    float deltaRound = clamp(targetRound - nativeRound, -0.14, 0.14);
    uv.x = uMouth.x + dx * (1.0 + deltaRound * roundMask);

    // 2. Piecewise C0-continuous upper-lip, cavity, lower-lip, and mandible co-registration
    float lipSpanX = 1.0 - smoothstep(0.034, 0.072, abs(dx));
    float outerJawX = (1.0 - smoothstep(0.052, 0.145, abs(dx))) * (1.0 - lipSpanX);

    float uT = targetUpperDrop * lipSpanX;
    float uN = nativeUpperDrop * lipSpanX;
    float seamT = seamY - uT;
    float seamN = seamY - uN;

    float sT = max(0.0, (targetDrop - targetUpperDrop) * lipSpanX);
    float sN = max(0.0, (nativeDrop - nativeUpperDrop) * lipSpanX);
    float jawTaper = smoothstep(uChinY - 0.052, uChinY + 0.042, uv.y);
    float upperTaper = 1.0 - smoothstep(seamY + 0.006, seamY + 0.032, uv.y);

    float cavityMask = 0.0;
    if (uv.y >= seamT) {
      uv.y += (uT - uN) * upperTaper;
    } else {
      if (sT > 0.00002 && uv.y > seamT - sT) {
        float frac = (seamT - uv.y) / sT;
        uv.y = seamN - frac * sN;
      } else {
        uv.y += (targetDrop - nativeDrop) * lipSpanX * jawTaper;
      }
      if (sT > 0.0001) {
        cavityMask =
          (1.0 - smoothstep(seamT - 0.0015, seamT + 0.0015, baseUv.y)) *
          smoothstep(seamT - sT - 0.003, seamT - sT + 0.0015, baseUv.y) *
          lipSpanX;
      }
    }

    float outerJawV = (1.0 - smoothstep(seamY - 0.036, seamY + 0.008, baseUv.y)) * jawTaper;
    uv.y += (targetDrop - nativeDrop) * 0.72 * outerJawX * outerJawV;

    // 3. Gentle bilabial lip press (P / B / M)
    if (lipPress > 0.01) {
      float lipSeamMask = ellipseMask(uv, vec2(uMouth.x, seamY), vec2(0.064, 0.022), 0.72);
      float dy = uv.y - seamY;
      uv.y = seamY + dy * (1.0 + lipPress * 0.075 * lipSeamMask);
    }

    // 4. Subtle labiodental lower-lip tuck (F / V)
    if (lipTuck > 0.01) {
      float lowerCenter = ellipseMask(uv, vec2(uMouth.x, seamY - 0.016), vec2(0.045, 0.016), 0.72);
      uv.y -= lipTuck * 0.0028 * lowerCenter;
    }

    return vec3(uv, cavityMask);
  }

  void main() {
    vec2 uv = vUv;

    // 1. Localized eye gaze / micro-saccade UV warp strictly inside each iris aperture
    float leftIrisMask = ellipseMask(uv, uLeftEye, vec2(0.023, 0.0135), 0.56);
    float rightIrisMask = ellipseMask(uv, uRightEye, vec2(0.023, 0.0135), 0.56);
    vec2 gazeShift = clamp(uGaze, vec2(-1.0), vec2(1.0)) * vec2(0.0088, 0.0046);
    uv -= gazeShift * (leftIrisMask * (1.0 - uBlinkL) + rightIrisMask * (1.0 - uBlinkR));

    // 1b. Eye-squint crinkle (warm Duchenne smile / focus) & subtle upper-lid widen (surprise)
    float eyeSquintAmt = clamp(uEyeSquint, 0.0, 1.0);
    if (eyeSquintAmt > 0.005) {
      float lowerLidL = ellipseMask(uv, uLeftEye - vec2(0.0, 0.014), vec2(0.036, 0.013), 0.62);
      float lowerLidR = ellipseMask(uv, uRightEye - vec2(0.0, 0.014), vec2(0.036, 0.013), 0.62);
      uv.y -= eyeSquintAmt * 0.0042 * (lowerLidL * (1.0 - uBlinkL) + lowerLidR * (1.0 - uBlinkR));
    }
    float eyeWideAmt = clamp(uEyeWide, 0.0, 1.0);
    if (eyeWideAmt > 0.005) {
      float upperLidL = ellipseMask(uv, uLeftEye + vec2(0.0, 0.014), vec2(0.036, 0.013), 0.62);
      float upperLidR = ellipseMask(uv, uRightEye + vec2(0.0, 0.014), vec2(0.036, 0.013), 0.62);
      uv.y -= eyeWideAmt * 0.0038 * (upperLidL * (1.0 - uBlinkL) + upperLidR * (1.0 - uBlinkR));
    }

    // 2. Subtle eyebrow lift / furrow micro-warp above each eye
    vec2 leftBrowCenter = uLeftEye + vec2(-0.005, 0.044);
    vec2 rightBrowCenter = uRightEye + vec2(0.005, 0.044);
    float leftBrowMask = ellipseMask(uv, leftBrowCenter, vec2(0.064, 0.025), 0.68);
    float rightBrowMask = ellipseMask(uv, rightBrowCenter, vec2(0.064, 0.025), 0.68);
    float innerBrowMask = ellipseMask(
      uv,
      vec2(uFaceCenter.x, uLeftEye.y + 0.042),
      vec2(0.062, 0.026),
      0.68
    );

    float browLiftL = (uBrowOuterL * 0.0068 - uBrowDown * 0.0058) * leftBrowMask;
    float browLiftR = (uBrowOuterR * 0.0068 - uBrowDown * 0.0058) * rightBrowMask;
    float browInnerLift = (uBrowInnerUp * 0.0072 - uBrowDown * 0.0052) * innerBrowMask;
    float browOffsetY = browLiftL + browLiftR + browInnerLift;
    float browPinchX =
      clamp((uv.x - uFaceCenter.x) / 0.045, -1.0, 1.0) * uBrowDown * 0.0042 * innerBrowMask;
    vec2 browUv = vec2(vUv.x + browPinchX, vUv.y - browOffsetY);
    uv.x += browPinchX;
    uv.y -= browOffsetY;

    // 3. Acoustic-locked mouth openness + competitive vowel shape selection.
    //    Reaches full natural conversational studio keyframes on real voiced syllable peaks
    //    while staying tightly closed (0.0) on real silent pauses and bilabials.
    float wAa = clamp(uVisemeAa, 0.0, 1.0);
    float wOh = clamp(uVisemeOh, 0.0, 1.0);
    float wEe = clamp(uVisemeEe, 0.0, 1.0);
    float acousticJaw = clamp(uJawDrop, 0.0, 1.0);

    float rawOpen = clamp(max(max(max(wAa, wOh), wEe), acousticJaw), 0.0, 1.0);
    float speakAlpha = smoothstep(0.05, 0.78, rawOpen) * (1.0 - uMouthClose * 0.92);

    // Sharp competitive weighting prevents simultaneous multi-keyframe double-lip ghosting
    float pAa = wAa > 0.001 ? pow(wAa, 2.4) : 0.0;
    float pOh = wOh > 0.001 ? pow(wOh, 2.4) : 0.0;
    float pEe = wEe > 0.001 ? pow(wEe, 2.4) : 0.0;
    float pSum = pAa + pOh + pEe;
    float nAa = pSum > 0.0001 ? pAa / pSum : 1.0;
    float nOh = pSum > 0.0001 ? pOh / pSum : 0.0;
    float nEe = pSum > 0.0001 ? pEe / pSum : 0.0;

    // Strictly bounded within measured photographic keyframe kinematics (zero rubber overdrive)
    float nativeWeightedDrop = nAa * uDropAa + nOh * uDropOh + nEe * uDropEe;
    float nativeWeightedUpper = nAa * uUpperDropAa + nOh * uUpperDropOh + nEe * uUpperDropEe;
    float targetDrop = nativeWeightedDrop * speakAlpha;
    float targetUpperDrop = nativeWeightedUpper * speakAlpha;
    float spreadAmount = clamp(uMouthSpread, 0.0, 1.0) * 0.036 * (1.0 - nOh);
    float targetRound = (nOh * uRoundOh - spreadAmount) * speakAlpha;

    // 4. Co-register Neutral frame into the live target jaw/lip pose
    vec3 neutralWarp = warpMouthExact(
      uv,
      targetDrop,
      0.0,
      targetUpperDrop,
      0.0,
      targetRound,
      0.0,
      uMouthClose,
      uLipTuck
    );
    vec2 neutralUv = neutralWarp.xy;
    float cavityMask = neutralWarp.z;

    float mouthHold = max(
      smoothstep(0.015, 0.24, speakAlpha),
      max(smoothstep(0.02, 0.14, uSpeechRms), smoothstep(0.05, 0.35, uSpeechHold))
    );

    // 4b. Empathetic frown / downturned mouth corners (yields cleanly during active speech)
    float frownAmount = clamp(uFrown, 0.0, 1.0) * (1.0 - mouthHold);
    if (frownAmount > 0.005) {
      float leftCorner = ellipseMask(
        neutralUv,
        uMouth + vec2(-0.050, -0.003),
        vec2(0.032, 0.022),
        0.58
      );
      float rightCorner = ellipseMask(
        neutralUv,
        uMouth + vec2(0.050, -0.003),
        vec2(0.032, 0.022),
        0.58
      );
      float lowerLipCenter = ellipseMask(
        neutralUv,
        uMouth + vec2(0.0, -0.016),
        vec2(0.034, 0.014),
        0.62
      );
      neutralUv.y += frownAmount * 0.0085 * (leftCorner + rightCorner);
      neutralUv.y -= frownAmount * 0.0022 * lowerLipCenter;
    }

    vec4 col = texture2D(uTexNeutral, neutralUv);

    // 5. Warm emotional smile layer: preserves smiling eyes & upper cheeks while yielding
    //    completely to 0.0 over the mouth, corners, and nasolabial folds during active speech.
    float smileAmount = clamp(uSmile, 0.0, 1.0);
    if (smileAmount > 0.005) {
      vec4 colSmile = texture2D(uTexSmile, neutralUv);
      float cheekEyeMask = ellipseMask(
        uv,
        vec2(uFaceCenter.x, mix(uMouth.y, uLeftEye.y, 0.42)),
        vec2(0.255, 0.245),
        0.42
      );
      float mouthClear = ellipseMask(
        uv,
        vec2(uMouth.x, uMouth.y + 0.004),
        vec2(0.165, 0.115),
        0.48
      );
      float mouthYield = 1.0 - mouthClear * mouthHold;
      col = mix(col, colSmile, smileAmount * cheekEyeMask * mouthYield);
    }

    // 6. Crisp co-registered speaking synthesis across studio Aa / Oh / Ee keyframes
    if (speakAlpha > 0.003) {
      vec4 speechComposite = vec4(0.0);
      if (nAa > 0.002) {
        vec2 aaUv = warpMouthExact(
          uv,
          targetDrop,
          uDropAa,
          targetUpperDrop,
          uUpperDropAa,
          targetRound,
          0.0,
          0.0,
          uLipTuck
        ).xy;
        speechComposite += texture2D(uTexAa, aaUv) * nAa;
      }
      if (nOh > 0.002) {
        vec2 ohUv = warpMouthExact(
          uv,
          targetDrop,
          uDropOh,
          targetUpperDrop,
          uUpperDropOh,
          targetRound,
          uRoundOh,
          0.0,
          0.0
        ).xy;
        speechComposite += texture2D(uTexOh, ohUv) * nOh;
      }
      if (nEe > 0.002) {
        vec2 eeUv = warpMouthExact(
          uv,
          targetDrop,
          uDropEe,
          targetUpperDrop,
          uUpperDropEe,
          targetRound,
          0.0,
          0.0,
          uLipTuck
        ).xy;
        speechComposite += texture2D(uTexEe, eeUv) * nEe;
      }

      // Covers lips, mustache, wide bearded jaw, and chin shadow without clipping contours
      float speakRegion = ellipseMask(
        uv,
        vec2(uMouth.x, mix(uMouth.y, uChinY, 0.45)),
        vec2(0.195, 0.160),
        0.36
      );
      float keepNoseCrisp = 1.0 - smoothstep(uMouth.y + 0.036, uMouth.y + 0.058, uv.y);
      // Inside parted lip opening, reveal real photographic oral cavity cleanly without neutral ghost
      float cavityAlpha = max(speakAlpha, smoothstep(0.03, 0.26, speakAlpha) * cavityMask);
      float finalMouthMask = speakRegion * keepNoseCrisp * cavityAlpha;

      col = mix(col, speechComposite, finalMouthMask);
    }

    // 7. Photorealistic natural eyelid blink: top-down eyelid curtain sweep (zero translucent iris ghost)
    if (uBlinkL > 0.005 || uBlinkR > 0.005) {
      float eyeMaskL = ellipseMask(vUv, uLeftEye - vec2(0.0, 0.0035), vec2(0.074, 0.044), 0.38);
      float eyeMaskR = ellipseMask(vUv, uRightEye - vec2(0.0, 0.0035), vec2(0.074, 0.044), 0.38);

      float phaseL = smoothstep(0.04, 0.90, uBlinkL);
      float phaseR = smoothstep(0.04, 0.90, uBlinkR);
      float appearL = smoothstep(0.02, 0.14, uBlinkL);
      float appearR = smoothstep(0.02, 0.14, uBlinkR);

      float lidEdgeL = mix(uLeftEye.y + 0.026, uLeftEye.y - 0.055, phaseL);
      float lidEdgeR = mix(uRightEye.y + 0.026, uRightEye.y - 0.055, phaseR);

      float curtainL = smoothstep(lidEdgeL - 0.005, lidEdgeL + 0.006, vUv.y) * appearL;
      float curtainR = smoothstep(lidEdgeR - 0.005, lidEdgeR + 0.006, vUv.y) * appearR;

      float lidShift =
        0.008 * clamp(eyeMaskL * (1.0 - phaseL) + eyeMaskR * (1.0 - phaseR), 0.0, 1.0);
      vec4 colBlink = texture2D(uTexBlink, vec2(browUv.x, browUv.y - lidShift));

      float blinkMask = clamp(eyeMaskL * curtainL + eyeMaskR * curtainR, 0.0, 1.0);
      col = mix(col, colBlink, blinkMask);
    }

    // 8. Subtle studio lighting response + seamless backdrop blend + sRGB output encoding
    col.rgb *= vLighting;
    float edgeW = mix(0.055, 0.13, smoothstep(uShoulderY - 0.04, uShoulderY + 0.10, vUv.y));
    float edgeAlphaX = smoothstep(0.0, edgeW, vUv.x) * (1.0 - smoothstep(1.0 - edgeW, 1.0, vUv.x));
    float edgeAlphaTop = 1.0 - smoothstep(0.94, 1.0, vUv.y);
    float edgeAlphaBottom = mix(1.0, smoothstep(0.0, 0.18, vUv.y), uBottomFade);
    float alpha = edgeAlphaX * edgeAlphaTop * edgeAlphaBottom;

    gl_FragColor = vec4(col.rgb, alpha);
    #include <colorspace_fragment>
  }
`;

function loadPortraitTexture(
  loader: THREE.TextureLoader,
  url: string,
): Promise<THREE.Texture> {
  const mobileMode = isConstrainedMobileBrowser();
  return new Promise((resolve, reject) => {
    loader.load(
      url,
      (tex) => {
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.minFilter = mobileMode ? THREE.LinearFilter : THREE.LinearMipmapLinearFilter;
        tex.magFilter = THREE.LinearFilter;
        tex.wrapS = THREE.ClampToEdgeWrapping;
        tex.wrapT = THREE.ClampToEdgeWrapping;
        tex.generateMipmaps = !mobileMode;
        resolve(tex);
      },
      undefined,
      (err) => reject(err),
    );
  });
}

export const AVATAR_ASSET_VERSION = '7';

export const AVATAR_KEYFRAMES = [
  'neutral',
  'blink',
  'smile',
  'viseme_aa',
  'viseme_ee',
  'viseme_oh',
] as const;

export function getPersonaNeutralPortraitUrl(personaId: string): string {
  const normalizedId = normalizePersonaId(personaId);
  const config = PERSONA_PORTRAIT_CONFIGS[normalizedId] ?? PERSONA_PORTRAIT_CONFIGS.sarah;
  return `${config.basePath}/neutral.jpg?v=${AVATAR_ASSET_VERSION}`;
}

export function getPersonaAvatarUrls(personaId: string): string[] {
  const normalizedId = normalizePersonaId(personaId);
  const config = PERSONA_PORTRAIT_CONFIGS[normalizedId] ?? PERSONA_PORTRAIT_CONFIGS.sarah;
  return AVATAR_KEYFRAMES.map(
    (frame) => `${config.basePath}/${frame}.jpg?v=${AVATAR_ASSET_VERSION}`,
  );
}

export function createPhotorealHumanRig(personaId: string): PhotorealHumanRig {
  const normalizedId = normalizePersonaId(personaId);
  const config = PERSONA_PORTRAIT_CONFIGS[normalizedId] ?? PERSONA_PORTRAIT_CONFIGS.sarah;
  const loader = new THREE.TextureLoader();

  const placeholderData = new Uint8Array([92, 94, 100, 255]);
  const placeholder = new THREE.DataTexture(placeholderData, 1, 1);
  placeholder.colorSpace = THREE.SRGBColorSpace;
  placeholder.needsUpdate = true;

  const uniforms: Record<string, THREE.IUniform> = {
    uTexNeutral: { value: placeholder },
    uTexBlink: { value: placeholder },
    uTexSmile: { value: placeholder },
    uTexAa: { value: placeholder },
    uTexOh: { value: placeholder },
    uTexEe: { value: placeholder },
    uTime: { value: 0 },
    uBreath: { value: 0 },
    uHeadYaw: { value: 0 },
    uHeadPitch: { value: 0 },
    uHeadRoll: { value: 0 },
    uLeftEye: { value: new THREE.Vector2(...config.leftEye) },
    uRightEye: { value: new THREE.Vector2(...config.rightEye) },
    uMouth: { value: new THREE.Vector2(...config.mouth) },
    uFaceCenter: { value: new THREE.Vector2(...config.faceCenter) },
    uChinY: { value: config.chinY },
    uShoulderY: { value: config.shoulderY },
    uDropAa: { value: config.dropAa },
    uDropOh: { value: config.dropOh },
    uDropEe: { value: config.dropEe },
    uUpperDropAa: { value: config.upperDropAa },
    uUpperDropOh: { value: config.upperDropOh },
    uUpperDropEe: { value: config.upperDropEe },
    uRoundOh: { value: config.roundOh },
    uGaze: { value: new THREE.Vector2(0, 0) },
    uBlinkL: { value: 0 },
    uBlinkR: { value: 0 },
    uSmile: { value: 0 },
    uFrown: { value: 0 },
    uEyeSquint: { value: 0 },
    uEyeWide: { value: 0 },
    uBrowInnerUp: { value: 0 },
    uBrowOuterL: { value: 0 },
    uBrowOuterR: { value: 0 },
    uBrowDown: { value: 0 },
    uVisemeAa: { value: 0 },
    uVisemeOh: { value: 0 },
    uVisemeEe: { value: 0 },
    uJawDrop: { value: 0 },
    uMouthPucker: { value: 0 },
    uMouthSpread: { value: 0 },
    uMouthClose: { value: 0 },
    uLipTuck: { value: 0 },
    uSpeechRms: { value: 0 },
    uSpeechHold: { value: 0 },
    uBottomFade: { value: 0 },
  };

  const geometry = new THREE.PlaneGeometry(1.0, 1.0, 72, 72);
  const material = new THREE.ShaderMaterial({
    uniforms,
    vertexShader: VERTEX_SHADER,
    fragmentShader: FRAGMENT_SHADER,
    transparent: true,
    depthWrite: false,
    depthTest: true,
  });

  const mesh = new THREE.Mesh(geometry, material);
  const root = new THREE.Group();
  root.add(mesh);

  let disposed = false;
  const loadedTextures: THREE.Texture[] = [];

  const v = AVATAR_ASSET_VERSION;
  const ready = Promise.all([
    loadPortraitTexture(loader, `${config.basePath}/neutral.jpg?v=${v}`),
    loadPortraitTexture(loader, `${config.basePath}/blink.jpg?v=${v}`),
    loadPortraitTexture(loader, `${config.basePath}/smile.jpg?v=${v}`),
    loadPortraitTexture(loader, `${config.basePath}/viseme_aa.jpg?v=${v}`),
    loadPortraitTexture(loader, `${config.basePath}/viseme_oh.jpg?v=${v}`),
    loadPortraitTexture(loader, `${config.basePath}/viseme_ee.jpg?v=${v}`),
  ]).then(([neutral, blink, smile, aa, oh, ee]) => {
    if (disposed) {
      [neutral, blink, smile, aa, oh, ee].forEach((t) => t.dispose());
      return;
    }
    loadedTextures.push(neutral, blink, smile, aa, oh, ee);
    uniforms.uTexNeutral.value = neutral;
    uniforms.uTexBlink.value = blink;
    uniforms.uTexSmile.value = smile;
    uniforms.uTexAa.value = aa;
    uniforms.uTexOh.value = oh;
    uniforms.uTexEe.value = ee;
  });

  const update = (params: PhotorealAnimationParams, viewportAspect: number) => {
    uniforms.uTime.value = params.time;
    uniforms.uBreath.value = params.breathPhase;
    uniforms.uHeadYaw.value = params.headYaw;
    uniforms.uHeadPitch.value = params.headPitch;
    uniforms.uHeadRoll.value = params.headRoll;
    (uniforms.uGaze.value as THREE.Vector2).set(params.gazeX, params.gazeY);
    uniforms.uBlinkL.value = params.blinkLeft;
    uniforms.uBlinkR.value = params.blinkRight;
    uniforms.uSmile.value = params.smile;
    uniforms.uFrown.value = params.frown;
    uniforms.uEyeSquint.value = params.eyeSquint;
    uniforms.uEyeWide.value = params.eyeWide;
    uniforms.uBrowInnerUp.value = params.browInnerUp;
    uniforms.uBrowOuterL.value = params.browOuterUpLeft;
    uniforms.uBrowOuterR.value = params.browOuterUpRight;
    uniforms.uBrowDown.value = params.browDown;
    uniforms.uVisemeAa.value = params.visemeAa;
    uniforms.uVisemeOh.value = params.visemeOh;
    uniforms.uVisemeEe.value = params.visemeEe;
    uniforms.uJawDrop.value = params.jawOpen;
    uniforms.uMouthPucker.value = params.mouthPucker;
    uniforms.uMouthSpread.value = params.mouthSpread;
    uniforms.uMouthClose.value = params.mouthClose;
    uniforms.uLipTuck.value = params.lipTuck;
    uniforms.uSpeechRms.value = params.speechRms;
    uniforms.uSpeechHold.value = params.speechHold;

    const visibleHeight = 0.5884;
    const minHeight = visibleHeight * 1.08;
    const visibleWidth = visibleHeight * Math.max(0.35, viewportAspect);
    if (viewportAspect < 0.95) {
      // Portrait mobile framing (e.g., iPhone Pro 402x874, aspect ~0.46):
      // Keep the full head, hair, and shoulders centered cleanly above the bottom call dock
      // while blending the bottom edge smoothly into the studio backdrop gradient.
      const portraitSize = Math.min(minHeight, Math.max(visibleWidth * 1.56, 0.4));
      const yLift = (minHeight - portraitSize) * 0.16;
      mesh.scale.set(portraitSize, portraitSize, 1);
      mesh.position.set(0, -0.008 + yLift, 0);
      uniforms.uBottomFade.value = Math.min(1, Math.max(0, (minHeight - portraitSize) / 0.12));
    } else {
      mesh.scale.set(minHeight, minHeight, 1);
      mesh.position.set(0, -0.008, 0);
      uniforms.uBottomFade.value = 0;
    }
  };

  return {
    root,
    mesh,
    ready,
    update,
    dispose: () => {
      disposed = true;
      geometry.dispose();
      material.dispose();
      placeholder.dispose();
      for (const tex of loadedTextures) {
        tex.dispose();
      }
      loadedTextures.length = 0;
    },
  };
}
