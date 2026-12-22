import type { FaceLandmarker } from '@mediapipe/tasks-vision';
import type { IVisionPresenceProvider } from '../../core/interfaces';
import type {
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
 * Extracts normalized head and eye bounding boxes (+ iris centers) from MediaPipe Face Landmarker
 * points for the optional camera debug overlay (brown head box + small green eye boxes).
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
    leftIris,
    rightIris,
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

export interface FacialExpressionScores {
  smileScore: number;
  frownScore: number;
  browLiftScore: number;
  browFurrowScore: number;
  squintScore: number;
  surpriseScore: number;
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
    };
  }
  const map = new Map<string, number>();
  for (const cat of categories) {
    map.set(cat.categoryName, cat.score);
  }
  const get = (name: string) => map.get(name) ?? 0;
  const clamp01 = (v: number) => Math.min(1, Math.max(0, v));

  const mouthSmile = (get('mouthSmileLeft') + get('mouthSmileRight')) * 0.5;
  const cheekSquint = (get('cheekSquintLeft') + get('cheekSquintRight')) * 0.5;
  const eyeSquint = (get('eyeSquintLeft') + get('eyeSquintRight')) * 0.5;
  const mouthFrown = (get('mouthFrownLeft') + get('mouthFrownRight')) * 0.5;
  const mouthPress = (get('mouthPressLeft') + get('mouthPressRight')) * 0.5;
  const browDown = (get('browDownLeft') + get('browDownRight')) * 0.5;
  const browInnerUp = get('browInnerUp');
  const browOuterUp = (get('browOuterUpLeft') + get('browOuterUpRight')) * 0.5;
  const eyeWide = (get('eyeWideLeft') + get('eyeWideRight')) * 0.5;
  const jawOpen = get('jawOpen');

  const smileScore = clamp01(mouthSmile + cheekSquint * 0.22);
  const frownScore = clamp01(mouthFrown + mouthPress * 0.22 + browDown * 0.14);
  const browLiftScore = clamp01(Math.max(browInnerUp, browOuterUp));
  const browFurrowScore = clamp01(browDown);
  const squintScore = clamp01(Math.max(eyeSquint, cheekSquint * 0.9));
  const surpriseScore = clamp01(browInnerUp * 0.42 + eyeWide * 0.4 + jawOpen * 0.18);

  return {
    smileScore,
    frownScore,
    browLiftScore,
    browFurrowScore,
    squintScore,
    surpriseScore,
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
  } = scores;

  if (smileScore >= 0.46 && squintScore >= 0.26) {
    return 'amused';
  }
  if (smileScore >= 0.24 && smileScore >= frownScore + 0.08) {
    return 'happy';
  }
  if (surpriseScore >= 0.34 && browLiftScore >= 0.28 && smileScore < 0.35) {
    return 'surprised';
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
  private smoothDebugBoxes: WebcamTrackingDebugBoxes | null = null;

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
            const errMsg = inferErr instanceof Error ? inferErr.message : String(inferErr);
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
              detectedEmotion: 'neutral',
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
        detectedEmotion: 'neutral',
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

    const detectedEmotion = classifyUserFacialEmotion({
      smileScore: this.smoothSmile,
      frownScore: this.smoothFrown,
      browLiftScore: this.smoothBrowLift,
      browFurrowScore: this.smoothBrowFurrow,
      squintScore: this.smoothSquint,
      surpriseScore: this.smoothSurprise,
    });

    const rawBoxes = extractTrackingDebugBoxes(landmarks);
    if (rawBoxes) {
      const boxAlpha = 0.45;
      this.smoothDebugBoxes = this.smoothDebugBoxes
        ? {
            headBox: lerpBox(this.smoothDebugBoxes.headBox, rawBoxes.headBox, boxAlpha),
            leftEyeBox: lerpBox(this.smoothDebugBoxes.leftEyeBox, rawBoxes.leftEyeBox, boxAlpha),
            rightEyeBox: lerpBox(this.smoothDebugBoxes.rightEyeBox, rawBoxes.rightEyeBox, boxAlpha),
            leftIris: lerpPoint(this.smoothDebugBoxes.leftIris, rawBoxes.leftIris, 0.55),
            rightIris: lerpPoint(this.smoothDebugBoxes.rightIris, rawBoxes.rightIris, 0.55),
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
      detectedEmotion,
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
