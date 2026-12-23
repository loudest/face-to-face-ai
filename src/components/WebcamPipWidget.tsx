import React, { useCallback, useEffect, useRef, useState } from 'react';
import { CornerDownLeft, CornerDownRight } from 'lucide-react';
import type {
  DeceptionCueLevel,
  DeceptionCueReading,
  NormalizedBox,
  NormalizedPoint,
  VisualPresenceData,
} from '../core/types';

export type WebcamPipPinMode = 'pin-bottom-left' | 'pin-bottom-right' | 'free';

export interface Point2D {
  x: number;
  y: number;
}

export interface Size2D {
  width: number;
  height: number;
}

export interface ViewportInsets {
  top: number;
  right: number;
  bottom: number;
  left: number;
}

export interface UserMoodMicroExpression {
  mood: string;
  microExpression: string;
  color: string;
  confidence: number | null;
  expressions: string[];
}

export interface DeceptionCueDisplay {
  label: DeceptionCueReading['label'];
  score: number;
  level: DeceptionCueLevel;
  color: string;
  signals: string[];
  blinkRatePerMin: number;
  calibrated: boolean;
}

export const WEBCAM_PIP_ASPECT = 0.62;
const WEBCAM_PIP_FOOTER_ESTIMATE_PX = 86;
const WEBCAM_PIP_WIDTH_STORAGE_KEY = 'face-to-face-webcam-pip-width-v1';

function loadPersistedWebcamPipWidth(): number | null {
  if (typeof window === 'undefined') return null;
  try {
    const raw = window.localStorage.getItem(WEBCAM_PIP_WIDTH_STORAGE_KEY);
    if (!raw) return null;
    const parsed = Number(raw);
    if (Number.isFinite(parsed) && parsed >= 124 && parsed <= 520) {
      return Math.round(parsed);
    }
  } catch {
    // Ignore storage errors
  }
  return null;
}

function savePersistedWebcamPipWidth(width: number | null): void {
  if (typeof window === 'undefined') return;
  try {
    if (width === null) {
      window.localStorage.removeItem(WEBCAM_PIP_WIDTH_STORAGE_KEY);
    } else {
      window.localStorage.setItem(WEBCAM_PIP_WIDTH_STORAGE_KEY, String(Math.round(width)));
    }
  } catch {
    // Ignore storage quota errors
  }
}

/**
 * Formats the user's live mood and active micro-expression from MediaPipe presence data.
 * Returns null when no face is detected (no "Searching" placeholder text).
 */
export function describeUserMoodAndMicroExpression(
  visualPresence: VisualPresenceData | null,
): UserMoodMicroExpression | null {
  if (!visualPresence?.faceDetected) return null;

  const smile = visualPresence.smileScore ?? 0;
  const frown = visualPresence.frownScore ?? 0;
  const browLift = visualPresence.browLiftScore ?? 0;
  const browFurrow = visualPresence.browFurrowScore ?? 0;
  const squint = visualPresence.squintScore ?? 0;
  const surprise = visualPresence.surpriseScore ?? 0;
  const lipCompression = visualPresence.lipCompressionScore ?? 0;
  const gazeAversion = visualPresence.gazeAversionScore ?? 0;
  const noseSneer = visualPresence.noseSneerScore ?? 0;
  const smirk = visualPresence.smirkScore ?? 0;
  const browAsymmetry = visualPresence.browAsymmetryScore ?? 0;
  const mouthPucker = visualPresence.mouthPuckerScore ?? 0;
  const emotion = visualPresence.detectedEmotion ?? 'neutral';

  let mood = 'Calm';
  let color = '#6ee7b7';
  if (emotion === 'amused') {
    mood = 'Amused';
    color = '#6ee7b7';
  } else if (emotion === 'happy' || (emotion === 'neutral' && smile > 0.32)) {
    mood = 'Happy';
    color = '#6ee7b7';
  } else if (emotion === 'disgusted') {
    mood = 'Disgusted';
    color = '#fbbf24';
  } else if (emotion === 'angry') {
    mood = 'Angry';
    color = '#fb7185';
  } else if (emotion === 'skeptical') {
    mood = 'Skeptical';
    color = '#c4b5fd';
  } else if (emotion === 'stressed') {
    mood = 'Stressed';
    color = '#fca5a5';
  } else if (emotion === 'sad') {
    mood = 'Sad';
    color = '#93c5fd';
  } else if (emotion === 'frowning') {
    mood = 'Frowning';
    color = '#fcd34d';
  } else if (emotion === 'concerned') {
    mood = 'Concerned';
    color = '#fcd34d';
  } else if (emotion === 'surprised') {
    mood = 'Surprised';
    color = '#93c5fd';
  } else if (emotion === 'focused') {
    mood = 'Focused';
    color = '#93c5fd';
  }

  let microExpression = 'Eye Contact';
  if (surprise > 0.34) {
    microExpression = 'Wide Eyes';
  } else if (noseSneer > 0.3 && smile < 0.28) {
    microExpression = 'Nose Wrinkle';
  } else if (smile > 0.36 && squint > 0.24 && smirk < 0.36) {
    microExpression = 'Eye Crinkle';
  } else if (smirk > 0.3 && smile < 0.42) {
    microExpression = 'Asymmetric Smirk';
  } else if (browAsymmetry > 0.3 && smile < 0.36) {
    microExpression = 'Raised Eyebrow';
  } else if (smile > 0.22) {
    microExpression = 'Smile';
  } else if (frown > 0.24 && browFurrow > 0.22) {
    microExpression = 'Frown + Furrow';
  } else if (frown > 0.22) {
    microExpression = 'Lip Frown';
  } else if (lipCompression > 0.32) {
    microExpression = 'Lip Press';
  } else if (mouthPucker > 0.35) {
    microExpression = 'Lip Pucker';
  } else if (browFurrow > 0.25) {
    microExpression = 'Brow Furrow';
  } else if (browLift > 0.26) {
    microExpression = 'Brow Lift';
  } else if (squint > 0.26) {
    microExpression = 'Squint';
  } else if (gazeAversion > 0.36) {
    microExpression = 'Gaze Aversion';
  }

  const expressions =
    visualPresence.activeExpressions && visualPresence.activeExpressions.length > 0
      ? visualPresence.activeExpressions
      : [microExpression];
  const confidence =
    typeof visualPresence.emotionConfidence === 'number' &&
    visualPresence.emotionConfidence > 0
      ? Math.round(visualPresence.emotionConfidence * 100)
      : null;

  return { mood, microExpression, color, confidence, expressions };
}

/**
 * Formats the on-device deception/stress cue reading for compact display inside the camera PiP.
 */
export function describeDeceptionCueDisplay(
  visualPresence: VisualPresenceData | null,
): DeceptionCueDisplay | null {
  if (!visualPresence?.faceDetected || !visualPresence.deceptionCues) return null;
  const dc = visualPresence.deceptionCues;
  const color =
    dc.level === 'high' ? '#fb7185' : dc.level === 'elevated' ? '#fbbf24' : '#34d399';
  return {
    label: dc.label,
    score: dc.score,
    level: dc.level,
    color,
    signals: dc.signals,
    blinkRatePerMin: dc.blinkRatePerMin,
    calibrated: dc.calibrated,
  };
}

/**
 * Clamps the camera widget width and derived video height strictly within safe screen bounds
 * so resizing can never collapse the footer or overflow the viewport.
 */
export function clampWebcamPipSize(
  requestedWidth: number,
  stageSize: Size2D,
  insets: ViewportInsets,
): { width: number; mediaHeight: number; totalHeight: number } {
  const minWidth = stageSize.width <= 640 ? 124 : 144;
  const maxByViewportWidth = Math.max(minWidth, stageSize.width - insets.left - insets.right);
  const maxMediaHeight = Math.max(
    Math.round(minWidth * WEBCAM_PIP_ASPECT),
    Math.floor(stageSize.height * 0.6) - WEBCAM_PIP_FOOTER_ESTIMATE_PX,
  );
  const maxByViewportHeight = Math.max(minWidth, Math.floor(maxMediaHeight / WEBCAM_PIP_ASPECT));
  const maxWidth = Math.min(520, maxByViewportWidth, maxByViewportHeight);

  const width = Math.round(Math.min(maxWidth, Math.max(minWidth, requestedWidth)));
  const mediaHeight = Math.round(width * WEBCAM_PIP_ASPECT);
  return {
    width,
    mediaHeight,
    totalHeight: mediaHeight + WEBCAM_PIP_FOOTER_ESTIMATE_PX,
  };
}

/**
 * Clamps the camera widget position strictly within the stage viewport bounds so
 * dragging or resizing can never overflow the widget off any edge of the screen.
 */
export function clampWebcamPipPosition(
  pos: Point2D,
  widgetSize: Size2D,
  stageSize: Size2D,
  insets: ViewportInsets,
): Point2D {
  const minX = insets.left;
  const maxX = Math.max(minX, stageSize.width - widgetSize.width - insets.right);
  const minY = insets.top;
  const maxY = Math.max(minY, stageSize.height - widgetSize.height - insets.bottom);
  return {
    x: Math.min(maxX, Math.max(minX, pos.x)),
    y: Math.min(maxY, Math.max(minY, pos.y)),
  };
}

/**
 * Computes the lower-left and lower-right pinned corner coordinates for the widget.
 */
export function getWebcamPipCornerAnchors(
  widgetSize: Size2D,
  stageSize: Size2D,
  insets: ViewportInsets,
): { bottomLeft: Point2D; bottomRight: Point2D } {
  const bottomLeft = clampWebcamPipPosition(
    { x: insets.left, y: stageSize.height - widgetSize.height - insets.bottom },
    widgetSize,
    stageSize,
    insets,
  );
  const bottomRight = clampWebcamPipPosition(
    {
      x: stageSize.width - widgetSize.width - insets.right,
      y: stageSize.height - widgetSize.height - insets.bottom,
    },
    widgetSize,
    stageSize,
    insets,
  );
  return { bottomLeft, bottomRight };
}

/**
 * Clamps a dropped drag coordinate to the screen and snaps/pins to lower-left or
 * lower-right when released within the magnetic corner snap radius.
 */
export function resolveWebcamPipDropPosition(
  pos: Point2D,
  widgetSize: Size2D,
  stageSize: Size2D,
  insets: ViewportInsets,
  snapRadius = 72,
): { mode: WebcamPipPinMode; position: Point2D } {
  const clamped = clampWebcamPipPosition(pos, widgetSize, stageSize, insets);
  const { bottomLeft, bottomRight } = getWebcamPipCornerAnchors(widgetSize, stageSize, insets);

  const distLeft = Math.hypot(clamped.x - bottomLeft.x, clamped.y - bottomLeft.y);
  const distRight = Math.hypot(clamped.x - bottomRight.x, clamped.y - bottomRight.y);

  if (distLeft <= snapRadius && distLeft <= distRight) {
    return { mode: 'pin-bottom-left', position: bottomLeft };
  }
  if (distRight <= snapRadius) {
    return { mode: 'pin-bottom-right', position: bottomRight };
  }
  return { mode: 'free', position: clamped };
}

/**
 * Projects a normalized MediaPipe bounding box ([0..1] in source video space) onto a
 * CSS `object-fit: cover` canvas, accounting for aspect-ratio cropping and horizontal mirror.
 */
export function projectNormalizedBoxToCoverCanvas(
  box: NormalizedBox,
  videoWidth: number,
  videoHeight: number,
  canvasWidth: number,
  canvasHeight: number,
  mirrored = true,
): { x: number; y: number; width: number; height: number } {
  const vw = videoWidth > 0 ? videoWidth : canvasWidth || 1;
  const vh = videoHeight > 0 ? videoHeight : canvasHeight || 1;
  const scale = Math.max(canvasWidth / vw, canvasHeight / vh);
  const renderedW = vw * scale;
  const renderedH = vh * scale;
  const offsetX = (canvasWidth - renderedW) * 0.5;
  const offsetY = (canvasHeight - renderedH) * 0.5;

  const normX = mirrored ? 1 - (box.x + box.width) : box.x;
  return {
    x: offsetX + normX * renderedW,
    y: offsetY + box.y * renderedH,
    width: box.width * renderedW,
    height: box.height * renderedH,
  };
}

export function projectNormalizedPointToCoverCanvas(
  point: NormalizedPoint,
  videoWidth: number,
  videoHeight: number,
  canvasWidth: number,
  canvasHeight: number,
  mirrored = true,
): Point2D {
  const vw = videoWidth > 0 ? videoWidth : canvasWidth || 1;
  const vh = videoHeight > 0 ? videoHeight : canvasHeight || 1;
  const scale = Math.max(canvasWidth / vw, canvasHeight / vh);
  const renderedW = vw * scale;
  const renderedH = vh * scale;
  const offsetX = (canvasWidth - renderedW) * 0.5;
  const offsetY = (canvasHeight - renderedH) * 0.5;
  const normX = mirrored ? 1 - point.x : point.x;
  return {
    x: offsetX + normX * renderedW,
    y: offsetY + point.y * renderedH,
  };
}

function computeResponsiveInsets(stageWidth: number): ViewportInsets {
  if (stageWidth <= 640) {
    return { top: 64, right: 12, bottom: 162, left: 12 };
  }
  if (stageWidth <= 820) {
    return { top: 68, right: 14, bottom: 108, left: 14 };
  }
  return { top: 72, right: 20, bottom: 24, left: 20 };
}

function computeDragBoundsInsets(stageWidth: number): ViewportInsets {
  const side = stageWidth <= 640 ? 10 : 12;
  return { top: 12, right: side, bottom: 12, left: side };
}

type ResizeCorner = 'top-right' | 'top-left' | 'bottom-right';

interface WebcamPipWidgetProps {
  webcamEnabled: boolean;
  debugMode: boolean;
  emotionTrackingEnabled?: boolean;
  lieDetectionEnabled?: boolean;
  webcamVideoRef: React.RefObject<HTMLVideoElement | null>;
  visualPresence: VisualPresenceData | null;
}

export const WebcamPipWidget: React.FC<WebcamPipWidgetProps> = ({
  webcamEnabled,
  debugMode,
  emotionTrackingEnabled = true,
  lieDetectionEnabled = true,
  webcamVideoRef,
  visualPresence,
}) => {
  const pipRef = useRef<HTMLDivElement | null>(null);
  const mediaRef = useRef<HTMLDivElement | null>(null);
  const debugCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const [pinMode, setPinMode] = useState<WebcamPipPinMode>('pin-bottom-left');
  const [freePos, setFreePos] = useState<Point2D | null>(null);
  const [customWidth, setCustomWidth] = useState<number | null>(loadPersistedWebcamPipWidth);
  const [mediaBoxSize, setMediaBoxSize] = useState<Size2D>({ width: 0, height: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const [isResizing, setIsResizing] = useState(false);
  const [snapPreview, setSnapPreview] = useState<'pin-bottom-left' | 'pin-bottom-right' | null>(
    null,
  );

  const dragStateRef = useRef<{
    pointerId: number;
    startClientX: number;
    startClientY: number;
    startPos: Point2D;
    widgetSize: Size2D;
    stageSize: Size2D;
    pinInsets: ViewportInsets;
    dragInsets: ViewportInsets;
  } | null>(null);

  const resizeStateRef = useRef<{
    pointerId: number;
    corner: ResizeCorner;
    startClientX: number;
    startClientY: number;
    startWidth: number;
    stageSize: Size2D;
    dragInsets: ViewportInsets;
    startFreePos: Point2D | null;
  } | null>(null);

  const getStageAndWidgetMetrics = useCallback(() => {
    const pip = pipRef.current;
    const parent = pip?.offsetParent as HTMLElement | null;
    const stageSize: Size2D = {
      width: parent?.clientWidth ?? (typeof window !== 'undefined' ? window.innerWidth : 1280),
      height: parent?.clientHeight ?? (typeof window !== 'undefined' ? window.innerHeight : 720),
    };
    const rect = pip?.getBoundingClientRect();
    const footerEstimate = debugMode ? WEBCAM_PIP_FOOTER_ESTIMATE_PX : 0;
    const widgetSize: Size2D = {
      width: rect && rect.width > 0 ? rect.width : customWidth ?? 192,
      height:
        rect && rect.height > 0
          ? rect.height
          : Math.round((customWidth ?? 192) * WEBCAM_PIP_ASPECT) + footerEstimate,
    };
    return {
      pip,
      parent,
      stageSize,
      widgetSize,
      pinInsets: computeResponsiveInsets(stageSize.width),
      dragInsets: computeDragBoundsInsets(stageSize.width),
    };
  }, [customWidth, debugMode]);

  // Observe live video container size so debug tracking boxes redraw immediately when resized
  useEffect(() => {
    const media = mediaRef.current;
    if (!media || typeof ResizeObserver === 'undefined') return;
    const updateSize = () => {
      const w = media.clientWidth;
      const h = media.clientHeight;
      if (w > 0 && h > 0) {
        setMediaBoxSize((prev) =>
          prev.width === w && prev.height === h ? prev : { width: w, height: h },
        );
      }
    };
    updateSize();
    const ro = new ResizeObserver(updateSize);
    ro.observe(media);
    return () => ro.disconnect();
  }, [webcamEnabled]);

  // Re-clamp custom size and free position on viewport resize so the widget can never overflow
  useEffect(() => {
    if (!webcamEnabled) return;

    const handleResize = () => {
      const { widgetSize, stageSize, dragInsets } = getStageAndWidgetMetrics();
      let effectiveSize = widgetSize;
      if (customWidth !== null) {
        const clampedSize = clampWebcamPipSize(customWidth, stageSize, dragInsets);
        effectiveSize = { width: clampedSize.width, height: clampedSize.totalHeight };
        if (clampedSize.width !== customWidth) {
          setCustomWidth(clampedSize.width);
          savePersistedWebcamPipWidth(clampedSize.width);
        }
      }
      if (pinMode === 'free' && freePos) {
        setFreePos((prev) => {
          if (!prev) return prev;
          const clamped = clampWebcamPipPosition(prev, effectiveSize, stageSize, dragInsets);
          if (Math.abs(clamped.x - prev.x) < 0.5 && Math.abs(clamped.y - prev.y) < 0.5) {
            return prev;
          }
          return clamped;
        });
      }
    };

    window.addEventListener('resize', handleResize);
    return () => window.removeEventListener('resize', handleResize);
  }, [webcamEnabled, pinMode, freePos, customWidth, getStageAndWidgetMetrics]);

  // Draw head (brown) and eye (small green) tracking boxes when debugMode is enabled
  useEffect(() => {
    const canvas = debugCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const video = webcamVideoRef.current;
    const cssWidth = mediaBoxSize.width || video?.clientWidth || canvas.clientWidth || 0;
    const cssHeight = mediaBoxSize.height || video?.clientHeight || canvas.clientHeight || 0;
    if (cssWidth <= 0 || cssHeight <= 0) return;

    const dpr = typeof window !== 'undefined' ? Math.min(window.devicePixelRatio || 1, 2) : 1;
    const targetW = Math.round(cssWidth * dpr);
    const targetH = Math.round(cssHeight * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssWidth, cssHeight);

    if (!webcamEnabled || !debugMode || !visualPresence?.faceDetected || !visualPresence.debugBoxes) {
      return;
    }

    const vw = video?.videoWidth || cssWidth;
    const vh = video?.videoHeight || cssHeight;
    const {
      headBox,
      leftEyeBox,
      rightEyeBox,
      mouthBox,
      leftIris,
      rightIris,
      lipOuterContour,
      lipInnerContour,
    } = visualPresence.debugBoxes;

    // 1. Brown bounding box around the head
    const headRect = projectNormalizedBoxToCoverCanvas(headBox, vw, vh, cssWidth, cssHeight, true);
    ctx.save();
    ctx.lineJoin = 'round';
    ctx.strokeStyle = 'rgba(0, 0, 0, 0.55)';
    ctx.lineWidth = 3.6;
    ctx.strokeRect(headRect.x, headRect.y, headRect.width, headRect.height);

    ctx.strokeStyle = '#b56b35';
    ctx.lineWidth = 2.2;
    ctx.strokeRect(headRect.x, headRect.y, headRect.width, headRect.height);
    ctx.restore();

    // 2. Small green bounding boxes around both eyes (+ green iris tracking dots)
    const drawEyeBox = (eyeBox: NormalizedBox, iris?: NormalizedPoint) => {
      const rect = projectNormalizedBoxToCoverCanvas(eyeBox, vw, vh, cssWidth, cssHeight, true);
      ctx.save();
      ctx.lineJoin = 'round';
      ctx.strokeStyle = 'rgba(0, 0, 0, 0.55)';
      ctx.lineWidth = 3.2;
      ctx.strokeRect(rect.x, rect.y, rect.width, rect.height);

      ctx.strokeStyle = '#22c55e';
      ctx.lineWidth = 1.9;
      ctx.strokeRect(rect.x, rect.y, rect.width, rect.height);

      if (iris) {
        const pt = projectNormalizedPointToCoverCanvas(iris, vw, vh, cssWidth, cssHeight, true);
        ctx.fillStyle = '#4ade80';
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, 2.0, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    };

    drawEyeBox(leftEyeBox, leftIris);
    drawEyeBox(rightEyeBox, rightIris);

    // 3. Yellow/orange bounding box around the mouth + live outer/inner lip tracking contours
    if (mouthBox) {
      const mouthRect = projectNormalizedBoxToCoverCanvas(
        mouthBox,
        vw,
        vh,
        cssWidth,
        cssHeight,
        true,
      );
      ctx.save();
      ctx.lineJoin = 'round';
      ctx.strokeStyle = 'rgba(0, 0, 0, 0.55)';
      ctx.lineWidth = 3.3;
      ctx.strokeRect(mouthRect.x, mouthRect.y, mouthRect.width, mouthRect.height);

      const mouthGrad = ctx.createLinearGradient(
        mouthRect.x,
        mouthRect.y,
        mouthRect.x + mouthRect.width,
        mouthRect.y + mouthRect.height,
      );
      mouthGrad.addColorStop(0, '#facc15');
      mouthGrad.addColorStop(1, '#f97316');
      ctx.strokeStyle = mouthGrad;
      ctx.lineWidth = 2.0;
      ctx.strokeRect(mouthRect.x, mouthRect.y, mouthRect.width, mouthRect.height);

      const drawLipLoop = (
        contour: NormalizedPoint[] | undefined,
        strokeStyle: string,
        lineWidth: number,
      ) => {
        if (!contour || contour.length < 3) return;
        ctx.beginPath();
        contour.forEach((pt, idx) => {
          const projected = projectNormalizedPointToCoverCanvas(
            pt,
            vw,
            vh,
            cssWidth,
            cssHeight,
            true,
          );
          if (idx === 0) {
            ctx.moveTo(projected.x, projected.y);
          } else {
            ctx.lineTo(projected.x, projected.y);
          }
        });
        ctx.closePath();
        ctx.strokeStyle = strokeStyle;
        ctx.lineWidth = lineWidth;
        ctx.stroke();
      };

      drawLipLoop(lipOuterContour, 'rgba(253, 224, 71, 0.92)', 1.25);
      drawLipLoop(lipInnerContour, 'rgba(251, 146, 60, 0.88)', 1.0);

      // Highlight left/right mouth corners (landmarks #61 and #291 -> indices 0 and 10)
      if (lipOuterContour && lipOuterContour.length >= 11) {
        ctx.fillStyle = '#fef08a';
        for (const cornerIdx of [0, 10]) {
          const pt = projectNormalizedPointToCoverCanvas(
            lipOuterContour[cornerIdx],
            vw,
            vh,
            cssWidth,
            cssHeight,
            true,
          );
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, 1.8, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.restore();
    }
  }, [webcamEnabled, debugMode, visualPresence, webcamVideoRef, mediaBoxSize]);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 && e.pointerType === 'mouse') return;
    if ((e.target as HTMLElement | null)?.closest('button, .webcam-pip-resize-handle')) return;

    const { pip, parent, stageSize, widgetSize, pinInsets, dragInsets } =
      getStageAndWidgetMetrics();
    if (!pip) return;

    const pipRect = pip.getBoundingClientRect();
    const parentRect = parent?.getBoundingClientRect() ?? { left: 0, top: 0 };
    const startPos = clampWebcamPipPosition(
      {
        x: pipRect.left - parentRect.left,
        y: pipRect.top - parentRect.top,
      },
      widgetSize,
      stageSize,
      dragInsets,
    );

    dragStateRef.current = {
      pointerId: e.pointerId,
      startClientX: e.clientX,
      startClientY: e.clientY,
      startPos,
      widgetSize,
      stageSize,
      pinInsets,
      dragInsets,
    };

    try {
      pip.setPointerCapture(e.pointerId);
    } catch {
      // Synthetic pointer events in tests may not support pointer capture
    }

    setPinMode('free');
    setFreePos(startPos);
    setIsDragging(true);
    setSnapPreview(null);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragStateRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;

    const rawNext: Point2D = {
      x: drag.startPos.x + (e.clientX - drag.startClientX),
      y: drag.startPos.y + (e.clientY - drag.startClientY),
    };
    const clamped = clampWebcamPipPosition(
      rawNext,
      drag.widgetSize,
      drag.stageSize,
      drag.dragInsets,
    );
    setFreePos(clamped);

    const dropPreview = resolveWebcamPipDropPosition(
      clamped,
      drag.widgetSize,
      drag.stageSize,
      drag.pinInsets,
    );
    setSnapPreview(dropPreview.mode === 'free' ? null : dropPreview.mode);
  };

  const finishDrag = (e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragStateRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    dragStateRef.current = null;

    try {
      pipRef.current?.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore if pointer capture already released
    }

    const rawNext: Point2D = {
      x: drag.startPos.x + (e.clientX - drag.startClientX),
      y: drag.startPos.y + (e.clientY - drag.startClientY),
    };
    const clamped = clampWebcamPipPosition(
      rawNext,
      drag.widgetSize,
      drag.stageSize,
      drag.dragInsets,
    );
    const resolved = resolveWebcamPipDropPosition(
      clamped,
      drag.widgetSize,
      drag.stageSize,
      drag.pinInsets,
    );

    setIsDragging(false);
    setSnapPreview(null);
    if (resolved.mode === 'pin-bottom-left' || resolved.mode === 'pin-bottom-right') {
      setPinMode(resolved.mode);
      setFreePos(null);
    } else {
      setPinMode('free');
      setFreePos(resolved.position);
    }
  };

  const resizeCorner: ResizeCorner =
    pinMode === 'pin-bottom-left'
      ? 'top-right'
      : pinMode === 'pin-bottom-right'
        ? 'top-left'
        : 'bottom-right';

  const handleResizePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0 && e.pointerType === 'mouse') return;
    e.stopPropagation();

    const { stageSize, widgetSize, dragInsets } = getStageAndWidgetMetrics();
    resizeStateRef.current = {
      pointerId: e.pointerId,
      corner: resizeCorner,
      startClientX: e.clientX,
      startClientY: e.clientY,
      startWidth: widgetSize.width,
      stageSize,
      dragInsets,
      startFreePos: freePos,
    };

    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // Ignore synthetic events
    }
    setIsResizing(true);
  };

  const handleResizePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const rs = resizeStateRef.current;
    if (!rs || rs.pointerId !== e.pointerId) return;
    e.stopPropagation();

    const dx = e.clientX - rs.startClientX;
    const dy = e.clientY - rs.startClientY;

    // Combine horizontal and vertical drag into intuitive diagonal scaling per corner
    let deltaWidth = 0;
    if (rs.corner === 'top-right') {
      deltaWidth = (dx - dy / WEBCAM_PIP_ASPECT) * 0.5;
    } else if (rs.corner === 'top-left') {
      deltaWidth = (-dx - dy / WEBCAM_PIP_ASPECT) * 0.5;
    } else {
      deltaWidth = (dx + dy / WEBCAM_PIP_ASPECT) * 0.5;
    }

    const nextSize = clampWebcamPipSize(rs.startWidth + deltaWidth, rs.stageSize, rs.dragInsets);
    setCustomWidth(nextSize.width);

    if (pinMode === 'free' && rs.startFreePos) {
      const clampedPos = clampWebcamPipPosition(
        rs.startFreePos,
        { width: nextSize.width, height: nextSize.totalHeight },
        rs.stageSize,
        rs.dragInsets,
      );
      setFreePos(clampedPos);
    }
  };

  const finishResize = (e: React.PointerEvent<HTMLDivElement>) => {
    const rs = resizeStateRef.current;
    if (!rs || rs.pointerId !== e.pointerId) return;
    e.stopPropagation();
    resizeStateRef.current = null;
    try {
      e.currentTarget.releasePointerCapture(e.pointerId);
    } catch {
      // Ignore
    }
    const dx = e.clientX - rs.startClientX;
    const dy = e.clientY - rs.startClientY;
    let deltaWidth = 0;
    if (rs.corner === 'top-right') {
      deltaWidth = (dx - dy / WEBCAM_PIP_ASPECT) * 0.5;
    } else if (rs.corner === 'top-left') {
      deltaWidth = (-dx - dy / WEBCAM_PIP_ASPECT) * 0.5;
    } else {
      deltaWidth = (dx + dy / WEBCAM_PIP_ASPECT) * 0.5;
    }
    const nextSize = clampWebcamPipSize(rs.startWidth + deltaWidth, rs.stageSize, rs.dragInsets);
    setCustomWidth(nextSize.width);
    savePersistedWebcamPipWidth(nextSize.width);
    setIsResizing(false);
  };

  const handleResetSize = (e: React.MouseEvent<HTMLDivElement>) => {
    e.stopPropagation();
    setCustomWidth(null);
    savePersistedWebcamPipWidth(null);
  };

  const handlePinCorner = (corner: 'pin-bottom-left' | 'pin-bottom-right') => {
    setPinMode(corner);
    setFreePos(null);
    setSnapPreview(null);
  };

  const showTrackingDetails = debugMode;
  const reading =
    showTrackingDetails && emotionTrackingEnabled
      ? describeUserMoodAndMicroExpression(visualPresence)
      : null;
  const deceptionDisplay =
    showTrackingDetails && lieDetectionEnabled
      ? describeDeceptionCueDisplay(visualPresence)
      : null;
  const customMediaHeight =
    customWidth !== null ? Math.round(customWidth * WEBCAM_PIP_ASPECT) : undefined;

  const inlinePositionStyle: React.CSSProperties = {
    display: webcamEnabled ? 'block' : 'none',
    ...(customWidth !== null ? { width: `${customWidth}px` } : {}),
    ...(pinMode === 'free' && freePos
      ? {
          left: `${Math.round(freePos.x)}px`,
          top: `${Math.round(freePos.y)}px`,
          right: 'auto',
          bottom: 'auto',
        }
      : {}),
  };

  const deceptionBorderClass =
    showTrackingDetails && deceptionDisplay?.level === 'high'
      ? 'is-deception-high'
      : showTrackingDetails && deceptionDisplay?.level === 'elevated'
        ? 'is-deception-elevated'
        : '';

  const pinControls = (
    <span
      className={`webcam-pip-pin-controls ${showTrackingDetails ? '' : 'is-overlay'}`}
      onPointerDown={(e) => e.stopPropagation()}
    >
      <button
        type="button"
        className={`webcam-pip-pin-btn ${pinMode === 'pin-bottom-left' ? 'active' : ''}`}
        onClick={() => handlePinCorner('pin-bottom-left')}
        title="Pin camera widget to lower left"
        aria-label="Pin camera widget to lower left"
        aria-pressed={pinMode === 'pin-bottom-left'}
      >
        <CornerDownLeft size={11} />
      </button>
      <button
        type="button"
        className={`webcam-pip-pin-btn ${pinMode === 'pin-bottom-right' ? 'active' : ''}`}
        onClick={() => handlePinCorner('pin-bottom-right')}
        title="Pin camera widget to lower right"
        aria-label="Pin camera widget to lower right"
        aria-pressed={pinMode === 'pin-bottom-right'}
      >
        <CornerDownRight size={11} />
      </button>
    </span>
  );

  return (
    <div
      ref={pipRef}
      className={`webcam-pip ${
        pinMode === 'pin-bottom-right'
          ? 'is-pinned-right'
          : pinMode === 'pin-bottom-left'
            ? 'is-pinned-left'
            : 'is-free'
      } ${isDragging ? 'is-dragging' : ''} ${isResizing ? 'is-resizing' : ''} ${
        snapPreview ? 'is-snap-ready' : ''
      } ${deceptionBorderClass}`}
      style={inlinePositionStyle}
      aria-label="Draggable and resizable webcam eye tracking preview"
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={finishDrag}
      onPointerCancel={finishDrag}
    >
      <div
        ref={mediaRef}
        className="webcam-pip-media"
        style={customMediaHeight !== undefined ? { height: `${customMediaHeight}px` } : undefined}
      >
        <video ref={webcamVideoRef} muted playsInline draggable={false} />
        {debugMode && (
          <canvas
            ref={debugCanvasRef}
            className="webcam-pip-debug-canvas"
            aria-label="Eye, lip, mouth, and head tracking debug overlay"
          />
        )}
        {debugMode && visualPresence?.debugNote && !visualPresence.faceDetected && (
          <div className="webcam-pip-debug-badge" title={visualPresence.debugNote}>
            Debug: {visualPresence.debugNote}
          </div>
        )}
        {!showTrackingDetails && pinControls}
        <div
          className={`webcam-pip-resize-handle corner-${resizeCorner}`}
          role="slider"
          aria-label="Resize camera feed"
          aria-valuemin={124}
          aria-valuemax={520}
          aria-valuenow={customWidth ?? 192}
          title="Drag corner to resize camera feed (double-click to reset)"
          onPointerDown={handleResizePointerDown}
          onPointerMove={handleResizePointerMove}
          onPointerUp={finishResize}
          onPointerCancel={finishResize}
          onDoubleClick={handleResetSize}
        />
      </div>

      {showTrackingDetails && (
        <div className="webcam-pip-footer">
          <span
            className="webcam-pip-mood"
            style={{ color: reading?.color ?? 'var(--text-secondary)' }}
            title={
              reading
                ? `${reading.mood}${reading.confidence !== null ? ` (${reading.confidence}%)` : ''} - ${reading.microExpression}`
                : undefined
            }
          >
            {reading ? (
              <>
                <span
                  className="webcam-pip-status-dot"
                  style={{ backgroundColor: reading.color }}
                  aria-hidden="true"
                />
                <span className="webcam-pip-mood-label">{reading.mood}</span>
                <span className="webcam-pip-mood-sep" aria-hidden="true">
                  ·
                </span>
                <span className="webcam-pip-micro-label">{reading.microExpression}</span>
              </>
            ) : null}
          </span>

          {pinControls}
        </div>
      )}

      {showTrackingDetails && (reading || deceptionDisplay) && (
        <div className="webcam-pip-telemetry">
          {reading && reading.expressions.length > 0 && (
            <div
              className="webcam-pip-expressions"
              aria-label="Detected facial expressions"
            >
              {reading.expressions.slice(0, 3).map((exprLabel) => (
                <span key={exprLabel} className="webcam-pip-expr-chip">
                  {exprLabel}
                </span>
              ))}
            </div>
          )}

          {deceptionDisplay && (
            <div
              className={`webcam-pip-deception level-${deceptionDisplay.level}`}
              role="status"
              aria-label={`Deception cue reading: ${deceptionDisplay.label} ${deceptionDisplay.score} percent`}
              title="Experimental on-device behavioral cue meter (gaze aversion, blink spikes, lip press, facial asymmetry). Not a scientific polygraph."
            >
              <div className="webcam-pip-deception-row">
                <span
                  className="webcam-pip-deception-label"
                  style={{ color: deceptionDisplay.color }}
                >
                  <span
                    className="webcam-pip-status-dot"
                    style={{ backgroundColor: deceptionDisplay.color }}
                    aria-hidden="true"
                  />
                  <span>{deceptionDisplay.label}</span>
                </span>
                <span className="webcam-pip-deception-score">
                  {deceptionDisplay.score}%
                  {debugMode ? ` · ${deceptionDisplay.blinkRatePerMin} bpm` : ''}
                </span>
              </div>
              <div className="webcam-pip-deception-track" aria-hidden="true">
                <div
                  className="webcam-pip-deception-fill"
                  style={{
                    width: `${Math.max(4, Math.min(100, deceptionDisplay.score))}%`,
                    backgroundColor: deceptionDisplay.color,
                  }}
                />
              </div>
              {deceptionDisplay.signals.length > 0 && (
                <div className="webcam-pip-deception-signals">
                  {deceptionDisplay.signals.slice(0, 2).join(' · ')}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
