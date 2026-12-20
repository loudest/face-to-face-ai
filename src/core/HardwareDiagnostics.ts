import type { HardwareDiagnosticsReport, MobileCompatibilityReport } from './types';
import {
  isConstrainedMobileBrowser,
  isIOSDevice,
  type NavigatorLike,
} from './PlatformProfile';

interface WebGLProbeResult {
  webglSupported: boolean;
  webgl2Supported: boolean;
  webglRendererName: string;
  reason: string | null;
}

/**
 * Probes WebGL2 (with WebGL1 fallback) on an offscreen canvas and immediately releases
 * the temporary context so mobile GPU context budgets are never wasted.
 */
export function probeWebGLSupport(): WebGLProbeResult {
  if (typeof document === 'undefined' || typeof document.createElement !== 'function') {
    return {
      webglSupported: false,
      webgl2Supported: false,
      webglRendererName: 'Unavailable',
      reason: 'Browser DOM canvas is unavailable, so WebGL cannot initialize.',
    };
  }

  try {
    const canvas = document.createElement('canvas');
    let gl: WebGL2RenderingContext | WebGLRenderingContext | null = null;
    let webgl2Supported = false;

    try {
      gl = canvas.getContext('webgl2', {
        failIfMajorPerformanceCaveat: false,
      }) as WebGL2RenderingContext | null;
      if (gl) {
        webgl2Supported = true;
      }
    } catch {
      gl = null;
    }

    if (!gl) {
      try {
        gl = (canvas.getContext('webgl') ||
          canvas.getContext('experimental-webgl')) as WebGLRenderingContext | null;
      } catch {
        gl = null;
      }
    }

    if (!gl) {
      return {
        webglSupported: false,
        webgl2Supported: false,
        webglRendererName: 'Unavailable',
        reason:
          'WebGL is disabled or unsupported by this mobile browser/GPU, which is required to render the live avatar.',
      };
    }

    let rendererName = webgl2Supported ? 'WebGL2 Ready' : 'WebGL1 Ready';
    try {
      const dbg = gl.getExtension('WEBGL_debug_renderer_info');
      if (dbg) {
        const renderer = gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL);
        if (typeof renderer === 'string' && renderer.trim()) {
          rendererName = renderer.trim();
        }
      }
    } catch {
      // Ignore restricted renderer info
    }

    try {
      gl.getExtension('WEBGL_lose_context')?.loseContext();
    } catch {
      // Ignore cleanup errors
    }

    return {
      webglSupported: true,
      webgl2Supported,
      webglRendererName: rendererName,
      reason: null,
    };
  } catch (err) {
    return {
      webglSupported: false,
      webgl2Supported: false,
      webglRendererName: 'Unavailable',
      reason: `WebGL initialization failed: ${err instanceof Error ? err.message : String(err)}`,
    };
  }
}

export async function runHardwareDiagnostics(): Promise<HardwareDiagnosticsReport> {
  const warnings: string[] = [];

  let webgpuSupported = false;
  let webgpuAdapterName = 'Unavailable';
  let webgpuShaderF16 = false;
  let webgpuMaxBufferMb: number | null = null;
  let webgpuFailureReason: string | null = null;

  if (typeof navigator !== 'undefined' && 'gpu' in navigator && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter({
        powerPreference: 'high-performance',
      });
      if (adapter && typeof adapter.requestDevice === 'function') {
        webgpuSupported = true;
        webgpuShaderF16 = adapter.features.has('shader-f16');
        const maxBuf = adapter.limits?.maxBufferSize;
        if (typeof maxBuf === 'number') {
          webgpuMaxBufferMb = Math.round(maxBuf / (1024 * 1024));
        }
        const info =
          adapter.info ??
          (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : undefined);
        const parts = [info?.vendor, info?.description || info?.device || info?.architecture]
          .filter(Boolean)
          .join(' ');
        webgpuAdapterName = parts || 'WebGPU Adapter Ready';
      } else {
        webgpuFailureReason =
          'WebGPU API is exposed, but your mobile browser did not provide a compatible GPU adapter for WebLLM.';
        warnings.push(webgpuFailureReason);
      }
    } catch (err) {
      webgpuFailureReason = `WebGPU probe failed: ${err instanceof Error ? err.message : String(err)}`;
      warnings.push(webgpuFailureReason);
    }
  } else {
    webgpuFailureReason =
      'WebGPU is not available in this browser, which WebLLM requires to run the on-device AI language model.';
    warnings.push(
      'WebGPU is not available in this browser. Use Chrome/Edge 113+ or Safari/iOS with WebGPU enabled for local WebLLM.',
    );
  }

  const wasmSupported =
    typeof WebAssembly === 'object' && typeof WebAssembly.instantiate === 'function';
  const workerSupported = typeof Worker === 'function';

  let webllmUnsupportedReason: string | null = null;
  if (!webgpuSupported) {
    webllmUnsupportedReason =
      webgpuFailureReason ??
      'WebGPU is not available in this browser, which WebLLM requires for on-device inference.';
  } else if (!wasmSupported) {
    webllmUnsupportedReason =
      'WebAssembly is disabled or unavailable in this browser, which WebLLM requires for its local runtime.';
  } else if (!workerSupported) {
    webllmUnsupportedReason =
      'Web Workers are unavailable in this browser, which WebLLM requires to run local inference.';
  }
  const webllmSupported = webgpuSupported && wasmSupported && workerSupported;

  const webglProbe = probeWebGLSupport();
  if (!webglProbe.webglSupported && webglProbe.reason) {
    warnings.push(webglProbe.reason);
  }

  if (webgpuSupported && !webgpuShaderF16) {
    warnings.push(
      'Your GPU adapter does not report shader-f16 support. f16 quantized WebLLM models may fall back or fail to compile.',
    );
  }

  const crossOriginIsolated =
    typeof window !== 'undefined' ? Boolean(window.crossOriginIsolated) : false;
  const sharedArrayBufferSupported = typeof SharedArrayBuffer !== 'undefined';

  if (!crossOriginIsolated) {
    warnings.push(
      'Page is not cross-origin isolated (COOP/COEP headers). ONNX WASM workers will run single-threaded.',
    );
  }

  const audioContextSupported =
    typeof window !== 'undefined' &&
    Boolean(
      window.AudioContext ||
        (window as unknown as { webkitAudioContext?: unknown }).webkitAudioContext,
    );
  const mediaDevicesSupported =
    typeof navigator !== 'undefined' && Boolean(navigator.mediaDevices?.getUserMedia);
  const webSpeechSTTSupported =
    typeof window !== 'undefined' &&
    Boolean(window.SpeechRecognition || window.webkitSpeechRecognition);
  const webSpeechTTSSupported =
    typeof window !== 'undefined' && Boolean(window.speechSynthesis);

  const hardwareConcurrency =
    typeof navigator !== 'undefined' && navigator.hardwareConcurrency
      ? navigator.hardwareConcurrency
      : 4;
  const deviceMemoryGb =
    typeof navigator !== 'undefined' && typeof navigator.deviceMemory === 'number'
      ? navigator.deviceMemory
      : null;

  const ua = typeof navigator !== 'undefined' ? navigator.userAgent : '';
  const isChromiumRecommended = /Chrome|Edg|Chromium/.test(ua) && !/OPR/.test(ua);

  return {
    webgpuSupported,
    webgpuAdapterName,
    webgpuShaderF16,
    webgpuMaxBufferMb,
    webglSupported: webglProbe.webglSupported,
    webgl2Supported: webglProbe.webgl2Supported,
    webglRendererName: webglProbe.webglRendererName,
    wasmSupported,
    workerSupported,
    webllmSupported,
    webllmUnsupportedReason,
    webglUnsupportedReason: webglProbe.reason,
    crossOriginIsolated,
    sharedArrayBufferSupported,
    audioContextSupported,
    mediaDevicesSupported,
    webSpeechSTTSupported,
    webSpeechTTSSupported,
    hardwareConcurrency,
    deviceMemoryGb,
    isChromiumRecommended,
    warnings,
  };
}

/**
 * Evaluates on preload whether a mobile browser supports both WebLLM (WebGPU + WASM + Workers)
 * and WebGL (avatar rendering). When either requirement is missing on mobile, returns a clear
 * start-page explanation describing why this device/browser is not supported.
 */
export function evaluateMobileCompatibility(
  diagnostics: Pick<
    HardwareDiagnosticsReport,
    | 'webllmSupported'
    | 'webglSupported'
    | 'webgpuSupported'
    | 'wasmSupported'
    | 'workerSupported'
    | 'webllmUnsupportedReason'
    | 'webglUnsupportedReason'
  >,
  nav?: NavigatorLike | null,
  options?: { enforceOnDesktop?: boolean },
): MobileCompatibilityReport {
  const isMobile = isConstrainedMobileBrowser(nav);
  const enforceGate = isMobile || Boolean(options?.enforceOnDesktop);
  const webllmSupported = Boolean(diagnostics.webllmSupported);
  const webglSupported = Boolean(diagnostics.webglSupported);

  if (!enforceGate || (webllmSupported && webglSupported)) {
    return {
      isMobile,
      supported: true,
      webllmSupported,
      webglSupported,
      headline: 'Device supported',
      reasons: [],
      recommendations: [],
    };
  }

  const reasons: string[] = [];
  if (!webllmSupported) {
    reasons.push(
      diagnostics.webllmUnsupportedReason ??
        (!diagnostics.webgpuSupported
          ? 'WebLLM is not supported because this browser does not expose WebGPU hardware acceleration.'
          : !diagnostics.wasmSupported
            ? 'WebLLM is not supported because WebAssembly is unavailable in this browser.'
            : 'WebLLM is not supported because Web Workers are unavailable in this browser.'),
    );
  }
  if (!webglSupported) {
    reasons.push(
      diagnostics.webglUnsupportedReason ??
        'WebGL is not supported or is disabled on this browser, which is required for live avatar rendering.',
    );
  }

  const recommendations: string[] = isIOSDevice(nav)
    ? [
        'Update to the latest iOS version and open this page in Safari or Chrome with WebGPU and WebGL enabled (not an in-app social webview).',
        'Or open Face to Face on a desktop browser (Chrome, Edge, or Safari with WebGPU and WebGL).',
      ]
    : isMobile
      ? [
          'Use a recent Chrome or Edge mobile browser with WebGPU and WebGL hardware acceleration enabled (not an in-app webview).',
          'Or open Face to Face on a desktop browser (Chrome, Edge, or Safari with WebGPU and WebGL).',
        ]
      : [
          'Open Face to Face in Chrome 113+, Microsoft Edge 113+, or Safari 18+ with WebGPU and WebGL hardware acceleration enabled.',
          'Check that hardware acceleration is enabled in your browser settings.',
        ];

  const headline =
    !webllmSupported && !webglSupported
      ? 'WebLLM and WebGL Are Not Supported on Your Device'
      : !webllmSupported
        ? 'WebLLM Is Not Supported on Your Device'
        : 'WebGL Is Not Supported on Your Device';

  return {
    isMobile,
    supported: false,
    webllmSupported,
    webglSupported,
    headline,
    reasons,
    recommendations,
  };
}
