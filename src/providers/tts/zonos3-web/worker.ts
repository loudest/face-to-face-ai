// Engine worker: owns the WebGPU device and ZONOS3-Mini models, serving the v2 TTS API one request at a time.
// The codec's host half (iSTFT, mixer, resampler) runs in the codec worker behind `codecPort`.
/// <reference lib="webworker" />
import type { Engine, Decoder, DefaultVoice } from './api/engine';
import { loadEmbeddingVector } from './api/speakers';
import { Api } from './api/router';
import { Backbone } from './backbone';
import { BLOCK_FRAMES, ZacStream } from './zac';
import { RefEncoder } from './encoder';
import { parseGguf } from './gguf';
import { Gpu, initGpu } from './gpu/device';
import {
  batchProgress,
  cachedFetchBytes,
  cachedFetchText,
  fetchJson,
  loadModel,
  type LoadProgress,
} from './gpu/weights';
import { loadReferenceCodes } from './npy';
import { buildPrompt, modelHp, NCB, type ModelHp } from './prompt';
import { LaciHeads } from './request/laci';
import { controlsDocument, loadSteer, type SteerBundle } from './request/steer';
import { defaultSampling } from './sampler';
import { SpeakerEncoder } from './speaker';
import { RemoteSpecSink } from './spec-sink';
import { isConstrainedMobileBrowser } from '../../../core/PlatformProfile';
import { createTokenizer } from './tokenizer';

declare const self: DedicatedWorkerGlobalScope;

export type InMsg =
  | { type: 'init'; base: string; cache: boolean; voicesPcm: Record<string, Float32Array>; codecPort: MessagePort }
  | {
    type: 'req';
    id: number;
    method: string;
    path: string;
    headers: Record<string, string>;
    body: ArrayBuffer | null;
    pcm?: Float32Array;
    pcmSeconds?: number;
  }
  | { type: 'abort'; id: number }
  | { type: 'dispose' };

export type OutMsg =
  | ({ type: 'progress' } & LoadProgress)
  | { type: 'status'; phase: 'voices' | 'weights' | 'compiling'; message: string }
  | { type: 'ready' }
  | { type: 'disposed' }
  | { type: 'fatal'; message: string }
  | { type: 'res'; id: number; status: number; headers: Record<string, string> }
  | { type: 'chunk'; id: number; data: ArrayBuffer }
  | { type: 'end'; id: number };

const post = (m: OutMsg, transfer: Transferable[] = []) => self.postMessage(m, transfer);

let api: Api | null = null;
let gpuDevice: GPUDevice | null = null;
const aborted = new Set<number>();
let queue: Promise<void> = Promise.resolve();

/** A companion GGUF, or null when the export has none (404). */
async function companion(base: string, name: string, cache: boolean): Promise<ArrayBuffer | null> {
  return cachedFetchBytes(new URL('companions/' + name, base).href, cache);
}

/** laci/index.json and every heads file it names; empty without LACI heads (404). */
async function loadLaci(base: string, cache: boolean): Promise<Map<string, LaciHeads>> {
  const out = new Map<string, LaciHeads>();
  const indexText = await cachedFetchText(new URL('laci/index.json', base).href, cache);
  if (!indexText) return out;
  const index = JSON.parse(indexText) as Record<string, string>;
  const files = new Map<string, LaciHeads>();
  for (const f of new Set(Object.values(index))) {
    const text = await cachedFetchText(new URL('laci/' + f, base).href, cache);
    if (text) files.set(f, LaciHeads.parse(text, f));
  }
  for (const [lang, f] of Object.entries(index)) {
    const heads = files.get(f);
    if (heads) out.set(lang, heads);
  }
  return out;
}

/** The default decoder's model directory `zac` comes from this GGUF. */
const DEFAULT_DECODER_CHECKPOINT = 'zac-keep2.gguf';

function decoderId(meta: Record<string, unknown>, dir: string): string {
  const id = meta['head.variant'];
  if (typeof id !== 'string' || !id) {
    throw new Error(`${dir}: no head.variant in its manifest`);
  }
  return id;
}

async function init(
  base: string,
  cache: boolean,
  voicesPcm: Record<string, Float32Array>,
  codecPort: MessagePort,
): Promise<void> {
  const device = await initGpu((message) => post({ type: 'fatal', message }));
  gpuDevice = device;
  const gpu = new Gpu(device);
  const progress = (p: LoadProgress) => post({ type: 'progress', ...p });

  post({ type: 'status', phase: 'voices', message: 'Loading ZONOS3-Mini voice embeddings and steering controls...' });
  const voicesBase = new URL('voices/', base).href;
  const voicesRaw = await fetchJson<
    { id: string; label: string; file: string; codes: string; embedding: string }[]
  >(voicesBase + 'voices.json', cache);

  const fetchVoiceAsset = async (rel: string): Promise<ArrayBuffer> => {
    const url = new URL(rel, voicesBase).href;
    const buf = await cachedFetchBytes(url, cache);
    if (!buf) throw new Error(`failed to fetch ${url}: 404`);
    return buf;
  };
  const resolvedVoiceFiles = await Promise.all(
    voicesRaw.map((v) => Promise.all([fetchVoiceAsset(v.codes), fetchVoiceAsset(v.embedding)])),
  );

  post({ type: 'status', phase: 'weights', message: 'Loading ZONOS3-Mini WebGPU weights (~920 MB cached locally)...' });
  const boot = await batchProgress(base, ['backbone', 'zac'], progress);
  const bbw = await loadModel(gpu, base, 'backbone', boot, cache);
  const zacw = await loadModel(gpu, base, 'zac', boot, cache);
  const hp = modelHp(bbw.meta);

  const voices: DefaultVoice[] = resolvedVoiceFiles.map(([codes, emb], i) => {
    const v = voicesRaw[i];
    return {
      id: v.id,
      label: v.label,
      file: v.file,
      pcm: voicesPcm[v.id] ?? null,
      codes: loadReferenceCodes(codes),
      embedding: hp.speakerDim > 0 ? loadEmbeddingVector(new Uint8Array(emb), hp.speakerDim, v.embedding) : null,
    };
  });

  const steerBuf = await companion(base, 'steer.gguf', cache);
  const steer: SteerBundle | null = steerBuf
    ? loadSteer(parseGguf(steerBuf), { nEmbd: hp.nEmbd, nLayer: hp.nLayer, speakerDim: hp.speakerDim })
    : null;
  const laci = await loadLaci(base, cache);

  post({ type: 'status', phase: 'compiling', message: 'Compiling ZONOS3-Mini WebGPU shaders...' });
  const mobileMode = isConstrainedMobileBrowser();
  const steerSources = steer ? steer.sources : [];
  const backbone = new Backbone(
    gpu,
    bbw,
    steerSources,
    null,
    mobileMode ? { prefillChunk: 32, contextCapacity: 1024 } : {},
  );
  // On mobile/iOS browsers, keep ZAC codec matrices in compact Q8 instead of repacking to F16 (h8),
  // saving ~160 MB of GPU VRAM and avoiding shader tuning spikes, and cap frame history to 512 (~34s/chunk).
  const zac = await ZacStream.create(
    gpu,
    zacw,
    (p) => new RemoteSpecSink(codecPort, p),
    mobileMode ? { skinny: 'q8', large: 'q8' } : undefined,
    mobileMode ? { maxFrames: 512 } : undefined,
  );
  const tokenizer = createTokenizer();
  await warmup(backbone, zac, hp, mobileMode);

  const decoders: Decoder[] = [
    {
      id: decoderId(zacw.meta, 'zac'),
      checkpoint: DEFAULT_DECODER_CHECKPOINT,
      headroomDb: Number(zacw.meta.headroom_db ?? 3),
      codec: async () => zac,
    },
  ];

  let spk: Promise<SpeakerEncoder> | null = null;
  let ref: Promise<RefEncoder> | null = null;
  const engine: Engine = {
    hp,
    modelFile: 'backbone-ptq.gguf',
    backbone,
    decoders,
    tokenizer,
    steer,
    controlsDoc: steer ? controlsDocument(steer, hp.speakerDim) : null,
    laci,
    voices,
    async embedSpeaker(pcm) {
      const enc = await (spk ??= batchProgress(base, ['spk'], progress)
        .then((p) => SpeakerEncoder.load(gpu, base, p, cache))
        .catch((e: unknown) => {
          spk = null;
          throw e;
        }));
      return enc.embed(pcm);
    },
    async encodeReference(pcm) {
      const enc = await (ref ??= batchProgress(base, ['encoder', 'teacher'], progress)
        .then((p) => RefEncoder.load(gpu, base, p, cache))
        .catch((e: unknown) => {
          ref = null;
          throw e;
        }));
      return enc.encode(pcm);
    },
    edit: null,
  };
  api = new Api(engine);
}

/** Runs every program the first request needs once so pipeline compilation lands before 'ready'. */
async function warmup(backbone: Backbone, zac: ZacStream, hp: ModelHp, mobileMode = false): Promise<void> {
  const tok = createTokenizer();
  const short = buildPrompt(tok, 'Hi.', { buckets: [], silencePrefill: 3 }, hp);
  if (mobileMode) {
    await backbone.prefill(0, short.ids, short.cond);
    backbone.startSampling({ sp: defaultSampling(), minFrames: 0, cfgScale: null });
    await backbone.sampleFirst(0);
    await backbone.stepSample(1, null, null, null);
    await zac.chunk(new Int32Array(NCB * BLOCK_FRAMES), 0, BLOCK_FRAMES);
    zac.reset();
    return;
  }
  const ref = buildPrompt(tok, 'Hi.', { referenceCodes: new Int32Array(300 * NCB), buckets: [], silencePrefill: 3 }, hp);
  for (const slot of [0, 1] as const) {
    await backbone.prefill(slot, short.ids, short.cond);
    await backbone.prefill(slot, ref.ids, ref.cond);
  }
  for (const cfgScale of [null, 1.5]) {
    backbone.startSampling({ sp: defaultSampling(), minFrames: 0, cfgScale });
    await backbone.sampleFirst(0);
    await backbone.stepSample(1, null, null, null);
  }
  await zac.chunk(new Int32Array(NCB * BLOCK_FRAMES), 0, BLOCK_FRAMES);
  zac.reset();
}

async function serve(m: Extract<InMsg, { type: 'req' }>): Promise<void> {
  const id = m.id;
  const sink = {
    start: (status: number, headers: Record<string, string>) => post({ type: 'res', id, status, headers }),
    chunk: (data: Uint8Array) => {
      const copy = data.slice().buffer;
      post({ type: 'chunk', id, data: copy }, [copy]);
    },
    end: () => post({ type: 'end', id }),
  };
  try {
    if (!api) {
      sink.start(503, { 'content-type': 'application/json' });
      sink.chunk(new TextEncoder().encode(JSON.stringify({ detail: 'engine not initialized' })));
      sink.end();
      return;
    }
    await api.handle(
      {
        method: m.method,
        path: m.path,
        headers: m.headers,
        body: m.body,
        pcm: m.pcm,
        pcmSeconds: m.pcmSeconds,
      },
      sink,
      () => aborted.has(id),
    );
  } finally {
    aborted.delete(id);
  }
}

self.onmessage = (ev: MessageEvent<InMsg>) => {
  const m = ev.data;
  if (m.type === 'init') {
    init(m.base, m.cache, m.voicesPcm, m.codecPort).then(
      () => post({ type: 'ready' }),
      (e) => post({ type: 'fatal', message: e instanceof Error ? e.message : String(e) }),
    );
  } else if (m.type === 'req') {
    queue = queue.then(() => serve(m));
  } else if (m.type === 'abort') {
    aborted.add(m.id);
  } else if (m.type === 'dispose') {
    api = null;
    try {
      gpuDevice?.destroy();
    } catch {
      // Ignore already-destroyed device
    }
    gpuDevice = null;
    post({ type: 'disposed' });
  }
};
