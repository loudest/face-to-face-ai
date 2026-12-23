import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { VRMLoaderPlugin, type VRM } from '@pixiv/three-vrm';
import type { IAvatarController } from '../core/interfaces';
import type {
  AudioPlaybackFrame,
  ConversationState,
  EmotionState,
  GestureType,
  OculusViseme,
  VisualPresenceData,
} from '../core/types';
import { getPersonaById } from '../config/personas';
import { isConstrainedMobileBrowser } from '../core/PlatformProfile';
import {
  ALL_OCULUS_VISEMES,
  OCULUS_TO_ARKIT_MAP,
  OCULUS_TO_VRM_MAP,
  sampleVisemesAtTime,
} from './PhonemeVisemeMapper';
import {
  PROCEDURAL_MORPH_COUNT,
  createProceduralPersonaRig,
  type ProceduralAvatarRig,
} from './ProceduralPersonaMesh';
import {
  createPhotorealHumanRig,
  type PhotorealHumanRig,
} from './PhotorealHumanAvatar';
import type { VisemeCue } from '../core/types';

const EMOTION_PROFILES: Record<EmotionState, Record<string, number>> = {
  neutral: {
    mouthSmileLeft: 0.1,
    mouthSmileRight: 0.1,
    cheekSquintLeft: 0.04,
    cheekSquintRight: 0.04,
  },
  warm: {
    mouthSmileLeft: 0.42,
    mouthSmileRight: 0.42,
    cheekSquintLeft: 0.28,
    cheekSquintRight: 0.28,
    eyeSquintLeft: 0.14,
    eyeSquintRight: 0.14,
    browInnerUp: 0.12,
  },
  curious: {
    mouthSmileLeft: 0.18,
    mouthSmileRight: 0.24,
    browInnerUp: 0.28,
    browOuterUpRight: 0.36,
    browOuterUpLeft: 0.14,
    eyeWideLeft: 0.18,
    eyeWideRight: 0.22,
  },
  amused: {
    mouthSmileLeft: 0.64,
    mouthSmileRight: 0.64,
    cheekSquintLeft: 0.48,
    cheekSquintRight: 0.48,
    eyeSquintLeft: 0.32,
    eyeSquintRight: 0.32,
    browOuterUpLeft: 0.16,
    browOuterUpRight: 0.16,
  },
  thoughtful: {
    mouthSmileLeft: 0.04,
    mouthSmileRight: 0.04,
    mouthFrownLeft: 0.14,
    mouthFrownRight: 0.14,
    browDownLeft: 0.22,
    browDownRight: 0.22,
    browInnerUp: 0.18,
    eyeSquintLeft: 0.12,
    eyeSquintRight: 0.12,
  },
};

const MAX_EXTERNAL_AVATAR_BYTES = 100 * 1024 * 1024; // 100 MB cap for custom GLB/VRM blobs

function assertSafeExternalModelUrl(rawUrl: string): void {
  const trimmed = rawUrl.trim();
  if (!trimmed) {
    throw new Error('External avatar URL cannot be empty.');
  }
  // Allow same-origin relative paths (e.g. "/avatars/custom.glb"), rejecting protocol-relative "//"
  if (trimmed.startsWith('/') && !trimmed.startsWith('//')) {
    return;
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error('Invalid external avatar URL.');
  }
  if (parsed.username || parsed.password) {
    throw new Error('External avatar URLs must not contain embedded credentials.');
  }
  const isLoopbackHttp =
    parsed.protocol === 'http:' &&
    (parsed.hostname === 'localhost' ||
      parsed.hostname === '127.0.0.1' ||
      parsed.hostname === '[::1]' ||
      parsed.hostname === '::1');
  if (parsed.protocol !== 'https:' && parsed.protocol !== 'blob:' && !isLoopbackHttp) {
    throw new Error('Blocked unsafe external avatar URL protocol.');
  }
}

async function assertValidExternalAvatarBlob(blob: Blob): Promise<void> {
  if (blob.size <= 0) {
    throw new Error('Custom avatar file is empty.');
  }
  if (blob.size > MAX_EXTERNAL_AVATAR_BYTES) {
    throw new Error('Custom avatar file exceeds the 100 MB safety limit.');
  }
  const headerBuf = await blob.slice(0, 4).arrayBuffer();
  const header = new Uint8Array(headerBuf);
  const isGlbMagic =
    header.length >= 4 &&
    header[0] === 0x67 && // 'g'
    header[1] === 0x6c && // 'l'
    header[2] === 0x54 && // 'T'
    header[3] === 0x46; // 'F'
  const isJsonStart = header.length >= 1 && (header[0] === 0x7b || header[0] === 0x20 || header[0] === 0x0a);
  if (!isGlbMagic && !isJsonStart) {
    throw new Error('Invalid avatar file format. Expected a valid .glb or .vrm binary (glTF header).');
  }
}

interface ExternalModelState {
  format: 'glb' | 'vrm';
  label: string;
  scene: THREE.Object3D;
  vrm: VRM | null;
  morphMeshes: THREE.Mesh[];
  morphTargetCount: number;
  hasOculusVisemes: boolean;
  hasArkit: boolean;
  headBone: THREE.Object3D | null;
  neckBone: THREE.Object3D | null;
  chestBone: THREE.Object3D | null;
  leftEyeBone: THREE.Object3D | null;
  rightEyeBone: THREE.Object3D | null;
  baseHeadQuat: THREE.Quaternion;
  baseNeckQuat: THREE.Quaternion;
}

/**
 * 60 FPS Three.js real-time 3D avatar & facial animation controller.
 * Drives both the built-in studio-sculpted morph-target persona rig and any
 * user-supplied GLB (ARKit 52 / Oculus visemes) or VRM 0.x/1.0 avatar seamlessly.
 */
export class AvatarController implements IAvatarController {
  private container: HTMLElement | null = null;
  private renderer: THREE.WebGLRenderer | null = null;
  private scene: THREE.Scene | null = null;
  private camera: THREE.PerspectiveCamera | null = null;
  private resizeObserver: ResizeObserver | null = null;

  private keyLight: THREE.DirectionalLight | null = null;
  private fillLight: THREE.DirectionalLight | null = null;
  private rimLight: THREE.SpotLight | null = null;
  private hemiLight: THREE.HemisphereLight | null = null;

  private photorealRig: PhotorealHumanRig | null = null;
  private proceduralRig: ProceduralAvatarRig | null = null;
  private externalModel: ExternalModelState | null = null;
  private activePersonaId = 'sarah';
  private preferredBuiltInMode: 'photoreal' | 'procedural' = 'photoreal';

  // Optional speaking animation preview (runs real viseme timeline without requiring audio)
  private previewSpeechStartAt = -1;
  private previewSpeechDuration = 0;
  private previewSpeechCues: VisemeCue[] = [];

  private conversationState: ConversationState = 'UNINITIALIZED';
  private targetEmotion: EmotionState = 'warm';
  private currentWeights: Record<string, number> = {};
  private playbackFrame: AudioPlaybackFrame = {
    isPlaying: false,
    turnId: null,
    chunkIndex: null,
    elapsedSec: 0,
    rms: 0,
    activeViseme: 'viseme_sil',
    visemeWeights: {},
  };
  private micRms = 0;
  private smoothedMicRms = 0;
  private smoothedSpeechRms = 0;
  private speechPhraseHold = 0;
  private visualPresence: VisualPresenceData | null = null;

  // Procedural animation state
  private rafId: number | null = null;
  private lastFrameMs = 0;
  private elapsedSec = 0;
  private fpsAccumFrames = 0;
  private fpsAccumSec = 0;
  private currentFps = 60;

  // Blinking & saccades
  private nextBlinkAt = 2.6;
  private blinkElapsed = -1;
  private pendingDoubleBlink = false;
  private nextSaccadeAt = 1.4;
  private saccadeTargetX = 0;
  private saccadeTargetY = 0;
  private currentGazeX = 0;
  private currentGazeY = 0;

  // Active listening & gestures
  private activeGesture: { type: GestureType; startedAt: number; duration: number } | null =
    null;
  private lastListeningNodAt = 0;
  private headPitch = 0;
  private headYaw = 0;
  private headRoll = 0;

  private readonly tempEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  private readonly tempQuat = new THREE.Quaternion();

  public mount(container: HTMLElement): void {
    this.unmount();
    this.container = container;

    const width = Math.max(1, container.clientWidth);
    const height = Math.max(1, container.clientHeight);

    this.scene = new THREE.Scene();

    this.camera = new THREE.PerspectiveCamera(28, width / height, 0.1, 20);
    this.camera.position.set(0, 0.04, 1.18);
    this.camera.lookAt(0, 0.01, 0);

    const mobileMode = isConstrainedMobileBrowser();
    this.renderer = new THREE.WebGLRenderer({
      antialias: !mobileMode,
      alpha: true,
      powerPreference: mobileMode ? 'default' : 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, mobileMode ? 1.5 : 2));
    this.renderer.setSize(width, height);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    // Photoreal shader portrait plane does not use shadow maps; enable shadows only for 3D meshes
    this.renderer.shadowMap.enabled = false;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    container.appendChild(this.renderer.domElement);

    this.setupStudioLighting();
    this.usePhotorealAvatar(this.activePersonaId);

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);

    this.lastFrameMs = performance.now();
    this.startRenderLoop();
  }

  private setupStudioLighting(): void {
    if (!this.scene) return;

    this.hemiLight = new THREE.HemisphereLight(0xf6f0ea, 0x1d202b, 0.72);
    this.scene.add(this.hemiLight);

    // Flattering soft 3-point portrait studio lighting
    this.keyLight = new THREE.DirectionalLight(0xfff1e4, 2.15);
    this.keyLight.position.set(-0.95, 1.15, 1.65);
    this.keyLight.castShadow = false;
    this.keyLight.shadow.mapSize.set(1024, 1024);
    this.keyLight.shadow.bias = -0.0005;
    this.scene.add(this.keyLight);

    this.fillLight = new THREE.DirectionalLight(0xdbe8ff, 0.85);
    this.fillLight.position.set(1.25, 0.35, 1.2);
    this.scene.add(this.fillLight);

    this.rimLight = new THREE.SpotLight(0xa6c8ff, 3.2, 8, Math.PI / 4, 0.6, 1.2);
    this.rimLight.position.set(0.85, 0.95, -1.25);
    this.rimLight.target.position.set(0, 0.05, 0);
    this.scene.add(this.rimLight);
    this.scene.add(this.rimLight.target);
  }

  private applyLightingForPersona(personaId: string): void {
    const persona = getPersonaById(personaId);
    if (this.keyLight) {
      this.keyLight.color.set(persona.visualTheme.keyLightColor);
    }
    if (this.rimLight) {
      this.rimLight.color.set(persona.visualTheme.rimLightColor);
    }
  }

  public async applyPersona(
    personaId: string,
    customModelBlob?: Blob | null,
  ): Promise<void> {
    this.resetSpeechState();
    const persona = getPersonaById(personaId);
    this.activePersonaId = persona.id;
    this.targetEmotion = persona.defaultMood;
    this.applyLightingForPersona(persona.id);

    if (customModelBlob) {
      await this.loadExternalModel(customModelBlob, `${persona.name}.glb`);
    } else if (persona.customAvatarUrl) {
      try {
        await this.loadExternalModel(persona.customAvatarUrl, `${persona.name}.glb`);
      } catch {
        if (this.preferredBuiltInMode === 'photoreal') {
          this.usePhotorealAvatar(personaId);
        } else {
          this.useBuiltInAvatar(personaId);
        }
      }
    } else if (this.preferredBuiltInMode === 'photoreal') {
      this.usePhotorealAvatar(personaId);
    } else {
      this.useBuiltInAvatar(personaId);
    }
  }

  public usePhotorealAvatar(personaId: string): void {
    if (!this.scene) return;
    this.activePersonaId = personaId;
    this.preferredBuiltInMode = 'photoreal';
    this.clearCurrentAvatar();

    this.applyLightingForPersona(personaId);
    if (this.renderer) this.renderer.shadowMap.enabled = false;
    if (this.keyLight) this.keyLight.castShadow = false;
    this.photorealRig = createPhotorealHumanRig(personaId);
    void this.photorealRig.ready.catch(() => {});
    this.scene.add(this.photorealRig.root);

    if (this.camera) {
      this.camera.position.set(0, 0, 1.18);
      this.camera.lookAt(0, 0, 0);
    }
  }

  public useBuiltInAvatar(personaId: string): void {
    if (!this.scene) return;
    this.activePersonaId = personaId;
    this.preferredBuiltInMode = 'procedural';
    this.clearCurrentAvatar();

    const persona = getPersonaById(personaId);
    this.applyLightingForPersona(personaId);
    if (this.renderer) this.renderer.shadowMap.enabled = !isConstrainedMobileBrowser();
    if (this.keyLight) this.keyLight.castShadow = !isConstrainedMobileBrowser();
    this.proceduralRig = createProceduralPersonaRig(persona.visualTheme);
    this.scene.add(this.proceduralRig.root);

    if (this.camera) {
      this.camera.position.set(0, 0.04, 1.18);
      this.camera.lookAt(0, 0.01, 0);
    }
  }

  public startSpeakingPreview(durationSec = 6.2): void {
    const scale = Math.max(0.5, durationSec / 6.2);
    this.previewSpeechStartAt = this.elapsedSec;
    this.previewSpeechDuration = durationSec;
    // Syllable-paced conversational timeline (~3.8Hz syllables) showcasing aa, oh, ee,
    // bilabial P/B/M closures, and two genuine closed-lip conversational pauses.
    const rawCues: Array<[OculusViseme, number, number, number]> = [
      // Phrase 1: "Hey, how are you?"
      ['viseme_E', 0.16, 0.42, 0.88],
      ['viseme_aa', 0.44, 0.72, 0.96],
      ['viseme_O', 0.74, 0.98, 0.88],
      ['viseme_aa', 1.02, 1.28, 0.94],
      ['viseme_U', 1.30, 1.56, 0.9],
      ['viseme_sil', 1.58, 1.94, 0],
      // Phrase 2: "It is so good to see you today."
      ['viseme_I', 1.96, 2.20, 0.88],
      ['viseme_O', 2.24, 2.52, 0.9],
      ['viseme_aa', 2.56, 2.84, 0.96],
      ['viseme_I', 2.88, 3.16, 0.92],
      ['viseme_U', 3.20, 3.46, 0.88],
      ['viseme_aa', 3.50, 3.82, 0.96],
      ['viseme_sil', 3.84, 4.24, 0],
      // Phrase 3: "Tell me all about it."
      ['viseme_aa', 4.26, 4.54, 0.94],
      ['viseme_PP', 4.56, 4.70, 0.92],
      ['viseme_I', 4.72, 4.98, 0.92],
      ['viseme_aa', 5.02, 5.34, 0.98],
      ['viseme_O', 5.36, 5.62, 0.88],
      ['viseme_I', 5.66, 5.90, 0.82],
    ];
    this.previewSpeechCues = rawCues.map(([viseme, startTime, endTime, weight]) => ({
      viseme,
      startTime: startTime * scale,
      endTime: endTime * scale,
      weight,
    }));
    this.triggerGesture('nod');
  }

  public async loadExternalModel(
    source: string | Blob,
    fileName = 'avatar.glb',
  ): Promise<{
    format: 'glb' | 'vrm';
    morphTargetCount: number;
    hasArkit: boolean;
    hasOculusVisemes: boolean;
  }> {
    if (!this.scene) {
      throw new Error('AvatarController is not mounted.');
    }

    if (typeof source === 'string') {
      assertSafeExternalModelUrl(source);
    } else {
      await assertValidExternalAvatarBlob(source);
    }

    const url = typeof source === 'string' ? source : URL.createObjectURL(source);
    const shouldRevoke = typeof source !== 'string';

    try {
      const loader = new GLTFLoader();
      loader.register((parser) => new VRMLoaderPlugin(parser));

      const gltf = await loader.loadAsync(url);
      this.clearCurrentAvatar();

      const vrm = (gltf.userData?.vrm as VRM | undefined) ?? null;
      const modelRoot = vrm ? vrm.scene : gltf.scene;

      // VRM 0.x models face +Z or -Z depending on spec; face camera consistently
      if (vrm) {
        modelRoot.rotation.y = Math.PI;
      }

      const morphMeshes: THREE.Mesh[] = [];
      const uniqueTargets = new Set<string>();
      let headBone: THREE.Object3D | null = null;
      let neckBone: THREE.Object3D | null = null;
      let chestBone: THREE.Object3D | null = null;
      let leftEyeBone: THREE.Object3D | null = null;
      let rightEyeBone: THREE.Object3D | null = null;

      modelRoot.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          const mesh = obj as THREE.Mesh;
          mesh.castShadow = true;
          mesh.receiveShadow = true;
          if (mesh.morphTargetDictionary && mesh.morphTargetInfluences) {
            morphMeshes.push(mesh);
            for (const name of Object.keys(mesh.morphTargetDictionary)) {
              uniqueTargets.add(name);
            }
          }
        }
        const lower = obj.name.toLowerCase();
        if (!headBone && (lower === 'head' || lower.includes('mixamorighead') || lower.endsWith('_head'))) {
          headBone = obj;
        } else if (!neckBone && (lower === 'neck' || lower.includes('mixamorigneck'))) {
          neckBone = obj;
        } else if (!chestBone && (lower === 'spine2' || lower === 'upperchest' || lower === 'chest')) {
          chestBone = obj;
        } else if (!leftEyeBone && lower.includes('lefteye')) {
          leftEyeBone = obj;
        } else if (!rightEyeBone && lower.includes('righteye')) {
          rightEyeBone = obj;
        }
      });

      if (vrm?.humanoid) {
        headBone = vrm.humanoid.getNormalizedBoneNode('head') ?? headBone;
        neckBone = vrm.humanoid.getNormalizedBoneNode('neck') ?? neckBone;
        chestBone =
          vrm.humanoid.getNormalizedBoneNode('upperChest') ??
          vrm.humanoid.getNormalizedBoneNode('chest') ??
          chestBone;
        leftEyeBone = vrm.humanoid.getNormalizedBoneNode('leftEye') ?? leftEyeBone;
        rightEyeBone = vrm.humanoid.getNormalizedBoneNode('rightEye') ?? rightEyeBone;
      }

      this.scene.add(modelRoot);
      if (this.renderer) this.renderer.shadowMap.enabled = !isConstrainedMobileBrowser();
      if (this.keyLight) this.keyLight.castShadow = !isConstrainedMobileBrowser();

      // Auto-frame portrait half-body camera around the model's head / upper chest
      modelRoot.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(modelRoot);
      const size = box.getSize(new THREE.Vector3());
      const center = box.getCenter(new THREE.Vector3());

      // Normalize tall full-body avatars onto portrait origin
      const headWorldPos = new THREE.Vector3(center.x, box.max.y - size.y * 0.14, center.z);
      if (headBone) {
        (headBone as THREE.Object3D).getWorldPosition(headWorldPos);
      }
      modelRoot.position.sub(new THREE.Vector3(headWorldPos.x, headWorldPos.y - 0.04, headWorldPos.z));

      if (this.camera) {
        const framingDist = Math.max(0.75, Math.min(1.55, size.y * 0.58));
        this.camera.position.set(0, 0.03, framingDist);
        this.camera.lookAt(0, 0.0, 0);
      }

      const hasOculusVisemes = ALL_OCULUS_VISEMES.some((v) => uniqueTargets.has(v));
      const hasArkit =
        uniqueTargets.has('jawOpen') ||
        uniqueTargets.has('eyeBlinkLeft') ||
        uniqueTargets.has('mouthSmileLeft');
      const format: 'glb' | 'vrm' =
        vrm || fileName.toLowerCase().endsWith('.vrm') ? 'vrm' : 'glb';

      const baseHeadQuat = headBone
        ? (headBone as THREE.Object3D).quaternion.clone()
        : new THREE.Quaternion();
      const baseNeckQuat = neckBone
        ? (neckBone as THREE.Object3D).quaternion.clone()
        : new THREE.Quaternion();

      this.externalModel = {
        format,
        label: fileName,
        scene: modelRoot,
        vrm,
        morphMeshes,
        morphTargetCount: uniqueTargets.size,
        hasOculusVisemes,
        hasArkit,
        headBone,
        neckBone,
        chestBone,
        leftEyeBone,
        rightEyeBone,
        baseHeadQuat,
        baseNeckQuat,
      };

      return {
        format,
        morphTargetCount: uniqueTargets.size,
        hasArkit,
        hasOculusVisemes,
      };
    } finally {
      if (shouldRevoke) {
        URL.revokeObjectURL(url);
      }
    }
  }

  private resetSpeechState(): void {
    this.previewSpeechStartAt = -1;
    this.previewSpeechDuration = 0;
    this.previewSpeechCues = [];
    this.smoothedSpeechRms = 0;
    this.speechPhraseHold = 0;
    this.playbackFrame = {
      isPlaying: false,
      turnId: null,
      chunkIndex: null,
      elapsedSec: 0,
      rms: 0,
      activeViseme: 'viseme_sil',
      visemeWeights: {},
    };
    for (const key of Object.keys(this.currentWeights)) {
      if (
        key.startsWith('viseme_') ||
        key === 'jawOpen' ||
        key.startsWith('mouthPucker') ||
        key.startsWith('mouthFunnel') ||
        key.startsWith('mouthClose') ||
        key.startsWith('mouthLowerDown') ||
        key.startsWith('mouthUpperUp') ||
        key.startsWith('mouthStretch') ||
        key.startsWith('mouthRollLower') ||
        key.startsWith('mouthPress') ||
        key === 'tongueOut'
      ) {
        this.currentWeights[key] = 0;
      }
    }
  }

  private clearCurrentAvatar(): void {
    this.resetSpeechState();
    if (this.photorealRig && this.scene) {
      this.scene.remove(this.photorealRig.root);
      this.photorealRig.dispose();
      this.photorealRig = null;
    }
    if (this.proceduralRig && this.scene) {
      this.scene.remove(this.proceduralRig.root);
      this.proceduralRig.dispose();
      this.proceduralRig = null;
    }
    if (this.externalModel && this.scene) {
      this.scene.remove(this.externalModel.scene);
      this.externalModel.scene.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          const m = obj as THREE.Mesh;
          m.geometry?.dispose();
          if (Array.isArray(m.material)) {
            m.material.forEach((mat) => mat.dispose());
          } else {
            m.material?.dispose();
          }
        }
      });
      this.externalModel = null;
    }
  }

  public setConversationState(state: ConversationState): void {
    const prev = this.conversationState;
    if (prev === state) return;
    if (state === 'THINKING' || state === 'SPEAKING' || prev === 'SPEAKING') {
      this.previewSpeechStartAt = -1;
    }
    const wasThinking = prev === 'THINKING' || prev === 'TRANSCRIBING';
    const isThinking = state === 'THINKING' || state === 'TRANSCRIBING';
    if (wasThinking !== isThinking) {
      // Smoothly re-center eye contact when starting to speak or listen after thinking
      this.nextSaccadeAt = this.elapsedSec;
    }
    this.conversationState = state;
  }

  public setEmotion(emotion: EmotionState): void {
    this.targetEmotion = emotion;
  }

  public triggerGesture(gesture: GestureType): void {
    const durationMap: Record<GestureType, number> = {
      nod: 0.72,
      tilt: 1.05,
      smile: 1.35,
      blink: 0.22,
    };
    if (gesture === 'blink') {
      this.blinkElapsed = 0;
      return;
    }
    this.activeGesture = {
      type: gesture,
      startedAt: this.elapsedSec,
      duration: durationMap[gesture],
    };
  }

  public updatePlaybackFrame(frame: AudioPlaybackFrame): void {
    if (frame.isPlaying && this.previewSpeechStartAt >= 0) {
      this.previewSpeechStartAt = -1;
    }
    this.playbackFrame = frame;
  }

  public updateMicLevel(rms: number): void {
    this.micRms = rms;
  }

  public updateVisualPresence(data: VisualPresenceData | null): void {
    this.visualPresence = data;
  }

  public getFps(): number {
    return this.currentFps;
  }

  public getAvatarInfo(): {
    mode: 'photoreal' | 'procedural' | 'glb' | 'vrm';
    label: string;
    morphTargetCount: number;
  } {
    if (this.externalModel) {
      return {
        mode: this.externalModel.format,
        label: this.externalModel.label,
        morphTargetCount: this.externalModel.morphTargetCount,
      };
    }
    const persona = getPersonaById(this.activePersonaId);
    if (this.photorealRig) {
      return {
        mode: 'photoreal',
        label: `${persona.name} (Photorealistic Human Studio)`,
        morphTargetCount: 15,
      };
    }
    return {
      mode: 'procedural',
      label: `${persona.name} (Stylized 3D Mesh)`,
      morphTargetCount: PROCEDURAL_MORPH_COUNT,
    };
  }

  private handleResize(): void {
    if (!this.container || !this.renderer || !this.camera) return;
    const width = Math.max(1, this.container.clientWidth);
    const height = Math.max(1, this.container.clientHeight);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
  }

  private startRenderLoop(): void {
    if (this.rafId !== null) return;

    const tick = (nowMs: number) => {
      const dt = Math.min(0.05, Math.max(0.001, (nowMs - this.lastFrameMs) / 1000));
      this.lastFrameMs = nowMs;
      this.elapsedSec += dt;

      this.fpsAccumFrames += 1;
      this.fpsAccumSec += dt;
      if (this.fpsAccumSec >= 0.5) {
        this.currentFps = Math.round(this.fpsAccumFrames / this.fpsAccumSec);
        this.fpsAccumFrames = 0;
        this.fpsAccumSec = 0;
      }

      this.stepAnimation(dt);

      if (this.renderer && this.scene && this.camera) {
        this.renderer.render(this.scene, this.camera);
      }

      this.rafId = requestAnimationFrame(tick);
    };

    this.rafId = requestAnimationFrame(tick);
  }

  private stepAnimation(dt: number): void {
    const t = this.elapsedSec;
    this.smoothedMicRms += (this.micRms - this.smoothedMicRms) * Math.min(1, dt * 10);

    // 1. Target emotional expression blendshapes
    const desired: Record<string, number> = {};
    const emotionBase = EMOTION_PROFILES[this.targetEmotion];
    for (const [key, value] of Object.entries(emotionBase)) {
      desired[key] = value;
    }

    // Active listening micro-expression boost
    if (this.conversationState === 'LISTENING') {
      const attentiveBoost = Math.min(0.25, this.smoothedMicRms * 1.4);
      desired.browInnerUp = (desired.browInnerUp ?? 0) + 0.08 + attentiveBoost * 0.4;
      desired.mouthSmileLeft = (desired.mouthSmileLeft ?? 0) + 0.1 + attentiveBoost * 0.25;
      desired.mouthSmileRight = (desired.mouthSmileRight ?? 0) + 0.1 + attentiveBoost * 0.25;

      // Subtle natural acknowledgement nod while user speaks
      if (
        this.smoothedMicRms > 0.045 &&
        !this.activeGesture &&
        t - this.lastListeningNodAt > 3.2
      ) {
        this.lastListeningNodAt = t;
        this.triggerGesture('nod');
      }
    }

    // Thinking facial expression
    if (this.conversationState === 'THINKING' || this.conversationState === 'TRANSCRIBING') {
      desired.browInnerUp = Math.max(desired.browInnerUp ?? 0, 0.18);
      desired.browDownLeft = Math.max(desired.browDownLeft ?? 0, 0.12);
      desired.eyeSquintLeft = Math.max(desired.eyeSquintLeft ?? 0, 0.14);
      desired.eyeSquintRight = Math.max(desired.eyeSquintRight ?? 0, 0.14);
    }

    // Webcam local emotion reading: reciprocal smiling, empathetic frowning, and micro-expressions
    let webcamEmpatheticRoll = 0;
    let webcamAttentivePitch = 0;
    if (this.visualPresence?.faceDetected) {
      const vp = this.visualPresence;
      const smileScore = vp.smileScore ?? 0;
      const frownScore = vp.frownScore ?? 0;
      const browLift = vp.browLiftScore ?? 0;
      const browFurrow = vp.browFurrowScore ?? 0;
      const squintScore = vp.squintScore ?? 0;
      const surpriseScore = vp.surpriseScore ?? 0;
      const userEmotion = vp.detectedEmotion ?? 'neutral';

      // Subtle organic micro-expression modulation synced to reading user emotion
      const microWave = Math.sin(t * 1.9) * 0.5 + 0.5;
      const microAsym = Math.sin(t * 0.92 + 0.8) * 0.04;

      if (smileScore > 0.16 && smileScore >= frownScore) {
        const smileBoost = Math.min(0.54, (smileScore - 0.14) * 0.72);
        desired.mouthSmileLeft = Math.min(0.95, (desired.mouthSmileLeft ?? 0) + smileBoost);
        desired.mouthSmileRight = Math.min(0.95, (desired.mouthSmileRight ?? 0) + smileBoost);
        desired.cheekSquintLeft = Math.min(0.75, (desired.cheekSquintLeft ?? 0) + smileBoost * 0.75);
        desired.cheekSquintRight = Math.min(0.75, (desired.cheekSquintRight ?? 0) + smileBoost * 0.75);
        const eyeCrinkle = Math.min(0.68, smileBoost * 0.85 + squintScore * 0.35);
        desired.eyeSquintLeft = Math.min(0.75, (desired.eyeSquintLeft ?? 0) + eyeCrinkle);
        desired.eyeSquintRight = Math.min(0.75, (desired.eyeSquintRight ?? 0) + eyeCrinkle);
        desired.browOuterUpLeft = Math.min(
          0.5,
          (desired.browOuterUpLeft ?? 0) + smileBoost * 0.24 + Math.max(0, microAsym),
        );
        desired.browOuterUpRight = Math.min(
          0.5,
          (desired.browOuterUpRight ?? 0) + smileBoost * 0.24 + Math.max(0, -microAsym),
        );
        desired.mouthFrownLeft = 0;
        desired.mouthFrownRight = 0;
        if (userEmotion === 'amused') {
          webcamEmpatheticRoll = 0.032 * Math.sin(t * 1.1);
        }
      } else if (
        frownScore > 0.16 ||
        userEmotion === 'frowning' ||
        userEmotion === 'concerned' ||
        userEmotion === 'stressed' ||
        userEmotion === 'sad' ||
        userEmotion === 'angry' ||
        userEmotion === 'disgusted'
      ) {
        const frownStrength = Math.min(
          0.8,
          Math.max(
            (frownScore - 0.12) * 1.05,
            userEmotion === 'frowning' || userEmotion === 'angry'
              ? 0.55
              : userEmotion === 'sad' || userEmotion === 'disgusted'
                ? 0.45
                : userEmotion === 'concerned' || userEmotion === 'stressed'
                  ? 0.36
                  : 0,
          ),
        );
        // Relax resting smile so the avatar responds with genuine empathetic concern
        const smileRelax = Math.max(0.06, 1 - frownStrength * 1.35);
        desired.mouthSmileLeft = (desired.mouthSmileLeft ?? 0) * smileRelax;
        desired.mouthSmileRight = (desired.mouthSmileRight ?? 0) * smileRelax;
        desired.mouthFrownLeft = Math.min(0.85, (desired.mouthFrownLeft ?? 0) + frownStrength * 0.82);
        desired.mouthFrownRight = Math.min(0.85, (desired.mouthFrownRight ?? 0) + frownStrength * 0.82);
        desired.browInnerUp = Math.min(0.68, (desired.browInnerUp ?? 0) + frownStrength * 0.42);
        desired.browDownLeft = Math.min(
          0.72,
          (desired.browDownLeft ?? 0) + frownStrength * 0.46 + browFurrow * 0.35,
        );
        desired.browDownRight = Math.min(
          0.72,
          (desired.browDownRight ?? 0) + frownStrength * 0.46 + browFurrow * 0.35,
        );
        desired.eyeSquintLeft = Math.min(0.55, (desired.eyeSquintLeft ?? 0) + frownStrength * 0.28);
        desired.eyeSquintRight = Math.min(0.55, (desired.eyeSquintRight ?? 0) + frownStrength * 0.28);
        webcamEmpatheticRoll = 0.052 * frownStrength;
        webcamAttentivePitch = 0.022 * frownStrength;
      }

      if (userEmotion === 'skeptical') {
        desired.browOuterUpRight = Math.min(0.7, (desired.browOuterUpRight ?? 0) + 0.32);
        desired.browDownLeft = Math.min(0.55, (desired.browDownLeft ?? 0) + 0.2);
        desired.eyeSquintLeft = Math.min(0.45, (desired.eyeSquintLeft ?? 0) + 0.16);
        webcamEmpatheticRoll = -0.04;
      }

      if (vp.deceptionCues?.level === 'high') {
        // Subtle perceptive eyebrow raise and attentive squint when high deception cues register
        desired.browOuterUpRight = Math.min(0.72, (desired.browOuterUpRight ?? 0) + 0.26);
        desired.eyeSquintLeft = Math.min(0.5, (desired.eyeSquintLeft ?? 0) + 0.16);
        desired.eyeSquintRight = Math.min(0.5, (desired.eyeSquintRight ?? 0) + 0.12);
        webcamEmpatheticRoll = -0.042;
      }

      if (surpriseScore > 0.22 || userEmotion === 'surprised') {
        const surpriseBoost = Math.min(
          0.75,
          Math.max((surpriseScore - 0.18) * 1.15, userEmotion === 'surprised' ? 0.48 : 0),
        );
        desired.browInnerUp = Math.min(0.75, (desired.browInnerUp ?? 0) + surpriseBoost * 0.52);
        desired.browOuterUpLeft = Math.min(0.7, (desired.browOuterUpLeft ?? 0) + surpriseBoost * 0.48);
        desired.browOuterUpRight = Math.min(0.7, (desired.browOuterUpRight ?? 0) + surpriseBoost * 0.48);
        desired.eyeWideLeft = Math.min(0.75, (desired.eyeWideLeft ?? 0) + surpriseBoost * 0.72);
        desired.eyeWideRight = Math.min(0.75, (desired.eyeWideRight ?? 0) + surpriseBoost * 0.72);
      }

      if (userEmotion === 'focused' || (browFurrow > 0.18 && smileScore < 0.18)) {
        const focusStrength = Math.min(0.58, browFurrow * 0.75);
        desired.browDownLeft = Math.min(0.65, (desired.browDownLeft ?? 0) + focusStrength * 0.55);
        desired.browDownRight = Math.min(0.65, (desired.browDownRight ?? 0) + focusStrength * 0.55);
        desired.eyeSquintLeft = Math.min(0.52, (desired.eyeSquintLeft ?? 0) + squintScore * 0.38);
        desired.eyeSquintRight = Math.min(0.52, (desired.eyeSquintRight ?? 0) + squintScore * 0.38);
        webcamAttentivePitch = Math.max(webcamAttentivePitch, 0.025 * focusStrength);
      }

      // Subtle continuous micro-expression mirroring of user brow movement
      if (browLift > 0.14) {
        const liftMicro = Math.min(0.32, (browLift - 0.12) * 0.42) * (0.85 + 0.15 * microWave);
        desired.browInnerUp = Math.min(0.7, (desired.browInnerUp ?? 0) + liftMicro * 0.7);
        desired.browOuterUpLeft = Math.min(
          0.65,
          (desired.browOuterUpLeft ?? 0) + liftMicro * 0.55 + Math.max(0, microAsym),
        );
        desired.browOuterUpRight = Math.min(
          0.65,
          (desired.browOuterUpRight ?? 0) + liftMicro * 0.55 + Math.max(0, -microAsym),
        );
      }
    }

    // Gesture smile swell
    if (this.activeGesture?.type === 'smile') {
      const progress = (t - this.activeGesture.startedAt) / this.activeGesture.duration;
      if (progress >= 1) {
        this.activeGesture = null;
      } else {
        const swell = Math.sin(progress * Math.PI) * 0.34;
        desired.mouthSmileLeft = Math.min(0.9, (desired.mouthSmileLeft ?? 0) + swell);
        desired.mouthSmileRight = Math.min(0.9, (desired.mouthSmileRight ?? 0) + swell);
        desired.cheekSquintLeft = Math.min(0.65, (desired.cheekSquintLeft ?? 0) + swell * 0.7);
        desired.cheekSquintRight = Math.min(0.65, (desired.cheekSquintRight ?? 0) + swell * 0.7);
      }
    }

    // 2. Natural blinking (randomized intervals + occasional double blink)
    if (this.blinkElapsed < 0 && t >= this.nextBlinkAt) {
      this.blinkElapsed = 0;
      this.pendingDoubleBlink = Math.random() < 0.18;
    }
    let blinkValue = 0;
    if (this.blinkElapsed >= 0) {
      this.blinkElapsed += dt;
      const blinkDur = 0.13;
      if (this.blinkElapsed >= blinkDur) {
        this.blinkElapsed = -1;
        if (this.pendingDoubleBlink) {
          this.pendingDoubleBlink = false;
          this.nextBlinkAt = t + 0.18;
        } else {
          this.nextBlinkAt = t + 2.3 + Math.random() * 3.4;
        }
      } else {
        // Brisk realistic eyelid closure, brief full-shut hold, crisp reopen
        const p = this.blinkElapsed / blinkDur;
        if (p < 0.32) {
          blinkValue = Math.sin((p / 0.32) * (Math.PI / 2));
        } else if (p < 0.5) {
          blinkValue = 1;
        } else {
          blinkValue = Math.cos(((p - 0.5) / 0.5) * (Math.PI / 2));
        }
      }
    }
    desired.eyeBlinkLeft = blinkValue;
    desired.eyeBlinkRight = blinkValue;

    // 3. Synchronized viseme + audio energy lip-sync weights (live TTS or active speaking preview)
    let activeFrame = this.playbackFrame;
    if (!activeFrame.isPlaying && this.previewSpeechStartAt >= 0) {
      const previewElapsed = t - this.previewSpeechStartAt;
      if (previewElapsed <= this.previewSpeechDuration) {
        const sampled = sampleVisemesAtTime(this.previewSpeechCues, previewElapsed);
        const isSilent = sampled.activeViseme === 'viseme_sil';
        let peakWeight = 0;
        if (!isSilent) {
          for (const [k, v] of Object.entries(sampled.weights) as [OculusViseme, number][]) {
            if (k !== 'viseme_PP' && v > peakWeight) peakWeight = v;
          }
        }
        activeFrame = {
          isPlaying: true,
          turnId: 0,
          chunkIndex: 0,
          elapsedSec: previewElapsed,
          rms: isSilent ? 0 : Math.min(0.4, peakWeight * 0.4),
          activeViseme: sampled.activeViseme,
          visemeWeights: isSilent ? {} : sampled.weights,
        };
      } else {
        this.previewSpeechStartAt = -1;
      }
    }

    const targetSpeechRms = activeFrame.isPlaying ? activeFrame.rms : 0;
    const speechRmsSpeed = targetSpeechRms > this.smoothedSpeechRms ? 18 : 7.5;
    this.smoothedSpeechRms +=
      (targetSpeechRms - this.smoothedSpeechRms) * (1 - Math.exp(-speechRmsSpeed * dt));
    if (this.smoothedSpeechRms < 0.002) {
      this.smoothedSpeechRms = 0;
    }

    // Phrase-level speech hold prevents resting smile corners from snapping back on ~300ms
    // intra-sentence pauses while relaxing warmly once the speaking turn completes.
    const isActivelyVoiced = activeFrame.isPlaying && activeFrame.rms > 0.015;
    const inSpeakingTurn = activeFrame.isPlaying || this.conversationState === 'SPEAKING';
    const holdTarget = isActivelyVoiced ? 1 : 0;
    const holdSpeed = isActivelyVoiced ? 20.0 : inSpeakingTurn ? 1.15 : 3.2;
    this.speechPhraseHold +=
      (holdTarget - this.speechPhraseHold) * (1 - Math.exp(-holdSpeed * dt));
    if (this.speechPhraseHold < 0.002) {
      this.speechPhraseHold = 0;
    }

    const visemeTargets: Record<string, number> = {};
    if (activeFrame.isPlaying) {
      let maxVisemeWeight = 0;
      for (const [viseme, weight] of Object.entries(activeFrame.visemeWeights) as [
        OculusViseme,
        number,
      ][]) {
        visemeTargets[viseme] = weight;
        if (viseme !== 'viseme_PP' && weight > maxVisemeWeight) maxVisemeWeight = weight;

        // Also project into ARKit blendshape equivalents for ARKit-only GLBs
        const arkitMap = OCULUS_TO_ARKIT_MAP[viseme];
        if (arkitMap) {
          for (const [akKey, akVal] of Object.entries(arkitMap)) {
            if (
              this.photorealRig &&
              (akKey === 'mouthSmileLeft' || akKey === 'mouthSmileRight')
            ) {
              continue;
            }
            visemeTargets[akKey] = Math.max(visemeTargets[akKey] ?? 0, akVal * weight);
          }
        }
      }

      // Acoustic jaw drive: tracks real voiced PCM openness smoothly (strictly 0 on real pauses)
      if (activeFrame.rms > 0.014) {
        const rmsJaw = Math.min(0.92, activeFrame.rms * 2.05);
        visemeTargets.jawOpen = Math.max(visemeTargets.jawOpen ?? 0, rmsJaw);
      } else {
        visemeTargets.jawOpen = 0;
      }

      // Subtle natural eyebrow emphasis on vocal stress peaks
      if (activeFrame.rms > 0.16) {
        const stressLift = Math.min(0.14, (activeFrame.rms - 0.15) * 0.85);
        desired.browInnerUp = Math.min(0.65, (desired.browInnerUp ?? 0) + stressLift);
        desired.browOuterUpLeft = Math.min(0.65, (desired.browOuterUpLeft ?? 0) + stressLift * 0.6);
        desired.browOuterUpRight = Math.min(0.65, (desired.browOuterUpRight ?? 0) + stressLift * 0.6);
      }

      // Keep warm eye/cheek smile intact; only softly relax strong resting smile during wide speech
      if (maxVisemeWeight > 0.25) {
        desired.mouthSmileLeft = (desired.mouthSmileLeft ?? 0) * 0.82;
        desired.mouthSmileRight = (desired.mouthSmileRight ?? 0) * 0.82;
      }
    }

    // 4. Smoothly interpolate all morph weights (snappier for visemes/blinks, silky for emotions)
    const allKeys = new Set<string>([
      ...Object.keys(this.currentWeights),
      ...Object.keys(desired),
      ...Object.keys(visemeTargets),
    ]);

    for (const key of allKeys) {
      const targetVal = Math.min(1, (desired[key] ?? 0) + (visemeTargets[key] ?? 0));
      const prevVal = this.currentWeights[key] ?? 0;
      const isBlinkChannel = key.startsWith('eyeBlink');
      const isSpeechChannel =
        key.startsWith('viseme_') ||
        key === 'jawOpen' ||
        key.startsWith('mouthPucker') ||
        key.startsWith('mouthFunnel') ||
        key.startsWith('mouthClose');
      // Crisp eyelids (~24ms close / ~31ms open), responsive natural lip articulation (~36ms open / ~50ms close)
      const speed = isBlinkChannel
        ? targetVal > prevVal
          ? 42
          : 32
        : isSpeechChannel
          ? targetVal > prevVal
            ? 28.0
            : 20.0
          : 4.8;
      const alpha = 1 - Math.exp(-speed * dt);
      const nextVal = prevVal + (targetVal - prevVal) * alpha;
      this.currentWeights[key] = nextVal < 0.002 ? 0 : nextVal;
    }

    // 5. Procedural Gaze, Saccades, Breathing, Idle Sway, and Head Gestures
    if (t >= this.nextSaccadeAt) {
      this.nextSaccadeAt = t + 0.85 + Math.random() * 2.1;
      if (this.conversationState === 'THINKING' || this.conversationState === 'TRANSCRIBING') {
        this.saccadeTargetX = (Math.random() > 0.3 ? 0.14 : -0.14) + (Math.random() - 0.5) * 0.05;
        this.saccadeTargetY = 0.09 + Math.random() * 0.05;
      } else {
        this.saccadeTargetX = (Math.random() - 0.5) * 0.065;
        this.saccadeTargetY = (Math.random() - 0.5) * 0.045;
      }
    }

    const hasWebcamFace = Boolean(this.visualPresence?.faceDetected);
    const userEyeX = hasWebcamFace
      ? (this.visualPresence!.eyeX ?? this.visualPresence!.headX)
      : 0;
    const userEyeY = hasWebcamFace
      ? (this.visualPresence!.eyeY ?? this.visualPresence!.headY)
      : 0;
    const presenceX = hasWebcamFace ? userEyeX * 0.22 : 0;
    const presenceY = hasWebcamFace ? userEyeY * 0.2 : 0;
    // Keep magnetic eye contact on the user when webcam tracking is active,
    // retaining only subtle micro-saccades unless the avatar is thinking.
    const saccadeScale =
      hasWebcamFace &&
      this.conversationState !== 'THINKING' &&
      this.conversationState !== 'TRANSCRIBING'
        ? 0.28
        : 1.0;

    const targetGazeX = this.saccadeTargetX * saccadeScale + presenceX;
    const targetGazeY = this.saccadeTargetY * saccadeScale + presenceY;
    const gazeAlpha = 1 - Math.exp(-(hasWebcamFace ? 16 : 12) * dt);
    this.currentGazeX += (targetGazeX - this.currentGazeX) * gazeAlpha;
    this.currentGazeY += (targetGazeY - this.currentGazeY) * gazeAlpha;

    // Breathing rhythm (~14 breaths/min)
    const breathPhase = Math.sin(t * 1.48);
    const secondarySway = Math.sin(t * 0.62) * 0.025 + Math.cos(t * 0.37) * 0.018;

    let targetYaw = secondarySway + presenceX * 0.68;
    let targetPitch =
      Math.sin(t * 0.85) * 0.015 +
      breathPhase * 0.01 +
      presenceY * 0.48 +
      webcamAttentivePitch;
    let targetRoll = Math.sin(t * 0.49) * 0.022 + webcamEmpatheticRoll;

    if (this.conversationState === 'THINKING' || this.conversationState === 'TRANSCRIBING') {
      targetYaw += 0.09;
      targetPitch -= 0.055;
      targetRoll += 0.055;
    } else if (this.conversationState === 'SPEAKING' || activeFrame.isPlaying) {
      // Calm, unhurried conversational head cadence synced softly to speech energy
      targetPitch += Math.sin(t * 1.25) * this.smoothedSpeechRms * 0.14 + Math.cos(t * 0.78) * 0.012;
      targetYaw += Math.sin(t * 0.68) * 0.024;
      targetRoll += Math.sin(t * 0.52) * 0.018;
    } else if (this.conversationState === 'LISTENING') {
      // Slight attentive lean-in pitch
      targetPitch += 0.024;
    }

    // Active gesture impulses (nod / tilt)
    if (this.activeGesture && this.activeGesture.type !== 'smile') {
      const p = (t - this.activeGesture.startedAt) / this.activeGesture.duration;
      if (p >= 1) {
        this.activeGesture = null;
      } else if (this.activeGesture.type === 'nod') {
        targetPitch += Math.sin(p * Math.PI * 2) * Math.sin(p * Math.PI) * 0.1;
      } else if (this.activeGesture.type === 'tilt') {
        targetRoll += Math.sin(p * Math.PI) * 0.1;
      }
    }

    const headAlpha = 1 - Math.exp(-3.6 * dt);
    this.headYaw += (targetYaw - this.headYaw) * headAlpha;
    this.headPitch += (targetPitch - this.headPitch) * headAlpha;
    this.headRoll += (targetRoll - this.headRoll) * headAlpha;

    // 6. Apply transforms & morph weights to active avatar rig
    if (this.photorealRig) {
      const w = this.currentWeights;
      const bilabialClose = Math.min(1, (w.viseme_PP ?? 0) * 1.05);
      const openSuppress = 1 - bilabialClose * 0.9;

      // Pure separated vowel/consonant shape channels balanced for natural English speech:
      // - Open conversational vowels (aa, E/eh, kk, DD, nn on voiced peaks) -> relaxed viseme_aa
      // - Rounded vowels (O, U, gentle R/CH) -> tasteful viseme_oh
      // - High front / spread vowels and fricatives (I, SS, TH, FF) -> crisp viseme_ee
      const rawAa = Math.min(
        1,
        Math.max(
          (w.viseme_aa ?? 0) * 1.05,
          (w.viseme_E ?? 0) * 0.92,
          (w.viseme_kk ?? 0) * 0.72,
          (w.viseme_DD ?? 0) * 0.65,
          (w.viseme_nn ?? 0) * 0.58,
        ),
      );

      // Reserve viseme_oh for genuine rounded vowels (O/U) at natural conversational amplitude;
      // keep R/CH gentle so Sarah never gets stuck in an exaggerated trout-pout.
      const rawOh = Math.min(
        1,
        Math.max(
          (w.viseme_O ?? 0) * 0.94,
          (w.viseme_U ?? 0) * 0.96,
          (w.viseme_RR ?? 0) * 0.36,
          (w.viseme_CH ?? 0) * 0.32,
        ),
      );

      const rawEe = Math.min(
        1,
        Math.max(
          (w.viseme_I ?? 0) * 0.96,
          (w.viseme_E ?? 0) * 0.32,
          (w.viseme_SS ?? 0) * 0.62,
          (w.viseme_TH ?? 0) * 0.58,
          (w.viseme_FF ?? 0) * 0.56,
        ),
      );

      const maxShape = Math.max(rawAa, rawOh, rawEe);
      const jawFallback = maxShape < 0.12 ? Math.min(1, (w.jawOpen ?? 0) * 0.9) : 0;

      const visemeAa = Math.max(rawAa, jawFallback) * openSuppress;
      const visemeOh = rawOh * openSuppress;
      const visemeEe = rawEe * openSuppress;

      const lipTuck = Math.min(1, (w.viseme_FF ?? 0) * 0.65);
      const mouthSpread = Math.min(
        1,
        Math.max((w.viseme_E ?? 0) * 0.55, (w.viseme_I ?? 0) * 0.55, (w.viseme_SS ?? 0) * 0.35),
      );

      const smile = Math.min(
        1,
        ((w.mouthSmileLeft ?? 0) + (w.mouthSmileRight ?? 0)) * 0.5,
      );
      const frown = Math.min(
        1,
        ((w.mouthFrownLeft ?? 0) + (w.mouthFrownRight ?? 0)) * 0.5,
      );
      const eyeSquint = Math.min(
        1,
        ((w.eyeSquintLeft ?? 0) + (w.eyeSquintRight ?? 0)) * 0.5,
      );
      const eyeWide = Math.min(
        1,
        ((w.eyeWideLeft ?? 0) + (w.eyeWideRight ?? 0)) * 0.5,
      );
      const browDown = ((w.browDownLeft ?? 0) + (w.browDownRight ?? 0)) * 0.5;
      const aspect = this.camera ? this.camera.aspect : 1.5;

      this.photorealRig.update(
        {
          time: t,
          headYaw: this.headYaw,
          headPitch: this.headPitch,
          headRoll: this.headRoll,
          gazeX: this.currentGazeX * 4.8,
          gazeY: this.currentGazeY * 4.8,
          breathPhase,
          blinkLeft: w.eyeBlinkLeft ?? 0,
          blinkRight: w.eyeBlinkRight ?? 0,
          smile,
          frown,
          eyeSquint,
          eyeWide,
          browInnerUp: w.browInnerUp ?? 0,
          browOuterUpLeft: w.browOuterUpLeft ?? 0,
          browOuterUpRight: w.browOuterUpRight ?? 0,
          browDown,
          visemeAa,
          visemeOh,
          visemeEe,
          jawOpen: (w.jawOpen ?? 0) * openSuppress,
          mouthPucker: Math.max(w.mouthPucker ?? 0, visemeOh * 0.72),
          mouthSpread,
          mouthClose: bilabialClose,
          lipTuck,
          speechRms: this.smoothedSpeechRms,
          speechHold: this.speechPhraseHold,
          isSpeaking: activeFrame.isPlaying,
        },
        aspect,
      );
    } else if (this.proceduralRig) {
      this.proceduralRig.torsoGroup.position.y = breathPhase * 0.0045;
      this.proceduralRig.torsoGroup.scale.y = 1 + breathPhase * 0.008;

      this.proceduralRig.neckBone.rotation.set(
        this.headPitch * 0.35,
        this.headYaw * 0.4,
        this.headRoll * 0.35,
      );
      this.proceduralRig.headBone.rotation.set(
        this.headPitch * 0.65,
        this.headYaw * 0.6,
        this.headRoll * 0.65,
      );

      this.proceduralRig.leftEyePivot.rotation.set(-this.currentGazeY, this.currentGazeX, 0);
      this.proceduralRig.rightEyePivot.rotation.set(-this.currentGazeY, this.currentGazeX, 0);

      this.proceduralRig.applyMorphWeights(this.currentWeights);
    } else if (this.externalModel) {
      this.applyToExternalModel(this.externalModel, dt, breathPhase);
    }
  }

  private applyToExternalModel(
    model: ExternalModelState,
    dt: number,
    breathPhase: number,
  ): void {
    // 1. Apply head / neck / eye / chest bones
    if (model.headBone) {
      this.tempEuler.set(this.headPitch * 0.7, this.headYaw * 0.7, this.headRoll * 0.7);
      this.tempQuat.setFromEuler(this.tempEuler);
      model.headBone.quaternion.copy(model.baseHeadQuat).multiply(this.tempQuat);
    }
    if (model.neckBone) {
      this.tempEuler.set(this.headPitch * 0.3, this.headYaw * 0.3, this.headRoll * 0.3);
      this.tempQuat.setFromEuler(this.tempEuler);
      model.neckBone.quaternion.copy(model.baseNeckQuat).multiply(this.tempQuat);
    }
    if (model.chestBone) {
      model.chestBone.rotation.x = breathPhase * 0.018;
    }
    if (model.leftEyeBone) {
      model.leftEyeBone.rotation.set(-this.currentGazeY * 0.8, this.currentGazeX * 0.8, 0);
    }
    if (model.rightEyeBone) {
      model.rightEyeBone.rotation.set(-this.currentGazeY * 0.8, this.currentGazeX * 0.8, 0);
    }

    // 2. Drive VRM expressionManager if present
    if (model.vrm?.expressionManager) {
      const em = model.vrm.expressionManager;
      const vrmVisemes: Record<string, number> = { aa: 0, ih: 0, ou: 0, ee: 0, oh: 0 };

      for (const viseme of ALL_OCULUS_VISEMES) {
        const w = this.currentWeights[viseme] ?? 0;
        if (w <= 0.005) continue;
        const map = OCULUS_TO_VRM_MAP[viseme];
        for (const [preset, scale] of Object.entries(map)) {
          vrmVisemes[preset] = Math.max(vrmVisemes[preset] ?? 0, w * scale);
        }
      }

      for (const [preset, val] of Object.entries(vrmVisemes)) {
        em.setValue(preset, Math.min(1, val));
      }
      em.setValue('blinkLeft', this.currentWeights.eyeBlinkLeft ?? 0);
      em.setValue('blinkRight', this.currentWeights.eyeBlinkRight ?? 0);
      const smile =
        ((this.currentWeights.mouthSmileLeft ?? 0) +
          (this.currentWeights.mouthSmileRight ?? 0)) *
        0.5;
      em.setValue('happy', Math.min(1, smile));
      em.setValue('relaxed', this.targetEmotion === 'warm' ? 0.25 : 0);
      model.vrm.update(dt);
    }

    // 3. Drive raw ARKit / Oculus morphTargetInfluences on all GLB meshes
    for (const mesh of model.morphMeshes) {
      const dict = mesh.morphTargetDictionary;
      const inf = mesh.morphTargetInfluences;
      if (!dict || !inf) continue;

      for (const [name, idx] of Object.entries(dict)) {
        if (name in this.currentWeights) {
          inf[idx] = Math.min(1, Math.max(0, this.currentWeights[name]));
        }
      }
    }
  }

  public unmount(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    if (this.resizeObserver) {
      this.resizeObserver.disconnect();
      this.resizeObserver = null;
    }
    this.clearCurrentAvatar();
    if (this.renderer) {
      this.renderer.dispose();
      if (this.renderer.domElement.parentNode) {
        this.renderer.domElement.parentNode.removeChild(this.renderer.domElement);
      }
      this.renderer = null;
    }
    this.scene = null;
    this.camera = null;
    this.container = null;
  }
}
