import * as THREE from 'three';
import type { AvatarVisualTheme } from '../core/types';
import { ALL_OCULUS_VISEMES } from './PhonemeVisemeMapper';

export interface ProceduralAvatarRig {
  root: THREE.Group;
  torsoGroup: THREE.Group;
  neckBone: THREE.Group;
  headBone: THREE.Group;
  leftEyePivot: THREE.Group;
  rightEyePivot: THREE.Group;
  leftBrow: THREE.Mesh;
  rightBrow: THREE.Mesh;
  leftUpperLid: THREE.Mesh;
  rightUpperLid: THREE.Mesh;
  leftLowerLid: THREE.Mesh;
  rightLowerLid: THREE.Mesh;
  mouthMesh: THREE.Mesh;
  headMesh: THREE.Mesh;
  morphMeshes: THREE.Mesh[];
  applyMorphWeights: (weights: Record<string, number>) => void;
  dispose: () => void;
}

const PROCEDURAL_MORPH_NAMES: string[] = [
  ...ALL_OCULUS_VISEMES,
  'jawOpen',
  'mouthSmileLeft',
  'mouthSmileRight',
  'mouthFrownLeft',
  'mouthFrownRight',
  'mouthPucker',
  'mouthFunnel',
  'mouthClose',
  'cheekSquintLeft',
  'cheekSquintRight',
  'eyeBlinkLeft',
  'eyeBlinkRight',
  'eyeSquintLeft',
  'eyeSquintRight',
  'eyeWideLeft',
  'eyeWideRight',
  'browInnerUp',
  'browOuterUpLeft',
  'browOuterUpRight',
  'browDownLeft',
  'browDownRight',
];

function createIrisTexture(irisHex: string): THREE.CanvasTexture {
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const cx = size / 2;
  const cy = size / 2;

  ctx.fillStyle = '#0c0f15';
  ctx.fillRect(0, 0, size, size);

  const baseColor = new THREE.Color(irisHex);
  const lighter = baseColor.clone().offsetHSL(0.02, 0.08, 0.2);
  const darker = baseColor.clone().multiplyScalar(0.42);

  const grad = ctx.createRadialGradient(cx, cy, size * 0.14, cx, cy, size * 0.48);
  grad.addColorStop(0, `#${darker.getHexString()}`);
  grad.addColorStop(0.28, `#${lighter.getHexString()}`);
  grad.addColorStop(0.75, `#${baseColor.getHexString()}`);
  grad.addColorStop(0.94, `#${darker.getHexString()}`);
  grad.addColorStop(1, '#0b0e14');

  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(cx, cy, size * 0.48, 0, Math.PI * 2);
  ctx.fill();

  ctx.save();
  ctx.translate(cx, cy);
  for (let i = 0; i < 64; i += 1) {
    const angle = (i / 64) * Math.PI * 2;
    ctx.strokeStyle =
      i % 2 === 0 ? 'rgba(255, 255, 255, 0.14)' : 'rgba(15, 20, 30, 0.18)';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(Math.cos(angle) * size * 0.17, Math.sin(angle) * size * 0.17);
    ctx.lineTo(Math.cos(angle) * size * 0.44, Math.sin(angle) * size * 0.44);
    ctx.stroke();
  }
  ctx.restore();

  // Pupil
  ctx.fillStyle = '#08090d';
  ctx.beginPath();
  ctx.arc(cx, cy, size * 0.19, 0, Math.PI * 2);
  ctx.fill();

  // Soft studio catchlights
  ctx.fillStyle = 'rgba(255, 255, 255, 0.92)';
  ctx.beginPath();
  ctx.ellipse(cx - 19, cy - 20, 13, 10, -0.35, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = 'rgba(220, 236, 255, 0.5)';
  ctx.beginPath();
  ctx.arc(cx + 22, cy + 16, 5.5, 0, Math.PI * 2);
  ctx.fill();

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

/**
 * Sculpts a smooth stylized organic portrait head geometry with real morph targets
 * for jaw drop, cheek lift, and subtle facial volume deformation.
 */
function buildSculptedHeadGeometry(): THREE.BufferGeometry {
  const geo = new THREE.SphereGeometry(0.155, 64, 48);
  const pos = geo.attributes.position as THREE.BufferAttribute;

  for (let i = 0; i < pos.count; i += 1) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);

    y *= 1.24;
    x *= 0.91;
    z *= 0.98;

    // Graceful tapered jawline and soft chin
    if (y < 0) {
      const t = Math.min(1, Math.abs(y) / 0.19);
      const jawTaper = 1 - 0.35 * Math.pow(t, 1.42);
      x *= jawTaper;
      if (z > 0) {
        z *= 1 - 0.11 * t + 0.085 * Math.exp(-Math.pow((y + 0.145) / 0.038, 2));
      }
    }

    // Subtle cheekbones
    const cheekDistL = Math.hypot((x + 0.072) * 1.4, (y + 0.015) * 1.6, (z - 0.115) * 1.8);
    const cheekDistR = Math.hypot((x - 0.072) * 1.4, (y + 0.015) * 1.6, (z - 0.115) * 1.8);
    z +=
      0.009 * Math.exp(-cheekDistL * cheekDistL * 220) +
      0.009 * Math.exp(-cheekDistR * cheekDistR * 220);

    // Orbital socket recess around eye centers (x = +/-0.050, y = 0.024)
    const eyeL = Math.hypot((x + 0.05) * 1.25, (y - 0.024) * 1.65);
    const eyeR = Math.hypot((x - 0.05) * 1.25, (y - 0.024) * 1.65);
    if (z > 0.07) {
      z -=
        0.021 * Math.exp(-(eyeL * eyeL) / 0.0014) +
        0.021 * Math.exp(-(eyeR * eyeR) / 0.0014);
    }

    // Refined nose bridge and soft tip
    if (z > 0.08 && y < 0.04 && y > -0.052) {
      const noseWidth = Math.exp(-(x * x) / 0.00024);
      const noseProfile = Math.exp(-Math.pow((y + 0.022) / 0.024, 2));
      z += 0.022 * noseWidth * noseProfile;
      const bridgeProfile = Math.exp(-Math.pow((y - 0.012) / 0.024, 2));
      z += 0.009 * Math.exp(-(x * x) / 0.00014) * bridgeProfile;
    }

    // Soft lip pillow contour behind the articulated morph-target mouth
    if (z > 0.08 && y < -0.058 && y > -0.106) {
      const mouthMask =
        Math.exp(-(x * x) / 0.0016) * Math.exp(-Math.pow((y + 0.082) / 0.018, 2));
      z -= 0.006 * mouthMask;
    }

    pos.setXYZ(i, x, y, z);
  }

  geo.computeVertexNormals();

  const baseArr = pos.array as Float32Array;
  const morphTargets: THREE.BufferAttribute[] = [];
  const dict: Record<string, number> = {};

  const addMorph = (
    name: string,
    deform: (x: number, y: number, z: number) => [number, number, number],
  ) => {
    const arr = new Float32Array(baseArr.length);
    for (let i = 0; i < pos.count; i += 1) {
      const x = baseArr[i * 3];
      const y = baseArr[i * 3 + 1];
      const z = baseArr[i * 3 + 2];
      const [dx, dy, dz] = deform(x, y, z);
      arr[i * 3] = x + dx;
      arr[i * 3 + 1] = y + dy;
      arr[i * 3 + 2] = z + dz;
    }
    dict[name] = morphTargets.length;
    morphTargets.push(new THREE.BufferAttribute(arr, 3));
  };

  addMorph('jawOpen', (x, y, z) => {
    if (y > -0.068 || z < 0.01) return [0, 0, 0];
    const influence = Math.min(1, (-y - 0.068) / 0.11) * Math.exp(-(x * x) / 0.009);
    return [0, -0.022 * influence, -0.005 * influence];
  });

  addMorph('cheekSquintLeft', (x, y, z) => {
    if (x >= 0 || z < 0.06) return [0, 0, 0];
    const d = Math.hypot((x + 0.065) * 1.4, (y + 0.012) * 1.6);
    const w = Math.exp(-(d * d) / 0.003);
    return [-0.003 * w, 0.007 * w, 0.005 * w];
  });

  addMorph('cheekSquintRight', (x, y, z) => {
    if (x <= 0 || z < 0.06) return [0, 0, 0];
    const d = Math.hypot((x - 0.065) * 1.4, (y + 0.012) * 1.6);
    const w = Math.exp(-(d * d) / 0.003);
    return [0.003 * w, 0.007 * w, 0.005 * w];
  });

  addMorph('viseme_aa', (x, y, z) => {
    if (y > -0.068 || z < 0.01) return [0, 0, 0];
    const influence = Math.min(1, (-y - 0.068) / 0.11) * Math.exp(-(x * x) / 0.009);
    return [0, -0.02 * influence, -0.004 * influence];
  });

  addMorph('viseme_O', (x, y, z) => {
    if (y > -0.068 || z < 0.01) return [0, 0, 0];
    const influence = Math.min(1, (-y - 0.068) / 0.11) * Math.exp(-(x * x) / 0.008);
    return [-x * 0.05 * influence, -0.015 * influence, 0.003 * influence];
  });

  geo.morphAttributes.position = morphTargets;
  (geo as THREE.BufferGeometry & { userData: Record<string, unknown> }).userData.morphDict = dict;
  return geo;
}

/**
 * Builds sculpted morph-target lips that rest softly closed when idle
 * and articulate smoothly across all 15 Oculus visemes and ARKit mouth shapes.
 */
function buildMorphTargetLipsGeometry(): {
  geometry: THREE.BufferGeometry;
  dictionary: Record<string, number>;
} {
  // Use a closed-seam torus compressed vertically so upper & lower lips gently touch at rest
  const geo = new THREE.TorusGeometry(0.025, 0.0078, 22, 52);
  const pos = geo.attributes.position as THREE.BufferAttribute;

  for (let i = 0; i < pos.count; i += 1) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);

    x *= 1.24;
    // Compress vertical opening so upper and lower lip cushions meet cleanly at y=0
    y *= 0.23;
    z *= 0.85;

    // Gentle cupid's bow on upper lip and pillowy fullness on lower lip
    const centerBell = Math.exp(-(x * x) / 0.00055);
    if (y >= 0) {
      y += (0.0022 * Math.cos(x * 92) + 0.0014) * centerBell;
    } else {
      y -= 0.0024 * centerBell;
    }

    // Subtle natural relaxed upward lip corner curve
    const cornerFrac = Math.min(1, Math.abs(x) / 0.036);
    y += 0.0018 * cornerFrac * cornerFrac;

    // Curve gently around face surface
    z -= x * x * 1.4;

    // Taper thickness toward corners
    const cornerTaper = Math.max(0.28, 1 - Math.pow(cornerFrac, 2));
    z *= 0.55 + 0.45 * cornerTaper;

    pos.setXYZ(i, x, y, z);
  }

  geo.computeVertexNormals();

  const base = pos.array as Float32Array;
  const morphs: THREE.BufferAttribute[] = [];
  const dictionary: Record<string, number> = {};

  interface LipPose {
    openY: number;
    widthScale: number;
    puckerZ: number;
    upperLift: number;
    cornerLiftL: number;
    cornerLiftR: number;
    lowerTuckZ?: number;
  }

  const lipPoses: Record<string, LipPose> = {
    viseme_sil: { openY: 0, widthScale: 1, puckerZ: 0, upperLift: 0, cornerLiftL: 0, cornerLiftR: 0 },
    viseme_PP: { openY: -0.0018, widthScale: 0.96, puckerZ: -0.0015, upperLift: -0.001, cornerLiftL: 0, cornerLiftR: 0 },
    viseme_FF: { openY: 0.0055, widthScale: 1.04, puckerZ: 0.001, upperLift: 0.003, cornerLiftL: 0.001, cornerLiftR: 0.001, lowerTuckZ: -0.006 },
    viseme_TH: { openY: 0.0085, widthScale: 1.03, puckerZ: 0.002, upperLift: 0.002, cornerLiftL: 0, cornerLiftR: 0 },
    viseme_DD: { openY: 0.0105, widthScale: 1.02, puckerZ: 0.001, upperLift: 0.002, cornerLiftL: 0.001, cornerLiftR: 0.001 },
    viseme_kk: { openY: 0.0125, widthScale: 1.04, puckerZ: 0, upperLift: 0.002, cornerLiftL: 0, cornerLiftR: 0 },
    viseme_CH: { openY: 0.01, widthScale: 0.86, puckerZ: 0.009, upperLift: 0.003, cornerLiftL: 0, cornerLiftR: 0 },
    viseme_SS: { openY: 0.007, widthScale: 1.12, puckerZ: -0.001, upperLift: 0.002, cornerLiftL: 0.0025, cornerLiftR: 0.0025 },
    viseme_nn: { openY: 0.008, widthScale: 1.02, puckerZ: 0, upperLift: 0.001, cornerLiftL: 0, cornerLiftR: 0 },
    viseme_RR: { openY: 0.0095, widthScale: 0.88, puckerZ: 0.007, upperLift: 0.002, cornerLiftL: 0, cornerLiftR: 0 },
    viseme_aa: { openY: 0.023, widthScale: 1.04, puckerZ: 0.001, upperLift: 0.004, cornerLiftL: -0.001, cornerLiftR: -0.001 },
    viseme_E: { openY: 0.0135, widthScale: 1.15, puckerZ: 0, upperLift: 0.003, cornerLiftL: 0.0035, cornerLiftR: 0.0035 },
    viseme_I: { openY: 0.0105, widthScale: 1.2, puckerZ: -0.001, upperLift: 0.003, cornerLiftL: 0.005, cornerLiftR: 0.005 },
    viseme_O: { openY: 0.0185, widthScale: 0.78, puckerZ: 0.011, upperLift: 0.003, cornerLiftL: -0.001, cornerLiftR: -0.001 },
    viseme_U: { openY: 0.011, widthScale: 0.68, puckerZ: 0.014, upperLift: 0.002, cornerLiftL: 0, cornerLiftR: 0 },
    jawOpen: { openY: 0.021, widthScale: 1.0, puckerZ: 0, upperLift: 0.002, cornerLiftL: 0, cornerLiftR: 0 },
    mouthSmileLeft: { openY: 0.0005, widthScale: 1.06, puckerZ: -0.0015, upperLift: 0.0005, cornerLiftL: 0.0095, cornerLiftR: 0 },
    mouthSmileRight: { openY: 0.0005, widthScale: 1.06, puckerZ: -0.0015, upperLift: 0.0005, cornerLiftL: 0, cornerLiftR: 0.0095 },
    mouthFrownLeft: { openY: 0, widthScale: 0.96, puckerZ: 0.001, upperLift: 0, cornerLiftL: -0.0065, cornerLiftR: 0 },
    mouthFrownRight: { openY: 0, widthScale: 0.96, puckerZ: 0.001, upperLift: 0, cornerLiftL: 0, cornerLiftR: -0.0065 },
    mouthPucker: { openY: 0.004, widthScale: 0.7, puckerZ: 0.013, upperLift: 0.002, cornerLiftL: 0, cornerLiftR: 0 },
    mouthFunnel: { openY: 0.011, widthScale: 0.82, puckerZ: 0.011, upperLift: 0.003, cornerLiftL: 0, cornerLiftR: 0 },
    mouthClose: { openY: -0.002, widthScale: 0.97, puckerZ: -0.0015, upperLift: -0.001, cornerLiftL: 0, cornerLiftR: 0 },
  };

  for (const [name, pose] of Object.entries(lipPoses)) {
    const target = new Float32Array(base.length);
    for (let i = 0; i < pos.count; i += 1) {
      const bx = base[i * 3];
      const by = base[i * 3 + 1];
      const bz = base[i * 3 + 2];

      const centerFactor = Math.exp(-(bx * bx) / 0.0008);
      const isUpper = by >= 0;

      let nx = bx * pose.widthScale;
      let ny = by;
      let nz = bz + pose.puckerZ * centerFactor;

      if (isUpper) {
        ny += (pose.openY * 0.26 + pose.upperLift) * centerFactor;
      } else {
        ny -= pose.openY * 0.88 * centerFactor;
        if (pose.lowerTuckZ) {
          nz += pose.lowerTuckZ * centerFactor;
        }
      }

      if (bx < 0 && pose.cornerLiftL !== 0) {
        const cornerW = Math.min(1, Math.abs(bx) / 0.032);
        ny += pose.cornerLiftL * cornerW * cornerW;
        nx -= 0.003 * Math.sign(pose.cornerLiftL) * cornerW;
      } else if (bx > 0 && pose.cornerLiftR !== 0) {
        const cornerW = Math.min(1, Math.abs(bx) / 0.032);
        ny += pose.cornerLiftR * cornerW * cornerW;
        nx += 0.003 * Math.sign(pose.cornerLiftR) * cornerW;
      }

      target[i * 3] = nx;
      target[i * 3 + 1] = ny;
      target[i * 3 + 2] = nz;
    }

    dictionary[name] = morphs.length;
    morphs.push(new THREE.BufferAttribute(target, 3));
  }

  geo.morphAttributes.position = morphs;
  return { geometry: geo, dictionary };
}

/**
 * Sculpts a smooth upper torso/shoulder mantle with rounded organic shoulders
 * so there are no sharp cylinder cap edges or clipping collar geometry.
 */
function buildSculptedTorsoGeometry(): THREE.BufferGeometry {
  const geo = new THREE.SphereGeometry(0.32, 56, 36, 0, Math.PI * 2, 0, Math.PI * 0.62);
  const pos = geo.attributes.position as THREE.BufferAttribute;

  for (let i = 0; i < pos.count; i += 1) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);

    // Broad graceful shoulders, gentle chest depth
    x *= 1.18;
    y *= 0.88;
    z *= 0.56;

    // Flatten neckline opening softly around neck radius
    const radial = Math.hypot(x, z);
    if (y > 0.16 && radial < 0.095) {
      y = 0.22 - (0.095 - radial) * 0.18;
    }

    pos.setXYZ(i, x, y, z);
  }

  geo.computeVertexNormals();
  return geo;
}

/**
 * Builds an open-face sculpted hair crown shell that arches cleanly above the forehead,
 * frames the temples behind the eyes, and wraps smoothly down the back of the head.
 */
function buildSculptedHairCrownGeometry(style: 'bob' | 'sleek'): THREE.BufferGeometry {
  const geo = new THREE.SphereGeometry(0.17, 64, 48);
  const pos = geo.attributes.position as THREE.BufferAttribute;

  for (let i = 0; i < pos.count; i += 1) {
    let x = pos.getX(i);
    let y = pos.getY(i);
    let z = pos.getZ(i);

    // Match head silhouette with natural hair volume
    x *= style === 'bob' ? 1.02 : 0.96;
    y *= 1.24;
    z *= 1.03;

    // Carve an open facial window in front (+Z): pull vertices below the arched hairline
    // smoothly back behind the temples & forehead so eyes, brows, and cheeks are 100% unobstructed.
    const frontHairlineY =
      (style === 'bob' ? 0.092 : 0.102) -
      0.036 * Math.pow(Math.min(1, Math.abs(x) / 0.13), 1.8) +
      (style === 'sleek' ? x * 0.12 : -x * 0.06);

    if (z > -0.025 && y < frontHairlineY) {
      // Smoothly wrap lower front vertices backward behind the cheeks/temples
      const below = Math.min(1, (frontHairlineY - y) / 0.075);
      const faceCenterMask = Math.exp(-(x * x) / 0.018);

      // Push front-center hair behind the forehead/face into the interior/back
      if (faceCenterMask > 0.15) {
        z = Math.min(z, -0.015 - 0.06 * faceCenterMask * below);
        y = Math.max(y, frontHairlineY - 0.015 * (1 - faceCenterMask));
      } else {
        // Side locks frame softly outside cheekbones without covering the eyes
        z = Math.min(z, 0.032 - 0.02 * below);
      }
    }

    // Bob style extends fuller at the back/lower sides; sleek tapers close to nape
    if (style === 'bob' && y < -0.02 && z < 0.04) {
      const drop = Math.min(1, (-y - 0.02) / 0.18);
      x *= 1 + 0.12 * drop;
      y -= 0.055 * drop;
    } else if (style === 'sleek' && y < -0.05) {
      const taper = Math.min(1, (-y - 0.05) / 0.16);
      x *= 1 - 0.18 * taper;
    }

    pos.setXYZ(i, x, y, z);
  }

  geo.computeVertexNormals();
  return geo;
}

export function createProceduralPersonaRig(theme: AvatarVisualTheme): ProceduralAvatarRig {
  const disposables: { dispose: () => void }[] = [];
  const track = <T extends { dispose: () => void }>(item: T): T => {
    disposables.push(item);
    return item;
  };

  const root = new THREE.Group();
  const torsoGroup = new THREE.Group();
  root.add(torsoGroup);

  const skinMat = track(
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(theme.skinTone),
      roughness: 0.52,
      metalness: 0.0,
      sheen: 0.35,
      sheenRoughness: 0.68,
      sheenColor: new THREE.Color(theme.skinShadow),
      clearcoat: 0.05,
      clearcoatRoughness: 0.75,
    }),
  );

  const lipMat = track(
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(theme.lipColor),
      roughness: 0.38,
      metalness: 0.0,
      clearcoat: 0.24,
      clearcoatRoughness: 0.4,
    }),
  );

  const hairMat = track(
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(theme.hairColor),
      roughness: 0.58,
      metalness: 0.04,
      sheen: 0.5,
      sheenRoughness: 0.52,
      sheenColor: new THREE.Color(theme.hairHighlight),
    }),
  );

  const browMat = track(
    new THREE.MeshStandardMaterial({
      color: new THREE.Color(theme.eyebrowColor),
      roughness: 0.72,
    }),
  );

  const lashMat = track(
    new THREE.MeshStandardMaterial({
      color: new THREE.Color(theme.eyebrowColor).multiplyScalar(0.55),
      roughness: 0.6,
    }),
  );

  const outfitMat = track(
    new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(theme.outfitColor),
      roughness: 0.82,
      sheen: 0.42,
      sheenRoughness: 0.78,
      sheenColor: new THREE.Color(theme.outfitAccent),
    }),
  );

  const collarMat = track(
    new THREE.MeshStandardMaterial({
      color: new THREE.Color(theme.outfitAccent),
      roughness: 0.78,
    }),
  );

  // Smooth sculpted half-body shoulder mantle
  const torsoGeo = track(buildSculptedTorsoGeometry());
  const torsoMesh = new THREE.Mesh(torsoGeo, outfitMat);
  torsoMesh.position.set(0, -0.4, -0.02);
  torsoMesh.castShadow = true;
  torsoMesh.receiveShadow = true;
  torsoGroup.add(torsoMesh);

  // Clean flush crew/mock neckline hugging the neck base (no floating chest clip)
  const collarGeo = track(new THREE.CylinderGeometry(0.072, 0.088, 0.046, 36));
  const collarMesh = new THREE.Mesh(collarGeo, collarMat);
  collarMesh.position.set(0, -0.172, -0.008);
  torsoGroup.add(collarMesh);

  // Neck bone + sculpted neck
  const neckBone = new THREE.Group();
  neckBone.position.set(0, -0.155, -0.005);
  torsoGroup.add(neckBone);

  const neckGeo = track(new THREE.CylinderGeometry(0.054, 0.066, 0.145, 32));
  const neckMesh = new THREE.Mesh(neckGeo, skinMat);
  neckMesh.position.set(0, 0.055, 0);
  neckMesh.castShadow = true;
  neckMesh.receiveShadow = true;
  neckBone.add(neckMesh);

  // Head pivot bone
  const headBone = new THREE.Group();
  headBone.position.set(0, 0.185, 0.012);
  neckBone.add(headBone);

  const headGeo = track(buildSculptedHeadGeometry());
  const headMesh = new THREE.Mesh(headGeo, skinMat);
  headMesh.morphTargetDictionary =
    ((headGeo as THREE.BufferGeometry & { userData: Record<string, unknown> }).userData
      .morphDict as Record<string, number>) ?? {};
  headMesh.morphTargetInfluences = new Array(
    Object.keys(headMesh.morphTargetDictionary).length,
  ).fill(0);
  headMesh.castShadow = true;
  headMesh.receiveShadow = true;
  headBone.add(headMesh);

  // Subtle sculpted ears
  const earGeo = track(new THREE.SphereGeometry(0.022, 20, 16));
  const leftEar = new THREE.Mesh(earGeo, skinMat);
  leftEar.scale.set(0.45, 1.32, 0.72);
  leftEar.position.set(-0.135, -0.004, -0.012);
  leftEar.rotation.z = 0.12;
  headBone.add(leftEar);

  const rightEar = new THREE.Mesh(earGeo, skinMat);
  rightEar.scale.set(0.45, 1.32, 0.72);
  rightEar.position.set(0.135, -0.004, -0.012);
  rightEar.rotation.z = -0.12;
  headBone.add(rightEar);

  // Inner mouth cavity + subtle upper teeth (hidden when lips are resting closed)
  const cavityGeo = track(new THREE.SphereGeometry(0.025, 24, 16));
  const cavityMat = track(new THREE.MeshBasicMaterial({ color: 0x260f13 }));
  const cavityMesh = new THREE.Mesh(cavityGeo, cavityMat);
  cavityMesh.scale.set(1.12, 0.08, 0.35);
  cavityMesh.position.set(0, -0.082, 0.12);
  cavityMesh.visible = false;
  headBone.add(cavityMesh);

  const teethGeo = track(
    new THREE.CylinderGeometry(0.02, 0.02, 0.0065, 20, 1, true, -0.85, 1.7),
  );
  const teethMat = track(
    new THREE.MeshStandardMaterial({ color: 0xf7f4ef, roughness: 0.28 }),
  );
  const teethMesh = new THREE.Mesh(teethGeo, teethMat);
  teethMesh.position.set(0, -0.077, 0.109);
  teethMesh.visible = false;
  headBone.add(teethMesh);

  // Morph-target sculpted lips
  const { geometry: mouthGeo, dictionary: mouthDict } = buildMorphTargetLipsGeometry();
  track(mouthGeo);
  const mouthMesh = new THREE.Mesh(mouthGeo, lipMat);
  mouthMesh.morphTargetDictionary = mouthDict;
  mouthMesh.morphTargetInfluences = new Array(Object.keys(mouthDict).length).fill(0);
  mouthMesh.position.set(0, -0.082, 0.131);
  headBone.add(mouthMesh);

  // Expressive eyes with iris texture, corneal sheen, eyelids, and subtle upper lash rim
  const irisTex = track(createIrisTexture(theme.eyeColor));
  const scleraMat = track(
    new THREE.MeshPhysicalMaterial({
      color: 0xfaf8f6,
      roughness: 0.16,
      clearcoat: 0.65,
      clearcoatRoughness: 0.08,
    }),
  );
  const irisMat = track(
    new THREE.MeshStandardMaterial({
      map: irisTex,
      roughness: 0.14,
      metalness: 0.05,
    }),
  );
  const lidGeo = track(
    new THREE.SphereGeometry(0.0238, 24, 16, 0, Math.PI * 2, 0, Math.PI * 0.5),
  );
  const lashRimGeo = track(
    new THREE.TorusGeometry(0.0238, 0.0018, 10, 28, Math.PI),
  );
  const eyeBallGeo = track(new THREE.SphereGeometry(0.0215, 28, 22));
  const irisGeo = track(new THREE.CircleGeometry(0.0124, 32));

  const buildEye = (side: -1 | 1) => {
    const socket = new THREE.Group();
    socket.position.set(side * 0.05, 0.024, 0.123);
    headBone.add(socket);

    const pivot = new THREE.Group();
    socket.add(pivot);

    const ball = new THREE.Mesh(eyeBallGeo, scleraMat);
    pivot.add(ball);

    const iris = new THREE.Mesh(irisGeo, irisMat);
    iris.position.set(0, 0, 0.0219);
    pivot.add(iris);

    const upperLid = new THREE.Mesh(lidGeo, skinMat);
    upperLid.rotation.x = -0.82;
    const lashRim = new THREE.Mesh(lashRimGeo, lashMat);
    lashRim.rotation.x = Math.PI / 2;
    upperLid.add(lashRim);
    socket.add(upperLid);

    const lowerLid = new THREE.Mesh(lidGeo, skinMat);
    lowerLid.rotation.x = Math.PI + 0.94;
    socket.add(lowerLid);

    return { pivot, upperLid, lowerLid };
  };

  const leftEye = buildEye(-1);
  const rightEye = buildEye(1);

  // Sculpted expressive eyebrows sitting cleanly above eye sockets
  const browCurveL = new THREE.CatmullRomCurve3([
    new THREE.Vector3(-0.022, 0.001, 0.005),
    new THREE.Vector3(-0.051, 0.009, 0.008),
    new THREE.Vector3(-0.078, 0.001, -0.007),
  ]);
  const browCurveR = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0.022, 0.001, 0.005),
    new THREE.Vector3(0.051, 0.009, 0.008),
    new THREE.Vector3(0.078, 0.001, -0.007),
  ]);
  const leftBrowGeo = track(new THREE.TubeGeometry(browCurveL, 20, 0.0038, 10, false));
  const rightBrowGeo = track(new THREE.TubeGeometry(browCurveR, 20, 0.0038, 10, false));

  const leftBrow = new THREE.Mesh(leftBrowGeo, browMat);
  leftBrow.position.set(0, 0.055, 0.135);
  headBone.add(leftBrow);

  const rightBrow = new THREE.Mesh(rightBrowGeo, browMat);
  rightBrow.position.set(0, 0.055, 0.135);
  headBone.add(rightBrow);

  // Open-face sculpted hairstyle per persona
  buildHairGeometry(headBone, hairMat, theme.hairStyle, track);

  const morphMeshes = [mouthMesh, headMesh];

  const applyMorphWeights = (weights: Record<string, number>) => {
    for (const mesh of morphMeshes) {
      const dict = mesh.morphTargetDictionary;
      const inf = mesh.morphTargetInfluences;
      if (!dict || !inf) continue;
      for (const [key, idx] of Object.entries(dict)) {
        inf[idx] = Math.min(1, Math.max(0, weights[key] ?? 0));
      }
    }

    // Dynamically reveal dark mouth cavity & subtle teeth glint only when mouth opens
    const mouthOpen = Math.max(
      weights.jawOpen ?? 0,
      weights.viseme_aa ?? 0,
      (weights.viseme_O ?? 0) * 0.9,
      (weights.viseme_E ?? 0) * 0.72,
      (weights.viseme_I ?? 0) * 0.62,
      (weights.viseme_U ?? 0) * 0.55,
      (weights.viseme_kk ?? 0) * 0.6,
      (weights.viseme_DD ?? 0) * 0.5,
      (weights.viseme_CH ?? 0) * 0.5,
      (weights.viseme_TH ?? 0) * 0.45,
      (weights.viseme_RR ?? 0) * 0.45,
    );
    const showCavity = mouthOpen > 0.06;
    cavityMesh.visible = showCavity;
    teethMesh.visible = mouthOpen > 0.14;
    if (showCavity) {
      const openScaleY = Math.min(0.75, mouthOpen * 0.72);
      cavityMesh.scale.set(1.08, openScaleY, 0.42);
      cavityMesh.position.y = -0.083 - mouthOpen * 0.008;
    }

    // Drive articulated upper & lower eyelids
    const blinkL = Math.min(1, Math.max(0, weights.eyeBlinkLeft ?? 0));
    const blinkR = Math.min(1, Math.max(0, weights.eyeBlinkRight ?? 0));
    const squintL = Math.min(1, Math.max(0, weights.eyeSquintLeft ?? 0));
    const squintR = Math.min(1, Math.max(0, weights.eyeSquintRight ?? 0));
    const wideL = Math.min(1, Math.max(0, weights.eyeWideLeft ?? 0));
    const wideR = Math.min(1, Math.max(0, weights.eyeWideRight ?? 0));

    leftEye.upperLid.rotation.x = -0.82 - wideL * 0.16 + blinkL * 1.24 + squintL * 0.2;
    rightEye.upperLid.rotation.x = -0.82 - wideR * 0.16 + blinkR * 1.24 + squintR * 0.2;
    leftEye.lowerLid.rotation.x = Math.PI + 0.94 - blinkL * 0.28 - squintL * 0.22;
    rightEye.lowerLid.rotation.x = Math.PI + 0.94 - blinkR * 0.28 - squintR * 0.22;

    // Drive sculpted eyebrows
    const innerUp = weights.browInnerUp ?? 0;
    const outerUpL = weights.browOuterUpLeft ?? 0;
    const outerUpR = weights.browOuterUpRight ?? 0;
    const downL = weights.browDownLeft ?? 0;
    const downR = weights.browDownRight ?? 0;

    leftBrow.position.y = 0.055 + (innerUp * 0.5 + outerUpL * 0.5 - downL * 0.65) * 0.015;
    rightBrow.position.y = 0.055 + (innerUp * 0.5 + outerUpR * 0.5 - downR * 0.65) * 0.015;
    leftBrow.rotation.z = innerUp * 0.16 - outerUpL * 0.12 - downL * 0.14;
    rightBrow.rotation.z = -innerUp * 0.16 + outerUpR * 0.12 + downR * 0.14;
  };

  return {
    root,
    torsoGroup,
    neckBone,
    headBone,
    leftEyePivot: leftEye.pivot,
    rightEyePivot: rightEye.pivot,
    leftBrow,
    rightBrow,
    leftUpperLid: leftEye.upperLid,
    rightUpperLid: rightEye.upperLid,
    leftLowerLid: leftEye.lowerLid,
    rightLowerLid: rightEye.lowerLid,
    mouthMesh,
    headMesh,
    morphMeshes,
    applyMorphWeights,
    dispose: () => {
      for (const item of disposables) {
        item.dispose();
      }
    },
  };
}

function buildHairGeometry(
  headBone: THREE.Group,
  hairMat: THREE.Material,
  style: 'bob' | 'sleek',
  track: <T extends { dispose: () => void }>(item: T) => T,
): void {
  const hairGroup = new THREE.Group();
  headBone.add(hairGroup);

  // Open-face sculpted crown shell (zero eye/forehead clipping)
  const crownGeo = track(buildSculptedHairCrownGeometry(style));
  const crown = new THREE.Mesh(crownGeo, hairMat);
  crown.position.set(0, 0.016, -0.01);
  crown.castShadow = true;
  hairGroup.add(crown);

  if (style === 'bob') {
    // Soft framing bob locks resting outside the jawline
    const sideGeo = track(new THREE.CapsuleGeometry(0.052, 0.21, 14, 24));
    const leftSide = new THREE.Mesh(sideGeo, hairMat);
    leftSide.position.set(-0.144, -0.035, -0.025);
    leftSide.rotation.z = -0.14;
    leftSide.rotation.x = 0.06;
    leftSide.scale.set(0.75, 1.05, 1.25);
    hairGroup.add(leftSide);

    const rightSide = new THREE.Mesh(sideGeo, hairMat);
    rightSide.position.set(0.144, -0.035, -0.025);
    rightSide.rotation.z = 0.14;
    rightSide.rotation.x = 0.06;
    rightSide.scale.set(0.75, 1.05, 1.25);
    hairGroup.add(rightSide);

    // Back bob curtain behind neck
    const backGeo = track(new THREE.SphereGeometry(0.155, 36, 28));
    const back = new THREE.Mesh(backGeo, hairMat);
    back.position.set(0, -0.055, -0.072);
    back.scale.set(1.06, 1.18, 0.72);
    hairGroup.add(back);

    // Soft side-parted temple sweep high above eyebrows
    const partCurveL = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-0.02, 0.172, 0.078),
      new THREE.Vector3(-0.088, 0.142, 0.074),
      new THREE.Vector3(-0.142, 0.072, 0.02),
    ]);
    const partCurveR = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-0.015, 0.174, 0.076),
      new THREE.Vector3(0.072, 0.148, 0.078),
      new THREE.Vector3(0.14, 0.074, 0.022),
    ]);
    const waveL = new THREE.Mesh(
      track(new THREE.TubeGeometry(partCurveL, 24, 0.028, 14, false)),
      hairMat,
    );
    waveL.scale.set(1, 0.78, 0.85);
    hairGroup.add(waveL);

    const waveR = new THREE.Mesh(
      track(new THREE.TubeGeometry(partCurveR, 24, 0.03, 14, false)),
      hairMat,
    );
    waveR.scale.set(1, 0.8, 0.85);
    hairGroup.add(waveR);
  } else {
    // Sleek sculpted architectural side-part + low back chignon
    const sweepCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-0.065, 0.168, 0.068),
      new THREE.Vector3(0.035, 0.162, 0.088),
      new THREE.Vector3(0.132, 0.095, 0.032),
    ]);
    const sweep = new THREE.Mesh(
      track(new THREE.TubeGeometry(sweepCurve, 24, 0.027, 14, false)),
      hairMat,
    );
    sweep.scale.set(1.0, 0.75, 0.82);
    hairGroup.add(sweep);

    const leftSweepCurve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-0.055, 0.166, 0.068),
      new THREE.Vector3(-0.115, 0.125, 0.052),
      new THREE.Vector3(-0.142, 0.05, 0.0),
    ]);
    const leftSweep = new THREE.Mesh(
      track(new THREE.TubeGeometry(leftSweepCurve, 20, 0.022, 12, false)),
      hairMat,
    );
    hairGroup.add(leftSweep);

    // Sculpted back chignon bun behind the head
    const bunGeo = track(new THREE.SphereGeometry(0.08, 28, 24));
    const bun = new THREE.Mesh(bunGeo, hairMat);
    bun.position.set(0, -0.025, -0.162);
    bun.scale.set(1.12, 0.94, 0.82);
    hairGroup.add(bun);
  }
}

export const PROCEDURAL_MORPH_COUNT = PROCEDURAL_MORPH_NAMES.length;
