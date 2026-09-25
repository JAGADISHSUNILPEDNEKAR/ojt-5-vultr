import { useEffect, useLayoutEffect, useMemo, useRef, type MutableRefObject } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";

import { GRADIENT_ENCODING_MAX, type PreparedVolume } from "../../lib/volumeRendering";

/**
 * Opaque-ish scene objects that should occlude the brain volume (visible tumor
 * surfaces, MRI slice planes) are put on this layer. Each frame they are
 * rendered depth-only into an offscreen target and the volume ray-marcher
 * stops every ray at that depth — so brain tissue in front of them covers
 * them, and tissue behind them does not bleed through.
 */
export const OCCLUDER_LAYER = 5;

/** Ray-march step in voxels: fine when idle, coarse while the view moves. */
const STEP_IDLE = 0.5;
const STEP_ROTATING = 0.8;
const STEP_INTERACTING = 1.4;
/** Time after the last camera change before rendering at full quality. */
const REFINE_DELAY_MS = 160;

/** Key light in camera space (toward the light): above-left, slightly in front. */
const KEY_LIGHT_CAMERA = new THREE.Vector3(-0.45, 0.7, 0.55).normalize();

const VOLUME_VERT = /* glsl */ `
  varying vec3 vTex;
  void main() {
    vTex = position;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

/**
 * Direct volume rendering of the patient's MRI (front-to-back
 * emission–absorption, opacity-corrected for the step size).
 *
 * Positions are in voxel units q ∈ [0, shape]; texture coords = q / shape.
 * Shading happens in an orthonormal millimetre frame aligned with the voxel
 * axes (q-directions scaled by spacing), where the precomputed per-mm
 * gradient is a true physical normal — so anisotropic voxels shade correctly.
 *
 * Transfer function (all inputs are this scan's own voxels):
 *   - opacity   = boundary strength: smoothstep of |∇I| relative to the
 *                 scan's own 90th-percentile gradient, so it picks out real
 *                 interfaces — pial surface, sulcal CSF, ventricle walls,
 *                 grey/white boundaries — while homogeneous tissue stays
 *                 clear; interfaces seen edge-on (silhouettes) are weighted up;
 *                 plus a faint intensity-proportional tissue density.
 *   - color     = windowed MRI intensity (σ≈1 voxel smoothed) on a neutral grey ramp, lit by a key
 *                 light and a headlight using the gradient normal (two-sided
 *                 Lambert + weak Blinn–Phong), with depth cueing so deeper
 *                 structures recede.
 */
const VOLUME_FRAG = /* glsl */ `
  precision highp float;
  precision highp sampler3D;

  uniform sampler3D uVolume;
  uniform sampler3D uGradient;
  uniform sampler3D uBoundary;
  uniform sampler2D uDepth;
  uniform float uUseDepth;
  uniform vec2 uResolution;
  uniform mat4 uClipToTex;
  uniform vec3 uCameraTex;
  uniform vec3 uShape;
  uniform vec3 uSpacing;
  uniform vec3 uBoxMin;
  uniform vec3 uBoxMax;
  uniform vec3 uLight;
  uniform float uStep;
  uniform float uOpacity;
  uniform float uDetail;
  uniform float uGradRef;
  uniform float uDepthRange;

  varying vec3 vTex;

  const int MAX_STEPS = 1400;
  const float GMAX = ${GRADIENT_ENCODING_MAX.toFixed(4)};

  vec2 hitBox(vec3 o, vec3 d) {
    vec3 inv = 1.0 / d;
    vec3 t0 = (uBoxMin - o) * inv;
    vec3 t1 = (uBoxMax - o) * inv;
    vec3 tmin = min(t0, t1);
    vec3 tmax = max(t0, t1);
    return vec2(max(max(tmin.x, tmin.y), tmin.z), min(min(tmax.x, tmax.y), tmax.z));
  }

  void main() {
    vec3 o = uCameraTex * uShape;
    vec3 d = normalize(vTex * uShape - o);
    vec2 span = hitBox(o, d);
    float tNear = max(span.x, 0.0);
    float tFar = span.y;

    // Stop at the front surface of occluders (tumor, slice planes).
    if (uUseDepth > 0.5) {
      vec2 uv = gl_FragCoord.xy / uResolution;
      float z = texture(uDepth, uv).x;
      if (z < 1.0) {
        vec4 p = uClipToTex * vec4(uv * 2.0 - 1.0, z * 2.0 - 1.0, 1.0);
        vec3 hit = (p.xyz / p.w) * uShape;
        tFar = min(tFar, dot(hit - o, d));
      }
    }
    if (tFar <= tNear) discard;

    // Per-pixel start offset breaks up wood-grain banding. Interleaved
    // gradient noise stays well distributed at any pixel coordinate (a
    // sin-based hash loses float precision there and becomes structured).
    float jitter = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float t = tNear + jitter * uStep;

    vec3 invShape = 1.0 / uShape;
    vec3 viewMm = -normalize(d * uSpacing);
    vec3 halfVec = normalize(uLight + viewMm);

    // Anatomical detail: how weak an interface (relative to this scan's
    // typical gradient) still becomes visible.
    float edgeLo = mix(1.5, 0.30, uDetail);
    float edgeHi = edgeLo * 2.5;
    float density = mix(0.003, 0.012, uDetail);

    vec4 acc = vec4(0.0);
    float tEntry = -1.0;
    for (int i = 0; i < MAX_STEPS; i++) {
      if (t > tFar || acc.a > 0.975) break;
      vec3 tc = (o + d * t) * invShape;
      float tHere = t;
      t += uStep;

      float v = texture(uVolume, tc).r;
      if (v < 0.003) continue;
      // Fade in across the tissue/air boundary using the smoothed volume, so
      // the outer surface — and the depth cue measured from it — is not
      // terraced by the slice-wise skull-strip mask.
      float vs = texture(uBoundary, tc).r;
      float inside = smoothstep(0.08, 0.22, vs);
      if (inside <= 0.0) continue;
      if (tEntry < 0.0) tEntry = tHere;

      vec4 gs = texture(uGradient, tc);
      vec3 gv = gs.rgb * 2.0 - 1.0;
      float gm = gs.a * gs.a * GMAX;
      float edge = smoothstep(edgeLo, edgeHi, gm / uGradRef);

      float glen = length(gv);
      vec3 n = glen > 1e-4 ? gv / glen : viewMm;
      float facing = dot(n, viewMm);
      n = facing < 0.0 ? -n : n;
      float sil = 1.0 - abs(facing);

      float diffuse = max(dot(n, uLight), 0.0);
      float head = abs(facing);
      float spec = pow(max(dot(n, halfVec), 0.0), 36.0);

      // Tone from the σ≈1 voxel smoothed intensity: raw trilinear values dip
      // toward the zero-valued air at the terraced mask edge, which would draw
      // a dark line along every slice.
      vec3 tissue = mix(vec3(0.46, 0.49, 0.55), vec3(0.98, 0.98, 1.0), vs);
      vec3 col = tissue * (0.42 + 0.62 * diffuse + 0.30 * head);
      col += vec3(0.22) * spec * edge;
      // Cool tint on grazing interfaces: reads as a translucent boundary.
      col = mix(col, vec3(0.62, 0.74, 0.92) * (0.55 + 0.45 * v), 0.45 * sil * sil * edge);
      // Depth cueing inside the brain.
      float depth = clamp((tHere - tEntry) / uDepthRange, 0.0, 1.0);
      col *= mix(1.0, 0.55, depth);

      float a = uOpacity * inside * (edge * (0.28 + 0.72 * sil) * 0.8 + density * vs);
      a = 1.0 - pow(1.0 - clamp(a, 0.0, 0.995), uStep);
      acc.rgb += (1.0 - acc.a) * a * col;
      acc.a += (1.0 - acc.a) * a;
    }

    if (acc.a < 0.002) discard;
    gl_FragColor = vec4(acc.rgb, acc.a);
  }
`;

export interface VolumeTextures {
  intensity: THREE.Data3DTexture;
  gradient: THREE.Data3DTexture;
  boundary: THREE.Data3DTexture;
}

function makeTexture(
  data: Uint8Array,
  shape: [number, number, number],
  format: THREE.PixelFormat,
  filter: THREE.MagnificationTextureFilter,
): THREE.Data3DTexture {
  const tex = new THREE.Data3DTexture(data, shape[0], shape[1], shape[2]);
  tex.format = format;
  tex.type = THREE.UnsignedByteType;
  tex.minFilter = filter;
  tex.magFilter = filter;
  tex.wrapS = tex.wrapT = tex.wrapR = THREE.ClampToEdgeWrapping;
  tex.unpackAlignment = 1;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

/** GPU textures for one prepared volume; disposed when the volume changes. */
export function useVolumeTextures(volume: PreparedVolume): VolumeTextures {
  const textures = useMemo(
    () => ({
      intensity: makeTexture(volume.data, volume.shape, THREE.RedFormat, THREE.LinearFilter),
      gradient: makeTexture(volume.gradient, volume.shape, THREE.RGBAFormat, THREE.LinearFilter),
      boundary: makeTexture(volume.boundary, volume.shape, THREE.RedFormat, THREE.LinearFilter),
    }),
    [volume],
  );
  useEffect(
    () => () => {
      textures.intensity.dispose();
      textures.gradient.dispose();
      textures.boundary.dispose();
    },
    [textures],
  );
  return textures;
}

/** Segmentation labels as a nearest-filtered 3D texture (for slice contours). */
export function useLabelTexture(labels: Uint8Array | null, shape: [number, number, number] | null) {
  const texture = useMemo(
    () => (labels && shape ? makeTexture(labels, shape, THREE.RedFormat, THREE.NearestFilter) : null),
    [labels, shape],
  );
  useEffect(() => () => texture?.dispose(), [texture]);
  return texture;
}

/** Row-major Float64Array → THREE.Matrix4. */
export function toMatrix4(m: Float64Array): THREE.Matrix4 {
  return new THREE.Matrix4().set(
    m[0]!, m[1]!, m[2]!, m[3]!,
    m[4]!, m[5]!, m[6]!, m[7]!,
    m[8]!, m[9]!, m[10]!, m[11]!,
    m[12]!, m[13]!, m[14]!, m[15]!,
  );
}

interface BrainVolumeProps {
  volume: PreparedVolume;
  textures: VolumeTextures;
  opacity: number;
  /** 0 = only strong interfaces (cortex outline), 1 = fine sulcal detail. */
  detail: number;
  /** Whether objects on OCCLUDER_LAYER should stop the rays. */
  useOccluders: boolean;
  /** performance.now() of the last camera change (drives progressive refinement). */
  lastInteraction: MutableRefObject<number>;
  autoRotate: boolean;
}

export function BrainVolume({
  volume,
  textures,
  opacity,
  detail,
  useOccluders,
  lastInteraction,
  autoRotate,
}: BrainVolumeProps) {
  const meshRef = useRef<THREE.Mesh>(null);

  // Proxy geometry = the tissue bounding box only, so rays never march
  // through the empty air around the head.
  const { geometry, boxMin, boxMax } = useMemo(() => {
    const [nx, ny, nz] = volume.shape;
    const { min, max } = volume.tissueBox;
    const lo = new THREE.Vector3(Math.max(0, min[0] - 1), Math.max(0, min[1] - 1), Math.max(0, min[2] - 1));
    const hi = new THREE.Vector3(Math.min(nx, max[0] + 2), Math.min(ny, max[1] + 2), Math.min(nz, max[2] + 2));
    const size = hi.clone().sub(lo);
    const geo = new THREE.BoxGeometry(size.x / nx, size.y / ny, size.z / nz).translate(
      (lo.x + size.x / 2) / nx,
      (lo.y + size.y / 2) / ny,
      (lo.z + size.z / 2) / nz,
    );
    return { geometry: geo, boxMin: lo, boxMax: hi };
  }, [volume]);

  const uniforms = useMemo(
    () => {
      const size = boxMax.clone().sub(boxMin);
      return {
        uVolume: { value: textures.intensity },
        uGradient: { value: textures.gradient },
        uBoundary: { value: textures.boundary },
        uDepth: { value: null as THREE.Texture | null },
        uUseDepth: { value: 0 },
        uResolution: { value: new THREE.Vector2(1, 1) },
        uClipToTex: { value: new THREE.Matrix4() },
        uCameraTex: { value: new THREE.Vector3() },
        uShape: { value: new THREE.Vector3(...volume.shape) },
        uSpacing: { value: new THREE.Vector3(...volume.spacing) },
        uBoxMin: { value: boxMin },
        uBoxMax: { value: boxMax },
        uLight: { value: new THREE.Vector3(0, 0, 1) },
        uStep: { value: STEP_IDLE },
        uOpacity: { value: opacity },
        uDetail: { value: detail },
        uGradRef: { value: volume.gradientReference },
        // Depth cueing spans ~60 % of the brain's extent along a ray.
        uDepthRange: { value: 0.6 * Math.max(size.x, size.y, size.z) },
      };
    },
    // opacity/detail are pushed per frame; the uniform objects stay stable.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [textures, volume, boxMin, boxMax],
  );

  const material = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: VOLUME_VERT,
        fragmentShader: VOLUME_FRAG,
        uniforms,
        transparent: true,
        depthTest: false,
        depthWrite: false,
        side: THREE.BackSide,
        blending: THREE.CustomBlending,
        blendSrc: THREE.OneFactor,
        blendDst: THREE.OneMinusSrcAlphaFactor,
      }),
    [uniforms],
  );

  const textureToWorld = useMemo(() => toMatrix4(volume.textureToWorld), [volume]);

  useLayoutEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;
    mesh.matrixAutoUpdate = false;
    mesh.matrix.copy(textureToWorld);
    mesh.matrixWorldNeedsUpdate = true;
  }, [textureToWorld]);

  // Offscreen depth target for the occluder pre-pass. Occluders render with
  // their own materials so fragments they discard (slice-plane background,
  // fully transparent tumor) do not block the rays.
  const depthTarget = useRef<THREE.WebGLRenderTarget | null>(null);
  const scratch = useMemo(
    () => ({
      size: new THREE.Vector2(),
      inv: new THREE.Matrix4(),
      cam: new THREE.Vector3(),
      light: new THREE.Vector3(),
      rot: new THREE.Matrix3(),
    }),
    [],
  );

  useFrame(({ gl, scene, camera, invalidate }) => {
    const mesh = meshRef.current;
    if (!mesh) return;

    // Progressive refinement: coarse steps while the view is moving, then
    // one more frame at full sampling density once it settles.
    const sinceChange = performance.now() - lastInteraction.current;
    const moving = sinceChange < REFINE_DELAY_MS;
    uniforms.uStep.value = moving ? STEP_INTERACTING : autoRotate ? STEP_ROTATING : STEP_IDLE;
    if (moving) invalidate();

    uniforms.uOpacity.value = opacity;
    uniforms.uDetail.value = detail;

    mesh.updateWorldMatrix(true, false);
    scratch.inv.copy(mesh.matrixWorld).invert();
    camera.getWorldPosition(scratch.cam).applyMatrix4(scratch.inv);
    uniforms.uCameraTex.value.copy(scratch.cam);
    uniforms.uClipToTex.value
      .copy(scratch.inv)
      .multiply(camera.matrixWorld)
      .multiply(camera.projectionMatrixInverse);

    // Key light: camera space → world → texture → q (× shape) → mm (× spacing).
    scratch.light.copy(KEY_LIGHT_CAMERA).transformDirection(camera.matrixWorld);
    scratch.rot.setFromMatrix4(scratch.inv);
    scratch.light.applyMatrix3(scratch.rot).multiply(uniforms.uShape.value).multiply(uniforms.uSpacing.value).normalize();
    uniforms.uLight.value.copy(scratch.light);

    gl.getDrawingBufferSize(scratch.size);
    uniforms.uResolution.value.copy(scratch.size);

    if (!useOccluders) {
      uniforms.uUseDepth.value = 0;
      return;
    }

    let target = depthTarget.current;
    if (!target || target.width !== scratch.size.x || target.height !== scratch.size.y) {
      target?.dispose();
      target = new THREE.WebGLRenderTarget(scratch.size.x, scratch.size.y, { depthBuffer: true });
      target.depthTexture = new THREE.DepthTexture(scratch.size.x, scratch.size.y);
      depthTarget.current = target;
    }

    const previousTarget = gl.getRenderTarget();
    const previousMask = camera.layers.mask;
    camera.layers.set(OCCLUDER_LAYER);
    gl.setRenderTarget(target);
    gl.clear();
    gl.render(scene, camera);
    gl.setRenderTarget(previousTarget);
    camera.layers.mask = previousMask;

    uniforms.uDepth.value = target.depthTexture;
    uniforms.uUseDepth.value = 1;
  });

  useEffect(() => () => material.dispose(), [material]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  useEffect(() => () => depthTarget.current?.dispose(), []);

  return (
    <mesh
      ref={meshRef}
      geometry={geometry}
      material={material}
      renderOrder={100}
      frustumCulled={false}
      raycast={() => null}
    />
  );
}
