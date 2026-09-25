import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";

import type { PreparedVolume } from "../../lib/volumeRendering";

/**
 * Tumor meshes that should occlude the brain volume are put on this layer.
 * Each frame they are rendered depth-only into an offscreen target, and the
 * volume ray-marcher stops every ray at that depth — so brain tissue in front
 * of the tumor covers it, and tissue behind it does not bleed through.
 */
export const TUMOR_DEPTH_LAYER = 5;

/** Ray-march step in voxels. Below 1 to avoid slicing artefacts. */
const STEP_VOXELS = 0.7;

const VOLUME_VERT = /* glsl */ `
  varying vec3 vTex;
  void main() {
    vTex = position;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

/**
 * Direct volume rendering of the MRI (front-to-back emission–absorption).
 * All work is in voxel coordinates q ∈ [0, shape]; texture coords = q / shape.
 *
 * Transfer function: opacity comes from the intensity GRADIENT, not the raw
 * intensity, so it highlights real tissue interfaces in this scan — the
 * pial surface, sulcal CSF, ventricle walls, grey/white boundaries — while
 * homogeneous tissue stays clear. Silhouette weighting (1 − |n·v|) gives the
 * translucent "glass brain" appearance used in neuro-oncology planning views.
 */
const VOLUME_FRAG = /* glsl */ `
  precision highp float;
  precision highp sampler3D;

  uniform sampler3D uVolume;
  uniform sampler2D uDepth;
  uniform float uUseDepth;
  uniform vec2 uResolution;
  uniform mat4 uClipToTex;
  uniform vec3 uCameraTex;
  uniform vec3 uShape;
  uniform float uStep;
  uniform float uOpacity;
  uniform float uDetail;
  uniform float uBrightness;

  varying vec3 vTex;

  const int MAX_STEPS = 900;

  vec2 hitBox(vec3 o, vec3 d, vec3 size) {
    vec3 inv = 1.0 / d;
    vec3 t0 = (vec3(0.0) - o) * inv;
    vec3 t1 = (size - o) * inv;
    vec3 tmin = min(t0, t1);
    vec3 tmax = max(t0, t1);
    return vec2(max(max(tmin.x, tmin.y), tmin.z), min(min(tmax.x, tmax.y), tmax.z));
  }

  float sampleVol(vec3 tc) { return texture(uVolume, tc).r; }

  void main() {
    vec3 o = uCameraTex * uShape;
    vec3 d = normalize((vTex - uCameraTex) * uShape);
    vec2 span = hitBox(o, d, uShape);
    float tNear = max(span.x, 0.0);
    float tFar = span.y;

    // Stop at the front surface of the (depth-pre-passed) tumor.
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

    // Per-pixel start offset breaks up wood-grain banding (deterministic hash).
    float jitter = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
    float t = tNear + jitter * uStep;

    vec3 invShape = 1.0 / uShape;
    vec3 dx = vec3(invShape.x, 0.0, 0.0);
    vec3 dy = vec3(0.0, invShape.y, 0.0);
    vec3 dz = vec3(0.0, 0.0, invShape.z);

    float edgeLo = mix(0.060, 0.010, uDetail);
    float edgeHi = mix(0.200, 0.090, uDetail);

    vec4 acc = vec4(0.0);
    for (int i = 0; i < MAX_STEPS; i++) {
      if (t > tFar || acc.a > 0.97) break;
      vec3 tc = (o + d * t) * invShape;
      t += uStep;

      float v = sampleVol(tc);
      if (v < 0.002) continue;

      vec3 g = 0.5 * vec3(
        sampleVol(tc + dx) - sampleVol(tc - dx),
        sampleVol(tc + dy) - sampleVol(tc - dy),
        sampleVol(tc + dz) - sampleVol(tc - dz)
      );
      float gm = length(g);
      float edge = smoothstep(edgeLo, edgeHi, gm);
      if (edge < 0.002) continue;

      vec3 n = -g / max(gm, 1e-5);
      float facing = abs(dot(n, d));
      float sil = pow(1.0 - facing, 1.5);

      // Tissue shade from the MRI intensity itself, lit by a headlight.
      vec3 tissue = mix(vec3(0.42, 0.46, 0.53), vec3(0.97, 0.97, 1.0), v);
      vec3 col = tissue * (0.40 + 0.60 * facing) * uBrightness;
      col += vec3(0.62, 0.74, 0.92) * sil * 0.55;

      float a = uOpacity * edge * (0.20 + 0.80 * sil);
      a = 1.0 - pow(1.0 - clamp(a, 0.0, 0.999), uStep);
      acc.rgb += (1.0 - acc.a) * a * col;
      acc.a += (1.0 - acc.a) * a;
    }

    if (acc.a < 0.002) discard;
    gl_FragColor = vec4(acc.rgb, acc.a);
  }
`;

interface BrainVolumeProps {
  volume: PreparedVolume;
  opacity: number;
  /** 0 = only strong interfaces (cortex outline), 1 = fine sulcal detail. */
  detail: number;
  /** Whether tumor meshes on TUMOR_DEPTH_LAYER should occlude the volume. */
  occludeWithTumor: boolean;
}

export function BrainVolume({ volume, opacity, detail, occludeWithTumor }: BrainVolumeProps) {
  const meshRef = useRef<THREE.Mesh>(null);

  const texture = useMemo(() => {
    const [nx, ny, nz] = volume.shape;
    const tex = new THREE.Data3DTexture(volume.data, nx, ny, nz);
    tex.format = THREE.RedFormat;
    tex.type = THREE.UnsignedByteType;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.wrapS = tex.wrapT = tex.wrapR = THREE.ClampToEdgeWrapping;
    tex.unpackAlignment = 1;
    tex.needsUpdate = true;
    return tex;
  }, [volume]);

  const geometry = useMemo(() => new THREE.BoxGeometry(1, 1, 1).translate(0.5, 0.5, 0.5), []);

  const uniforms = useMemo(
    () => ({
      uVolume: { value: texture },
      uDepth: { value: null as THREE.Texture | null },
      uUseDepth: { value: 0 },
      uResolution: { value: new THREE.Vector2(1, 1) },
      uClipToTex: { value: new THREE.Matrix4() },
      uCameraTex: { value: new THREE.Vector3() },
      uShape: { value: new THREE.Vector3(...volume.shape) },
      uStep: { value: STEP_VOXELS },
      uOpacity: { value: opacity },
      uDetail: { value: detail },
      uBrightness: { value: 1.0 },
    }),
    // opacity/detail are pushed per frame; the uniform objects stay stable.
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [texture, volume.shape],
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

  const textureToWorld = useMemo(() => {
    const m = volume.textureToWorld;
    return new THREE.Matrix4().set(
      m[0]!, m[1]!, m[2]!, m[3]!,
      m[4]!, m[5]!, m[6]!, m[7]!,
      m[8]!, m[9]!, m[10]!, m[11]!,
      m[12]!, m[13]!, m[14]!, m[15]!,
    );
  }, [volume]);

  useLayoutEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;
    mesh.matrixAutoUpdate = false;
    mesh.matrix.copy(textureToWorld);
    mesh.matrixWorldNeedsUpdate = true;
  }, [textureToWorld]);

  // Offscreen depth target for the tumor pre-pass.
  const depthTarget = useRef<THREE.WebGLRenderTarget | null>(null);
  const depthOnly = useMemo(() => new THREE.MeshBasicMaterial({ colorWrite: false }), []);
  const scratch = useMemo(
    () => ({ size: new THREE.Vector2(), inv: new THREE.Matrix4(), cam: new THREE.Vector3() }),
    [],
  );

  useFrame(({ gl, scene, camera }) => {
    const mesh = meshRef.current;
    if (!mesh) return;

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

    gl.getDrawingBufferSize(scratch.size);
    uniforms.uResolution.value.copy(scratch.size);

    if (!occludeWithTumor) {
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
    const previousOverride = scene.overrideMaterial;
    const previousMask = camera.layers.mask;
    camera.layers.set(TUMOR_DEPTH_LAYER);
    scene.overrideMaterial = depthOnly;
    gl.setRenderTarget(target);
    gl.clear();
    gl.render(scene, camera);
    gl.setRenderTarget(previousTarget);
    scene.overrideMaterial = previousOverride;
    camera.layers.mask = previousMask;

    uniforms.uDepth.value = target.depthTexture;
    uniforms.uUseDepth.value = 1;
  });

  useEffect(
    () => () => {
      texture.dispose();
      material.dispose();
    },
    [texture, material],
  );

  useEffect(
    () => () => {
      geometry.dispose();
      depthOnly.dispose();
      depthTarget.current?.dispose();
    },
    [geometry, depthOnly],
  );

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
