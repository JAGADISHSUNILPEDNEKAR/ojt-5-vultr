import { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { Loader2, AlertTriangle, Box, RotateCw } from "lucide-react";
import * as THREE from "three";

import type {
  NiftiVolume,
  MeshData,
  RegionVisibility as RegionVisibilityType,
} from "../../types/viewer";
import { REGION_CONFIG, BRATS_LABELS } from "../../types/viewer";
import { generateAllMeshes, generateBrainMesh } from "../../lib/meshGeneration";
import { getVolumeAlignmentIssue } from "../../lib/sliceExtraction";

/**
 * NIfTI world (RAS+, mm) → Three.js scene axes. One fixed rigid rotation,
 * applied identically to the brain and every tumor mesh, so it cannot move
 * the tumor relative to the brain:
 *
 *   scene +X = patient Left   (-R)   screen right, as when facing the patient
 *   scene +Y = patient Superior (+S) Three.js "up"
 *   scene +Z = patient Anterior (+A) toward the default camera
 *
 * det = +1 (proper rotation, no mirroring). Mesh vertices themselves stay in
 * world mm as produced by lib/meshGeneration (voxel index → NIfTI affine).
 */
const RAS_TO_SCENE_ROTATION = new THREE.Euler().setFromRotationMatrix(
  new THREE.Matrix4().set(
    -1, 0, 0, 0,
    0, 0, 1, 0,
    0, 1, 0, 0,
    0, 0, 0, 1,
  ),
);

// ─── Region & View Mode Model ───────────────────────────────────────────────

export type SegmentationRegion = "edema" | "enhancing" | "core";

export type SegmentationViewMode =
  | "all"
  | "isolate-edema"
  | "isolate-enhancing"
  | "isolate-core"
  | "separate";

export const BRATS_LABEL_TO_REGION: Record<number, SegmentationRegion> = {
  [BRATS_LABELS.ED]: "edema",
  [BRATS_LABELS.ET]: "enhancing",
  [BRATS_LABELS.NCR]: "core",
};

export const REGION_TO_BRATS_LABEL: Record<SegmentationRegion, number> = {
  edema: BRATS_LABELS.ED,
  enhancing: BRATS_LABELS.ET,
  core: BRATS_LABELS.NCR,
};

export const ORDERED_REGIONS: readonly SegmentationRegion[] = [
  "edema",
  "enhancing",
  "core",
] as const;

interface Tumor3DViewerProps {
  segVolume: NiftiVolume | null;
  /** The patient's own MRI volume, used to extract their real brain surface. */
  mriVolume: NiftiVolume | null;
  regionVisibility: RegionVisibilityType;
  loading: boolean;
  error: string | null;
  onClose: () => void;
}

/* ------------------------------------------------------------------ shading */

/** Shared analytic lighting rig: soft ambient, directional key, and subtle rim/back lighting. */
const LIGHT_RIG = /* glsl */ `
  const vec3 KEY_DIR = normalize(vec3( 0.55, 0.75, 0.75));
  const vec3 FILL_DIR = normalize(vec3(-0.85, 0.25, 0.55));
  const vec3 BACK_DIR = normalize(vec3( 0.15,-0.50,-0.90));
  const vec3 KEY_COL = vec3(1.000, 0.985, 0.955);
  const vec3 FILL_COL = vec3(0.680, 0.820, 0.920);

  vec3 rigLight(vec3 n, vec3 v, vec3 albedo, float wrap, float gloss) {
    float key = pow(clamp((dot(n, KEY_DIR) + wrap) / (1.0 + wrap), 0.0, 1.0), 1.25);
    float fill = clamp((dot(n, FILL_DIR) + 0.80) / 1.80, 0.0, 1.0);
    float back = clamp((dot(n, BACK_DIR) + 0.70) / 1.70, 0.0, 1.0);
    vec3 lit = albedo * (0.30 + 0.78 * key * KEY_COL + 0.36 * fill * FILL_COL);
    lit += albedo * 0.26 * pow(back, 2.0);
    vec3 h = normalize(KEY_DIR + v);
    lit += KEY_COL * pow(clamp(dot(n, h), 0.0, 1.0), 28.0) * gloss;
    return lit;
  }
`;

const CORTEX_VERT = /* glsl */ `
  varying vec3 vNormal;
  varying vec3 vView;
  varying vec3 vLocal;
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    vNormal = normalize(normalMatrix * normal);
    vView = normalize(-mv.xyz);
    vLocal = position;
    gl_Position = projectionMatrix * mv;
  }
`;

const CORTEX_FRAG = /* glsl */ `
  uniform vec3 uTissue;
  uniform float uOpacity;
  uniform float uRim;
  uniform float uFacing;
  uniform float uGloss;
  varying vec3 vNormal;
  varying vec3 vView;
  varying vec3 vLocal;
  ${LIGHT_RIG}
  void main() {
    vec3 n = normalize(vNormal) * uFacing;
    vec3 v = normalize(vView);
    float fresnel = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 2.2);

    vec3 albedo = uTissue;
    vec3 lit = rigLight(n, v, albedo, 0.55, uGloss);

    // Subtle cool cyan/sky-blue rim for translucent glass anatomical shell
    lit += vec3(0.68, 0.84, 0.96) * fresnel * uRim * 0.65;

    // Translucent anatomical surface: low base opacity in center, distinct at rim
    float alpha = uOpacity + fresnel * uRim * 0.35;
    if (alpha < 0.003) discard;
    gl_FragColor = vec4(lit, clamp(alpha, 0.0, 0.45));
  }
`;

const LESION_VERT = /* glsl */ `
  varying vec3 vNormal;
  varying vec3 vView;
  varying vec3 vLocal;
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    vNormal = normalize(normalMatrix * normal);
    vView = normalize(-mv.xyz);
    vLocal = position;
    gl_Position = projectionMatrix * mv;
  }
`;

const LESION_FRAG = /* glsl */ `
  uniform vec3 uColor;
  uniform float uOpacity;
  uniform float uRim;
  uniform float uFacing;
  uniform float uGloss;
  uniform float uEmissive;
  varying vec3 vNormal;
  varying vec3 vView;
  varying vec3 vLocal;
  ${LIGHT_RIG}
  void main() {
    vec3 n = normalize(vNormal) * uFacing;
    vec3 v = normalize(vView);
    float fresnel = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 2.0);
    vec3 albedo = uColor;
    vec3 lit = rigLight(n, v, albedo, 0.75, uGloss);
    lit += uColor * (0.55 + uEmissive * 0.40) * fresnel;
    // Internal luminance with subtle emissive response for hover/selection highlight
    lit += uColor * (0.14 + uEmissive * 0.28);
    float alpha = uOpacity + fresnel * uRim * 0.30;
    if (alpha < 0.004) discard;
    gl_FragColor = vec4(lit, clamp(alpha, 0.0, 1.0));
  }
`;



/* ------------------------------------------------------------------ cortex surface */

function CorticalSurface({ geometry }: { geometry: THREE.BufferGeometry }) {
  // Front material: translucent anatomical context with sleek cyan-slate tone
  const frontUniforms = useMemo(
    () => ({
      uOpacity: { value: 0.15 },
      uTissue: { value: new THREE.Color("#9cb0c6") },
      uRim: { value: 0.55 },
      uFacing: { value: 1 },
      uGloss: { value: 0.06 },
    }),
    [],
  );

  // Back material: subtle anatomical depth for the rear hemisphere
  const backUniforms = useMemo(
    () => ({
      uOpacity: { value: 0.06 },
      uTissue: { value: new THREE.Color("#607286") },
      uRim: { value: 0.25 },
      uFacing: { value: -1 },
      uGloss: { value: 0.0 },
    }),
    [],
  );

  const frontMat = useMemo(() => {
    return new THREE.ShaderMaterial({
      vertexShader: CORTEX_VERT,
      fragmentShader: CORTEX_FRAG,
      uniforms: frontUniforms,
      transparent: true,
      depthWrite: false,
      blending: THREE.NormalBlending,
      side: THREE.FrontSide,
    });
  }, [frontUniforms]);

  const backMat = useMemo(() => {
    return new THREE.ShaderMaterial({
      vertexShader: CORTEX_VERT,
      fragmentShader: CORTEX_FRAG,
      uniforms: backUniforms,
      transparent: true,
      depthWrite: false,
      blending: THREE.NormalBlending,
      side: THREE.BackSide,
    });
  }, [backUniforms]);

  useEffect(() => {
    return () => {
      frontMat.dispose();
      backMat.dispose();
    };
  }, [frontMat, backMat]);

  return (
    <>
      <mesh geometry={geometry} material={backMat} renderOrder={10} raycast={() => null} />
      <mesh geometry={geometry} material={frontMat} renderOrder={70} raycast={() => null} />
    </>
  );
}

/* ------------------------------------------------------------------ region surfaces */

const REGION_RENDER: Record<
  SegmentationRegion,
  {
    opacity: number;
    rim: number;
    gloss: number;
    renderBack: number;
    renderFront: number;
  }
> = {
  edema: { opacity: 0.62, rim: 0.28, gloss: 0.03, renderBack: 20, renderFront: 60 },
  enhancing: { opacity: 0.85, rim: 0.32, gloss: 0.03, renderBack: 30, renderFront: 50 },
  core: { opacity: 0.92, rim: 0.18, gloss: 0.05, renderBack: 40, renderFront: 40 },
};

interface TumorRegionProps {
  mesh: MeshData;
  region: SegmentationRegion;
  viewMode: SegmentationViewMode;
  targetOffset: THREE.Vector3;
  originalTransform: { position: THREE.Vector3; rotation: THREE.Euler; scale: THREE.Vector3 };
  isHovered: boolean;
  onHover: (region: SegmentationRegion | null) => void;
  onSelect: (region: SegmentationRegion) => void;
}

function TumorRegion({
  mesh,
  region,
  viewMode,
  targetOffset,
  originalTransform,
  isHovered,
  onHover,
  onSelect,
}: TumorRegionProps) {
  const groupRef = useRef<THREE.Group>(null);
  const currentPos = useRef(originalTransform.position.clone());

  const geometry = useMemo(() => {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(mesh.vertices, 3));
    geo.setIndex(new THREE.BufferAttribute(mesh.indices, 1));
    geo.computeVertexNormals();
    geo.computeBoundingBox();
    return geo;
  }, [mesh]);

  const baseColor = REGION_CONFIG[mesh.label]?.color ?? "#888888";
  const cfg = REGION_RENDER[region];

  const currentOpacity = useRef(cfg.opacity);
  const currentEmissive = useRef(0);

  const frontUniforms = useMemo(
    () => ({
      uColor: { value: new THREE.Color(baseColor) },
      uOpacity: { value: cfg.opacity },
      uRim: { value: cfg.rim },
      uFacing: { value: 1 },
      uGloss: { value: cfg.gloss },
      uEmissive: { value: 0 },
    }),
    [baseColor, cfg],
  );

  const backUniforms = useMemo(
    () => ({
      uColor: { value: new THREE.Color(baseColor) },
      uOpacity: { value: cfg.opacity * 0.55 },
      uRim: { value: cfg.rim * 0.4 },
      uFacing: { value: -1 },
      uGloss: { value: 0 },
      uEmissive: { value: 0 },
    }),
    [baseColor, cfg],
  );

  const frontMat = useMemo(() => {
    return new THREE.ShaderMaterial({
      vertexShader: LESION_VERT,
      fragmentShader: LESION_FRAG,
      uniforms: frontUniforms,
      transparent: true,
      depthWrite: mesh.label === 1 || mesh.label === 4,
      blending: THREE.NormalBlending,
      side: THREE.FrontSide,
    });
  }, [frontUniforms, mesh.label]);

  const backMat = useMemo(() => {
    return new THREE.ShaderMaterial({
      vertexShader: LESION_VERT,
      fragmentShader: LESION_FRAG,
      uniforms: backUniforms,
      transparent: true,
      depthWrite: false,
      blending: THREE.NormalBlending,
      side: THREE.BackSide,
    });
  }, [backUniforms]);

  // Pointer drag vs click discrimination
  const pointerDownPos = useRef<{ x: number; y: number }>({ x: 0, y: 0 });

  const handlePointerDown = (e: ThreeEvent<PointerEvent>) => {
    pointerDownPos.current = { x: e.clientX, y: e.clientY };
  };

  const handlePointerUp = (e: ThreeEvent<PointerEvent>) => {
    const dx = e.clientX - pointerDownPos.current.x;
    const dy = e.clientY - pointerDownPos.current.y;
    if (Math.hypot(dx, dy) <= 4) {
      e.stopPropagation();
      onSelect(region);
    }
  };

  const handlePointerOver = (e: ThreeEvent<PointerEvent>) => {
    e.stopPropagation();
    onHover(region);
    document.body.style.cursor = "pointer";
  };

  const handlePointerOut = () => {
    onHover(null);
    document.body.style.cursor = "auto";
  };

  useFrame((_, delta) => {
    // 1. Position interpolation: smooth damp toward target position
    currentPos.current.x = THREE.MathUtils.damp(currentPos.current.x, targetOffset.x, 6.5, delta);
    currentPos.current.y = THREE.MathUtils.damp(currentPos.current.y, targetOffset.y, 6.5, delta);
    currentPos.current.z = THREE.MathUtils.damp(currentPos.current.z, targetOffset.z, 6.5, delta);

    if (groupRef.current) {
      groupRef.current.position.copy(currentPos.current);
    }

    // 2. Opacity and Emissive interpolation
    let targetOpacity = cfg.opacity;
    let targetEmissive = 0.0;

    const isIsolated = viewMode === `isolate-${region}`;
    const isOtherIsolated = viewMode.startsWith("isolate-") && !isIsolated;

    if (isIsolated) {
      targetOpacity = Math.min(1.0, cfg.opacity * 1.15);
      targetEmissive = isHovered ? 0.55 : 0.22;
    } else if (isOtherIsolated) {
      targetOpacity = 0.04;
      targetEmissive = 0.0;
    } else {
      // "all" or "separate"
      targetOpacity = isHovered ? Math.min(1.0, cfg.opacity * 1.25) : cfg.opacity;
      targetEmissive = isHovered ? 0.45 : 0.0;
    }

    currentOpacity.current = THREE.MathUtils.damp(currentOpacity.current, targetOpacity, 7.5, delta);
    currentEmissive.current = THREE.MathUtils.damp(
      currentEmissive.current,
      targetEmissive,
      10.0,
      delta,
    );

    frontUniforms.uOpacity.value = currentOpacity.current;
    frontUniforms.uEmissive.value = currentEmissive.current;
    backUniforms.uOpacity.value = currentOpacity.current * 0.55;
    backUniforms.uEmissive.value = currentEmissive.current * 0.5;
  });

  useEffect(() => {
    return () => {
      document.body.style.cursor = "auto";
    };
  }, []);

  return (
    <group
      ref={groupRef}
      rotation={originalTransform.rotation}
      scale={originalTransform.scale}
      onPointerDown={handlePointerDown}
      onPointerUp={handlePointerUp}
      onPointerOver={handlePointerOver}
      onPointerOut={handlePointerOut}
    >
      <mesh geometry={geometry} material={backMat} renderOrder={cfg.renderBack} />
      <mesh geometry={geometry} material={frontMat} renderOrder={cfg.renderFront} />
    </group>
  );
}



/* ------------------------------------------------------------------ scene */

/** Canonical fallback directions if dynamic vectors are degenerate */
const FALLBACK_DIRECTIONS: Record<SegmentationRegion, THREE.Vector3> = {
  edema: new THREE.Vector3(0.05, 0.95, 0.30).normalize(),
  enhancing: new THREE.Vector3(0.90, 0.32, -0.30).normalize(),
  core: new THREE.Vector3(-0.25, -0.85, 0.46).normalize(),
};

/** Relative separation magnitudes proportional to lesion size */
const SEPARATION_FACTORS: Record<SegmentationRegion, number> = {
  edema: 0.60,
  enhancing: 0.40,
  core: 0.25,
};

interface SceneContentProps {
  meshes: MeshData[];
  /** Patient-derived brain surface mesh, or null when MRI is unavailable. */
  brainMesh: MeshData | null;
  regionVisibility: RegionVisibilityType;
  autoRotate: boolean;
  viewMode: SegmentationViewMode;
  hoveredRegion: SegmentationRegion | null;
  onHover: (region: SegmentationRegion | null) => void;
  onSelect: (region: SegmentationRegion) => void;
  resetSignal: number;
}

function SceneContent({
  meshes,
  brainMesh,
  regionVisibility,
  autoRotate,
  viewMode,
  hoveredRegion,
  onHover,
  onSelect,
  resetSignal,
}: SceneContentProps) {
  const controlsRef = useRef(null);
  const groupRef = useRef<THREE.Group>(null);

  // Build a Three.js geometry from the patient's own marching-cubes brain surface.
  const brainGeo = useMemo(() => {
    if (!brainMesh) return null;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(brainMesh.vertices, 3));
    geo.setIndex(new THREE.BufferAttribute(brainMesh.indices, 1));
    geo.computeVertexNormals();
    geo.computeBoundingBox();
    geo.computeBoundingSphere();
    return geo;
  }, [brainMesh]);

  useEffect(() => {
    return () => {
      if (brainGeo) brainGeo.dispose();
    };
  }, [brainGeo]);

  // Maintain explicit references to individual region meshes
  const edemaMesh = useMemo(
    () => meshes.find((m) => m.label === BRATS_LABELS.ED) ?? null,
    [meshes],
  );
  const enhancingMesh = useMemo(
    () => meshes.find((m) => m.label === BRATS_LABELS.ET) ?? null,
    [meshes],
  );
  const coreMesh = useMemo(
    () => meshes.find((m) => m.label === BRATS_LABELS.NCR) ?? null,
    [meshes],
  );

  // Scene centering: prefer the patient's brain bounding sphere; if the brain
  // is unavailable (MRI not yet loaded or mesh generation failed), fall back to
  // the tumor bounding sphere so the camera frames whatever geometry exists.
  const sceneCenter = useMemo(() => {
    if (brainGeo?.boundingSphere) return brainGeo.boundingSphere.center.clone();
    // Fallback: center on the tumor geometry
    if (meshes.length === 0) return new THREE.Vector3(0, 0, 0);
    const combined = new THREE.Box3();
    for (const m of meshes) {
      const tmpGeo = new THREE.BufferGeometry();
      tmpGeo.setAttribute("position", new THREE.BufferAttribute(m.vertices, 3));
      tmpGeo.computeBoundingBox();
      if (tmpGeo.boundingBox) combined.union(tmpGeo.boundingBox);
      tmpGeo.dispose();
    }
    const center = new THREE.Vector3();
    combined.getCenter(center);
    return center;
  }, [brainGeo, meshes]);

  const sceneRadius = useMemo(() => {
    if (brainGeo?.boundingSphere) return brainGeo.boundingSphere.radius;
    // Fallback: radius from tumor bounds
    if (meshes.length === 0) return 50; // safe default for camera framing
    const combined = new THREE.Box3();
    for (const m of meshes) {
      const tmpGeo = new THREE.BufferGeometry();
      tmpGeo.setAttribute("position", new THREE.BufferAttribute(m.vertices, 3));
      tmpGeo.computeBoundingBox();
      if (tmpGeo.boundingBox) combined.union(tmpGeo.boundingBox);
      tmpGeo.dispose();
    }
    const sizeVec = new THREE.Vector3();
    combined.getSize(sizeVec);
    return Math.max(sizeVec.x, sizeVec.y, sizeVec.z) * 0.6;
  }, [brainGeo, meshes]);

  // Compute the combined bounding box of all tumor meshes
  const tumorBounds = useMemo(() => {
    if (meshes.length === 0) return { center: new THREE.Vector3(), size: 1 };
    const combined = new THREE.Box3();
    for (const m of meshes) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(m.vertices, 3));
      geo.computeBoundingBox();
      if (geo.boundingBox) combined.union(geo.boundingBox);
      geo.dispose();
    }
    const center = new THREE.Vector3();
    combined.getCenter(center);
    const sizeVec = new THREE.Vector3();
    combined.getSize(sizeVec);
    return { center, size: Math.max(sizeVec.x, sizeVec.y, sizeVec.z) };
  }, [meshes]);

  // Compute bounding info and centroids for each region mesh
  const regionGeometry = useMemo(() => {
    const info: Partial<
      Record<
        SegmentationRegion,
        { center: THREE.Vector3; size: THREE.Vector3; bounds: THREE.Box3; triangleCount: number }
      >
    > = {};

    for (const m of meshes) {
      const reg = BRATS_LABEL_TO_REGION[m.label];
      if (!reg) continue;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(m.vertices, 3));
      geo.computeBoundingBox();
      if (geo.boundingBox) {
        const center = new THREE.Vector3();
        geo.boundingBox.getCenter(center);
        const size = new THREE.Vector3();
        geo.boundingBox.getSize(size);
        info[reg] = {
          center,
          size,
          bounds: geo.boundingBox.clone(),
          triangleCount: m.triangleCount,
        };
      }
      geo.dispose();
    }
    return info;
  }, [meshes]);

  // Calculate dynamic geometry-based separation directions and offsets
  const separationOffsets = useMemo(() => {
    const offsets: Record<SegmentationRegion, THREE.Vector3> = {
      edema: new THREE.Vector3(),
      enhancing: new THREE.Vector3(),
      core: new THREE.Vector3(),
    };

    const lesionCentroid = tumorBounds.center;
    const lesionSize = tumorBounds.size;

    for (const reg of ORDERED_REGIONS) {
      const regInfo = regionGeometry[reg];
      const fallback = FALLBACK_DIRECTIONS[reg];
      const distance = lesionSize * SEPARATION_FACTORS[reg];

      let dir: THREE.Vector3;
      if (regInfo) {
        const diff = regInfo.center.clone().sub(lesionCentroid);
        const len = diff.length();
        // If distance from lesion centroid is noticeable (> 5% of lesion size), base direction on geometry
        if (len > 0.05 * lesionSize) {
          dir = diff.normalize().lerp(fallback, 0.25).normalize();
        } else {
          dir = fallback.clone();
        }
      } else {
        dir = fallback.clone();
      }

      offsets[reg] = dir.multiplyScalar(distance);
    }

    return offsets;
  }, [tumorBounds, regionGeometry]);

  // Preserved original transforms for each mesh
  const originalTransforms = useRef<
    Record<
      SegmentationRegion,
      { position: THREE.Vector3; rotation: THREE.Euler; scale: THREE.Vector3 }
    >
  >({
    edema: {
      position: new THREE.Vector3(0, 0, 0),
      rotation: new THREE.Euler(0, 0, 0),
      scale: new THREE.Vector3(1, 1, 1),
    },
    enhancing: {
      position: new THREE.Vector3(0, 0, 0),
      rotation: new THREE.Euler(0, 0, 0),
      scale: new THREE.Vector3(1, 1, 1),
    },
    core: {
      position: new THREE.Vector3(0, 0, 0),
      rotation: new THREE.Euler(0, 0, 0),
      scale: new THREE.Vector3(1, 1, 1),
    },
  });

  const getTargetOffset = useCallback(
    (reg: SegmentationRegion) => {
      const orig = originalTransforms.current[reg].position;
      if (viewMode === "separate") {
        return orig.clone().add(separationOffsets[reg]);
      }
      return orig.clone();
    },
    [viewMode, separationOffsets],
  );

  const { camera } = useThree();
  const cameraInitialized = useRef(false);

  const resetCamera = useCallback(() => {
    const dir = new THREE.Vector3(-1.35, 0.65, 1.55).normalize();
    const dist = sceneRadius * 2.15;
    camera.position.copy(dir.multiplyScalar(dist));
    camera.lookAt(0, 0, 0);
    camera.updateProjectionMatrix();
    if (controlsRef.current) {
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      (controlsRef.current as any).target.set(0, 0, 0);
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      (controlsRef.current as any).update();
    }
  }, [sceneRadius, camera]);

  // Initialize camera when any geometry (brain or tumor) first becomes available.
  const hasGeometry = brainGeo !== null || meshes.length > 0;
  useEffect(() => {
    if (hasGeometry && !cameraInitialized.current) {
      cameraInitialized.current = true;
      resetCamera();
    }
  }, [hasGeometry, resetCamera]);

  // Respond to reset signal
  const isFirstRender = useRef(true);
  useEffect(() => {
    if (isFirstRender.current) {
      isFirstRender.current = false;
      return;
    }
    resetCamera();
  }, [resetSignal, resetCamera]);

  // Auto-rotation around brain center
  useFrame((_, delta) => {
    if (autoRotate && groupRef.current) {
      groupRef.current.rotation.y += delta * 0.25;
    }
  });

  return (
    <>
      <group ref={groupRef}>
        {/*
          Brain and tumor vertices are both world-mm coordinates obtained by
          applying the same NIfTI affine to the same voxel grid (verified in
          Tumor3DViewer before the brain is shown with the tumor). The only
          scene transforms are shared by both: a fixed RAS→scene rotation and
          a translation by -sceneCenter (derived from this patient's geometry)
          that centers the anatomy at the origin without moving the tumor
          relative to the brain.
        */}
        <group rotation={RAS_TO_SCENE_ROTATION}>
        <group position={[-sceneCenter.x, -sceneCenter.y, -sceneCenter.z]}>
          {/* Brain cortex shell: the patient's own surface extracted from MRI */}
          {brainGeo && <CorticalSurface geometry={brainGeo} />}

          {/* Tumor sub-regions, rendered directly in the shared mm coordinate space */}
          {ORDERED_REGIONS.map((region) => {
            const mesh =
              region === "edema"
                ? edemaMesh
                : region === "enhancing"
                  ? enhancingMesh
                  : coreMesh;

            if (!mesh) return null;

            // Fallback to outer regionVisibility if in "all" mode
            if (viewMode === "all" && regionVisibility[mesh.label] === false) {
              return null;
            }

            return (
              <TumorRegion
                key={region}
                mesh={mesh}
                region={region}
                viewMode={viewMode}
                targetOffset={getTargetOffset(region)}
                originalTransform={originalTransforms.current[region]}
                isHovered={hoveredRegion === region}
                onHover={onHover}
                onSelect={onSelect}
              />
            );
          })}
        </group>
        </group>
      </group>

      <OrbitControls
        ref={controlsRef}
        target={[0, 0, 0]}
        enableDamping
        dampingFactor={0.08}
        minDistance={sceneRadius * 0.4}
        maxDistance={sceneRadius * 4.5}
        rotateSpeed={0.65}
      />
    </>
  );
}

/* ------------------------------------------------------------------ wrapper */

export function Tumor3DViewer({
  segVolume,
  mriVolume,
  regionVisibility,
  loading,
  error,
  onClose,
}: Tumor3DViewerProps) {
  const [viewMode, setViewMode] = useState<SegmentationViewMode>("all");
  const [hoveredRegion, setHoveredRegion] = useState<SegmentationRegion | null>(null);
  const [autoRotate, setAutoRotate] = useState(true);
  const [resetSignal, setResetSignal] = useState(0);

  const meshes = useMemo<MeshData[]>(() => {
    if (!segVolume) return [];
    try {
      return generateAllMeshes(segVolume);
    } catch {
      return [];
    }
  }, [segVolume]);

  // Brain and tumor may only share a scene when they share a spatial frame:
  // same voxel grid, spacing and affine. Otherwise the brain is not drawn,
  // rather than drawing the tumor in the wrong place inside it.
  const frameIssue = useMemo(
    () => (mriVolume && segVolume ? getVolumeAlignmentIssue(mriVolume, segVolume) : null),
    [mriVolume, segVolume],
  );

  // Extract the patient's own brain surface from their MRI volume. Null when
  // the MRI is unavailable or the frames differ — no substitute model is used.
  const brainMesh = useMemo<MeshData | null>(() => {
    if (!mriVolume || frameIssue) return null;
    try {
      return generateBrainMesh(mriVolume);
    } catch {
      return null;
    }
  }, [mriVolume, frameIssue]);

  const hasMeshes = meshes.length > 0;
  const meshError =
    error ??
    (!loading && segVolume && !hasMeshes
      ? "Unable to generate 3D mesh. The segmentation may be empty."
      : null);

  // Calculate volume cm³ for each sub-region from voxel counts
  const regionVolumes = useMemo(() => {
    if (!segVolume) return { edema: 0, enhancing: 0, core: 0 };
    const [sx, sy, sz] = segVolume.spacing;
    const voxelVolumeMm3 = sx * sy * sz;
    let edemaVoxels = 0;
    let enhancingVoxels = 0;
    let coreVoxels = 0;
    const data = segVolume.data;
    for (let i = 0; i < data.length; i++) {
      const rawVal = data[i];
      if (rawVal === undefined) continue;
      const val = Math.round(rawVal);
      if (val === BRATS_LABELS.ED) edemaVoxels++;
      else if (val === BRATS_LABELS.ET) enhancingVoxels++;
      else if (val === BRATS_LABELS.NCR) coreVoxels++;
    }
    return {
      edema: Number(((edemaVoxels * voxelVolumeMm3) / 1000).toFixed(1)),
      enhancing: Number(((enhancingVoxels * voxelVolumeMm3) / 1000).toFixed(1)),
      core: Number(((coreVoxels * voxelVolumeMm3) / 1000).toFixed(1)),
    };
  }, [segVolume]);

  // Triangle count for each region mesh
  const meshTriangleCounts = useMemo(() => {
    const counts: Record<SegmentationRegion, number> = { edema: 0, enhancing: 0, core: 0 };
    for (const m of meshes) {
      const reg = BRATS_LABEL_TO_REGION[m.label];
      if (reg) counts[reg] = m.triangleCount;
    }
    return counts;
  }, [meshes]);

  const handleSelectRegion = useCallback((region: SegmentationRegion) => {
    setViewMode((prev) =>
      prev === `isolate-${region}` ? "all" : (`isolate-${region}` as SegmentationViewMode),
    );
  }, []);

  const handleReset = useCallback(() => {
    setViewMode("all");
    setHoveredRegion(null);
    setAutoRotate(true);
    setResetSignal((s) => s + 1);
  }, []);

  return (
    <div className="viewer-3d-container">
      {/* Header */}
      <div className="viewer-3d-header">
        <div className="viewer-3d-title-group">
          <Box className="h-4 w-4" style={{ color: "#66bbbb" }} />
          <h2 className="viewer-3d-title">3D Segmentation Mesh</h2>
        </div>
        <div className="viewer-3d-actions">
          <div
            className="viewer-3d-mode-controls"
            role="group"
            aria-label="3D visualization modes"
          >
            <button
              type="button"
              onClick={() => setViewMode("all")}
              className={`viewer-3d-chip ${viewMode === "all" ? "active" : ""}`}
              aria-pressed={viewMode === "all"}
              title="Show all regions in anatomical configuration"
            >
              ALL
            </button>
            <button
              type="button"
              onClick={() => setViewMode((m) => (m === "separate" ? "all" : "separate"))}
              className={`viewer-3d-chip ${viewMode === "separate" ? "active" : ""}`}
              aria-pressed={viewMode === "separate"}
              title="Spatially separate tumor sub-regions"
            >
              SEPARATE
            </button>
            <button
              type="button"
              onClick={handleReset}
              className="viewer-3d-chip"
              title="Reset view mode, transforms, and camera"
            >
              RESET
            </button>
          </div>

          <button
            onClick={() => setAutoRotate((v) => !v)}
            className={`viewer-3d-rotate-btn ${autoRotate ? "active" : ""}`}
            aria-label="Toggle auto-rotation"
          >
            <RotateCw className="h-3.5 w-3.5" />
            <span>{autoRotate ? "Stop" : "Rotate"}</span>
          </button>
          <button
            onClick={onClose}
            className="viewer-3d-close-btn"
            aria-label="Close 3D viewer"
          >
            Close
          </button>
        </div>
      </div>

      {/* Interactive Region Legend */}
      <div className="viewer-3d-legend" role="group" aria-label="Sub-region controls">
        {ORDERED_REGIONS.map((region) => {
          const label = REGION_TO_BRATS_LABEL[region];
          const cfg = REGION_CONFIG[label];
          if (!cfg) return null;
          const isIsolated = viewMode === `isolate-${region}`;
          const isDimmed = viewMode.startsWith("isolate-") && !isIsolated;
          const isHovered = hoveredRegion === region;
          const meshPresent = meshes.some((m) => m.label === label);

          return (
            <button
              key={region}
              type="button"
              disabled={!meshPresent}
              onClick={() => handleSelectRegion(region)}
              onMouseEnter={() => setHoveredRegion(region)}
              onMouseLeave={() => setHoveredRegion(null)}
              className={`viewer-3d-legend-btn ${isIsolated ? "isolated" : isDimmed ? "dimmed" : ""
                }`}
              aria-pressed={isIsolated}
              title={
                meshPresent
                  ? `Click to ${isIsolated ? "show all sub-regions" : `isolate ${cfg.name}`}`
                  : `${cfg.name} (not present in volume)`
              }
            >
              <span
                className="viewer-3d-legend-dot"
                style={{
                  backgroundColor: cfg.color,
                  boxShadow: isIsolated || isHovered ? `0 0 8px ${cfg.color}` : "none",
                }}
              />
              <span className="viewer-3d-legend-name">{cfg.name.toUpperCase()}</span>
              {isIsolated && <span className="viewer-3d-legend-badge">ISOLATED</span>}
            </button>
          );
        })}
        <span className="viewer-3d-legend-hint">
          Click region to isolate · Drag to orbit · Scroll to zoom
        </span>
      </div>

      {/* 3D Canvas Area */}
      <div className="viewer-3d-canvas-area" style={{ height: 520 }}>
        {loading && (
          <div className="viewer-3d-overlay">
            <Loader2 className="h-6 w-6 animate-spin" style={{ color: "#66bbbb" }} />
            <p className="viewer-3d-overlay-text">Preparing 3D mesh…</p>
          </div>
        )}

        {meshError && (
          <div className="viewer-3d-overlay">
            <AlertTriangle className="h-8 w-8" style={{ color: "#f59e0b" }} />
            <p className="viewer-3d-overlay-title">{meshError}</p>
            <p className="viewer-3d-overlay-sub">The 2D viewer remains available.</p>
          </div>
        )}

        {frameIssue && !meshError && (
          <p className="viewer-3d-hover-card" role="alert" data-testid="frame-issue">
            Brain surface hidden — MRI and segmentation are not in the same
            spatial frame ({frameIssue}).
          </p>
        )}

        {/* Hover metadata HUD card */}
        {hoveredRegion && (() => {
          const hoveredCfg = REGION_CONFIG[REGION_TO_BRATS_LABEL[hoveredRegion]];
          const color = hoveredCfg?.color ?? "#888888";
          const name = hoveredCfg?.name.toUpperCase() ?? "";
          return (
            <div className="viewer-3d-hover-card" role="status">
              <span
                className="viewer-3d-hover-dot"
                style={{ backgroundColor: color }}
              />
              <div className="viewer-3d-hover-info">
                <div className="viewer-3d-hover-header">
                  <span className="viewer-3d-hover-title">{name}</span>
                  {viewMode === `isolate-${hoveredRegion}` && (
                    <span className="viewer-3d-hover-badge">ISOLATED</span>
                  )}
                </div>
                <span className="viewer-3d-hover-meta">
                  {regionVolumes[hoveredRegion] > 0
                    ? `${regionVolumes[hoveredRegion]} cm³ · `
                    : ""}
                  {meshTriangleCounts[hoveredRegion].toLocaleString()} triangles
                </span>
              </div>
            </div>
          );
        })()}

        {hasMeshes && !loading && (
          <Canvas
            camera={{
              position: [-1.35, 0.65, 1.55],
              fov: 34,
              near: 0.01,
              far: 500,
            }}
            gl={{
              antialias: true,
              toneMapping: THREE.NoToneMapping,
              alpha: false,
            }}
            onCreated={({ gl }) => {
              gl.setClearColor(new THREE.Color("#080a0d"), 1);
            }}
          >
            <Suspense fallback={null}>
              <SceneContent
                meshes={meshes}
                brainMesh={brainMesh}
                regionVisibility={regionVisibility}
                autoRotate={autoRotate}
                viewMode={viewMode}
                hoveredRegion={hoveredRegion}
                onHover={setHoveredRegion}
                onSelect={handleSelectRegion}
                resetSignal={resetSignal}
              />
            </Suspense>
          </Canvas>
        )}
      </div>
    </div>
  );
}