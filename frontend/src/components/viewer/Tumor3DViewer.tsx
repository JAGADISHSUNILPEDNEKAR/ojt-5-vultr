import { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { OrbitControls, useGLTF } from "@react-three/drei";
import { Loader2, AlertTriangle, Box, RotateCw } from "lucide-react";
import * as THREE from "three";

import type {
  NiftiVolume,
  MeshData,
  RegionVisibility as RegionVisibilityType,
} from "../../types/viewer";
import { REGION_CONFIG, FOREGROUND_LABELS } from "../../types/viewer";
import { generateAllMeshes } from "../../lib/meshGeneration";

const BRAIN_MODEL = "/models/brain-lo.glb";

interface Tumor3DViewerProps {
  segVolume: NiftiVolume | null;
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
  attribute vec4 aCurvature;
  varying vec3 vNormal;
  varying vec3 vView;
  varying vec3 vCurvature;
  varying vec3 vLocal;
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    vNormal = normalize(normalMatrix * normal);
    vView = normalize(-mv.xyz);
    vCurvature = aCurvature.rgb;
    vLocal = position;
    gl_Position = projectionMatrix * mv;
  }
`;

const CORTEX_FRAG = /* glsl */ `
  uniform vec3 uTissue;
  uniform vec3 uSulcus;
  uniform float uOpacity;
  uniform float uRim;
  uniform float uFacing;
  uniform float uGloss;
  varying vec3 vNormal;
  varying vec3 vView;
  varying vec3 vCurvature;
  varying vec3 vLocal;
  ${LIGHT_RIG}
  void main() {
    vec3 n = normalize(vNormal) * uFacing;
    vec3 v = normalize(vView);
    float fresnel = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 2.4);

    float fine = (vCurvature.r - 0.5) * 2.0;
    float sulcal = (vCurvature.g - 0.5) * 2.0;
    float lobar = (vCurvature.b - 0.5) * 2.0;
    float cavity = clamp(0.5 * fine + 0.78 * sulcal + 0.46 * lobar, -1.0, 1.0);

    vec3 albedo = mix(uTissue, uSulcus, smoothstep(-0.30, 0.60, cavity));
    vec3 lit = rigLight(n, v, albedo, 0.55, uGloss);

    // Subtle cool rim for translucent glass anatomical shell
    lit += vec3(0.70, 0.82, 0.92) * fresnel * uRim * 0.50;

    // Translucent anatomical surface: low base opacity with subtle sulcal modulation
    float baseAlpha = uOpacity * (0.80 + 0.30 * smoothstep(-0.35, 0.55, cavity));
    float alpha = baseAlpha + fresnel * uRim * 0.30;
    if (alpha < 0.003) discard;
    gl_FragColor = vec4(lit, clamp(alpha, 0.0, 0.40));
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
    lit += uColor * 0.55 * fresnel;
    // Subtle internal luminance so tumor regions remain distinct and prominent inside translucent brain
    lit += uColor * 0.14;
    float alpha = uOpacity + fresnel * uRim * 0.30;
    if (alpha < 0.004) discard;
    gl_FragColor = vec4(lit, clamp(alpha, 0.0, 1.0));
  }
`;

/* ------------------------------------------------------------------ geometry helpers */

/** Prepare brain GLB geometry — apply dequantization transforms and extract curvature. */
const preparedCache = new WeakMap<THREE.Object3D, THREE.BufferGeometry | null>();

function prepareBrainGeometry(root: THREE.Object3D): THREE.BufferGeometry | null {
  if (preparedCache.has(root)) return preparedCache.get(root)!;
  
  let result: THREE.BufferGeometry | null = null;
  root.updateMatrixWorld(true);
  
  root.traverse((child) => {
    if (result) return;
    const mesh = child as THREE.Mesh;
    if (!mesh.isMesh || !mesh.geometry) return;

    const posAttr = mesh.geometry.attributes.position;
    if (!posAttr) return;

    const floatPos = new Float32Array(posAttr.count * 3);
    for (let i = 0; i < posAttr.count; i++) {
      floatPos[i * 3] = posAttr.getX(i);
      floatPos[i * 3 + 1] = posAttr.getY(i);
      floatPos[i * 3 + 2] = posAttr.getZ(i);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(floatPos, 3));
    if (mesh.geometry.index) {
      geometry.setIndex(mesh.geometry.index.clone());
    }

    const normAttr = mesh.geometry.attributes.normal;
    if (normAttr) {
      const floatNorm = new Float32Array(normAttr.count * 3);
      for (let i = 0; i < normAttr.count; i++) {
        floatNorm[i * 3] = normAttr.getX(i);
        floatNorm[i * 3 + 1] = normAttr.getY(i);
        floatNorm[i * 3 + 2] = normAttr.getZ(i);
      }
      geometry.setAttribute("normal", new THREE.BufferAttribute(floatNorm, 3));
    }

    const colAttr = mesh.geometry.attributes.color;
    if (colAttr) {
      const floatCol = new Float32Array(colAttr.count * 4);
      for (let i = 0; i < colAttr.count; i++) {
        floatCol[i * 4] = colAttr.getX(i);
        floatCol[i * 4 + 1] = colAttr.getY(i);
        floatCol[i * 4 + 2] = colAttr.getZ(i);
        floatCol[i * 4 + 3] = (colAttr as THREE.BufferAttribute).itemSize >= 4 ? colAttr.getW(i) : 1;
      }
      geometry.setAttribute("aCurvature", new THREE.BufferAttribute(floatCol, 4));
    }

    geometry.applyMatrix4(mesh.matrixWorld);
    if (!geometry.attributes.normal) geometry.computeVertexNormals();
    geometry.computeBoundingBox();
    geometry.computeBoundingSphere();
    result = geometry;
  });

  preparedCache.set(root, result);
  return result;
}

/* ------------------------------------------------------------------ cortex surface */

function CorticalSurface({ geometry }: { geometry: THREE.BufferGeometry }) {
  const hasCurvature = !!geometry.attributes.aCurvature;

  const frontUniforms = useMemo(() => ({
    uOpacity: { value: 0.16 },
    uTissue: { value: new THREE.Color("#c2bfc3") },
    uSulcus: { value: new THREE.Color("#544f53") },
    uRim: { value: 0.50 },
    uFacing: { value: 1 },
    uGloss: { value: 0.045 },
  }), []);

  const backUniforms = useMemo(() => ({
    uOpacity: { value: 0.08 },
    uTissue: { value: new THREE.Color("#c2bfc3") },
    uSulcus: { value: new THREE.Color("#544f53") },
    uRim: { value: 0.25 },
    uFacing: { value: -1 },
    uGloss: { value: 0.0 },
  }), []);

  const frontMat = useMemo(() => {
    if (hasCurvature) {
      const mat = new THREE.ShaderMaterial({
        vertexShader: CORTEX_VERT,
        fragmentShader: CORTEX_FRAG,
        uniforms: frontUniforms,
        transparent: true,
        depthWrite: false,
        blending: THREE.NormalBlending,
        side: THREE.FrontSide,
      });
      return mat;
    }
    // Fallback: no curvature attribute
    return new THREE.MeshPhysicalMaterial({
      color: "#c2bfc3",
      transparent: true,
      opacity: 0.16,
      roughness: 0.35,
      metalness: 0.02,
      side: THREE.FrontSide,
      depthWrite: false,
    });
  }, [hasCurvature, frontUniforms]);

  const backMat = useMemo(() => {
    if (hasCurvature) {
      const mat = new THREE.ShaderMaterial({
        vertexShader: CORTEX_VERT,
        fragmentShader: CORTEX_FRAG,
        uniforms: backUniforms,
        transparent: true,
        depthWrite: false,
        blending: THREE.NormalBlending,
        side: THREE.BackSide,
      });
      return mat;
    }
    return new THREE.MeshPhysicalMaterial({
      color: "#c2bfc3",
      transparent: true,
      opacity: 0.08,
      roughness: 0.45,
      metalness: 0.02,
      side: THREE.BackSide,
      depthWrite: false,
    });
  }, [hasCurvature, backUniforms]);

  return (
    <>
      <mesh geometry={geometry} material={backMat} renderOrder={10} />
      <mesh geometry={geometry} material={frontMat} renderOrder={70} />
    </>
  );
}

/* ------------------------------------------------------------------ region surfaces */

const REGION_RENDER: Record<number, { opacity: number; rim: number; gloss: number; renderBack: number; renderFront: number }> = {
  2: { opacity: 0.38, rim: 0.28, gloss: 0.03, renderBack: 20, renderFront: 60 },   // ED (edema)
  4: { opacity: 0.85, rim: 0.32, gloss: 0.03, renderBack: 30, renderFront: 50 },   // ET (enhancing)
  1: { opacity: 0.96, rim: 0.18, gloss: 0.05, renderBack: 40, renderFront: 40 },   // NCR (core)
};

function TumorRegion({ mesh }: { mesh: MeshData }) {
  const geometry = useMemo(() => {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(mesh.vertices, 3));
    geo.setIndex(new THREE.BufferAttribute(mesh.indices, 1));
    geo.computeVertexNormals();
    geo.computeBoundingBox();
    return geo;
  }, [mesh]);

  const baseColor = REGION_CONFIG[mesh.label]?.color ?? "#888888";
  const cfg = REGION_RENDER[mesh.label] ?? { opacity: 0.5, rim: 0.2, gloss: 0.03, renderBack: 25, renderFront: 55 };

  const frontUniforms = useMemo(() => ({
    uColor: { value: new THREE.Color(baseColor) },
    uOpacity: { value: cfg.opacity },
    uRim: { value: cfg.rim },
    uFacing: { value: 1 },
    uGloss: { value: cfg.gloss },
  }), [baseColor, cfg]);

  const backUniforms = useMemo(() => ({
    uColor: { value: new THREE.Color(baseColor) },
    uOpacity: { value: cfg.opacity * 0.55 },
    uRim: { value: cfg.rim * 0.4 },
    uFacing: { value: -1 },
    uGloss: { value: 0 },
  }), [baseColor, cfg]);

  const frontMat = useMemo(() => {
    const mat = new THREE.ShaderMaterial({
      vertexShader: LESION_VERT,
      fragmentShader: LESION_FRAG,
      uniforms: frontUniforms,
      transparent: true,
      depthWrite: mesh.label === 1 || mesh.label === 4, // Core and Enhancing write depth
      blending: THREE.NormalBlending,
      side: THREE.FrontSide,
    });
    return mat;
  }, [frontUniforms, mesh.label]);

  const backMat = useMemo(() => {
    const mat = new THREE.ShaderMaterial({
      vertexShader: LESION_VERT,
      fragmentShader: LESION_FRAG,
      uniforms: backUniforms,
      transparent: true,
      depthWrite: false,
      blending: THREE.NormalBlending,
      side: THREE.BackSide,
    });
    return mat;
  }, [backUniforms]);

  return (
    <>
      <mesh geometry={geometry} material={backMat} renderOrder={cfg.renderBack} />
      <mesh geometry={geometry} material={frontMat} renderOrder={cfg.renderFront} />
    </>
  );
}

/* ------------------------------------------------------------------ brain shell */

/** Dedicated component for the brain model so useGLTF is called unconditionally. */
function BrainShell({ onLoaded }: { onLoaded: (geo: THREE.BufferGeometry) => void }) {
  const brainGltf = useGLTF(BRAIN_MODEL);
  const brainGeo = useMemo(() => prepareBrainGeometry(brainGltf.scene), [brainGltf]);

  // Report geometry to parent once ready
  const reported = useRef(false);
  if (brainGeo && !reported.current) {
    reported.current = true;
    onLoaded(brainGeo);
  }

  if (!brainGeo) return null;
  return <CorticalSurface geometry={brainGeo} />;
}

// Preload the brain model so drei can start fetching immediately
useGLTF.preload(BRAIN_MODEL);

/* ------------------------------------------------------------------ scene */

function SceneContent({
  meshes,
  regionVisibility,
  autoRotate,
}: {
  meshes: MeshData[];
  regionVisibility: RegionVisibilityType;
  autoRotate: boolean;
}) {
  const controlsRef = useRef(null);
  const groupRef = useRef<THREE.Group>(null);
  const [brainGeo, setBrainGeo] = useState<THREE.BufferGeometry | null>(null);

  const handleBrainLoaded = useCallback((geo: THREE.BufferGeometry) => {
    setBrainGeo(geo);
  }, []);

  // Brain bounding info
  const brainCenter = useMemo(() => {
    if (!brainGeo?.boundingSphere) return new THREE.Vector3(0, 0, 0);
    return brainGeo.boundingSphere.center.clone();
  }, [brainGeo]);

  const brainRadius = useMemo(() => {
    if (!brainGeo?.boundingSphere) return 1;
    return brainGeo.boundingSphere.radius;
  }, [brainGeo]);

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

  // Scale factor: size tumor appropriately inside the brain
  const tumorScale = useMemo(() => {
    if (!brainGeo || tumorBounds.size === 0) return 1;
    const targetSize = brainRadius * 0.95; // ~48% of brain diameter so it is clearly visible and prominent
    return targetSize / tumorBounds.size;
  }, [brainGeo, brainRadius, tumorBounds]);

  const { camera } = useThree();
  const cameraInitialized = useRef(false);

  useEffect(() => {
    if (brainGeo && !cameraInitialized.current) {
      cameraInitialized.current = true;
      const dir = new THREE.Vector3(-1.35, 0.65, 1.55).normalize();
      const dist = brainRadius * 2.15;
      camera.position.copy(dir.multiplyScalar(dist));
      camera.lookAt(0, 0, 0);
      camera.updateProjectionMatrix();
      if (controlsRef.current) {
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        (controlsRef.current as any).target.set(0, 0, 0);
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        (controlsRef.current as any).update();
      }
    }
  }, [brainGeo, brainRadius, camera]);

  // Auto-rotation around brain center
  useFrame((_, delta) => {
    if (autoRotate && groupRef.current) {
      groupRef.current.rotation.y += delta * 0.25;
    }
  });

  return (
    <>
      <group ref={groupRef}>
        <group position={[-brainCenter.x, -brainCenter.y, -brainCenter.z]}>
          {/* Brain cortex shell */}
          <BrainShell onLoaded={handleBrainLoaded} />

          {/* Tumor group: scale down from voxel space → brain space, then translate to brain center */}
          <group
            position={[
              brainCenter.x - tumorBounds.center.x * tumorScale,
              brainCenter.y - tumorBounds.center.y * tumorScale,
              brainCenter.z - tumorBounds.center.z * tumorScale,
            ]}
            scale={[tumorScale, tumorScale, tumorScale]}
          >
            {meshes.map((mesh) => {
              const visible = regionVisibility[mesh.label] ?? false;
              if (!visible) return null;
              return (
                <TumorRegion
                  key={mesh.label}
                  mesh={mesh}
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
        minDistance={brainRadius * 0.4}
        maxDistance={brainRadius * 4.5}
        rotateSpeed={0.65}
      />
    </>
  );
}

/* ------------------------------------------------------------------ wrapper */

export function Tumor3DViewer({
  segVolume,
  regionVisibility,
  loading,
  error,
  onClose,
}: Tumor3DViewerProps) {
  const [autoRotate, setAutoRotate] = useState(true);

  const meshes = useMemo<MeshData[]>(() => {
    if (!segVolume) return [];
    try {
      return generateAllMeshes(segVolume);
    } catch {
      return [];
    }
  }, [segVolume]);

  const hasMeshes = meshes.length > 0;
  const meshError =
    error ?? (!loading && segVolume && !hasMeshes
      ? "Unable to generate 3D mesh. The segmentation may be empty."
      : null);

  return (
    <div className="viewer-3d-container">
      {/* Header */}
      <div className="viewer-3d-header">
        <div className="viewer-3d-title-group">
          <Box className="h-4 w-4" style={{ color: "#66bbbb" }} />
          <h2 className="viewer-3d-title">3D Segmentation Mesh</h2>
        </div>
        <div className="viewer-3d-actions">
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

      {/* Region legend */}
      <div className="viewer-3d-legend">
        {FOREGROUND_LABELS.map((label) => {
          const cfg = REGION_CONFIG[label];
          if (!cfg) return null;
          const visible = regionVisibility[label] ?? false;
          return (
            <div
              key={label}
              className={`viewer-3d-legend-item ${visible ? "visible" : ""}`}
            >
              <span
                className="viewer-3d-legend-dot"
                style={{ backgroundColor: cfg.color, boxShadow: visible ? `0 0 6px ${cfg.color}88` : "none" }}
              />
              <span className="viewer-3d-legend-name">{cfg.name}</span>
            </div>
          );
        })}
        <span className="viewer-3d-legend-hint">
          Drag to orbit · Scroll to zoom · Right-click to pan
        </span>
      </div>

      {/* 3D Canvas */}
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
                regionVisibility={regionVisibility}
                autoRotate={autoRotate}
              />
            </Suspense>
          </Canvas>
        )}
      </div>
    </div>
  );
}
