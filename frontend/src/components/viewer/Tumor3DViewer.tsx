import { Suspense, useMemo, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import { Loader2, AlertTriangle, Box, RotateCw } from "lucide-react";
import * as THREE from "three";

import type {
  NiftiVolume,
  MeshData,
  RegionVisibility as RegionVisibilityType,
} from "../../types/viewer";
import { REGION_CONFIG, FOREGROUND_LABELS } from "../../types/viewer";
import { generateAllMeshes } from "../../lib/meshGeneration";

interface Tumor3DViewerProps {
  segVolume: NiftiVolume | null;
  regionVisibility: RegionVisibilityType;
  loading: boolean;
  error: string | null;
  onClose: () => void;
}

/** Region mesh with premium material — clearcoat, emissive edge glow. */
function RegionMesh({ mesh }: { mesh: MeshData }) {
  const meshRef = useRef<THREE.Mesh>(null);

  const geometry = useMemo(() => {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(mesh.vertices, 3));
    geo.setIndex(new THREE.BufferAttribute(mesh.indices, 1));
    geo.computeVertexNormals();

    // Smooth normals for less faceted appearance
    const positions = geo.getAttribute("position");
    const normals = geo.getAttribute("normal");
    if (positions && normals) {
      const normalMap = new Map<string, THREE.Vector3>();
      const tempNormal = new THREE.Vector3();
      
      for (let i = 0; i < positions.count; i++) {
        const key = `${positions.getX(i).toFixed(2)},${positions.getY(i).toFixed(2)},${positions.getZ(i).toFixed(2)}`;
        tempNormal.set(normals.getX(i), normals.getY(i), normals.getZ(i));
        
        if (normalMap.has(key)) {
          normalMap.get(key)!.add(tempNormal);
        } else {
          normalMap.set(key, tempNormal.clone());
        }
      }
      
      for (let i = 0; i < positions.count; i++) {
        const key = `${positions.getX(i).toFixed(2)},${positions.getY(i).toFixed(2)},${positions.getZ(i).toFixed(2)}`;
        const smoothNormal = normalMap.get(key);
        if (smoothNormal) {
          const normalized = smoothNormal.clone().normalize();
          normals.setXYZ(i, normalized.x, normalized.y, normalized.z);
        }
      }
      normals.needsUpdate = true;
    }

    return geo;
  }, [mesh]);

  const baseColor = REGION_CONFIG[mesh.label]?.color ?? "#888888";
  const color = new THREE.Color(baseColor);

  // Create a slightly brighter emissive based on the region color
  const emissive = color.clone().multiplyScalar(0.15);

  return (
    <mesh ref={meshRef} geometry={geometry} castShadow receiveShadow>
      <meshPhysicalMaterial
        color={color}
        emissive={emissive}
        roughness={0.35}
        metalness={0.05}
        clearcoat={0.6}
        clearcoatRoughness={0.25}
        transparent
        opacity={0.88}
        side={THREE.DoubleSide}
        envMapIntensity={0.8}
      />
    </mesh>
  );
}

/** Wireframe outline for each mesh, giving an X-ray/medical feel. */
function RegionWireframe({ mesh }: { mesh: MeshData }) {
  const geometry = useMemo(() => {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(mesh.vertices, 3));
    geo.setIndex(new THREE.BufferAttribute(mesh.indices, 1));
    return geo;
  }, [mesh]);

  const baseColor = REGION_CONFIG[mesh.label]?.color ?? "#888888";

  return (
    <lineSegments>
      <wireframeGeometry args={[geometry]} />
      <lineBasicMaterial
        color={baseColor}
        transparent
        opacity={0.08}
        depthTest={true}
      />
    </lineSegments>
  );
}

/** Subtle grid floor for spatial context. */
function GridFloor({ center }: { center: THREE.Vector3 }) {
  return (
    <group position={[center.x, center.y - 50, center.z]}>
      <gridHelper
        args={[400, 40, "#1a3a3a", "#0d1f1f"]}
        rotation={[0, 0, 0]}
      />
    </group>
  );
}

/** Auto-rotating wrapper around the scene content. */
function AutoRotateGroup({
  children,
  autoRotate,
  center,
}: {
  children: React.ReactNode;
  autoRotate: boolean;
  center: THREE.Vector3;
}) {
  const groupRef = useRef<THREE.Group>(null);

  useFrame((_, delta) => {
    if (autoRotate && groupRef.current) {
      groupRef.current.rotation.y += delta * 0.3;
    }
  });

  return (
    <group ref={groupRef} position={[-center.x, -center.y, -center.z]}>
      {children}
    </group>
  );
}

/** The 3D scene content rendered inside the Canvas. */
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

  // Compute bounding box center for camera target
  const { center, size } = useMemo(() => {
    if (meshes.length === 0) return { center: new THREE.Vector3(0, 0, 0), size: 100 };
    const box = new THREE.Box3();
    for (const m of meshes) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(m.vertices, 3));
      geo.computeBoundingBox();
      if (geo.boundingBox) box.union(geo.boundingBox);
      geo.dispose();
    }
    const c = new THREE.Vector3();
    box.getCenter(c);
    const s = new THREE.Vector3();
    box.getSize(s);
    return { center: c, size: Math.max(s.x, s.y, s.z) };
  }, [meshes]);

  return (
    <>
      {/* Three-point lighting rig */}
      <ambientLight intensity={0.25} color="#b0c4c4" />
      <directionalLight
        position={[size * 0.8, size * 1.2, size * 1.0]}
        intensity={1.2}
        color="#ffffff"
        castShadow
        shadow-mapSize-width={1024}
        shadow-mapSize-height={1024}
      />
      <directionalLight
        position={[-size * 1.0, size * 0.3, size * 0.6]}
        intensity={0.4}
        color="#88bbcc"
      />
      <directionalLight
        position={[size * 0.2, -size * 0.5, -size * 1.0]}
        intensity={0.2}
        color="#aabbcc"
      />

      {/* Point light near the meshes for rim glow */}
      <pointLight
        position={[center.x, center.y + size * 0.6, center.z + size * 0.3]}
        intensity={0.5}
        color="#66aaaa"
        distance={size * 3}
      />

      <GridFloor center={center} />

      <AutoRotateGroup autoRotate={autoRotate} center={center}>
        {meshes.map((mesh) => {
          const visible = regionVisibility[mesh.label] ?? false;
          if (!visible) return null;
          return (
            <group key={mesh.label}>
              <RegionMesh mesh={mesh} />
              <RegionWireframe mesh={mesh} />
            </group>
          );
        })}
      </AutoRotateGroup>

      <OrbitControls
        ref={controlsRef}
        target={[0, 0, 0]}
        enableDamping
        dampingFactor={0.12}
        minDistance={size * 0.5}
        maxDistance={size * 5}
      />
    </>
  );
}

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

  // Compute initial camera distance
  const cameraDistance = useMemo(() => {
    if (!hasMeshes) return 300;
    const box = new THREE.Box3();
    for (const m of meshes) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(m.vertices, 3));
      geo.computeBoundingBox();
      if (geo.boundingBox) box.union(geo.boundingBox);
      geo.dispose();
    }
    const size = new THREE.Vector3();
    box.getSize(size);
    return Math.max(size.x, size.y, size.z) * 2.0;
  }, [meshes, hasMeshes]);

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
          Drag to rotate · Scroll to zoom · Right-click to pan
        </span>
      </div>

      {/* 3D Canvas */}
      <div className="viewer-3d-canvas-area" style={{ height: 480 }}>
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
              position: [cameraDistance * 0.5, cameraDistance * 0.4, cameraDistance * 0.7],
              fov: 45,
              near: 0.1,
              far: 50000,
            }}
            shadows
            gl={{ antialias: true, toneMapping: THREE.ACESFilmicToneMapping, toneMappingExposure: 1.2 }}
            style={{
              background: "radial-gradient(ellipse at 50% 45%, #0e1a20 0%, #080c10 55%, #050708 100%)",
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
