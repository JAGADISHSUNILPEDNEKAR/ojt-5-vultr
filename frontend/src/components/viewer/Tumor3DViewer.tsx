import { Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import { GizmoHelper, GizmoViewport, OrbitControls } from "@react-three/drei";
import { AlertTriangle, ArrowLeft, Loader2, Pause, Play, RotateCcw } from "lucide-react";
import * as THREE from "three";

import type { MeshData, Modality, NiftiVolume, PlaneId, SliceState } from "../../types/viewer";
import { ALL_MODALITY_LABELS, MODALITIES } from "../../types/viewer";
import type { EvaluationInfo } from "../../types/api";
import type { ProvenanceKind } from "../../lib/provenance";
import { generateMeshForLabelSet, smoothMesh } from "../../lib/meshGeneration";
import {
  countBratsLabels,
  fuseModalities,
  labelBoundingBox,
  labelCentroid,
  normalizeModality,
  packForRendering,
  packLabels,
  prepareVolumeForRendering,
  textureToWorldMatrix,
  voxelBoxWorldCorners,
  voxelVolumeMm3,
  type BrainSource,
  type NormalizedVolume,
  type PreparedVolume,
  type VoxelBox,
} from "../../lib/volumeRendering";
import { REGION_SCHEMES, labelMask, type RegionScheme, type TumorRegionDef } from "../../lib/tumorRegions";
import { fitDistance, type Vec3 } from "../../lib/cameraFraming";
import {
  computeDisplayOrientation,
  getSliceCount,
  getVolumeAlignmentIssue,
  type DisplayOrientation,
} from "../../lib/sliceExtraction";
import { BrainVolume, OCCLUDER_LAYER, useLabelTexture, useVolumeTextures } from "./BrainVolume";
import { VolumeOverlays } from "./VolumeOverlays";
import { ModalityThumbnails } from "./ModalityThumbnails";

/**
 * NIfTI world (RAS+, mm) → Three.js scene axes. One fixed rigid rotation,
 * applied identically to the brain and every tumor mesh, so it cannot move
 * the tumor relative to the brain:
 *
 *   scene +X = patient Left   (-R)
 *   scene +Y = patient Superior (+S) Three.js "up"
 *   scene +Z = patient Anterior (+A)
 *
 * det = +1 (proper rotation, no mirroring).
 */
const RAS_TO_SCENE = new THREE.Matrix4().set(
  -1, 0, 0, 0,
  0, 0, 1, 0,
  0, 1, 0, 0,
  0, 0, 0, 1,
);
const RAS_TO_SCENE_ROTATION = new THREE.Euler().setFromRotationMatrix(RAS_TO_SCENE);

// ─── Display settings & presets ─────────────────────────────────────────────

/** Per-region values, indexed outermost (0) → innermost (2) region. */
type Slots<T> = [T, T, T];

export interface DisplaySettings {
  showBrain: boolean;
  brainOpacity: number;
  brainDetail: number;
  regionEnabled: Slots<boolean>;
  regionOpacity: Slots<number>;
  showAxes: boolean;
  showSlicePlanes: boolean;
  showContour: boolean;
  showCrosshair: boolean;
  showBoundingBox: boolean;
}

const BASE: DisplaySettings = {
  showBrain: true,
  brainOpacity: 0.4,
  brainDetail: 0.6,
  regionEnabled: [true, true, true],
  regionOpacity: [0.4, 0.7, 0.9],
  showAxes: true,
  showSlicePlanes: false,
  showContour: true,
  showCrosshair: false,
  showBoundingBox: false,
};

export const DISPLAY_PRESETS: Record<string, { label: string; settings: DisplaySettings }> = {
  default: { label: "Default", settings: BASE },
  tumor: {
    label: "Tumor only",
    settings: { ...BASE, showBrain: false, regionOpacity: [0.45, 0.75, 1] },
  },
  brain: {
    label: "Brain only",
    settings: { ...BASE, brainOpacity: 0.75, brainDetail: 0.7, regionEnabled: [false, false, false] },
  },
  transparent: {
    label: "Transparent",
    settings: { ...BASE, brainOpacity: 0.28, brainDetail: 0.45, regionOpacity: [0.22, 0.45, 0.75] },
  },
  clinical: {
    label: "Clinical view",
    settings: {
      ...BASE,
      brainOpacity: 0.45,
      brainDetail: 0.75,
      regionOpacity: [0.3, 0.7, 0.95],
      showSlicePlanes: true,
      showContour: true,
      showCrosshair: true,
      showBoundingBox: true,
    },
  },
};

// ─── Brain source preparation ───────────────────────────────────────────────

export const SOURCE_LABEL: Record<BrainSource, string> = {
  t1: "T1",
  t1ce: "T1ce",
  t2: "T2",
  flair: "FLAIR",
  fused: "Fused",
};

/** "Brain rendered from patient FLAIR voxels" / "… T1 + T1ce + T2 + FLAIR". */
export function sourceDescription(source: BrainSource): string {
  const what =
    source === "fused" ? ALL_MODALITY_LABELS.map((m) => m.label).join(" + ") : SOURCE_LABEL[source];
  return `Brain rendered from patient ${what} voxels`;
}

type BrainState =
  | { status: "waiting"; source: BrainSource }
  | { status: "preparing"; source: BrainSource }
  | { status: "ready"; source: BrainSource; prepared: PreparedVolume }
  | { status: "unavailable"; source: BrainSource; reason: string };

const PREPARED_CACHE_SIZE = 2;

/**
 * Prepare the selected MRI source for the GPU, after the current frame has
 * painted (so the UI can show progress). Results for the last two sources
 * are cached, keyed by the identity of the NIfTI volumes they came from.
 */
function usePreparedBrain(
  source: BrainSource,
  volumes: Partial<Record<Modality, NiftiVolume>>,
  failed: Partial<Record<Modality, boolean>>,
  segVolume: NiftiVolume | null,
): BrainState {
  const cache = useRef<{ source: BrainSource; inputs: NiftiVolume[]; prepared: PreparedVolume | null }[]>([]);
  const [state, setState] = useState<BrainState>({ status: "waiting", source });

  useEffect(() => {
    const needed: Modality[] = source === "fused" ? [...MODALITIES] : [source];
    const inputs = needed.map((m) => volumes[m]);
    const missing = needed.filter((m) => !volumes[m]);
    if (missing.some((m) => failed[m])) {
      setState({
        status: "unavailable",
        source,
        reason: `${missing.map((m) => SOURCE_LABEL[m]).join(", ")} could not be loaded.`,
      });
      return;
    }
    if (missing.length > 0) {
      setState({ status: "waiting", source });
      return;
    }
    const present = inputs as NiftiVolume[];

    // All sources must share the segmentation's voxel grid (and each other's).
    const reference = segVolume ?? present[0]!;
    for (const volume of present) {
      const issue = volume === reference ? null : getVolumeAlignmentIssue(volume, reference);
      if (issue) {
        setState({ status: "unavailable", source, reason: issue });
        return;
      }
    }

    const hit = cache.current.find(
      (entry) => entry.source === source && entry.inputs.every((v, i) => v === present[i]),
    );
    if (hit) {
      setState(
        hit.prepared
          ? { status: "ready", source, prepared: hit.prepared }
          : { status: "unavailable", source, reason: "The MRI contains no non-background voxels." },
      );
      return;
    }

    setState({ status: "preparing", source });
    const timer = setTimeout(() => {
      let prepared: PreparedVolume | null = null;
      try {
        if (source === "fused") {
          const normalized = present.map((volume, i) => ({
            modality: needed[i]!,
            volume: normalizeModality(volume),
          }));
          const usable = normalized.filter(
            (n): n is { modality: Modality; volume: NormalizedVolume } => n.volume !== null,
          );
          const fused = usable.length === needed.length ? fuseModalities(usable) : null;
          prepared = fused ? packForRendering(fused) : null;
        } else {
          prepared = prepareVolumeForRendering(present[0]!);
        }
      } catch {
        prepared = null;
      }
      cache.current = [{ source, inputs: present, prepared }, ...cache.current].slice(0, PREPARED_CACHE_SIZE);
      setState(
        prepared
          ? { status: "ready", source, prepared }
          : { status: "unavailable", source, reason: "The MRI contains no non-background voxels." },
      );
    }, 0);
    return () => clearTimeout(timer);
    // Re-run only when a volume this source reads actually changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [source, volumes.t1, volumes.t1ce, volumes.t2, volumes.flair, segVolume, failed]);

  return state.source === source ? state : { status: "waiting", source };
}

// ─── Tumor surface rendering ────────────────────────────────────────────────

const LESION_VERT = /* glsl */ `
  varying vec3 vNormal;
  varying vec3 vView;
  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    vNormal = normalize(normalMatrix * normal);
    vView = normalize(-mv.xyz);
    gl_Position = projectionMatrix * mv;
  }
`;

/**
 * Translucent segmentation surface. Color is the region's class color under a
 * key light plus a soft fill (view space), with a weak specular highlight — no
 * emissive or additive glow. Opacity follows Beer–Lambert through a thin shell:
 * the path through the surface grows as 1/cos(θ), so the outline of a region
 * reads more opaque than its face-on centre, which conveys shape and depth.
 */
const LESION_FRAG = /* glsl */ `
  uniform vec3 uColor;
  uniform float uOpacity;
  uniform float uFacing;
  uniform float uHighlight;
  varying vec3 vNormal;
  varying vec3 vView;
  const vec3 KEY = normalize(vec3(-0.45, 0.7, 0.55));
  const vec3 FILL = normalize(vec3(0.6, -0.2, 0.75));
  void main() {
    vec3 n = normalize(vNormal) * uFacing;
    vec3 v = normalize(vView);
    float ndv = clamp(dot(n, v), 0.0, 1.0);
    float key = max(dot(n, KEY), 0.0);
    float fill = max(dot(n, FILL), 0.0);
    float spec = pow(max(dot(n, normalize(KEY + v)), 0.0), 48.0);
    vec3 col = uColor * (0.30 + 0.62 * key + 0.22 * fill) + vec3(0.18 * spec);
    // Inner (back) faces are seen through the shell: darker, like shadowed interior.
    col *= uFacing > 0.0 ? 1.0 + 0.12 * uHighlight : 0.55;
    float path = 1.0 / max(ndv, 0.25);
    float alpha = 1.0 - pow(1.0 - clamp(uOpacity, 0.0, 0.999), path);
    if (alpha < 0.004) discard;
    gl_FragColor = vec4(col, alpha);
  }
`;

/** Hex color with its components passed to shaders unchanged (display space). */
function displayColor(hex: string): THREE.Color {
  return new THREE.Color().setStyle(hex, THREE.LinearSRGBColorSpace);
}

interface TumorSurfaceProps {
  mesh: MeshData;
  slot: number;
  color: string;
  opacity: number;
  highlighted: boolean;
  onHover: (slot: number | null) => void;
  onSelect: (slot: number) => void;
}

function TumorSurface({ mesh, slot, color, opacity, highlighted, onHover, onSelect }: TumorSurfaceProps) {
  const frontRef = useRef<THREE.Mesh>(null);
  const invalidate = useThree().invalidate;

  const geometry = useMemo(() => {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(mesh.vertices, 3));
    geo.setIndex(new THREE.BufferAttribute(mesh.indices, 1));
    geo.computeVertexNormals();
    geo.computeBoundingSphere();
    return geo;
  }, [mesh]);

  const [front, back] = useMemo(
    () =>
      ([1, -1] as const).map(
        (facing) =>
          new THREE.ShaderMaterial({
            vertexShader: LESION_VERT,
            fragmentShader: LESION_FRAG,
            uniforms: {
              uColor: { value: displayColor(color) },
              uOpacity: { value: opacity },
              uFacing: { value: facing },
              uHighlight: { value: 0 },
            },
            transparent: true,
            // Front faces write depth so a concave region does not blend over
            // itself and the volume pre-pass sees it; back faces do not.
            depthWrite: facing > 0,
            side: facing > 0 ? THREE.FrontSide : THREE.BackSide,
          }),
      ) as [THREE.ShaderMaterial, THREE.ShaderMaterial],
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [color],
  );

  const current = useRef({ opacity, highlight: 0 });

  useFrame((_, delta) => {
    const c = current.current;
    const targetHighlight = highlighted ? 1 : 0;
    c.opacity = THREE.MathUtils.damp(c.opacity, opacity, 9, delta);
    c.highlight = THREE.MathUtils.damp(c.highlight, targetHighlight, 12, delta);
    if (Math.abs(c.opacity - opacity) > 0.002 || Math.abs(c.highlight - targetHighlight) > 0.01) invalidate();
    front.uniforms.uOpacity!.value = c.opacity;
    front.uniforms.uHighlight!.value = c.highlight;
    back.uniforms.uOpacity!.value = c.opacity * 0.6;
    const mesh = frontRef.current;
    if (mesh) {
      if (c.opacity > 0.02) mesh.layers.enable(OCCLUDER_LAYER);
      else mesh.layers.disable(OCCLUDER_LAYER);
    }
  });

  useEffect(() => () => geometry.dispose(), [geometry]);
  useEffect(
    () => () => {
      front.dispose();
      back.dispose();
    },
    [front, back],
  );
  useEffect(() => () => void (document.body.style.cursor = "auto"), []);

  const down = useRef({ x: 0, y: 0 });
  // Nested shells composite back-to-front: outer back faces first, then inner
  // back faces, inner front faces, and the outer front face last.
  return (
    <group
      onPointerDown={(e: ThreeEvent<PointerEvent>) => (down.current = { x: e.clientX, y: e.clientY })}
      onPointerUp={(e: ThreeEvent<PointerEvent>) => {
        if (Math.hypot(e.clientX - down.current.x, e.clientY - down.current.y) <= 4) {
          e.stopPropagation();
          onSelect(slot);
        }
      }}
      onPointerOver={(e: ThreeEvent<PointerEvent>) => {
        e.stopPropagation();
        onHover(slot);
        document.body.style.cursor = "pointer";
      }}
      onPointerOut={() => {
        onHover(null);
        document.body.style.cursor = "auto";
      }}
    >
      <mesh geometry={geometry} material={back} renderOrder={20 + slot} />
      <mesh ref={frontRef} geometry={geometry} material={front} renderOrder={60 - slot} />
    </group>
  );
}

// ─── Scene ──────────────────────────────────────────────────────────────────

interface SceneFrame {
  kind: "brain" | "tumor";
  /** World (RAS mm) point placed at the scene origin. */
  center: THREE.Vector3;
  /** Corners of the framed box in scene axes, relative to the origin. */
  corners: Vec3[];
  /** Default camera direction (scene axes), from the target toward the camera. */
  viewDir: Vec3;
}

function makeFrame(
  kind: SceneFrame["kind"],
  corners: [number, number, number][],
  tumorCenter: THREE.Vector3 | null,
): SceneFrame {
  const center = new THREE.Vector3();
  for (const c of corners) center.add(new THREE.Vector3(...c));
  center.divideScalar(corners.length);
  const toScene = (p: THREE.Vector3) => p.clone().sub(center).applyMatrix4(RAS_TO_SCENE);
  // Lateral view from the hemisphere that holds the tumor (brain left if none).
  const side = tumorCenter ? Math.sign(toScene(tumorCenter).x) || 1 : 1;
  return {
    kind,
    center,
    corners: corners.map((c) => toScene(new THREE.Vector3(...c)).toArray() as Vec3),
    viewDir: new THREE.Vector3(side, 0.3, 0.22).normalize().toArray() as Vec3,
  };
}

interface SceneContentProps {
  frame: SceneFrame;
  grid: { shape: [number, number, number]; textureToWorld: Float64Array } | null;
  orientation: DisplayOrientation;
  brain: PreparedVolume | null;
  labels: Uint8Array | null;
  regions: readonly TumorRegionDef[];
  meshes: (MeshData | null)[];
  settings: DisplaySettings;
  isolated: number | null;
  hovered: number | null;
  onHover: (slot: number | null) => void;
  onSelect: (slot: number) => void;
  sliceIndex: Record<PlaneId, number>;
  tumorBox: VoxelBox | null;
  autoRotate: boolean;
  resetSignal: number;
}

function SceneContent({
  frame,
  grid,
  orientation,
  brain,
  labels,
  regions,
  meshes,
  settings,
  isolated,
  hovered,
  onHover,
  onSelect,
  sliceIndex,
  tumorBox,
  autoRotate,
  resetSignal,
}: SceneContentProps) {
  const { camera, size, invalidate } = useThree();
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const controlsRef = useRef<any>(null);
  const lastInteraction = useRef(0);
  const [fitDist, setFitDist] = useState(300);

  const textures = useOptionalVolumeTextures(brain);
  const labelTexture = useLabelTexture(labels, grid?.shape ?? null);

  // Fit the camera to the framed box (brain voxels when available).
  const fit = useCallback(() => {
    const persp = camera as THREE.PerspectiveCamera;
    const aspect = size.width / Math.max(1, size.height);
    const dist = fitDistance(frame.corners, frame.viewDir, [0, 1, 0], persp.fov, aspect, 0.03);
    const dir = new THREE.Vector3(...frame.viewDir);
    persp.position.copy(dir.multiplyScalar(dist));
    persp.up.set(0, 1, 0);
    persp.near = Math.max(0.1, dist * 0.02);
    persp.far = dist * 20;
    persp.lookAt(0, 0, 0);
    persp.updateProjectionMatrix();
    const controls = controlsRef.current;
    if (controls) {
      controls.target.set(0, 0, 0);
      controls.update();
    }
    setFitDist(dist);
    invalidate();
    // size is read at call time; refitting on every resize would fight the user.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [frame, camera, invalidate]);

  useEffect(() => {
    fit();
  }, [fit, resetSignal]);

  // Anything the shaders read per frame needs a new frame in demand mode.
  useEffect(() => {
    invalidate();
  }, [invalidate, settings, isolated, hovered, sliceIndex, brain, meshes]);

  const regionMasks = regions.map((r, slot) =>
    settings.regionEnabled[slot] ? labelMask(r.labels) : 0,
  ) as Slots<number>;
  const regionColors = regions.map((r) => r.color) as Slots<string>;

  return (
    <>
      <group rotation={RAS_TO_SCENE_ROTATION}>
        <group position={[-frame.center.x, -frame.center.y, -frame.center.z]}>
          {brain && textures && settings.showBrain && (
            <BrainVolume
              volume={brain}
              textures={textures}
              opacity={settings.brainOpacity}
              detail={settings.brainDetail}
              useOccluders
              lastInteraction={lastInteraction}
              autoRotate={autoRotate}
            />
          )}

          {grid && (
            <VolumeOverlays
              shape={grid.shape}
              textureToWorld={grid.textureToWorld}
              orientation={orientation}
              sliceIndex={sliceIndex}
              showPlanes={settings.showSlicePlanes}
              showContour={settings.showContour}
              showCrosshair={settings.showCrosshair}
              boundingBox={settings.showBoundingBox ? tumorBox : null}
              volumeTexture={textures?.intensity ?? null}
              labelTexture={labelTexture}
              regionMasks={regionMasks}
              regionColors={regionColors}
            />
          )}

          {meshes.map((mesh, slot) => {
            if (!mesh || !settings.regionEnabled[slot]) return null;
            const opacity =
              isolated === null || isolated === slot ? settings.regionOpacity[slot]! : 0.04;
            return (
              <TumorSurface
                key={`${regions[slot]!.id}-${slot}`}
                mesh={mesh}
                slot={slot}
                color={regions[slot]!.color}
                opacity={opacity}
                highlighted={hovered === slot}
                onHover={onHover}
                onSelect={onSelect}
              />
            );
          })}
        </group>
      </group>

      <OrbitControls
        ref={controlsRef}
        makeDefault
        target={[0, 0, 0]}
        enableDamping
        dampingFactor={0.1}
        minDistance={fitDist * 0.25}
        maxDistance={fitDist * 3}
        rotateSpeed={0.7}
        zoomSpeed={0.8}
        autoRotate={autoRotate}
        autoRotateSpeed={0.9}
        onChange={() => {
          lastInteraction.current = performance.now();
        }}
      />

      {settings.showAxes && (
        <GizmoHelper alignment="bottom-left" margin={[72, 72]}>
          {/* Scene axes are patient axes: +X Left, +Y Superior, +Z Anterior. */}
          <GizmoViewport
            axisColors={["#ef4444", "#3b82f6", "#22c55e"]}
            labels={["L", "S", "A"]}
            labelColor="#ffffff"
            disabled
          />
        </GizmoHelper>
      )}
    </>
  );
}

/** GPU textures only while a prepared volume exists (hooks can't be conditional). */
function useOptionalVolumeTextures(brain: PreparedVolume | null) {
  const placeholder = useMemo<PreparedVolume>(
    () => ({
      data: new Uint8Array(1),
      gradient: new Uint8Array(4),
      boundary: new Uint8Array(1),
      shape: [1, 1, 1],
      spacing: [1, 1, 1],
      textureToWorld: new Float64Array(16),
      tissueBox: { min: [0, 0, 0], max: [0, 0, 0] },
      gradientReference: 1,
    }),
    [],
  );
  const textures = useVolumeTextures(brain ?? placeholder);
  return brain ? textures : null;
}

// ─── Wrapper ────────────────────────────────────────────────────────────────

export interface Tumor3DViewerProps {
  /** Model segmentation for this case (only passed when provenance allows). */
  segVolume: NiftiVolume | null;
  /** The MRI currently shown in the 2D viewer. */
  mriVolume: NiftiVolume | null;
  /** Modality of `mriVolume`; the initial brain source. */
  modality?: Modality;
  /** All modalities of this case loaded so far (same objects the 2D view uses). */
  modalityVolumes?: Partial<Record<Modality, NiftiVolume>>;
  /** Modalities whose NIfTI could not be loaded. */
  failedModalities?: Partial<Record<Modality, boolean>>;
  loading: boolean;
  error: string | null;
  onClose: () => void;
  caseId?: string;
  /** Provenance verdict of the displayed segmentation. */
  segmentationKind?: ProvenanceKind;
  /** Ground-truth evaluation of this result, when the backend computed one. */
  evaluation?: EvaluationInfo | null;
  /** Slice positions shared with the 2D planes. */
  slices?: Record<PlaneId, SliceState>;
  orientation?: DisplayOrientation;
  onSliceChange?: (plane: PlaneId, index: number) => void;
}

function formatCm3(value: number): string {
  return `${value.toFixed(value < 10 ? 2 : 1)} cm³`;
}

function SwitchRow({
  label,
  checked,
  disabled,
  onChange,
  hint,
}: {
  label: string;
  checked: boolean;
  disabled?: boolean;
  onChange: (value: boolean) => void;
  hint?: string;
}) {
  return (
    <label className={`v3d-switch-row ${disabled ? "disabled" : ""}`} title={hint}>
      <span>{label}</span>
      <input
        type="checkbox"
        role="switch"
        className="v3d-switch"
        checked={checked}
        disabled={disabled}
        onChange={(e) => onChange(e.target.checked)}
        aria-label={label}
      />
    </label>
  );
}

export function Tumor3DViewer({
  segVolume,
  mriVolume,
  modality,
  modalityVolumes,
  failedModalities,
  loading,
  error,
  onClose,
  caseId,
  segmentationKind,
  evaluation,
  slices,
  orientation: orientationProp,
  onSliceChange,
}: Tumor3DViewerProps) {
  const [source, setSource] = useState<BrainSource>(modality ?? "flair");
  const [scheme, setScheme] = useState<RegionScheme>("brats");
  const [settings, setSettings] = useState<DisplaySettings>(DISPLAY_PRESETS.default!.settings);
  const [activePreset, setActivePreset] = useState<string | null>("default");
  const [isolated, setIsolated] = useState<number | null>(null);
  const [hovered, setHovered] = useState<number | null>(null);
  const [autoRotate, setAutoRotate] = useState(false);
  const [resetSignal, setResetSignal] = useState(0);
  const [tab, setTab] = useState<"visualization" | "measurements">("visualization");

  const updateSettings = useCallback((patch: Partial<DisplaySettings>) => {
    setSettings((prev) => ({ ...prev, ...patch }));
    setActivePreset(null);
  }, []);

  // Esc closes the full-screen viewer; the page behind it does not scroll.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    const overflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      window.removeEventListener("keydown", onKey);
      document.body.style.overflow = overflow;
    };
  }, [onClose]);

  const volumes = useMemo(() => {
    const all: Partial<Record<Modality, NiftiVolume>> = { ...(modalityVolumes ?? {}) };
    if (modality && mriVolume && !all[modality]) all[modality] = mriVolume;
    return all;
  }, [modalityVolumes, modality, mriVolume]);
  const failed = useMemo(() => failedModalities ?? {}, [failedModalities]);

  const brainState = usePreparedBrain(source, volumes, failed, segVolume);
  const brain = brainState.status === "ready" ? brainState.prepared : null;

  // ── Segmentation-derived geometry and measurements ──
  const regions = REGION_SCHEMES[scheme].regions;
  const meshCache = useRef<{ seg: NiftiVolume | null; meshes: Map<string, MeshData | null> }>({
    seg: null,
    meshes: new Map(),
  });
  // Marching cubes on each region's exact label set, then Taubin smoothing to
  // remove the voxel staircase (vertices move sub-voxel; connectivity and
  // the voxel set — hence every reported volume — are untouched).
  const meshes = useMemo<(MeshData | null)[]>(() => {
    if (!segVolume) return [null, null, null];
    if (meshCache.current.seg !== segVolume) meshCache.current = { seg: segVolume, meshes: new Map() };
    return regions.map((region, slot) => {
      const key = region.labels.join(",");
      if (!meshCache.current.meshes.has(key)) {
        let mesh: MeshData | null = null;
        try {
          const raw = generateMeshForLabelSet(segVolume, region.labels, slot);
          mesh = raw ? smoothMesh(raw) : null;
        } catch {
          mesh = null;
        }
        meshCache.current.meshes.set(key, mesh);
      }
      const mesh = meshCache.current.meshes.get(key) ?? null;
      return mesh ? { ...mesh, label: slot } : null;
    });
  }, [segVolume, regions]);

  const stats = useMemo(() => {
    if (!segVolume) return null;
    const counts = countBratsLabels(segVolume);
    const voxelMm3 = voxelVolumeMm3(segVolume);
    const byLabel: Record<number, number> = { 1: counts.ncr, 2: counts.ed, 4: counts.et };
    const voxelsOf = (labels: readonly number[]) => labels.reduce((n, l) => n + (byLabel[l] ?? 0), 0);
    const wtBox = labelBoundingBox(segVolume, [1, 2, 4]);
    const wtCentroid = labelCentroid(segVolume, [1, 2, 4]);
    return {
      counts,
      voxelMm3,
      voxelsOf,
      cm3Of: (labels: readonly number[]) => (voxelsOf(labels) * voxelMm3) / 1000,
      wtBox,
      wtCentroid,
      extentMm: wtBox
        ? ([0, 1, 2].map((a) => (wtBox.max[a]! - wtBox.min[a]! + 1) * segVolume.spacing[a]!) as Vec3)
        : null,
    };
  }, [segVolume]);

  const labels = useMemo(() => (segVolume ? packLabels(segVolume) : null), [segVolume]);

  const gridVolume = segVolume ?? volumes[source === "fused" ? "flair" : source] ?? mriVolume;
  const grid = useMemo(
    () =>
      gridVolume ? { shape: gridVolume.shape, textureToWorld: textureToWorldMatrix(gridVolume) } : null,
    [gridVolume],
  );
  const orientation = useMemo(
    () => orientationProp ?? (gridVolume ? computeDisplayOrientation(gridVolume.affine) : null),
    [orientationProp, gridVolume],
  );

  // Slice positions: shared with the 2D viewer when provided, else local.
  const [localSlices, setLocalSlices] = useState<Record<PlaneId, number> | null>(null);
  const sliceIndex = useMemo<Record<PlaneId, number>>(() => {
    if (slices) return { axial: slices.axial.index, coronal: slices.coronal.index, sagittal: slices.sagittal.index };
    if (localSlices) return localSlices;
    if (!gridVolume || !orientation) return { axial: 0, coronal: 0, sagittal: 0 };
    const mid = (p: PlaneId) => Math.floor(getSliceCount(gridVolume, orientation.planes[p].sliceAxis) / 2);
    return { axial: mid("axial"), coronal: mid("coronal"), sagittal: mid("sagittal") };
  }, [slices, localSlices, gridVolume, orientation]);
  const sliceTotal = (plane: PlaneId) =>
    gridVolume && orientation ? getSliceCount(gridVolume, orientation.planes[plane].sliceAxis) : 1;
  const setSlice = (plane: PlaneId, index: number) => {
    if (onSliceChange) onSliceChange(plane, index);
    else setLocalSlices({ ...sliceIndex, [plane]: index });
  };

  // ── Camera frame: measured from this case's voxels ──
  const tumorCenter = useMemo(() => {
    if (!stats?.wtBox || !segVolume) return null;
    const corners = voxelBoxWorldCorners(segVolume, stats.wtBox);
    const c = new THREE.Vector3();
    for (const p of corners) c.add(new THREE.Vector3(...p));
    return c.divideScalar(8);
  }, [stats, segVolume]);

  const candidateFrame = useMemo<SceneFrame | null>(() => {
    if (brain && gridVolume) {
      return makeFrame("brain", voxelBoxWorldCorners(gridVolume, brain.tissueBox), tumorCenter);
    }
    if (segVolume && stats?.wtBox) {
      return makeFrame("tumor", voxelBoxWorldCorners(segVolume, stats.wtBox), tumorCenter);
    }
    return null;
  }, [brain, segVolume, gridVolume, stats, tumorCenter]);

  // Keep the frame stable across MRI-source switches (their tissue boxes differ
  // by a voxel or two); only upgrade from a tumor-only frame to the brain.
  const [frame, setFrame] = useState<SceneFrame | null>(null);
  useEffect(() => {
    if (!candidateFrame) {
      if (!gridVolume) setFrame(null);
      return;
    }
    setFrame((prev) => (!prev || (prev.kind === "tumor" && candidateFrame.kind === "brain") ? candidateFrame : prev));
  }, [candidateFrame, gridVolume]);

  const hasMeshes = meshes.some(Boolean);
  const meshError =
    error ??
    (!loading && segVolume && !hasMeshes ? "The segmentation contains no tumor voxels to render." : null);

  // Put all three slice planes through the whole-tumor voxel centroid.
  const centerSlicesOnTumor = useCallback(() => {
    const c = stats?.wtCentroid;
    if (!c || !orientation) return;
    const next = { ...sliceIndex };
    for (const plane of ["axial", "coronal", "sagittal"] as PlaneId[]) {
      next[plane] = Math.round(c[orientation.planes[plane].sliceAxis]);
    }
    if (onSliceChange) (Object.keys(next) as PlaneId[]).forEach((p) => onSliceChange(p, next[p]));
    else setLocalSlices(next);
  }, [stats, orientation, sliceIndex, onSliceChange]);

  const handleSelect = useCallback((slot: number) => {
    setIsolated((prev) => (prev === slot ? null : slot));
  }, []);

  const handleResetView = useCallback(() => {
    setIsolated(null);
    setHovered(null);
    setAutoRotate(false);
    setResetSignal((s) => s + 1);
  }, []);

  const evaluationAvailable =
    !!evaluation?.available && !!evaluation.ground_truth_available && !!evaluation.per_class?.length;
  const segSourceLabel =
    segmentationKind === "synthetic" ? "Synthetic (mock) output" : segVolume ? "Model prediction" : "None";
  const loadedCount = MODALITIES.filter((m) => volumes[m]).length;
  const fusedAvailable = MODALITIES.every((m) => volumes[m]);

  const brainStatusText =
    brainState.status === "waiting"
      ? `Loading ${source === "fused" ? "all four modalities" : SOURCE_LABEL[source]}…`
      : brainState.status === "preparing"
        ? `Preparing ${SOURCE_LABEL[source]} volume…`
        : brainState.status === "unavailable"
          ? `Brain hidden — ${brainState.reason}`
          : null;

  const showCanvas = !loading && frame !== null && (hasMeshes || brain !== null);

  return (
    <div className="v3d-root" role="dialog" aria-modal="true" aria-label="3D tumor viewer">
      <header className="v3d-header">
        <button type="button" onClick={onClose} className="v3d-back" aria-label="Close 3D viewer">
          <ArrowLeft className="h-4 w-4" />
          <span>Back to 2D slices</span>
        </button>
        <h2 className="v3d-title">3D Segmentation</h2>
        <div className="v3d-header-actions">
          <button
            type="button"
            className={`v3d-btn ${autoRotate ? "active" : ""}`}
            onClick={() => setAutoRotate((v) => !v)}
            aria-pressed={autoRotate}
            aria-label="Toggle auto-rotation"
          >
            {autoRotate ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
            <span>{autoRotate ? "Stop rotation" : "Auto-rotate"}</span>
          </button>
          <button type="button" className="v3d-btn" onClick={handleResetView} aria-label="Reset view">
            <RotateCcw className="h-3.5 w-3.5" />
            <span>Reset view</span>
          </button>
        </div>
      </header>

      <div className="v3d-body">
        {/* ── Left: case and MRI sources ── */}
        <aside className="v3d-left" aria-label="Case and MRI modalities">
          <div className="v3d-case">
            <div className="v3d-case-head">
              <span className="v3d-eyebrow">Case</span>
              <span className={`v3d-badge ${segmentationKind === "synthetic" ? "warn" : ""}`}>
                {segmentationKind === "synthetic" ? "Synthetic" : "Patient data"}
              </span>
            </div>
            {caseId && (
              <p className="v3d-case-id" title={caseId}>
                {caseId}
              </p>
            )}
            <p className="v3d-case-meta">
              {loadedCount}/4 MRI modalities loaded
              {gridVolume && (
                <>
                  <br />
                  {gridVolume.shape.join(" × ")} voxels · {gridVolume.spacing.map((s) => s.toFixed(2)).join(" × ")} mm
                  {orientation?.derivedFromAffine && <> · {orientation.axcodes.join("")}</>}
                </>
              )}
            </p>
          </div>
          <h3 className="v3d-section-title">MRI modalities</h3>
          <ModalityThumbnails
            volumes={volumes}
            failed={failed}
            active={source}
            axialIndex={gridVolume ? sliceIndex.axial : null}
            onSelect={setSource}
            fusedAvailable={fusedAvailable}
          />
        </aside>

        {/* ── Centre: 3D ── */}
        <main className="v3d-stage">
          {loading && (
            <div className="v3d-overlay">
              <Loader2 className="h-6 w-6 animate-spin" />
              <p>Loading segmentation…</p>
            </div>
          )}
          {!loading && !showCanvas && (
            <div className="v3d-overlay">
              {meshError ? (
                <>
                  <AlertTriangle className="h-7 w-7 text-amber-400" />
                  <p className="v3d-overlay-title">{meshError}</p>
                  <p>The 2D viewer remains available.</p>
                </>
              ) : (
                <>
                  <Loader2 className="h-6 w-6 animate-spin" />
                  <p>{brainStatusText ?? "Preparing 3D view…"}</p>
                </>
              )}
            </div>
          )}

          {showCanvas && (
            <Canvas
              frameloop={autoRotate ? "always" : "demand"}
              dpr={[1, 1.5]}
              camera={{ fov: 30, near: 1, far: 5000, position: [400, 0, 0] }}
              gl={{ antialias: true, toneMapping: THREE.NoToneMapping, alpha: false }}
              onCreated={({ gl }) => gl.setClearColor(new THREE.Color("#04060a"), 1)}
            >
              <Suspense fallback={null}>
                <SceneContent
                  frame={frame!}
                  grid={grid}
                  orientation={orientation!}
                  brain={brain}
                  labels={labels}
                  regions={regions}
                  meshes={meshes}
                  settings={settings}
                  isolated={isolated}
                  hovered={hovered}
                  onHover={setHovered}
                  onSelect={handleSelect}
                  sliceIndex={sliceIndex}
                  tumorBox={stats?.wtBox ?? null}
                  autoRotate={autoRotate}
                  resetSignal={resetSignal}
                />
              </Suspense>
            </Canvas>
          )}

          {/* Provenance: what every pixel on screen comes from. */}
          <div className="v3d-provenance" data-testid="provenance">
            <span>
              <b>Brain:</b> Patient MRI · {SOURCE_LABEL[source]}
            </span>
            <span>
              <b>Segmentation:</b> {segSourceLabel}
            </span>
            <span className="v3d-provenance-line">{sourceDescription(source)}</span>
          </div>

          {showCanvas && brainStatusText && <p className="v3d-status" role="status">{brainStatusText}</p>}
          {showCanvas && meshError && <p className="v3d-status warn" role="alert">{meshError}</p>}

          {hovered !== null && stats && regions[hovered] && (
            <div className="v3d-hover" role="status">
              <span className="v3d-dot" style={{ background: regions[hovered]!.color }} />
              <span>
                <strong>
                  {regions[hovered]!.name} ({regions[hovered]!.short})
                </strong>
                <small>
                  {formatCm3(stats.cm3Of(regions[hovered]!.labels))} ·{" "}
                  {isolated === hovered ? "click to show all" : "click to isolate"}
                </small>
              </span>
            </div>
          )}

          {stats && showCanvas && (
            <div className="v3d-stats" aria-label="Tumor volumes">
              {regions.map((region) => (
                <div key={region.id}>
                  <span>
                    {region.name} ({region.short})
                  </span>
                  <strong>{formatCm3(stats.cm3Of(region.labels))}</strong>
                </div>
              ))}
              <div>
                <span>
                  Dice{" "}
                  {evaluationAvailable &&
                    `(${evaluation!.per_class!.map((c) => c.class_name).join(" / ")})`}
                </span>
                <strong className={evaluationAvailable ? "" : "muted"}>
                  {evaluationAvailable
                    ? evaluation!.per_class!.map((c) => (c.dice ? c.dice.value.toFixed(2) : "—")).join(" / ")
                    : "Ground-truth comparison unavailable"}
                </strong>
              </div>
            </div>
          )}

          <p className="v3d-hint">Drag to rotate · Scroll to zoom · Right-drag to pan · Click a region to isolate</p>
        </main>

        {/* ── Right: controls ── */}
        <aside className="v3d-right" aria-label="3D display controls">
          <div className="v3d-tabs" role="tablist">
            {(["visualization", "measurements"] as const).map((t) => (
              <button
                key={t}
                type="button"
                role="tab"
                aria-selected={tab === t}
                className={tab === t ? "active" : ""}
                onClick={() => setTab(t)}
              >
                {t === "visualization" ? "Visualization" : "Measurements"}
              </button>
            ))}
          </div>

          {tab === "visualization" ? (
            <div className="v3d-panel">
              <section>
                <h3 className="v3d-section-title">Brain rendering</h3>
                <label className="v3d-field">
                  <span>MRI source</span>
                  <select
                    value={source}
                    onChange={(e) => setSource(e.target.value as BrainSource)}
                    aria-label="MRI source for brain rendering"
                  >
                    {ALL_MODALITY_LABELS.map((m) => (
                      <option key={m.key} value={m.key} disabled={!!failed[m.key as Modality]}>
                        {m.label} (patient MRI)
                      </option>
                    ))}
                    <option value="fused">Fused — T1 + T1ce + T2 + FLAIR</option>
                  </select>
                </label>
                <SwitchRow
                  label="Show brain"
                  checked={settings.showBrain}
                  onChange={(showBrain) => updateSettings({ showBrain })}
                />
                <label className="v3d-field">
                  <span>
                    Brain opacity <em>{settings.brainOpacity.toFixed(2)}</em>
                  </span>
                  <input
                    type="range"
                    min={0.05}
                    max={1}
                    step={0.01}
                    value={settings.brainOpacity}
                    disabled={!settings.showBrain}
                    onChange={(e) => updateSettings({ brainOpacity: Number(e.target.value) })}
                    aria-label="Brain opacity"
                  />
                </label>
                <label className="v3d-field">
                  <span>
                    Anatomical detail <em>{settings.brainDetail.toFixed(2)}</em>
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.01}
                    value={settings.brainDetail}
                    disabled={!settings.showBrain}
                    onChange={(e) => updateSettings({ brainDetail: Number(e.target.value) })}
                    aria-label="Anatomical detail"
                  />
                </label>
                <p className="v3d-note">
                  {brain
                    ? `${sourceDescription(source)} · ${brain.shape.join("×")} · ${brain.spacing
                        .map((v) => v.toFixed(1))
                        .join("/")} mm, full resolution`
                    : brainStatusText}
                </p>
              </section>

              <section>
                <div className="v3d-section-head">
                  <h3 className="v3d-section-title">Tumor segmentation</h3>
                  <div className="v3d-segmented" role="group" aria-label="Region definition">
                    {(Object.keys(REGION_SCHEMES) as RegionScheme[]).map((key) => (
                      <button
                        key={key}
                        type="button"
                        className={scheme === key ? "active" : ""}
                        aria-pressed={scheme === key}
                        title={REGION_SCHEMES[key].description}
                        onClick={() => {
                          setScheme(key);
                          setIsolated(null);
                        }}
                      >
                        {REGION_SCHEMES[key].label}
                      </button>
                    ))}
                  </div>
                </div>
                {regions.map((region, slot) => {
                  const present = !!meshes[slot];
                  const enabled = settings.regionEnabled[slot];
                  return (
                    <div key={region.id} className={`v3d-region ${present ? "" : "absent"}`}>
                      <div className="v3d-region-head">
                        <button
                          type="button"
                          className={`v3d-region-name ${isolated === slot ? "isolated" : ""}`}
                          aria-pressed={isolated === slot}
                          disabled={!present}
                          onClick={() => handleSelect(slot)}
                          onMouseEnter={() => setHovered(slot)}
                          onMouseLeave={() => setHovered(null)}
                          title={present ? (isolated === slot ? "Show all regions" : `Isolate ${region.name}`) : "Not present in this segmentation"}
                        >
                          <span className="v3d-dot" style={{ background: region.color }} />
                          {region.name} ({region.short})
                          {isolated === slot && <span className="v3d-chip">Isolated</span>}
                        </button>
                        <input
                          type="checkbox"
                          role="switch"
                          className="v3d-switch"
                          checked={enabled && present}
                          disabled={!present}
                          onChange={(e) => {
                            const next = [...settings.regionEnabled] as Slots<boolean>;
                            next[slot] = e.target.checked;
                            updateSettings({ regionEnabled: next });
                          }}
                          aria-label={`Show ${region.name}`}
                        />
                      </div>
                      <div className="v3d-region-slider">
                        <input
                          type="range"
                          min={0.05}
                          max={1}
                          step={0.01}
                          value={settings.regionOpacity[slot]}
                          disabled={!present || !enabled}
                          onChange={(e) => {
                            const next = [...settings.regionOpacity] as Slots<number>;
                            next[slot] = Number(e.target.value);
                            updateSettings({ regionOpacity: next });
                          }}
                          aria-label={`${region.name} opacity`}
                        />
                        <em>{present ? settings.regionOpacity[slot]!.toFixed(2) : "absent"}</em>
                      </div>
                    </div>
                  );
                })}
              </section>

              <section>
                <h3 className="v3d-section-title">View options</h3>
                <SwitchRow label="Orientation axes" checked={settings.showAxes} onChange={(showAxes) => updateSettings({ showAxes })} />
                <SwitchRow
                  label="Slice planes"
                  checked={settings.showSlicePlanes}
                  disabled={!brain}
                  onChange={(showSlicePlanes) => updateSettings({ showSlicePlanes })}
                />
                <SwitchRow
                  label="Tumor contour on slices"
                  checked={settings.showContour}
                  disabled={!settings.showSlicePlanes || !segVolume}
                  hint="Segmentation boundary drawn on the slice planes"
                  onChange={(showContour) => updateSettings({ showContour })}
                />
                <SwitchRow label="Crosshair" checked={settings.showCrosshair} onChange={(showCrosshair) => updateSettings({ showCrosshair })} />
                <SwitchRow
                  label="Tumor bounding box"
                  checked={settings.showBoundingBox}
                  disabled={!stats?.wtBox}
                  onChange={(showBoundingBox) => updateSettings({ showBoundingBox })}
                />
                {(settings.showSlicePlanes || settings.showCrosshair) && gridVolume && (
                  <div className="v3d-slices">
                    {stats?.wtCentroid && (
                      <button type="button" className="v3d-link" onClick={centerSlicesOnTumor}>
                        Center slices on tumor
                      </button>
                    )}
                    {(["axial", "coronal", "sagittal"] as PlaneId[]).map((plane) => (
                      <label key={plane} className="v3d-field compact">
                        <span>
                          {plane[0]!.toUpperCase() + plane.slice(1)}{" "}
                          <em>
                            {sliceIndex[plane] + 1}/{sliceTotal(plane)}
                          </em>
                        </span>
                        <input
                          type="range"
                          min={0}
                          max={sliceTotal(plane) - 1}
                          step={1}
                          value={sliceIndex[plane]}
                          onChange={(e) => setSlice(plane, Number(e.target.value))}
                          aria-label={`${plane} slice`}
                        />
                      </label>
                    ))}
                  </div>
                )}
              </section>

              <section>
                <h3 className="v3d-section-title">Presets</h3>
                <div className="v3d-presets">
                  {Object.entries(DISPLAY_PRESETS).map(([key, preset]) => (
                    <button
                      key={key}
                      type="button"
                      className={activePreset === key ? "active" : ""}
                      aria-pressed={activePreset === key}
                      onClick={() => {
                        setSettings(preset.settings);
                        setActivePreset(key);
                        setIsolated(null);
                        if (preset.settings.showSlicePlanes) centerSlicesOnTumor();
                      }}
                    >
                      {preset.label}
                    </button>
                  ))}
                </div>
              </section>
            </div>
          ) : (
            <div className="v3d-panel">
              {stats && segVolume ? (
                <>
                  <section>
                    <h3 className="v3d-section-title">Tumor volumes</h3>
                    <table className="v3d-table">
                      <thead>
                        <tr>
                          <th>Region</th>
                          <th>Labels</th>
                          <th>Voxels</th>
                          <th>Volume</th>
                        </tr>
                      </thead>
                      <tbody>
                        {[...REGION_SCHEMES.brats.regions, ...REGION_SCHEMES.labels.regions.slice(0, 2)].map((r) => (
                          <tr key={`${r.id}-${r.labels.join()}`}>
                            <td>
                              <span className="v3d-dot" style={{ background: r.color }} /> {r.short}
                            </td>
                            <td>{r.labels.join("+")}</td>
                            <td>{stats.voxelsOf(r.labels).toLocaleString()}</td>
                            <td>{formatCm3(stats.cm3Of(r.labels))}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    <p className="v3d-note">
                      volume = voxel count × {segVolume.spacing.map((s) => s.toFixed(2)).join(" × ")} mm (
                      {stats.voxelMm3.toFixed(3)} mm³ per voxel), counted on the unsmoothed segmentation.
                    </p>
                  </section>
                  {stats.extentMm && (
                    <section>
                      <h3 className="v3d-section-title">Whole-tumor extent</h3>
                      <p className="v3d-kv">
                        {stats.extentMm.map((v) => v.toFixed(1)).join(" × ")} mm
                        <small>
                          bounding box along voxel axes
                          {orientation?.derivedFromAffine && ` (${orientation.axcodes.join("/")})`}
                        </small>
                      </p>
                    </section>
                  )}
                  <section>
                    <h3 className="v3d-section-title">Agreement with ground truth</h3>
                    {evaluationAvailable ? (
                      <table className="v3d-table">
                        <thead>
                          <tr>
                            <th>Class</th>
                            <th>Dice</th>
                            <th>HD95</th>
                          </tr>
                        </thead>
                        <tbody>
                          {evaluation!.per_class!.map((c) => (
                            <tr key={c.label}>
                              <td>{c.class_name}</td>
                              <td>{c.dice ? c.dice.value.toFixed(3) : "—"}</td>
                              <td>
                                {c.hd95?.defined && c.hd95.value_mm !== null ? `${c.hd95.value_mm.toFixed(2)} mm` : "—"}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    ) : (
                      <p className="v3d-note">Ground-truth comparison unavailable for this case.</p>
                    )}
                  </section>
                </>
              ) : (
                <p className="v3d-note">No segmentation is loaded, so there is nothing to measure.</p>
              )}
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}

