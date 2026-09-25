import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";

import type { PlaneId } from "../../types/viewer";
import type { VoxelBox } from "../../lib/volumeRendering";
import type { DisplayOrientation } from "../../lib/sliceExtraction";
import { OCCLUDER_LAYER, toMatrix4 } from "./BrainVolume";

/**
 * Overlays drawn inside the voxel grid of the case: all coordinates below are
 * texture coordinates in [0,1]³ of the (shared) MRI/segmentation grid, placed
 * in the world by the same texture → world matrix as the brain volume, so
 * they register exactly with the volume and the tumor surfaces.
 */

const SLICE_VERT = /* glsl */ `
  varying vec3 vTex;
  void main() {
    vTex = position;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

/**
 * One MRI slice sampled straight from the brain's 3D texture (the patient's
 * windowed voxels, trilinear), with the segmentation boundary drawn from the
 * label texture (nearest, exact voxel boundaries). Background is discarded.
 */
const SLICE_FRAG = /* glsl */ `
  precision highp float;
  precision highp sampler3D;

  uniform sampler3D uVolume;
  uniform sampler3D uLabels;
  uniform float uHasVolume;
  uniform float uHasLabels;
  uniform float uContour;
  uniform vec3 uShape;
  uniform int uAxis;
  uniform ivec3 uMasks;   // label bit masks, outermost → innermost region
  uniform vec3 uColor0;
  uniform vec3 uColor1;
  uniform vec3 uColor2;

  varying vec3 vTex;

  int labelAt(ivec3 q) {
    q = clamp(q, ivec3(0), ivec3(uShape) - 1);
    return int(texelFetch(uLabels, q, 0).r * 255.0 + 0.5);
  }
  bool inMask(int label, int mask) {
    return label > 0 && ((mask >> label) & 1) == 1;
  }
  bool onBoundary(int c, int n1, int n2, int n3, int n4, int mask) {
    return mask != 0 && inMask(c, mask) &&
      (!inMask(n1, mask) || !inMask(n2, mask) || !inMask(n3, mask) || !inMask(n4, mask));
  }

  void main() {
    vec3 col = vec3(0.0);
    float a = 0.0;
    if (uHasVolume > 0.5) {
      float v = texture(uVolume, vTex).r;
      if (v >= 0.003) { col = vec3(v); a = 1.0; }
    }
    if (uContour > 0.5 && uHasLabels > 0.5) {
      ivec3 q = ivec3(floor(vTex * uShape));
      ivec3 e1 = uAxis == 0 ? ivec3(0, 1, 0) : ivec3(1, 0, 0);
      ivec3 e2 = uAxis == 2 ? ivec3(0, 1, 0) : ivec3(0, 0, 1);
      int c = labelAt(q);
      int n1 = labelAt(q + e1);
      int n2 = labelAt(q - e1);
      int n3 = labelAt(q + e2);
      int n4 = labelAt(q - e2);
      if (onBoundary(c, n1, n2, n3, n4, uMasks.z)) { col = uColor2; a = 1.0; }
      else if (onBoundary(c, n1, n2, n3, n4, uMasks.y)) { col = uColor1; a = 1.0; }
      else if (onBoundary(c, n1, n2, n3, n4, uMasks.x)) { col = uColor0; a = 1.0; }
    }
    if (a < 0.5) discard;
    gl_FragColor = vec4(col, 1.0);
  }
`;

function quadGeometry(axis: 0 | 1 | 2, coord: number): THREE.BufferGeometry {
  const corners: number[][] = [
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
  ];
  const [u, v] = ([0, 1, 2] as const).filter((a) => a !== axis) as [number, number];
  const positions = new Float32Array(12);
  corners.forEach(([cu, cv], i) => {
    positions[i * 3 + axis] = coord;
    positions[i * 3 + u] = cu!;
    positions[i * 3 + v] = cv!;
  });
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setIndex([0, 1, 2, 0, 2, 3]);
  return geo;
}

interface SlicePlaneProps {
  axis: 0 | 1 | 2;
  index: number;
  shape: [number, number, number];
  volumeTexture: THREE.Data3DTexture | null;
  labelTexture: THREE.Texture | null;
  contour: boolean;
  masks: [number, number, number];
  colors: [string, string, string];
}

function SlicePlane({ axis, index, shape, volumeTexture, labelTexture, contour, masks, colors }: SlicePlaneProps) {
  const meshRef = useRef<THREE.Mesh>(null);
  const coord = (Math.max(0, Math.min(index, shape[axis] - 1)) + 0.5) / shape[axis];
  const geometry = useMemo(() => quadGeometry(axis, coord), [axis, coord]);

  const material = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: SLICE_VERT,
        fragmentShader: SLICE_FRAG,
        side: THREE.DoubleSide,
        uniforms: {
          uVolume: { value: null },
          uLabels: { value: null },
          uHasVolume: { value: 0 },
          uHasLabels: { value: 0 },
          uContour: { value: 0 },
          uShape: { value: new THREE.Vector3() },
          uAxis: { value: 0 },
          uMasks: { value: [0, 0, 0] },
          uColor0: { value: new THREE.Color() },
          uColor1: { value: new THREE.Color() },
          uColor2: { value: new THREE.Color() },
        },
      }),
    [],
  );

  const u = material.uniforms;
  u.uVolume!.value = volumeTexture;
  u.uLabels!.value = labelTexture;
  u.uHasVolume!.value = volumeTexture ? 1 : 0;
  u.uHasLabels!.value = labelTexture ? 1 : 0;
  u.uContour!.value = contour ? 1 : 0;
  (u.uShape!.value as THREE.Vector3).set(...shape);
  u.uAxis!.value = axis;
  u.uMasks!.value = masks;
  (u.uColor0!.value as THREE.Color).set(colors[0]);
  (u.uColor1!.value as THREE.Color).set(colors[1]);
  (u.uColor2!.value as THREE.Color).set(colors[2]);

  useLayoutEffect(() => {
    meshRef.current?.layers.enable(OCCLUDER_LAYER);
  }, []);
  useEffect(() => () => geometry.dispose(), [geometry]);
  useEffect(() => () => material.dispose(), [material]);

  return <mesh ref={meshRef} geometry={geometry} material={material} renderOrder={5} raycast={() => null} />;
}

/** Colors of lines along the voxel axis aligned with R–L, A–P, S–I (as the axes gizmo). */
const AXIS_LINE_COLORS: Record<PlaneId, string> = {
  sagittal: "#ef4444",
  coronal: "#22c55e",
  axial: "#3b82f6",
};

function Lines({ positions, colors, opacity }: { positions: number[]; colors: number[]; opacity: number }) {
  const geometry = useMemo(() => {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    geo.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
    return geo;
  }, [positions, colors]);
  const material = useMemo(
    () => new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity, depthWrite: false }),
    [opacity],
  );
  useEffect(() => () => geometry.dispose(), [geometry]);
  useEffect(() => () => material.dispose(), [material]);
  return <lineSegments geometry={geometry} material={material} renderOrder={90} raycast={() => null} />;
}

export interface VolumeOverlaysProps {
  shape: [number, number, number];
  textureToWorld: Float64Array;
  orientation: DisplayOrientation;
  /** Voxel index of each plane's current slice (shared with the 2D viewer). */
  sliceIndex: Record<PlaneId, number>;
  showPlanes: boolean;
  showContour: boolean;
  showCrosshair: boolean;
  /** Box to outline, e.g. the whole-tumor voxel extent; null hides it. */
  boundingBox: VoxelBox | null;
  volumeTexture: THREE.Data3DTexture | null;
  labelTexture: THREE.Texture | null;
  regionMasks: [number, number, number];
  regionColors: [string, string, string];
}

export function VolumeOverlays({
  shape,
  textureToWorld,
  orientation,
  sliceIndex,
  showPlanes,
  showContour,
  showCrosshair,
  boundingBox,
  volumeTexture,
  labelTexture,
  regionMasks,
  regionColors,
}: VolumeOverlaysProps) {
  const groupRef = useRef<THREE.Group>(null);
  const matrix = useMemo(() => toMatrix4(textureToWorld), [textureToWorld]);

  useLayoutEffect(() => {
    const group = groupRef.current;
    if (!group) return;
    group.matrixAutoUpdate = false;
    group.matrix.copy(matrix);
    group.matrixWorldNeedsUpdate = true;
  }, [matrix]);

  const planes = (["axial", "coronal", "sagittal"] as const).map((plane) => ({
    plane,
    axis: orientation.planes[plane].sliceAxis,
    index: sliceIndex[plane],
  }));

  // Crosshair: three lines through the current slice intersection point.
  const crosshair = useMemo(() => {
    const point = [0, 0, 0];
    for (const { axis, index } of planes) point[axis] = (index + 0.5) / shape[axis];
    const positions: number[] = [];
    const colors: number[] = [];
    for (const { plane, axis } of planes) {
      const a = [...point];
      const b = [...point];
      a[axis] = 0;
      b[axis] = 1;
      positions.push(...a, ...b);
      const c = new THREE.Color(AXIS_LINE_COLORS[plane]);
      colors.push(c.r, c.g, c.b, c.r, c.g, c.b);
    }
    return { positions, colors };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shape, orientation, sliceIndex.axial, sliceIndex.coronal, sliceIndex.sagittal]);

  const box = useMemo(() => {
    if (!boundingBox) return null;
    const lo = boundingBox.min.map((v, i) => v / shape[i]!);
    const hi = boundingBox.max.map((v, i) => (v + 1) / shape[i]!);
    const corner = (c: number) => [c & 1 ? hi[0]! : lo[0]!, c & 2 ? hi[1]! : lo[1]!, c & 4 ? hi[2]! : lo[2]!];
    const edges = [
      [0, 1], [2, 3], [4, 5], [6, 7],
      [0, 2], [1, 3], [4, 6], [5, 7],
      [0, 4], [1, 5], [2, 6], [3, 7],
    ];
    const positions = edges.flatMap(([a, b]) => [...corner(a!), ...corner(b!)]);
    const colors = positions.map(() => 0.86);
    return { positions, colors };
  }, [boundingBox, shape]);

  return (
    <group ref={groupRef}>
      {showPlanes &&
        planes.map(({ plane, axis, index }) => (
          <SlicePlane
            key={plane}
            axis={axis}
            index={index}
            shape={shape}
            volumeTexture={volumeTexture}
            labelTexture={labelTexture}
            contour={showContour}
            masks={regionMasks}
            colors={regionColors}
          />
        ))}
      {showCrosshair && <Lines positions={crosshair.positions} colors={crosshair.colors} opacity={0.9} />}
      {box && <Lines positions={box.positions} colors={box.colors} opacity={0.75} />}
    </group>
  );
}
