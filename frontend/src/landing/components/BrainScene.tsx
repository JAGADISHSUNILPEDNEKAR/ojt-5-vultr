// @ts-nocheck — Integrated from landing page; uses looser TS settings (no noUncheckedIndexedAccess)
import { OrbitControls, useGLTF } from '@react-three/drei'
import { Canvas, useFrame, useThree, type ThreeEvent } from '@react-three/fiber'
import {
  Component, Suspense, useCallback, useEffect, useMemo, useRef, useState,
  type ErrorInfo, type MutableRefObject, type ReactNode,
} from 'react'
import * as THREE from 'three'
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib'

import { CONTRAST, type Contrast } from '../lib/contrast'
import { loadSections, type Plane } from './SectionViewer'

import {
  CASE, EXPLORER_STAGE, LAYERS, LESION_CENTRE, MODALITIES, STAGES, stageAtProgress,
  type AnchorId, type AnchorMap, type Stage, type TumorLayer,
} from '../lib/scene'

export type { TumorLayer }

const BRAIN_HI = '/models/brain-hi.glb'
const BRAIN_LO = '/models/brain-lo.glb'
const LESION = '/models/lesion.glb'

/* ------------------------------------------------------------------ shading */

/* One analytic three-direction rig shared by every surface in the scene: a
 * cool key from the upper right, a dim fill from the left and a faint counter
 * light. No light objects, so the cost is constant and the brain and the
 * segmentation always agree about where the light is. */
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
`

const SURFACE_VERT = /* glsl */ `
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
`

const CORTEX_FRAG = /* glsl */ `
  uniform vec3 uTissue;
  uniform vec3 uSulcus;
  uniform float uOpacity;
  uniform float uRim;
  uniform float uFacing;
  uniform float uGloss;
  uniform vec3 uLesion;
  uniform float uSection;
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
    
    alpha *= 1.0 - uSection * smoothstep(0.0, 0.28, vLocal.y - uSection * 1.6 + 0.8);
    if (alpha < 0.003) discard;
    
    gl_FragColor = vec4(lit, clamp(alpha, 0.0, 0.40));
  }
`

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
`

const LESION_FRAG = /* glsl */ `
  uniform vec3 uColor;
  uniform vec3 uMaskColor;
  uniform float uOpacity;
  uniform float uRim;
  uniform float uFacing;
  uniform float uGloss;
  uniform float uBands;
  uniform float uWire;
  uniform float uVoxel;
  uniform float uClassification;
  varying vec3 vNormal;
  varying vec3 vView;
  varying vec3 vLocal;
  ${LIGHT_RIG}
  void main() {
    float noise = sin(vLocal.x * 240.0) * sin(vLocal.y * 240.0) * sin(vLocal.z * 240.0);
    noise += sin(vLocal.x * 480.0) * sin(vLocal.y * 480.0) * sin(vLocal.z * 480.0) * 0.5;
    vec3 n = normalize(vNormal + vec3(sin(vLocal.y * 100.0), sin(vLocal.z * 100.0), sin(vLocal.x * 100.0)) * 0.15) * uFacing;
    vec3 v = normalize(vView);
    float fresnel = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 2.0);

    vec3 albedo = mix(uMaskColor, uColor, uClassification);
    albedo *= 1.0 - 0.25 * noise;
    
    float band = sin(vLocal.y * 210.0) * 0.5 + 0.5;
    albedo *= 1.0 - uBands * 0.12 * band;
    
    vec3 lit = rigLight(n, v, albedo, 0.75, uGloss);
    lit += uColor * 0.55 * fresnel;

    // Subtle internal luminance so tumor regions remain distinct and prominent inside translucent brain
    lit += uColor * 0.14 * uClassification;

    float scan = smoothstep(0.86, 1.0, sin(vLocal.y * 96.0) * 0.5 + 0.5);
    lit += uWire * scan * uColor * 0.8;

    // Before marching cubes resolves the mask, retain a fine voxel-grid read.
    // It is a material treatment on the same MRI-derived mesh, so geometry is
    // never regenerated while the visitor scrolls.
    vec3 cell = abs(fract(vLocal * 34.0 - 0.5) - 0.5);
    float voxelEdge = smoothstep(0.44, 0.5, max(max(cell.x, cell.y), cell.z));
    lit += uMaskColor * voxelEdge * uVoxel * 0.48;

    float alpha = uOpacity + fresnel * uRim * 0.30 + uWire * scan * 0.22;
    alpha *= mix(1.0, 0.72 + voxelEdge * 0.38, uVoxel);
    if (alpha < 0.004) discard;
    gl_FragColor = vec4(lit, clamp(alpha, 0.0, 1.0));
  }
`

function surfaceMaterial(kind: 'cortex' | 'lesion', uniforms: Record<string, THREE.IUniform>) {
  return new THREE.ShaderMaterial({
    vertexShader: kind === 'cortex' ? SURFACE_VERT : LESION_VERT,
    fragmentShader: kind === 'cortex' ? CORTEX_FRAG : LESION_FRAG,
    uniforms,
    transparent: true,
    depthWrite: false,
    blending: THREE.NormalBlending,
  })
}

/* ------------------------------------------------------------------ geometry */

/* gltfpack quantises positions and parks the dequantisation on a wrapper node,
 * so the raw geometry is in integer space until that transform is baked in.
 * Results are memoised against the cached glTF scene — `useGLTF` hands back the
 * same object on every mount, and this must not be applied twice. */
const prepared = new WeakMap<THREE.Object3D, Record<string, THREE.BufferGeometry>>()

function prepare(root: THREE.Object3D) {
  const cached = prepared.get(root)
  if (cached) return cached

  const out: Record<string, THREE.BufferGeometry> = {}
  root.updateMatrixWorld(true)
  root.traverse((child) => {
    const mesh = child as THREE.Mesh
    if (!mesh.isMesh || !mesh.geometry) return

    const posAttr = mesh.geometry.attributes.position
    if (!posAttr) return

    // Dequantize / unpack interleaved position to Float32
    const floatPos = new Float32Array(posAttr.count * 3)
    for (let i = 0; i < posAttr.count; i++) {
      floatPos[i * 3] = posAttr.getX(i)
      floatPos[i * 3 + 1] = posAttr.getY(i)
      floatPos[i * 3 + 2] = posAttr.getZ(i)
    }
    const geometry = new THREE.BufferGeometry()
    geometry.setAttribute('position', new THREE.BufferAttribute(floatPos, 3))
    if (mesh.geometry.index) {
      geometry.setIndex(mesh.geometry.index.clone())
    }

    const normAttr = mesh.geometry.attributes.normal
    if (normAttr) {
      const floatNorm = new Float32Array(normAttr.count * 3)
      for (let i = 0; i < normAttr.count; i++) {
        floatNorm[i * 3] = normAttr.getX(i)
        floatNorm[i * 3 + 1] = normAttr.getY(i)
        floatNorm[i * 3 + 2] = normAttr.getZ(i)
      }
      geometry.setAttribute('normal', new THREE.BufferAttribute(floatNorm, 3))
    }

    const colAttr = mesh.geometry.attributes.color
    if (colAttr) {
      const floatCol = new Float32Array(colAttr.count * 4)
      for (let i = 0; i < colAttr.count; i++) {
        floatCol[i * 4] = colAttr.getX(i)
        floatCol[i * 4 + 1] = colAttr.getY(i)
        floatCol[i * 4 + 2] = colAttr.getZ(i)
        floatCol[i * 4 + 3] = colAttr.getW !== undefined ? colAttr.getW(i) : 1
      }
      // Curvature baked into vertex color: R = fine curvature, G = sulcal depth, B = lobar depth
      geometry.setAttribute('aCurvature', new THREE.BufferAttribute(floatCol, 4))
    }

    // Apply wrapper node dequantization transform to unpacked float32 coordinates
    geometry.applyMatrix4(mesh.matrixWorld)
    if (!geometry.attributes.normal) {
      geometry.computeVertexNormals()
    }
    geometry.computeBoundingBox()
    geometry.computeBoundingSphere()

    // Traverse ancestors to locate semantic layer name (e.g. brain, core, edema, enhancing)
    let curr: THREE.Object3D | null = child
    const candidates: string[] = []
    while (curr) {
      if (curr.name && curr.name !== 'Scene') candidates.push(curr.name)
      curr = curr.parent
    }
    let name = ''
    for (const c of candidates) {
      if (['brain', 'core', 'edema', 'enhancing'].includes(c)) {
        name = c
        break
      }
    }
    if (!name) {
      for (const c of candidates) {
        if (!c.startsWith('mesh_')) {
          name = c
          break
        }
      }
    }
    out[name || candidates[0] || `mesh_${Object.keys(out).length}`] = geometry
  })

  prepared.set(root, out)
  return out
}

function useMeshes(quality: 'high' | 'low') {
  const brain = useGLTF(quality === 'high' ? BRAIN_HI : BRAIN_LO)
  const lesion = useGLTF(LESION)

  return useMemo(() => {
    const brainParts = prepare(brain.scene)
    const lesionParts = prepare(lesion.scene)
    const cortex = brainParts.brain ?? Object.values(brainParts)[0] ?? null
    const regions = {} as Record<TumorLayer, THREE.BufferGeometry>
    for (const layer of ['core', 'edema', 'enhancing'] as TumorLayer[]) {
      if (lesionParts[layer]) regions[layer] = lesionParts[layer]
    }
    return { cortex, regions }
  }, [brain, lesion])
}

/* ------------------------------------------------------------------ surfaces */

function CorticalSurface({ geometry, state }: { geometry: THREE.BufferGeometry; state: MutableRefObject<Live> }) {
  const uniforms = useMemo(() => ({
    uOpacity: { value: 0 },
    uTissue: { value: new THREE.Color('#c2bfc3') },
    uSulcus: { value: new THREE.Color('#544f53') },
    uRim: { value: 0.55 },
    uFacing: { value: 1 },
    uGloss: { value: 0.045 },
    uLesion: { value: new THREE.Vector3().fromArray(LESION_CENTRE) },
    uSection: { value: 0 },
  }), [])

  const backUniforms = useMemo(() => ({
    ...uniforms,
    uOpacity: { value: 0.15 },
    uRim: { value: 0.25 },
    uFacing: { value: -1 },
    uGloss: { value: 0.0 },
    uSection: { value: 0 },
  }), [uniforms])

  const front = useMemo(() => {
    const material = surfaceMaterial('cortex', uniforms)
    material.side = THREE.FrontSide
    material.depthWrite = false
    return material
  }, [uniforms])

  const back = useMemo(() => {
    const material = surfaceMaterial('cortex', backUniforms)
    material.side = THREE.BackSide
    material.depthWrite = false
    return material
  }, [backUniforms])

  useFrame(() => {
    const { cortex, section } = state.current
    uniforms.uOpacity.value = 1.0 * cortex
    uniforms.uRim.value = 0.50 * cortex
    uniforms.uSection.value = section
    backUniforms.uOpacity.value = 0.50 * cortex
    backUniforms.uRim.value = 0.25 * cortex
    backUniforms.uSection.value = section
  })

  return (
    <>
      <mesh geometry={geometry} material={back} renderOrder={10} />
      <mesh geometry={geometry} material={front} renderOrder={70} />
    </>
  )
}

const REGION_DEPTH: Record<TumorLayer, { back: number; front: number; opacity: number; rim: number }> = {
  edema: { back: 20, front: 60, opacity: 0.38, rim: 0.28 },
  enhancing: { back: 30, front: 50, opacity: 0.85, rim: 0.32 },
  core: { back: 40, front: 40, opacity: 0.96, rim: 0.18 },
}

function Region({
  layer, geometry, state, onHover,
}: {
  layer: TumorLayer
  geometry: THREE.BufferGeometry
  state: MutableRefObject<Live>
  onHover?: (layer: TumorLayer | null) => void
}) {
  const group = useRef<THREE.Group>(null)
  const config = REGION_DEPTH[layer]
  const centre = useMemo(() => new THREE.Vector3(...LESION_CENTRE), [])
  const offset = useMemo(() => {
    const direction = new THREE.Vector3(
      layer === 'core' ? -0.25 : layer === 'enhancing' ? 0.9 : 0.05,
      layer === 'core' ? -0.85 : layer === 'enhancing' ? 0.32 : 0.95,
      layer === 'core' ? 0.46 : layer === 'enhancing' ? -0.3 : 0.3,
    )
    return direction.normalize().multiplyScalar(layer === 'core' ? 0.03 : layer === 'enhancing' ? 0.075 : 0.125)
  }, [layer])

  const uniforms = useMemo(() => ({
    uColor: { value: new THREE.Color(LAYERS[layer].hex) },
    uMaskColor: { value: new THREE.Color('#88b7b2') },
    uOpacity: { value: config.opacity },
    uRim: { value: config.rim },
    uFacing: { value: 1 },
    uGloss: { value: layer === 'core' ? 0.05 : 0.03 },
    uBands: { value: 1 },
    uWire: { value: 0 },
    uVoxel: { value: 0 },
    uClassification: { value: 1 },
  }), [layer, config])

  const backUniforms = useMemo(() => ({
    ...uniforms,
    uOpacity: { value: config.opacity * 0.55 },
    uRim: { value: config.rim * 0.4 },
    uFacing: { value: -1 },
    uGloss: { value: 0 },
    uWire: { value: 0 },
    uVoxel: { value: 0 },
    uClassification: { value: 1 },
  }), [uniforms, config])

  const front = useMemo(() => {
    const material = surfaceMaterial('lesion', uniforms)
    material.side = THREE.FrontSide
    material.depthWrite = layer === 'core' || layer === 'enhancing'
    return material
  }, [uniforms, layer])

  const back = useMemo(() => {
    const material = surfaceMaterial('lesion', backUniforms)
    material.side = THREE.BackSide
    return material
  }, [backUniforms])

  useFrame((_, delta) => {
    const live = state.current
    const visible = live.layers[layer] ? 1 : 0
    live.regionFade[layer] = THREE.MathUtils.damp(live.regionFade[layer], visible, 7, delta)
    const fade = live.regionFade[layer] * live.lesion
    const emphasis = live.hovered === layer ? 1.25 : live.hovered ? 0.75 : 1
    const genericOpacity = layer === 'edema' ? 0.42 : layer === 'enhancing' ? 0.75 : 0.90
    const opacity = THREE.MathUtils.lerp(genericOpacity, config.opacity, live.classification)

    uniforms.uOpacity.value = opacity * fade * emphasis
    uniforms.uRim.value = config.rim * fade * emphasis
    uniforms.uWire.value = live.reconstruction * fade
    uniforms.uVoxel.value = live.voxel * fade
    uniforms.uClassification.value = live.classification
    backUniforms.uOpacity.value = opacity * 0.55 * fade
    backUniforms.uRim.value = config.rim * 0.4 * fade
    backUniforms.uWire.value = live.reconstruction * fade * 0.5
    backUniforms.uVoxel.value = live.voxel * fade
    backUniforms.uClassification.value = live.classification
    front.depthWrite = (layer === 'core' || layer === 'enhancing') && fade > 0.75

    if (group.current) {
      const push = live.separation
      group.current.position.set(offset.x * push, offset.y * push, offset.z * push)
      group.current.visible = fade > 0.004
    }
  })

  const enter = (event: ThreeEvent<PointerEvent>) => {
    event.stopPropagation()
    onHover?.(layer)
  }

  return (
    <group ref={group}>
      <mesh geometry={geometry} material={back} renderOrder={config.back} />
      <mesh
        geometry={geometry}
        material={front}
        renderOrder={config.front}
        onPointerOver={onHover ? enter : undefined}
        onPointerOut={onHover ? () => onHover(null) : undefined}
      />
      <primitive object={centre} visible={false} />
    </group>
  )
}

/* ------------------------------------------------- multimodal acquisition */

const PLANE_VERT = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`

/* Each modality is the same coronal section through the lesion centroid,
 * drawn with that sequence's schematic grey-level treatment. The modality tint
 * only ever touches the frame, never the tissue. */
const SLICE_FRAG = /* glsl */ `
  uniform sampler2D uMap;
  uniform vec3 uColor;
  uniform float uOpacity;
  uniform float uFrame;
  varying vec2 vUv;
  void main() {
    vec2 d = abs(vUv - 0.5) * 2.0;
    float edge = (1.0 - smoothstep(0.86, 1.0, d.x)) * (1.0 - smoothstep(0.86, 1.0, d.y));
    vec4 tex = texture2D(uMap, vUv);
    float frame = step(0.988, max(d.x, d.y));
    float corner = step(0.9, d.x) * step(0.9, d.y);
    float lines = smoothstep(0.96, 1.0, sin(vUv.y * 420.0) * 0.5 + 0.5) * 0.05;
    vec3 color = tex.rgb * 0.86 * (1.0 + lines);
    float a = tex.a * edge * uOpacity;
    color = mix(color, uColor, frame * uFrame);
    a = max(a, frame * uOpacity * uFrame * (0.28 + 0.6 * corner));
    if (a < 0.003) discard;
    gl_FragColor = vec4(color, a);
  }
`

type SliceSet = { textures: THREE.CanvasTexture[]; width: number; height: number }

function drawSlice(plane: Plane, tone: Contrast, pixels: number) {
  const [, , w, h] = plane.viewBox
  const canvas = document.createElement('canvas')
  canvas.width = pixels
  canvas.height = Math.round(pixels * (h / w))
  const ctx = canvas.getContext('2d')
  const texture = new THREE.CanvasTexture(canvas)
  if (!ctx) return texture
  const scale = pixels / w
  ctx.scale(scale, scale)
  const brain = new Path2D(plane.brain.join(' '))
  const soft = `blur(${(1.1 * scale).toFixed(2)}px)`

  ctx.filter = soft
  ctx.fillStyle = tone.fluid
  ctx.strokeStyle = tone.fluid
  ctx.lineWidth = 3
  ctx.lineJoin = 'round'
  ctx.stroke(brain)
  ctx.fill(brain)
  ctx.filter = 'none'
  ctx.fillStyle = tone.tissue
  ctx.fill(brain, 'evenodd')

  ctx.save()
  ctx.clip(brain, 'evenodd')
  ctx.filter = soft
  for (const layer of ['edema', 'enhancing', 'core'] as TumorLayer[]) {
    if (!plane[layer]?.length) continue
    ctx.fillStyle = tone.lesion[layer]
    ctx.fill(new Path2D(plane[layer].join(' ')), 'evenodd')
  }
  ctx.restore()
  ctx.filter = 'none'
  ctx.strokeStyle = tone.outline
  ctx.lineWidth = 0.35
  ctx.stroke(brain)

  texture.anisotropy = 4
  texture.needsUpdate = true
  return texture
}

function useSliceSet(quality: 'high' | 'low') {
  const [set, setSet] = useState<SliceSet | null>(null)
  useEffect(() => {
    let alive = true
    loadSections().then((planes) => {
      const coronal = planes.find((plane) => plane.id === 'CORONAL')
      if (!alive || !coronal) return
      const pixels = quality === 'high' ? 420 : 280
      const [, , w, h] = coronal.viewBox
      setSet({
        textures: MODALITIES.map((modality) => drawSlice(coronal, CONTRAST[modality.id], pixels)),
        width: w / CASE.mmPerUnit,
        height: h / CASE.mmPerUnit,
      })
    })
    return () => { alive = false }
  }, [quality])
  useEffect(() => () => set?.textures.forEach((texture) => texture.dispose()), [set])
  return set
}

const FAN_STEP = new THREE.Vector3(0.1, -0.02, 0.36)

function ModalityPlanes({ state, quality }: { state: MutableRefObject<Live>; quality: 'high' | 'low' }) {
  const slices = useSliceSet(quality)
  const meshes = useRef<(THREE.Mesh | null)[]>([])
  const materials = useMemo(() => MODALITIES.map((modality) => new THREE.ShaderMaterial({
    vertexShader: PLANE_VERT,
    fragmentShader: SLICE_FRAG,
    uniforms: {
      uMap: { value: null },
      uColor: { value: new THREE.Color(modality.hex) },
      uOpacity: { value: 0 },
      uFrame: { value: 1 },
    },
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  })), [])

  useEffect(() => {
    materials.forEach((material, index) => {
      material.uniforms.uMap.value = slices?.textures[index] ?? null
    })
  }, [materials, slices])

  useEffect(() => {
    if (!slices) return
    const corner = new THREE.Vector3(-slices.width / 2, slices.height / 2, 0)
    MODALITIES.forEach((modality, index) => {
      const mesh = meshes.current[index]
      if (mesh) state.current.anchors[`mod-${modality.id}`] = { object: mesh, point: corner, weight: 0 }
    })
    return () => {
      MODALITIES.forEach((modality) => { delete state.current.anchors[`mod-${modality.id}`] })
    }
  }, [slices, state])

  useFrame(() => {
    const live = state.current
    const spread = THREE.MathUtils.clamp(live.spread, 0, 1)
    materials.forEach((material, index) => {
      const carrying = THREE.MathUtils.clamp(live.planes - index, 0, 1)
      // Once co-registered, T1 carries the image and the others only add frame.
      const share = index === 0 ? 1 : 0.2 + 0.8 * spread
      // Slices are drawn over the cortex, so they recede while it is present.
      const context = 1 - 0.52 * THREE.MathUtils.clamp(live.cortex, 0, 1)
      const opacity = 0.92 * live.planeFade * carrying * share * context
      material.uniforms.uOpacity.value = opacity
      material.uniforms.uFrame.value = 0.35 + 0.65 * spread

      const mesh = meshes.current[index]
      if (!mesh) return
      const fan = (index - 1.5) * spread
      mesh.position.set(FAN_STEP.x * fan, FAN_STEP.y * fan, LESION_CENTRE[2] + FAN_STEP.z * fan)
      mesh.rotation.y = -0.32 * spread
      // Fanned out they read as four input cards; converged they sit at true
      // anatomical scale on the coronal plane through the lesion.
      mesh.scale.setScalar(1 - 0.4 * spread)
      mesh.visible = opacity > 0.004 && slices !== null

      const anchor = live.anchors[`mod-${MODALITIES[index].id}`]
      if (anchor) anchor.weight = spread * carrying * live.planeFade
    })
  })

  if (!slices) return null

  return (
    <group>
      {MODALITIES.map((modality, index) => (
        <mesh
          key={modality.id}
          ref={(node) => { meshes.current[index] = node }}
          material={materials[index]}
          renderOrder={75 + index}
        >
          <planeGeometry args={[slices.width, slices.height]} />
        </mesh>
      ))}
    </group>
  )
}

/* ------------------------------------------------------------ 3D U-Net */

type Block = { x: number; y: number; size: number; depth: number; color: string; kind: 'feature' | 'input' | 'output' }

/* A stylised encoder–decoder: feature maps shrink spatially and deepen in
 * channels on the way down, mirror on the way up, and each level is bridged by
 * a skip connection. Four modality channels in, sub-region logits out. */
const UNET = (() => {
  const levels = [
    { size: 0.3, depth: 0.035 },
    { size: 0.23, depth: 0.055 },
    { size: 0.17, depth: 0.08 },
    { size: 0.12, depth: 0.11 },
  ]
  const bottleneck = { size: 0.09, depth: 0.15 }
  const levelY = (index: number) => 0.46 - index * 0.27
  const blocks: Block[] = []
  const path: THREE.Vector3[] = []
  const skips: [THREE.Vector3, THREE.Vector3][] = []
  const feature = '#7e9ea2'

  MODALITIES.forEach((modality, index) => {
    blocks.push({ x: -1.24 + index * 0.024, y: levelY(0), size: 0.3, depth: 0.01, color: modality.hex, kind: 'input' })
  })
  path.push(new THREE.Vector3(-1.2, levelY(0), 0))

  const encoderRight: number[] = []
  levels.forEach((level, index) => {
    const x0 = -0.98 + index * 0.2
    const x1 = x0 + level.depth + 0.03
    blocks.push({ x: x0, y: levelY(index), ...level, color: feature, kind: 'feature' })
    blocks.push({ x: x1, y: levelY(index), ...level, color: feature, kind: 'feature' })
    path.push(new THREE.Vector3(x0, levelY(index), 0), new THREE.Vector3(x1, levelY(index), 0))
    encoderRight.push(x1)
  })

  const yb = levelY(4)
  const bx = bottleneck.depth / 2 + 0.018
  blocks.push({ x: -bx, y: yb, ...bottleneck, color: feature, kind: 'feature' })
  blocks.push({ x: bx, y: yb, ...bottleneck, color: feature, kind: 'feature' })
  path.push(new THREE.Vector3(-bx, yb, 0), new THREE.Vector3(bx, yb, 0))

  for (let index = levels.length - 1; index >= 0; index -= 1) {
    const level = levels[index]
    const x1 = 0.98 - index * 0.2
    const x0 = x1 - level.depth - 0.03
    blocks.push({ x: x0, y: levelY(index), ...level, color: feature, kind: 'feature' })
    blocks.push({ x: x1, y: levelY(index), ...level, color: feature, kind: 'feature' })
    path.push(new THREE.Vector3(x0, levelY(index), 0), new THREE.Vector3(x1, levelY(index), 0))
    const top = levelY(index) + level.size / 2 + 0.05
    skips.push([new THREE.Vector3(encoderRight[index], top, 0), new THREE.Vector3(x0, top, 0)])
  }

  ;(['edema', 'enhancing', 'core'] as TumorLayer[]).forEach((layer, index) => {
    blocks.push({ x: 1.2 + index * 0.024, y: levelY(0), size: 0.3, depth: 0.012, color: LAYERS[layer].hex, kind: 'output' })
  })
  path.push(new THREE.Vector3(1.2, levelY(0), 0))

  const lengths = [0]
  for (let i = 1; i < path.length; i += 1) lengths.push(lengths[i - 1] + path[i].distanceTo(path[i - 1]))

  return {
    blocks, path, lengths, skips,
    anchors: {
      network: new THREE.Vector3(-0.78, levelY(1) + 0.16, 0),
      in: new THREE.Vector3(-1.21, levelY(0) + 0.2, 0),
      mid: new THREE.Vector3(0, yb - 0.1, 0),
      out: new THREE.Vector3(1.22, levelY(0) + 0.2, 0),
    },
  }
})()

function UNetFigure({ state, reduced }: { state: MutableRefObject<Live>; reduced: boolean }) {
  const group = useRef<THREE.Group>(null)
  const fills = useRef<THREE.InstancedMesh>(null)
  const pulse = useRef<THREE.Group>(null)
  const camera = useThree((s) => s.camera)
  const scratch = useMemo(() => ({ v: new THREE.Vector3(), m: new THREE.Matrix4(), c: new THREE.Color() }), [])

  const baseColors = useMemo(() => UNET.blocks.map((block) => new THREE.Color(block.color)), [])
  const highlight = useMemo(() => new THREE.Color('#e4f1ec'), [])

  const edges = useMemo(() => {
    const unit = new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1))
    const source = unit.attributes.position
    const out = new Float32Array(UNET.blocks.length * source.count * 3)
    const v = new THREE.Vector3()
    UNET.blocks.forEach((block, b) => {
      for (let i = 0; i < source.count; i += 1) {
        v.fromBufferAttribute(source, i).multiply(new THREE.Vector3(block.depth, block.size, block.size))
        v.x += block.x
        v.y += block.y
        out.set([v.x, v.y, v.z], (b * source.count + i) * 3)
      }
    })
    unit.dispose()
    const geometry = new THREE.BufferGeometry()
    geometry.setAttribute('position', new THREE.BufferAttribute(out, 3))
    return geometry
  }, [])

  const flow = useMemo(() => {
    const points: number[] = []
    for (let i = 1; i < UNET.path.length; i += 1) {
      points.push(...UNET.path[i - 1].toArray(), ...UNET.path[i].toArray())
    }
    const geometry = new THREE.BufferGeometry()
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(points, 3))
    return geometry
  }, [])

  const skipLines = useMemo(() => {
    const points: number[] = []
    UNET.skips.forEach(([from, to]) => {
      const lift = new THREE.Vector3(0, -0.035, 0)
      points.push(...from.clone().add(lift).toArray(), ...from.toArray())
      points.push(...from.toArray(), ...to.toArray())
      points.push(...to.toArray(), ...to.clone().add(lift).toArray())
    })
    const geometry = new THREE.BufferGeometry()
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(points, 3))
    return geometry
  }, [])

  const materials = useMemo(() => ({
    fill: new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, opacity: 0 }),
    edge: new THREE.LineBasicMaterial({ color: '#a7c2c4', transparent: true, depthWrite: false, opacity: 0 }),
    flow: new THREE.LineBasicMaterial({ color: '#6f8c8f', transparent: true, depthWrite: false, opacity: 0 }),
    skip: new THREE.LineDashedMaterial({ color: '#8fb1b0', transparent: true, depthWrite: false, opacity: 0, dashSize: 0.022, gapSize: 0.018 }),
    pulse: new THREE.MeshBasicMaterial({ color: '#eef7f3', transparent: true, depthWrite: false, opacity: 0, blending: THREE.AdditiveBlending }),
  }), [])

  useEffect(() => {
    const mesh = fills.current
    if (!mesh) return
    UNET.blocks.forEach((block, index) => {
      scratch.m.makeScale(block.depth, block.size, block.size).setPosition(block.x, block.y, 0)
      mesh.setMatrixAt(index, scratch.m)
      mesh.setColorAt(index, baseColors[index])
    })
    mesh.instanceMatrix.needsUpdate = true
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true
  }, [baseColors, scratch])

  useEffect(() => {
    const node = group.current
    if (!node) return
    const live = state.current.anchors
    live.network = { object: node, point: UNET.anchors.network, weight: 0 }
    live['net-in'] = { object: node, point: UNET.anchors.in, weight: 0 }
    live['net-mid'] = { object: node, point: UNET.anchors.mid, weight: 0 }
    live['net-out'] = { object: node, point: UNET.anchors.out, weight: 0 }
    return () => {
      delete live.network
      delete live['net-in']
      delete live['net-mid']
      delete live['net-out']
    }
  }, [state])

  useFrame(({ clock }, delta) => {
    const node = group.current
    const live = state.current
    const amount = live.network
    if (!node) return
    node.visible = amount > 0.004
    for (const id of ['network', 'net-in', 'net-mid', 'net-out'] as const) {
      const anchor = live.anchors[id]
      if (anchor) anchor.weight = amount
    }
    if (!node.visible) return

    // Face the viewer (yaw only) so the U reads from any orbit angle.
    if (node.parent) {
      scratch.v.copy(camera.position)
      node.parent.worldToLocal(scratch.v)
      const yaw = Math.atan2(scratch.v.x, scratch.v.z)
      let diff = yaw - node.rotation.y
      diff = Math.atan2(Math.sin(diff), Math.cos(diff))
      node.rotation.y += diff * (1 - Math.exp(-6 * delta))
    }
    node.scale.setScalar(0.7 * (0.94 + 0.06 * amount))

    materials.fill.opacity = 0.2 * amount
    materials.edge.opacity = 0.62 * amount
    materials.flow.opacity = 0.42 * amount
    materials.skip.opacity = 0.5 * amount
    materials.pulse.opacity = reduced ? 0 : 0.95 * amount

    const mesh = fills.current
    const dot = pulse.current
    if (reduced || !mesh || !dot) return
    const total = UNET.lengths[UNET.lengths.length - 1]
    const travelled = ((clock.elapsedTime / 4.2) % 1) * total
    let segment = 1
    while (segment < UNET.lengths.length - 1 && UNET.lengths[segment] < travelled) segment += 1
    const span = UNET.lengths[segment] - UNET.lengths[segment - 1]
    const t = span > 0 ? (travelled - UNET.lengths[segment - 1]) / span : 0
    dot.position.lerpVectors(UNET.path[segment - 1], UNET.path[segment], t)

    UNET.blocks.forEach((block, index) => {
      const distance = Math.hypot(block.x - dot.position.x, block.y - dot.position.y)
      const glow = block.kind === 'feature' ? THREE.MathUtils.clamp(1 - distance / 0.2, 0, 1) : 0
      scratch.c.copy(baseColors[index]).lerp(highlight, glow * 0.7)
      mesh.setColorAt(index, scratch.c)
    })
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true
  })

  return (
    <group ref={group} position={[0, 0.06, 0]} visible={false}>
      <instancedMesh ref={fills} args={[undefined, undefined, UNET.blocks.length]} material={materials.fill} renderOrder={4}>
        <boxGeometry args={[1, 1, 1]} />
      </instancedMesh>
      <lineSegments geometry={edges} material={materials.edge} renderOrder={5} />
      <lineSegments geometry={flow} material={materials.flow} renderOrder={5} />
      <lineSegments
        geometry={skipLines}
        material={materials.skip}
        renderOrder={5}
        onUpdate={(self) => self.computeLineDistances()}
      />
      <group ref={pulse}>
        <mesh material={materials.pulse} renderOrder={6}>
          <sphereGeometry args={[0.016, 12, 12]} />
        </mesh>
      </group>
    </group>
  )
}

/* ------------------------------------------------------- reference layer */

/* Deliberately quiet: roughly half the density and half the brightness of a
 * default grid helper, faded radially so it frames the anatomy instead of
 * competing with it. */
const GRID_FRAG = /* glsl */ `
  uniform float uOpacity;
  varying vec2 vUv;
  float line(vec2 p, float cell, float weight) {
    vec2 g = abs(fract(p / cell - 0.5) - 0.5) / fwidth(p / cell);
    return 1.0 - min(min(g.x, g.y) / weight, 1.0);
  }
  void main() {
    vec2 p = (vUv - 0.5) * 9.0;
    float minor = line(p, 0.62, 1.1) * 0.055;
    float major = line(p, 2.48, 1.3) * 0.10;
    float radial = 1.0 - smoothstep(0.24, 0.5, length(vUv - 0.5));
    float a = (minor + major) * radial * uOpacity;
    if (a < 0.002) discard;
    gl_FragColor = vec4(vec3(0.596, 0.694, 0.741), a);
  }
`

function ReferenceGrid({ state }: { state: MutableRefObject<Live> }) {
  const material = useMemo(() => new THREE.ShaderMaterial({
    vertexShader: PLANE_VERT,
    fragmentShader: GRID_FRAG,
    uniforms: { uOpacity: { value: 1 } },
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  }), [])

  useFrame((_, delta) => {
    material.uniforms.uOpacity.value = THREE.MathUtils.damp(
      material.uniforms.uOpacity.value, state.current.grid, 4, delta,
    )
  })

  return (
    <mesh
      material={material}
      rotation={[-Math.PI / 2, 0, 0]}
      position={[0, -1.16, 0]}
      renderOrder={-1}
    >
      <planeGeometry args={[9, 9]} />
    </mesh>
  )
}

const SECTION_FRAG = /* glsl */ `
  uniform float uOpacity;
  varying vec2 vUv;
  void main() {
    vec2 d = abs(vUv - 0.5) * 2.0;
    float edge = (1.0 - smoothstep(0.6, 1.0, d.x)) * (1.0 - smoothstep(0.6, 1.0, d.y));
    float frame = step(0.988, max(d.x, d.y));
    float a = uOpacity * (edge * 0.10 + frame * edge * 0.85);
    if (a < 0.003) discard;
    gl_FragColor = vec4(vec3(0.678, 0.804, 0.808), a);
  }
`

function InspectionPlane({ state }: { state: MutableRefObject<Live> }) {
  const mesh = useRef<THREE.Mesh>(null)
  const material = useMemo(() => new THREE.ShaderMaterial({
    vertexShader: PLANE_VERT,
    fragmentShader: SECTION_FRAG,
    uniforms: { uOpacity: { value: 0 } },
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  }), [])

  useFrame(({ clock }) => {
    const amount = state.current.section
    material.uniforms.uOpacity.value = amount
    if (mesh.current) {
      mesh.current.position.y = Math.sin(clock.elapsedTime * 0.42) * 0.62 * amount
      mesh.current.visible = amount > 0.01
    }
  })

  return (
    <mesh ref={mesh} material={material} rotation={[-Math.PI / 2, 0, 0]} renderOrder={5}>
      <planeGeometry args={[2.3, 2.3]} />
    </mesh>
  )
}

/* ------------------------------------------------------- annotation anchors */

const ANCHOR_POINTS: [AnchorId, THREE.Vector3][] = [
  ['cortex', new THREE.Vector3(0.34, 0.86, 0.30)],
  ['lesion', new THREE.Vector3(LESION_CENTRE[0], LESION_CENTRE[1], LESION_CENTRE[2])],
  ['modalities', new THREE.Vector3(-0.02, -0.10, -0.62)],
  ['surface', new THREE.Vector3(0.16, -0.62, -0.72)],
  ['L', new THREE.Vector3(0.99, 0.02, -0.05)],
  ['R', new THREE.Vector3(-0.99, 0.02, -0.05)],
  ['A', new THREE.Vector3(0, -0.08, 1.0)],
  ['P', new THREE.Vector3(0, 0.06, -1.0)],
  ['S', new THREE.Vector3(0, 1.0, -0.06)],
]

function Anchors({
  group, state, onProject,
}: {
  group: MutableRefObject<THREE.Group | null>
  state: MutableRefObject<Live>
  onProject: (anchors: AnchorMap) => void
}) {
  const camera = useThree((s) => s.camera)
  const scratch = useMemo(() => new THREE.Vector3(), [])
  const out = useMemo<AnchorMap>(() => ({}), [])

  const write = (id: AnchorId, weight?: number) => {
    scratch.project(camera)
    out[id] = {
      x: (scratch.x * 0.5 + 0.5) * 100,
      y: (-scratch.y * 0.5 + 0.5) * 100,
      depth: scratch.z,
      weight,
    }
  }

  useFrame(() => {
    if (!group.current) return
    group.current.updateWorldMatrix(true, false)
    for (const [id, point] of ANCHOR_POINTS) {
      scratch.copy(point)
      group.current.localToWorld(scratch)
      write(id)
    }
    const dynamic = state.current.anchors
    for (const id of Object.keys(dynamic) as AnchorId[]) {
      const anchor = dynamic[id]
      if (!anchor) continue
      anchor.object.updateWorldMatrix(true, false)
      scratch.copy(anchor.point)
      anchor.object.localToWorld(scratch)
      write(id, anchor.weight)
    }
    onProject(out)
  })

  return null
}

/* ------------------------------------------------------------------ assembly */

type DynamicAnchor = { object: THREE.Object3D; point: THREE.Vector3; weight: number }

type Live = {
  layers: Record<TumorLayer, boolean>
  regionFade: Record<TumorLayer, number>
  hovered: TumorLayer | null
  cortex: number
  lesion: number
  classification: number
  separation: number
  voxel: number
  reconstruction: number
  section: number
  spread: number
  planes: number
  planeFade: number
  network: number
  grid: number
  parallax: boolean
  anchors: Partial<Record<AnchorId, DynamicAnchor>>
}

function Assembly({
  state, target, quality, onHover, onProject, compact, reduced,
}: {
  state: MutableRefObject<Live>
  target: MutableRefObject<Stage>
  quality: 'high' | 'low'
  onHover?: (layer: TumorLayer | null) => void
  onProject?: (anchors: AnchorMap) => void
  compact: boolean
  reduced: boolean
}) {
  const group = useRef<THREE.Group>(null)
  const { cortex, regions } = useMeshes(quality)

  useFrame(({ pointer }, delta) => {
    const live = state.current
    const goal = target.current
    const rate = reduced ? 9 : 2.6
    live.cortex = THREE.MathUtils.damp(live.cortex, goal.cortex, rate, delta)
    live.lesion = THREE.MathUtils.damp(live.lesion, goal.lesion, rate, delta)
    live.classification = THREE.MathUtils.damp(live.classification, goal.classification, rate, delta)
    live.separation = THREE.MathUtils.damp(live.separation, goal.separation, rate, delta)
    live.voxel = THREE.MathUtils.damp(live.voxel, goal.voxel, rate, delta)
    live.reconstruction = THREE.MathUtils.damp(live.reconstruction, goal.reconstruction, rate, delta)
    live.section = THREE.MathUtils.damp(live.section, goal.section, rate, delta)
    live.spread = THREE.MathUtils.damp(live.spread, goal.spread, rate, delta)
    live.planes = THREE.MathUtils.damp(live.planes, goal.planes, rate, delta)
    live.planeFade = THREE.MathUtils.damp(live.planeFade, goal.planes > 0 ? 1 : 0, rate, delta)
    live.network = THREE.MathUtils.damp(live.network, goal.network, rate, delta)

    if (!group.current) return
    // Parallax only — orbiting stays with the pointer drag, so the resting
    // scene drifts rather than spins.
    const sway = live.parallax && !reduced ? 1 : 0
    group.current.rotation.x = THREE.MathUtils.damp(
      group.current.rotation.x, pointer.y * 0.055 * sway, 2.2, delta,
    )
    group.current.rotation.y = THREE.MathUtils.damp(
      group.current.rotation.y, -pointer.x * 0.075 * sway, 2.2, delta,
    )
  })

  return (
    <group ref={group} scale={compact ? EXPLORER_SCALE : HERO_SCALE}>
      {cortex && <CorticalSurface geometry={cortex} state={state} />}
      {(['edema', 'enhancing', 'core'] as TumorLayer[]).map((layer) => (
        regions[layer]
          ? <Region key={layer} layer={layer} geometry={regions[layer]} state={state} onHover={onHover} />
          : null
      ))}
      {!compact && <ModalityPlanes state={state} quality={quality} />}
      {!compact && <UNetFigure state={state} reduced={reduced} />}
      <InspectionPlane state={state} />
      {onProject && <Anchors group={group} state={state} onProject={onProject} />}
    </group>
  )
}

/* ------------------------------------------------------------------ camera */

const HERO_SCALE = 1.16
const EXPLORER_SCALE = 1.50

export type SceneHandle = {
  reset: () => void
  zoom: (delta: number) => void
}

function Rig({
  handle, autoRotate, compact, coarse, onInteract, onWheelHint,
}: {
  handle?: MutableRefObject<SceneHandle | null>
  autoRotate: boolean
  compact: boolean
  coarse: boolean
  onInteract?: (active: boolean) => void
  onWheelHint?: () => void
}) {
  const controls = useRef<OrbitControlsImpl | null>(null)
  const camera = useThree((s) => s.camera)
  const gl = useThree((s) => s.gl)
  const size = useThree((s) => s.size)
  // OrbitControls attaches to the element R3F routes events through (the
  // canvas wrapper), and touch-action there wins over anything on the canvas.
  const connected = useThree((s) => s.events.connected) as HTMLElement | undefined

  // Portrait viewports see far less horizontally at the same vertical FOV, so
  // the camera backs off instead of cropping the anatomy.
  const aspect = size.width / Math.max(1, size.height)
  const fit = aspect < 1.15 ? THREE.MathUtils.clamp(1.15 / aspect, 1, 1.9) : 1

  const frame = useMemo(() => {
    const focus = compact
      ? new THREE.Vector3(
          LESION_CENTRE[0] * 0.35,
          LESION_CENTRE[1] * 0.25,
          LESION_CENTRE[2] * 0.35,
        ).multiplyScalar(EXPLORER_SCALE)
      : new THREE.Vector3()
    const direction = compact
      ? new THREE.Vector3(-0.68, 0.30, 0.67).normalize().multiplyScalar(2.15 * fit)
      : new THREE.Vector3(-2.62, 1.30, 2.86).multiplyScalar(fit)
    return {
      focus,
      home: focus.clone().add(direction),
      min: (compact ? 1.15 : 2.35) * Math.min(fit, 1.3),
      max: (compact ? 4.2 : 6.2) * fit,
    }
  }, [compact, fit])

  const zoomBy = useCallback((delta: number) => {
    const control = controls.current
    const target = control ? control.target : frame.focus
    const offset = camera.position.clone().sub(target)
    const distance = THREE.MathUtils.clamp(offset.length() * (1 - delta * 0.14), frame.min, frame.max)
    camera.position.copy(target).add(offset.setLength(distance))
    control?.update()
  }, [camera, frame])

  const reset = useCallback(() => {
    camera.position.copy(frame.home)
    const control = controls.current
    if (control) {
      control.target.copy(frame.focus)
      control.update()
    } else {
      camera.lookAt(frame.focus)
    }
  }, [camera, frame])

  useEffect(() => { reset() }, [reset])

  useEffect(() => {
    if (!handle) return
    handle.current = { reset, zoom: zoomBy }
    return () => { handle.current = null }
  }, [handle, reset, zoomBy])

  // Wheel and one-finger swipes belong to the page: the hero is a scroll
  // narrative and the explorer sits in the middle of it. Zoom is ⌘/Ctrl +
  // wheel (and trackpad pinch) on desktop, two fingers on touch.
  useEffect(() => {
    const targets = [gl.domElement, connected].filter((node): node is HTMLElement => Boolean(node))
    const apply = () => targets.forEach((node) => { node.style.touchAction = coarse ? 'pan-y' : 'none' })
    apply()
    // OrbitControls re-asserts `none` whenever it reconnects.
    const frame = requestAnimationFrame(apply)
    return () => cancelAnimationFrame(frame)
  }, [gl, connected, coarse])

  useEffect(() => {
    if (coarse) return
    const element = gl.domElement
    const onWheel = (event: WheelEvent) => {
      if (!(event.ctrlKey || event.metaKey)) {
        onWheelHint?.()
        return
      }
      event.preventDefault()
      zoomBy(-Math.sign(event.deltaY) * Math.min(1, Math.abs(event.deltaY) / 50))
    }
    element.addEventListener('wheel', onWheel, { passive: false })
    return () => element.removeEventListener('wheel', onWheel)
  }, [gl, coarse, zoomBy, onWheelHint])

  const clampPan = useCallback(() => {
    const control = controls.current
    if (!control || !compact) return
    if (control.target.length() > 1.4) control.target.setLength(1.4)
  }, [compact])

  return (
    <OrbitControls
      ref={controls}
      makeDefault={false}
      target={frame.focus}
      enablePan={compact}
      screenSpacePanning
      panSpeed={0.6}
      enableZoom={coarse}
      enableDamping
      dampingFactor={0.075}
      rotateSpeed={0.58}
      zoomSpeed={0.5}
      minDistance={frame.min}
      maxDistance={frame.max}
      minPolarAngle={0.42}
      maxPolarAngle={Math.PI - 0.5}
      autoRotate={autoRotate}
      autoRotateSpeed={0.42}
      touches={coarse ? { TWO: THREE.TOUCH.DOLLY_ROTATE } : { ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_PAN }}
      onStart={() => onInteract?.(true)}
      onEnd={() => onInteract?.(false)}
      onChange={clampPan}
    />
  )
}

/* ------------------------------------------------------------------ public */

export type BrainSceneProps = {
  stage?: number
  /** Normalized sticky-hero scroll progress. It interpolates one retained scene. */
  progress?: number
  layers?: Record<TumorLayer, boolean>
  compact?: boolean
  autoRotate?: boolean
  quality?: 'high' | 'low'
  hovered?: TumorLayer | null
  onHover?: (layer: TumorLayer | null) => void
  onProject?: (anchors: AnchorMap) => void
  handle?: MutableRefObject<SceneHandle | null>
  /** Explorer only: pull the sub-region surfaces apart along fixed axes. */
  explode?: boolean
  /** Rendering is paused (not unmounted) while false. */
  active?: boolean
  /** Touch devices: one finger scrolls the page, two fingers orbit. */
  coarse?: boolean
  reducedMotion?: boolean
  onWheelHint?: () => void
}

function Scene(props: BrainSceneProps & { compact: boolean; quality: 'high' | 'low' }) {
  const {
    stage = 0, progress, layers, compact, quality, hovered, onHover, onProject, handle,
    autoRotate = true, explode = false, coarse = false, reducedMotion = false, onWheelHint,
  } = props

  const live = useRef<Live>({
    layers: layers ?? { core: true, edema: true, enhancing: true },
    regionFade: { core: 1, edema: 1, enhancing: 1 },
    hovered: null,
    cortex: 1, lesion: compact ? 1 : 0, classification: compact ? 1 : 0, separation: 0, voxel: 0,
    reconstruction: 0, section: 0, spread: 0, planes: compact ? 0 : 1, planeFade: compact ? 0 : 1,
    network: 0, grid: 1, parallax: true, anchors: {},
  })

  const target = useRef<Stage>(STAGES[0])
  if (compact) {
    target.current = { ...EXPLORER_STAGE, separation: explode ? 3 : 0 }
  } else {
    target.current = progress === undefined
      ? STAGES[Math.max(0, Math.min(STAGES.length - 1, Math.round(stage)))]
      : stageAtProgress(progress)
  }
  live.current.layers = layers ?? live.current.layers
  live.current.hovered = hovered ?? null
  live.current.grid = compact ? 0.7 : 1

  return (
    <>
      <color attach="background" args={['#080a0d']} />
      <fog attach="fog" args={['#080a0d', 5.4, 11.5]} />
      <Suspense fallback={null}>
        <Assembly
          state={live}
          target={target}
          quality={quality}
          compact={compact}
          reduced={reducedMotion}
          onHover={onHover}
          onProject={onProject}
        />
      </Suspense>
      <ReferenceGrid state={live} />
      <Rig
        handle={handle}
        autoRotate={autoRotate && !reducedMotion}
        compact={compact}
        coarse={coarse}
        onWheelHint={onWheelHint}
        onInteract={(active) => { live.current.parallax = !active }}
      />
    </>
  )
}

class SceneBoundary extends Component<{ children: ReactNode; fallback: ReactNode }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() { return { failed: true } }
  componentDidCatch(error: Error, info: ErrorInfo) {
    if (import.meta.env.DEV) console.warn('BrainScene failed', error, info.componentStack)
  }
  render() {
    return this.state.failed ? this.props.fallback : this.props.children
  }
}

const SCENE_FALLBACK = (
  <div className="webgl-fallback">
    3D preview unavailable in this browser. The pipeline and evaluation sections below remain fully readable.
  </div>
)

export default function BrainScene(props: BrainSceneProps) {
  const compact = props.compact ?? false
  const quality = props.quality ?? 'high'
  const active = props.active ?? true
  const dpr = useMemo<[number, number]>(() => (quality === 'high' ? [1, 1.8] : [1, 1.35]), [quality])

  return (
    <SceneBoundary fallback={SCENE_FALLBACK}>
      <Canvas
        dpr={dpr}
        frameloop={active ? 'always' : 'never'}
        camera={{ position: [-2.62, 1.3, 2.86], fov: 34, near: 0.1, far: 24 }}
        gl={{ antialias: quality === 'high', powerPreference: 'high-performance', alpha: false }}
        fallback={SCENE_FALLBACK}
      >
        <Scene {...props} compact={compact} quality={quality} />
      </Canvas>
    </SceneBoundary>
  )
}

// The low-detail brain is fetched on demand; only the lesion is shared by
// every quality level.
useGLTF.preload(LESION)
