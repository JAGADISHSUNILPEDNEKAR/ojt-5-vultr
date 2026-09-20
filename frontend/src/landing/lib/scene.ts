// @ts-nocheck — Integrated from landing page; uses looser TS settings (no noUncheckedIndexedAccess)
import { caseManifest } from '../data/case'

export type TumorLayer = 'core' | 'edema' | 'enhancing'

export const LAYER_ORDER: TumorLayer[] = ['edema', 'enhancing', 'core']

/** Restrained segmentation palette — these colours carry class information and
 *  nothing else, so they stay muted enough to sit inside grey tissue. */
export const LAYERS: Record<TumorLayer, {
  label: string
  short: string
  hex: string
  note: string
}> = {
  core: {
    label: 'Necrotic Core',
    short: 'CORE',
    hex: '#bc4438',
    note: 'Non-enhancing centre of the mass',
  },
  edema: {
    label: 'Edema',
    short: 'EDEMA',
    hex: '#c2963f',
    note: 'Peritumoral signal change',
  },
  enhancing: {
    label: 'Enhancing Tumor',
    short: 'ENHANCING',
    hex: '#c1517f',
    note: 'Contrast-enhancing rim',
  },
}

/** Dice / HD95 on this page are example figures for illustration. Volumes
 *  come from the reconstructed surfaces in `case.json`. */
export const ILLUSTRATIVE_METRICS: Record<TumorLayer, { dice: string; hd95: string }> = {
  core: { dice: '0.71', hd95: '5.1 mm' },
  edema: { dice: '0.84', hd95: '3.2 mm' },
  enhancing: { dice: '0.79', hd95: '4.0 mm' },
}

/** One narrative, ten states, one brain. The index is shared by the hero
 *  visualisation, the section counter and every figure on the page. */
export type Stage = {
  number: string
  title: string
  readout: string
  description: string
  /** how far the four modality planes fan apart (0 = co-registered) */
  spread: number
  /** how many modality planes are carrying signal */
  planes: number
  /** presence of the stylised encoder–decoder figure */
  network: number
  /** overall presence of the predicted segmentation */
  lesion: number
  /** 0 keeps the lesion as one predicted mask; 1 reveals its classes */
  classification: number
  /** radial separation of the three sub-region surfaces */
  separation: number
  /** voxel-like treatment used before the surface is reconstructed */
  voxel: number
  /** surface-reconstruction wireframe over the sub-regions */
  reconstruction: number
  /** travelling inspection plane */
  section: number
  /** restrained readout for Dice / HD95 */
  evaluation: number
  /** 2D slice-viewer relationship to the reconstructed surface */
  inspection: number
  /** final pipeline summary overlay */
  analysis: number
  /** cortical surface opacity multiplier */
  cortex: number
}

type StageValues = Omit<Stage, 'number' | 'title' | 'readout' | 'description'>

const REST: StageValues = {
  spread: 0, planes: 0, network: 0, lesion: 0, classification: 0, separation: 0, voxel: 0,
  reconstruction: 0, section: 0, evaluation: 0, inspection: 0, analysis: 0, cortex: 1,
}

const stage = (
  number: string, title: string, readout: string, description: string, values: Partial<StageValues>,
): Stage => ({ number, title, readout, description, ...REST, ...values })

export const STAGES: Stage[] = [
  stage('01', 'MRI VOLUME', 'SINGLE ACQUIRED VOLUME',
    'A structural MRI volume, sliced through the region under review.',
    { planes: 1, cortex: 0.9 }),
  stage('02', 'FOUR MODALITIES', 'T1 · T1CE · T2 · FLAIR',
    'The model takes four MRI volumes of the same anatomy as its input.',
    { planes: 4, spread: 1, cortex: 0.12 }),
  stage('03', 'CO-REGISTERED VOLUME', 'ORIENTED · RESAMPLED · NORMALIZED',
    'Preprocessing aligns the four volumes onto one voxel grid.',
    { planes: 4, cortex: 0.3 }),
  stage('04', '3D U-NET', 'ENCODER · BOTTLENECK · DECODER',
    'A custom 3D U-Net reads the four-channel volume with sliding-window inference.',
    { network: 1, cortex: 0.1 }),
  stage('05', 'SEGMENTATION', 'PREDICTED TUMOR MASK',
    'Post-processed predictions form one continuous lesion mask.',
    { lesion: 1, voxel: 1, cortex: 0.35 }),
  stage('06', 'PREDICTED SUB-REGIONS', 'CORE · EDEMA · ENHANCING',
    'The mask resolves into its three predicted sub-region classes.',
    { lesion: 1, classification: 1, separation: 0.12, voxel: 0.7, cortex: 0.1 }),
  stage('07', 'SURFACE RECONSTRUCTION', 'MARCHING CUBES · DECIMATED',
    'Each sub-region mask becomes a decimated 3D surface mesh.',
    { lesion: 1, classification: 1, reconstruction: 1, cortex: 0.1 }),
  stage('08', 'QUANTITATIVE EVALUATION', 'DICE · HD95',
    'Overlap and boundary distance are reviewed with the reconstructed lesion.',
    { lesion: 1, classification: 1, reconstruction: 0.55, evaluation: 1, cortex: 0.3 }),
  stage('09', '2D + 3D INSPECTION', 'AXIAL · CORONAL · SAGITTAL',
    'Orthogonal sections are inspected against the same 3D segmentation.',
    { lesion: 1, classification: 1, reconstruction: 0.25, section: 1, inspection: 1, cortex: 0.34 }),
  stage('10', 'ANALYSIS', 'REVIEWABLE RESEARCH OUTPUT',
    'The evaluated segmentation is ready for research review.',
    { lesion: 1, classification: 1, reconstruction: 0.25, analysis: 1, cortex: 0.72 }),
]

/** State used by the standalone tumor explorer: clean surfaces, cortex as
 *  faint context only. */
export const EXPLORER_STAGE: Stage = stage('—', 'TUMOR EXPLORER', 'SUB-REGION SURFACES', '',
  { lesion: 1, classification: 1, reconstruction: 0.12, cortex: 0.15 })

export type ModalityId = 'T1' | 'T1ce' | 'T2' | 'FLAIR'

/** Modality tints are used only for frames and labels — never for tissue —
 *  so they cannot be confused with the segmentation classes. */
export const MODALITIES: { id: ModalityId; hex: string; title: string }[] = [
  { id: 'T1', hex: '#8fa7b3', title: 'Structural anatomy' },
  { id: 'T1ce', hex: '#c08a7c', title: 'Post-contrast information' },
  { id: 'T2', hex: '#7aa9b6', title: 'Fluid-sensitive imaging' },
  { id: 'FLAIR', hex: '#b4a179', title: 'Fluid-attenuated imaging' },
]

/** Anchors published by the scene every frame so the HTML annotation layer can
 *  draw leader lines that actually point at anatomy. */
export type AnchorId =
  | 'cortex' | 'lesion' | 'modalities' | 'surface' | 'network'
  | 'L' | 'R' | 'A' | 'P' | 'S'
  | 'mod-T1' | 'mod-T1ce' | 'mod-T2' | 'mod-FLAIR'
  | 'net-in' | 'net-mid' | 'net-out'

/** `weight` is set for anchors whose object fades in and out, so the label
 *  that belongs to it can fade with it. */
export type Anchor = { x: number; y: number; depth: number; weight?: number }
export type AnchorMap = Partial<Record<AnchorId, Anchor>>

export const CASE = caseManifest

export const LESION_CENTRE: [number, number, number] = [
  CASE.lesionCentreScene[0], CASE.lesionCentreScene[1], CASE.lesionCentreScene[2],
]

export function regionVolume(layer: TumorLayer) {
  return CASE.regions[layer].volumeCm3
}

/** Total predicted lesion extent — the outer envelope, i.e. "whole tumour". */
export const WHOLE_TUMOUR_CM3 = CASE.regions.edema.volumeCm3

export function clamp01(value: number) {
  return value < 0 ? 0 : value > 1 ? 1 : value
}

export function smoothstep(edge0: number, edge1: number, value: number) {
  const t = clamp01((value - edge0) / (edge1 - edge0))
  return t * t * (3 - 2 * t)
}

const NUMERIC_KEYS = Object.keys(REST) as (keyof StageValues)[]

/**
 * The sticky hero is a single continuous instrument, not ten canvases. This
 * returns a lightweight interpolation target for the one retained scene. Each
 * state holds for the first half of its scroll interval so it can be read, then
 * eases toward the next state during the second half.
 */
export function stageAtProgress(progress: number): Stage {
  const scaled = clamp01(progress) * STAGES.length
  const index = Math.min(STAGES.length - 1, Math.floor(scaled))
  const nextIndex = Math.min(STAGES.length - 1, index + 1)
  const mix = index === nextIndex ? 0 : smoothstep(0.5, 1, scaled - index)
  const from = STAGES[index]
  const to = STAGES[nextIndex]
  const out = { ...from }
  for (const key of NUMERIC_KEYS) out[key] = from[key] + (to[key] - from[key]) * mix
  return out
}
