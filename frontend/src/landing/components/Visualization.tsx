// @ts-nocheck — Integrated from landing page; uses looser TS settings (no noUncheckedIndexedAccess)
import { lazy, Suspense, useCallback, useEffect, useRef, useState, type CSSProperties } from 'react'

import SectionViewer, { useSections, type PlaneId } from './SectionViewer'
import { useCoarsePointer, useInView, useReducedMotion } from '../lib/hooks'
import {
  CASE, ILLUSTRATIVE_METRICS, LAYERS, LAYER_ORDER, MODALITIES, STAGES, clamp01, smoothstep, stageAtProgress,
  type AnchorId, type AnchorMap, type TumorLayer,
} from '../lib/scene'
import type { SceneHandle } from './BrainScene'

const BrainScene = lazy(() => import('./BrainScene'))

/** Fixed label positions with the anchor each leader line must reach. Labels
 *  never move; the line is what tracks the anatomy. The copy is deliberately
 *  complementary to the stage title rather than a repeat of it. */
type Annotation = {
  anchor: AnchorId
  title: string
  detail: string
  side: 'left' | 'right'
  /** origin of the leader line, in percent of the visualisation box */
  from: [number, number]
}

const STAGE_ANNOTATIONS: Annotation[] = [
  { anchor: 'cortex', title: 'MNI152 TEMPLATE SURFACE', detail: 'Anatomical reference frame', side: 'left', from: [17.4, 28] },
  { anchor: 'modalities', title: 'SAME ANATOMY', detail: 'Four contrasts · one voxel grid', side: 'left', from: [17.4, 62] },
  { anchor: 'modalities', title: 'PREPROCESSING', detail: 'Orientation · resampling · normalization · cropping', side: 'left', from: [17.4, 58] },
  { anchor: 'network', title: 'ENCODER–DECODER', detail: 'InstanceNorm3d · Dice + CE loss', side: 'left', from: [17.4, 68] },
  { anchor: 'lesion', title: 'PREDICTED MASK', detail: 'Connected-component filtered', side: 'right', from: [82.6, 34] },
  { anchor: 'lesion', title: 'SUB-REGION CLASSES', detail: 'Edema · enhancing · core', side: 'right', from: [82.6, 34] },
  { anchor: 'surface', title: 'SURFACE MESH', detail: 'Marching cubes · decimated', side: 'right', from: [82.6, 60] },
  { anchor: 'lesion', title: 'ILLUSTRATIVE METRICS', detail: 'Dice ↑ · HD95 ↓ per sub-region', side: 'left', from: [17.4, 55] },
  { anchor: 'surface', title: 'ORTHOGONAL SECTIONS', detail: 'Slice ↔ surface correspondence', side: 'left', from: [17.4, 34] },
  { anchor: 'cortex', title: 'REVIEWABLE OUTPUT', detail: '2D · 3D · metrics · provenance', side: 'left', from: [17.4, 56] },
]

const ORIENTATION: { id: AnchorId; label: string; title: string }[] = [
  { id: 'R', label: 'R', title: 'Right' },
  { id: 'L', label: 'L', title: 'Left' },
  { id: 'A', label: 'A', title: 'Anterior' },
  { id: 'P', label: 'P', title: 'Posterior' },
  { id: 'S', label: 'S', title: 'Superior' },
]

/** Labels pinned to objects that fade in and out with the narrative. */
const OBJECT_LABELS: { id: AnchorId; text: string; tone?: string; placement: 'above' | 'above-end' | 'below' }[] = [
  ...MODALITIES.map((modality) => ({
    id: `mod-${modality.id}` as AnchorId, text: modality.id, tone: modality.hex, placement: 'above' as const,
  })),
  { id: 'net-in', text: '4-CH INPUT', placement: 'above' },
  { id: 'net-mid', text: 'BOTTLENECK', placement: 'below' },
  { id: 'net-out', text: 'VOXEL-WISE LOGITS', placement: 'above-end' },
]

function SceneLoader() {
  return (
    <div className="webgl-fallback">
      <span className="loader-mark" aria-hidden="true" />
      Loading anatomical surface…
    </div>
  )
}

function overlayStyle(opacity: number): CSSProperties {
  return { opacity, visibility: opacity < 0.04 ? 'hidden' : 'visible' }
}

function EvaluationReadout({ opacity }: { opacity: number }) {
  return (
    <aside className="hero-evaluation" style={overlayStyle(opacity)} aria-hidden={opacity < 0.04}>
      <div className="hero-overlay-kicker"><i /> ILLUSTRATIVE EVALUATION</div>
      <div className="hero-evaluation-table">
        <span /><b>DICE ↑</b><b>HD95 ↓</b>
        {LAYER_ORDER.map((layer) => (
          <div className="hero-evaluation-row" key={layer}>
            <span><i style={{ background: LAYERS[layer].hex }} />{LAYERS[layer].short}</span>
            <em>{ILLUSTRATIVE_METRICS[layer].dice}</em>
            <em>{ILLUSTRATIVE_METRICS[layer].hd95}</em>
          </div>
        ))}
      </div>
      <small>EXAMPLE VALUES · NOT MODEL PERFORMANCE</small>
    </aside>
  )
}

function InspectionReadout({ opacity, planes, layers }: {
  opacity: number
  planes: ReturnType<typeof useSections>
  layers: Record<TumorLayer, boolean>
}) {
  const views: PlaneId[] = ['AXIAL', 'CORONAL', 'SAGITTAL']
  return (
    <aside className="hero-inspection" style={overlayStyle(opacity)} aria-hidden={opacity < 0.04}>
      <div className="hero-overlay-kicker"><i /> 2D + 3D INSPECTION</div>
      <div className="hero-slice-grid">
        {views.map((plane) => (
          <div className="hero-slice" key={plane}>
            <span>{plane}</span>
            <SectionViewer plane={plane} overlay layers={layers} planes={planes} variant="mark" />
          </div>
        ))}
      </div>
      <small>SLICE POSITION ↔ 3D TUMOR LOCATION</small>
    </aside>
  )
}

function AnalysisReadout({ opacity }: { opacity: number }) {
  return (
    <aside className="hero-analysis" style={overlayStyle(opacity)} aria-hidden={opacity < 0.04}>
      <div className="hero-overlay-kicker"><i /> RESEARCH OUTPUT</div>
      {['MULTIMODAL MRI', '3D U-NET SEGMENTATION', '3D RECONSTRUCTION', '2D + 3D REVIEW', 'QUANTITATIVE EVALUATION'].map((item, index) => (
        <div className="analysis-step" key={item}>
          <span>{item}</span>{index < 4 && <i>↓</i>}
        </div>
      ))}
    </aside>
  )
}

function ChainReadout({ opacity, items }: { opacity: number; items: string[] }) {
  return (
    <div className="hero-reconstruction" style={overlayStyle(opacity)} aria-hidden={opacity < 0.04}>
      {items.map((item, index) => (
        <span key={item}>{index > 0 && <i>→</i>}{item}</span>
      ))}
    </div>
  )
}

function useQuality() {
  const [quality, setQuality] = useState<'high' | 'low'>('high')
  useEffect(() => {
    const coarse = window.matchMedia('(max-width: 820px)')
    const calm = window.matchMedia('(prefers-reduced-motion: reduce)')
    const memory = (navigator as Navigator & { deviceMemory?: number }).deviceMemory
    const decide = () => setQuality(
      coarse.matches || calm.matches || (memory !== undefined && memory <= 4) ? 'low' : 'high',
    )
    decide()
    coarse.addEventListener('change', decide)
    calm.addEventListener('change', decide)
    return () => {
      coarse.removeEventListener('change', decide)
      calm.removeEventListener('change', decide)
    }
  }, [])
  return quality
}

/** Fade an outgoing overlay out during the first half of the incoming one's
 *  transition, and the incoming one in during the second half, so two panels
 *  never share the frame. */
const outgoing = (value: number, next: number) => value * (1 - smoothstep(0, 0.5, next))
const incoming = (value: number) => smoothstep(0.5, 1, value)

export default function Visualization({
  stage, progress, layers, onToggleLayer, onStage,
}: {
  stage: number
  progress: number
  layers: Record<TumorLayer, boolean>
  onToggleLayer: (layer: TumorLayer) => void
  onStage: (stage: number) => void
}) {
  const quality = useQuality()
  const coarse = useCoarsePointer()
  const reduced = useReducedMotion()
  const root = useRef<HTMLDivElement>(null)
  const active = useInView(root, { margin: '120px' })
  const handle = useRef<SceneHandle | null>(null)
  const [hovered, setHovered] = useState<TumorLayer | null>(null)
  const [autoRotate, setAutoRotate] = useState(true)
  const sectionPlanes = useSections()

  const leader = useRef<SVGLineElement | null>(null)
  const marker = useRef<SVGCircleElement | null>(null)
  const orient = useRef<(HTMLSpanElement | null)[]>([])
  const objectLabels = useRef<(HTMLSpanElement | null)[]>([])

  useEffect(() => { if (reduced) setAutoRotate(false) }, [reduced])

  const index = Math.max(0, Math.min(STAGES.length - 1, stage))
  const current = STAGES[index]
  const activeAnnotation = STAGE_ANNOTATIONS[index]
  const annotation = useRef(activeAnnotation)
  annotation.current = activeAnnotation

  // Written to imperatively from inside the render loop: annotations have to
  // track the camera every frame without re-rendering React.
  const project = useCallback((anchors: AnchorMap) => {
    const item = annotation.current
    const point = anchors[item.anchor]
    const line = leader.current
    const dot = marker.current
    if (point && line && dot) {
      line.setAttribute('x2', point.x.toFixed(2))
      line.setAttribute('y2', point.y.toFixed(2))
      dot.setAttribute('cx', point.x.toFixed(2))
      dot.setAttribute('cy', point.y.toFixed(2))
      const behind = point.depth > 0.996 ? 0.25 : 1
      const weight = point.weight ?? 1
      line.style.opacity = String(0.5 * behind * weight)
      dot.style.opacity = String(0.85 * behind * weight)
    }
    ORIENTATION.forEach((axis, axisIndex) => {
      const anchor = anchors[axis.id]
      const node = orient.current[axisIndex]
      if (!anchor || !node) return
      // Percentage translate resolves against the element, not the box, so the
      // position has to go through left/top.
      node.style.left = `${anchor.x}%`
      node.style.top = `${anchor.y}%`
      node.style.opacity = String(anchor.depth > 0.995 ? 0.22 : 0.72)
    })
    OBJECT_LABELS.forEach((label, labelIndex) => {
      const anchor = anchors[label.id]
      const node = objectLabels.current[labelIndex]
      if (!node) return
      const weight = anchor?.weight ?? 0
      const outside = !anchor || anchor.x < 1 || anchor.x > 99 || anchor.y < 4 || anchor.y > 96
      if (outside || weight < 0.02) {
        node.style.opacity = '0'
        return
      }
      node.style.left = `${anchor.x}%`
      node.style.top = `${anchor.y}%`
      node.style.opacity = String(Math.min(1, weight) * (anchor.depth > 0.998 ? 0.3 : 0.92))
    })
  }, [])

  const hoveredMeta = hovered ? LAYERS[hovered] : null
  const live = stageAtProgress(progress)
  const reconstructionOpacity = outgoing(incoming(live.reconstruction), live.evaluation)
  const evaluationOpacity = outgoing(incoming(live.evaluation), live.inspection)
  const inspectionOpacity = outgoing(incoming(live.inspection), live.analysis)
  const analysisOpacity = incoming(live.analysis)
  const networkOpacity = incoming(live.network)

  return (
    <div className="viz" ref={root}>
      <div className="viz-topline">
        <span className="viz-preview-tag"><i /> INTERACTIVE PREVIEW <em>· NOT LIVE ANALYSIS</em></span>
        <span className="viz-topline-right">
          MNI152 SURFACE · SYNTHETIC LESION
        </span>
      </div>

      <div className="scene-shell hero-scene">
        <Suspense fallback={<SceneLoader />}>
          <BrainScene
            stage={stage}
            progress={progress}
            layers={layers}
            quality={quality}
            autoRotate={autoRotate}
            hovered={hovered}
            onHover={setHovered}
            onProject={project}
            handle={handle}
            active={active}
            coarse={coarse}
            reducedMotion={reduced}
          />
        </Suspense>
      </div>

      <svg className="viz-leaders" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
        <g key={current.number}>
          <line
            ref={leader}
            x1={activeAnnotation.from[0]}
            y1={activeAnnotation.from[1]}
            x2={activeAnnotation.from[0]}
            y2={activeAnnotation.from[1]}
            vectorEffect="non-scaling-stroke"
            style={{ opacity: 0 }}
          />
          <circle
            ref={marker}
            r="2"
            cx={activeAnnotation.from[0]}
            cy={activeAnnotation.from[1]}
            vectorEffect="non-scaling-stroke"
            style={{ opacity: 0 }}
          />
        </g>
      </svg>

      <div className="viz-annotations" aria-hidden="true">
        <figcaption
          key={current.number}
          className={`viz-note viz-note-${activeAnnotation.side}`}
          style={{ top: `${activeAnnotation.from[1]}%` }}
        >
          <b>{activeAnnotation.title}</b>
          <span>{activeAnnotation.detail}</span>
        </figcaption>
      </div>

      <div className="viz-orient" aria-hidden="true">
        {ORIENTATION.map((axis, axisIndex) => (
          <span key={axis.id} ref={(node) => { orient.current[axisIndex] = node }} title={axis.title}>
            {axis.label}
          </span>
        ))}
      </div>

      <div className="viz-object-labels" aria-hidden="true">
        {OBJECT_LABELS.map((label, labelIndex) => (
          <span
            key={label.id}
            ref={(node) => { objectLabels.current[labelIndex] = node }}
            className={`viz-object-label ${label.placement}`}
            style={label.tone ? { '--tone': label.tone } as CSSProperties : undefined}
          >
            {label.tone && <i />}{label.text}
          </span>
        ))}
      </div>

      {hoveredMeta && (
        <div className="viz-hover" role="status">
          <i style={{ background: hoveredMeta.hex }} />
          <b>{hoveredMeta.label.toUpperCase()}</b>
          <span>{hoveredMeta.note}</span>
        </div>
      )}

      <div className="viz-state-overlay" key={current.number}>
        <div className="state-number" aria-hidden="true">{current.number}</div>
        <div className="state-details" aria-live="polite">
          <div className="state-title">{current.title}</div>
          <div className="state-description">{current.description}</div>
        </div>
      </div>

      <ChainReadout opacity={networkOpacity} items={['4 CHANNELS', 'INSTANCENORM3D', 'DICE + CE', 'SLIDING WINDOW']} />
      <ChainReadout opacity={reconstructionOpacity} items={['VOXEL MASK', 'MARCHING CUBES', 'DECIMATED SURFACE']} />
      <EvaluationReadout opacity={evaluationOpacity} />
      <InspectionReadout opacity={inspectionOpacity} planes={sectionPlanes} layers={layers} />
      <AnalysisReadout opacity={analysisOpacity} />

      <div className="viz-instrument">
        <div className="instrument-row instrument-states" role="group" aria-label="Pipeline state">
          <span className="instrument-tag">STATE</span>
          <div className="state-scrubber">
            {STAGES.map((item, itemIndex) => (
              <button
                key={item.number}
                type="button"
                className={itemIndex === index ? 'active' : itemIndex < index ? 'passed' : ''}
                onClick={() => onStage(itemIndex)}
                aria-label={`State ${item.number}: ${item.title}`}
                aria-current={itemIndex === index}
              >
                <i style={{ '--fill': clamp01(progress * STAGES.length - itemIndex) } as CSSProperties} />
              </button>
            ))}
          </div>
          <b>{current.number} <em>/ {String(STAGES.length).padStart(2, '0')}</em></b>
        </div>

        <div className="instrument-row">
          <span className="instrument-tag">SEGMENTATION</span>
          <div className="instrument-group">
            {LAYER_ORDER.map((layer) => (
              <button
                key={layer}
                type="button"
                className={`layer-chip ${layers[layer] ? 'on' : ''}`}
                onClick={() => onToggleLayer(layer)}
                onMouseEnter={() => setHovered(layer)}
                onMouseLeave={() => setHovered(null)}
                onFocus={() => setHovered(layer)}
                onBlur={() => setHovered(null)}
                aria-pressed={layers[layer]}
              >
                <i style={{ background: LAYERS[layer].hex }} />
                {LAYERS[layer].short}
              </button>
            ))}
          </div>

          <span className="instrument-tag instrument-tag-view">VIEW</span>
          <div className="instrument-group instrument-view">
            <button
              type="button"
              className={`view-chip ${autoRotate ? 'on' : ''}`}
              onClick={() => setAutoRotate((value) => !value)}
              aria-pressed={autoRotate}
            >
              ROTATE
            </button>
            <button type="button" className="view-chip stepper" onClick={() => handle.current?.zoom(-1)} aria-label="Zoom out">−</button>
            <button type="button" className="view-chip stepper" onClick={() => handle.current?.zoom(1)} aria-label="Zoom in">＋</button>
            <button type="button" className="view-chip" onClick={() => handle.current?.reset()}>RESET</button>
          </div>
        </div>
      </div>

      <div className="viz-baseline">
        <span>{current.readout}</span>
        <i />
        <span className="viz-gesture">{coarse ? 'TWO FINGERS TO ORBIT' : 'DRAG TO ORBIT · ⌘/CTRL + SCROLL TO ZOOM'}</span>
      </div>

      <span className="sr-only">
        Interactive preview built from the MNI152 template surface with a synthetic lesion. It is not a live analysis.
        {` ${CASE.regions.edema.volumeCm3} cm³ outer envelope.`}
      </span>
    </div>
  )
}
