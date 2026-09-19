// @ts-nocheck — Integrated from landing page; uses looser TS settings (no noUncheckedIndexedAccess)
import { useCallback, useLayoutEffect, useMemo, useRef, useState } from 'react'

import { SectionIntro } from '../ui'
import { useReducedMotion } from '../../lib/hooks'

type NodeId = 'user' | 'react' | 'fastapi' | 'job' | 'store' | 'pre' | 'unet' | 'post' | 'mesh' | 'results'

type ArchNode = { id: NodeId; label: string; tech: string; detail: string; step?: string }

const TIERS: { id: string; label: string; nodes: ArchNode[] }[] = [
  {
    id: 'client', label: 'CLIENT',
    nodes: [
      { id: 'user', step: '01', label: 'USER', tech: 'Research reviewer', detail: 'Uploads a four-modality case and reviews the result in the browser.' },
      { id: 'react', step: '02', label: 'REACT', tech: 'Tailwind CSS · react-three-fiber', detail: 'Upload flow, 2D slice viewer and 3D mesh viewer. Polls job status and renders results.' },
    ],
  },
  {
    id: 'api', label: 'API',
    nodes: [
      { id: 'fastapi', step: '03', label: 'FASTAPI', tech: 'API boundary', detail: 'Validates the uploaded volumes and creates a tracked analysis job. API contracts stay stable across the pipeline.' },
      { id: 'job', step: '04', label: 'ASYNC JOB', tech: 'Tracked processing job', detail: 'Runs the pipeline outside the request cycle and reports status back to the client.' },
      { id: 'store', label: 'CASE STORE', tech: 'SQLite MVP · PostgreSQL path', detail: 'Case, job and result metadata. SQLite for the MVP, with PostgreSQL as the upgrade path.' },
    ],
  },
  {
    id: 'worker', label: 'ML WORKER',
    nodes: [
      { id: 'pre', step: '05', label: 'PREPROCESSING', tech: 'NIfTI · nibabel · SimpleITK', detail: 'Orientation, resampling, foreground normalization and cropping of the four volumes.' },
      { id: 'unet', step: '06', label: 'PYTORCH · 3D U-NET', tech: 'Custom architecture · InstanceNorm3d', detail: 'Sliding-window inference with Gaussian-weighted blending over the full volume.' },
      { id: 'post', step: '07', label: 'POST-PROCESSING', tech: 'Connected components', detail: 'Filters isolated components from the predicted label map.' },
    ],
  },
  {
    id: 'output', label: 'OUTPUT',
    nodes: [
      { id: 'mesh', step: '08', label: 'MESH + METRICS', tech: 'Marching cubes · Dice · HD95', detail: 'Decimated sub-region surfaces, volumes, and Dice / HD95 against a reference mask when one is available.' },
      { id: 'results', step: '09', label: 'RESULTS', tech: '2D · 3D · metrics · provenance', detail: 'Slices, meshes, metrics, volumes and model provenance, returned to the client for review.' },
    ],
  },
]

const NODES = TIERS.flatMap((tier) => tier.nodes)

type Edge = { from: NodeId; to: NodeId; kind?: 'return' | 'side' }

const EDGES: Edge[] = [
  { from: 'user', to: 'react' },
  { from: 'react', to: 'fastapi' },
  { from: 'fastapi', to: 'job' },
  { from: 'job', to: 'store', kind: 'side' },
  { from: 'job', to: 'pre' },
  { from: 'pre', to: 'unet' },
  { from: 'unet', to: 'post' },
  { from: 'post', to: 'mesh' },
  { from: 'mesh', to: 'results' },
  { from: 'results', to: 'react', kind: 'return' },
]

type Wire = Edge & { d: string }

/** Orthogonal routes computed from the laid-out boxes, so the same diagram
 *  holds together as four tiers side by side or stacked on a phone. */
function route(edge: Edge, a: DOMRect, b: DOMRect, box: DOMRect, obstacles: DOMRect[]): string {
  const ax = a.left - box.left
  const ay = a.top - box.top
  const bx = b.left - box.left
  const by = b.top - box.top
  const aw = a.width
  const ah = a.height
  const bw = b.width
  const bh = b.height

  if (edge.kind === 'return') {
    const sideBySide = ax > bx + bw
    if (sideBySide) {
      const floor = box.height - 18
      return `M${ax + aw / 2} ${ay + ah} V${floor} H${bx + bw / 2} V${by + bh + 4}`
    }
    const gutter = Math.min(ax, bx) - 14
    return `M${ax} ${ay + ah / 2} H${gutter} V${by + bh / 2} H${bx - 4}`
  }

  const below = by >= ay + ah - 1
  const overlapX = bx < ax + aw && bx + bw > ax
  if (below && overlapX) {
    const x = Math.max(ax, bx) + Math.min(aw, bw) / 2
    // A node stacked in between (e.g. the case store on a phone): go round it
    // on the right-hand gutter instead of through it.
    const blocked = obstacles.some((rect) => {
      const top = rect.top - box.top
      const left = rect.left - box.left
      return top > ay + ah && top + rect.height < by && left < x && left + rect.width > x
    })
    if (blocked) {
      const gutter = Math.max(ax + aw, bx + bw) + 12
      return `M${ax + aw} ${ay + ah / 2} H${gutter} V${by + bh / 2} H${bx + bw + 4}`
    }
    return `M${x} ${ay + ah} V${by - 4}`
  }
  if (bx >= ax + aw - 1) {
    const mid = ax + aw + (bx - (ax + aw)) / 2
    return `M${ax + aw} ${ay + ah / 2} H${mid} V${by + bh / 2} H${bx - 4}`
  }
  // Target sits below and to the left (a wrapped grid): leave through the
  // column gap so the route never crosses nodes stacked under the source.
  const gapX = (bx + bw + ax) / 2
  return `M${ax} ${ay + ah / 2} H${gapX} V${by - 22} H${bx + bw / 2} V${by - 4}`
}

export default function ArchitectureDiagram() {
  const reduced = useReducedMotion()
  const board = useRef<HTMLDivElement>(null)
  const boxes = useRef<Partial<Record<NodeId, HTMLButtonElement | null>>>({})
  const [wires, setWires] = useState<Wire[]>([])
  const [size, setSize] = useState({ width: 0, height: 0 })
  const [focus, setFocus] = useState<NodeId>('unet')

  const measure = useCallback(() => {
    const node = board.current
    if (!node) return
    const box = node.getBoundingClientRect()
    const next: Wire[] = []
    const rects = NODES
      .map((node) => boxes.current[node.id]?.getBoundingClientRect())
      .filter((rect): rect is DOMRect => rect !== undefined)
    for (const edge of EDGES) {
      const a = boxes.current[edge.from]
      const b = boxes.current[edge.to]
      if (!a || !b) continue
      next.push({ ...edge, d: route(edge, a.getBoundingClientRect(), b.getBoundingClientRect(), box, rects) })
    }
    setSize({ width: box.width, height: box.height })
    setWires(next)
  }, [])

  useLayoutEffect(() => {
    measure()
    const node = board.current
    if (!node || typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(() => measure())
    observer.observe(node)
    return () => observer.disconnect()
  }, [measure])

  const current = useMemo(() => NODES.find((node) => node.id === focus) ?? NODES[0], [focus])
  const inbound = EDGES.filter((edge) => edge.to === focus).map((edge) => NODES.find((node) => node.id === edge.from)?.label)
  const outbound = EDGES.filter((edge) => edge.from === focus).map((edge) => NODES.find((node) => node.id === edge.to)?.label)

  return (
    <section className="architecture-section section-pad" id="architecture" aria-labelledby="architecture-title">
      <SectionIntro
        number="08"
        id="architecture-title"
        eyebrow="TECHNICAL ARCHITECTURE"
        title={<>A system designed<br />to be understood.</>}
        copy="From upload to reviewable result. Hover or tap a component to see its role; packets trace the path a case takes."
      />

      <div className="architecture-layout">
        <div className="arch-board" ref={board}>
          <svg className="arch-wires" width={size.width} height={size.height} aria-hidden="true">
            {wires.map((wire) => {
              const lit = wire.from === focus || wire.to === focus
              return (
                <g key={`${wire.from}-${wire.to}`} className={`arch-wire ${wire.kind ?? ''}${lit ? ' lit' : ''}`}>
                  <path d={wire.d} />
                  {!reduced && wire.kind !== 'side' && (
                    <circle r="2.2">
                      <animateMotion dur={wire.kind === 'return' ? '3.6s' : '2.2s'} repeatCount="indefinite" path={wire.d} />
                    </circle>
                  )}
                </g>
              )
            })}
          </svg>

          {TIERS.map((tier) => (
            <div className={`arch-tier tier-${tier.id}`} key={tier.id}>
              <span className="arch-tier-label">{tier.label}</span>
              {tier.nodes.map((node) => (
                <button
                  type="button"
                  key={node.id}
                  ref={(element) => { boxes.current[node.id] = element }}
                  className={`arch-node${focus === node.id ? ' active' : ''}${node.step ? '' : ' auxiliary'}`}
                  onMouseEnter={() => setFocus(node.id)}
                  onFocus={() => setFocus(node.id)}
                  onClick={() => setFocus(node.id)}
                  aria-pressed={focus === node.id}
                >
                  <span>{node.step ?? '··'}</span>
                  <b>{node.label}</b>
                  <small>{node.tech}</small>
                </button>
              ))}
            </div>
          ))}
        </div>

        <aside className="architecture-detail" aria-live="polite">
          <span>SELECTED COMPONENT</span>
          <strong>{current.label}</strong>
          <em>{current.tech}</em>
          <p>{current.detail}</p>
          <dl>
            <div><dt>IN</dt><dd>{inbound.length ? inbound.join(' · ') : '—'}</dd></div>
            <div><dt>OUT</dt><dd>{outbound.length ? outbound.join(' · ') : '—'}</dd></div>
          </dl>
        </aside>
      </div>
    </section>
  )
}
