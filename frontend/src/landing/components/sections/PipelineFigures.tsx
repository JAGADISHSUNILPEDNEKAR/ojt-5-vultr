// @ts-nocheck — Integrated from landing page; uses looser TS settings (no noUncheckedIndexedAccess)
import { useId, useMemo, type CSSProperties, type ReactNode } from 'react'

import type { Plane } from '../SectionViewer'
import { CONTRAST } from '../../lib/contrast'
import { LAYERS, MODALITIES } from '../../lib/scene'

/* Schematic figures for the seven pipeline stages. Every mark stands for an
 * operation named in the pipeline; none of them carries a measured value. */

type FigureProps = { planes: Plane[] | null; animate: boolean }

function Frame({ children, label }: { children: ReactNode; label: string }) {
  return (
    <svg className="fig" viewBox="0 0 520 320" role="img" aria-label={label}>
      {children}
    </svg>
  )
}

function Label({ x, y, children, anchor = 'start', dim = false }: {
  x: number; y: number; children: ReactNode; anchor?: 'start' | 'middle' | 'end'; dim?: boolean
}) {
  return <text x={x} y={y} textAnchor={anchor} className={dim ? 'fig-label dim' : 'fig-label'}>{children}</text>
}

function Arrow({ d, dashed = false, strong = false }: { d: string; dashed?: boolean; strong?: boolean }) {
  return (
    <path
      d={d}
      className={`fig-wire${dashed ? ' dashed' : ''}${strong ? ' strong' : ''}`}
      markerEnd="url(#fig-arrow)"
    />
  )
}

/** Shared marker definitions, rendered once per figure set. */
export function FigureDefs() {
  return (
    <svg width="0" height="0" style={{ position: 'absolute' }} aria-hidden="true">
      <defs>
        <marker id="fig-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0 0.8 L7 4 L0 7.2" fill="none" stroke="#8fb0ae" strokeWidth="1" />
        </marker>
        <pattern id="fig-hatch" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <line x1="0" y1="0" x2="0" y2="5" stroke="#9fc3be" strokeWidth="1" strokeOpacity=".55" />
        </pattern>
        <radialGradient id="fig-gauss">
          <stop offset="0%" stopColor="#d9ebe6" stopOpacity=".85" />
          <stop offset="45%" stopColor="#8fb3ae" stopOpacity=".35" />
          <stop offset="100%" stopColor="#8fb3ae" stopOpacity="0" />
        </radialGradient>
      </defs>
    </svg>
  )
}

/* 01 ------------------------------------------------------------------- */

function MultimodalFigure({ planes }: FigureProps) {
  const uid = useId().replace(/:/g, '')
  const axial = planes?.find((plane) => plane.id === 'AXIAL')
  const brain = axial?.brain.join(' ')
  return (
    <Frame label="Four co-registered MRI volumes: T1, T1ce, T2 and FLAIR">
      {brain && <defs><path id={`${uid}-brain`} d={brain} fillRule="evenodd" /></defs>}
      {MODALITIES.map((modality, index) => {
        const ox = 34 + index * 44
        const oy = 96 + index * 26
        return (
          <g key={modality.id} style={{ '--tone': modality.hex } as CSSProperties} className="fig-slab">
            <g transform={`matrix(0.76 -0.2 0.34 0.6 ${ox} ${oy})`}>
              <rect width="155" height="192" className="fig-slab-face" />
              {brain
                ? <use href={`#${uid}-brain`} fill={CONTRAST[modality.id].tissue} opacity=".9" />
                : <ellipse cx="77" cy="96" rx="58" ry="76" fill={CONTRAST[modality.id].tissue} opacity=".6" />}
            </g>
            <line x1={ox + 118} y1={oy - 30} x2={ox + 132} y2={oy - 38} className="fig-tick" />
            <text x={ox + 136} y={oy - 38} className="fig-label tone">{modality.id}</text>
          </g>
        )
      })}
      <path d="M384 70 H396 V262 H384" className="fig-wire" />
      <Label x={410} y={132}>4 × 3D VOLUME</Label>
      <Label x={410} y={150} dim>CO-REGISTERED</Label>
      <Label x={410} y={168} dim>SAME VOXEL GRID</Label>
      <Label x={410} y={196} dim>NIFTI INPUT</Label>
    </Frame>
  )
}

/* 02 ------------------------------------------------------------------- */

function Panel({ x, y, title, children }: { x: number; y: number; title: string; children: ReactNode }) {
  return (
    <g transform={`translate(${x} ${y})`}>
      <rect width="238" height="136" className="fig-panel" />
      <text x="12" y="20" className="fig-label">{title}</text>
      {children}
    </g>
  )
}

function PreprocessingFigure({ planes }: FigureProps) {
  const uid = useId().replace(/:/g, '')
  const axial = planes?.find((plane) => plane.id === 'AXIAL')
  const brain = axial?.brain.join(' ')
  const coarse = [0, 1, 2, 3].map((i) => 18 * i)
  const fine = Array.from({ length: 8 }, (_, i) => 9 * i)
  return (
    <Frame label="Preprocessing: orientation, resampling, foreground normalization and cropping">
      {brain && <defs><path id={`${uid}-crop`} d={brain} fillRule="evenodd" /></defs>}

      <Panel x={14} y={16} title="ORIENTATION">
        <g transform="translate(58 92)">
          <Arrow d="M0 0 H46" strong />
          <Arrow d="M0 0 L28 -22" strong />
          <Arrow d="M0 0 V-50" strong />
          <text x="52" y="4" className="fig-label">R</text>
          <text x="32" y="-26" className="fig-label">A</text>
          <text x="-4" y="-56" className="fig-label">S</text>
        </g>
        <rect x="140" y="46" width="46" height="46" className="fig-wire dashed" transform="rotate(-18 163 69)" />
        <rect x="140" y="46" width="46" height="46" className="fig-wire strong" />
        <text x="12" y="124" className="fig-label dim">COMMON ANATOMICAL FRAME</text>
      </Panel>

      <Panel x={268} y={16} title="RESAMPLING">
        <g transform="translate(24 42)">
          <rect width="54" height="54" className="fig-wire" />
          {coarse.map((v) => <line key={`cv${v}`} x1={v} y1="0" x2={v} y2="54" className="fig-grid" />)}
          {[0, 27].map((v) => <line key={`ch${v}`} x1="0" y1={v} x2="54" y2={v} className="fig-grid" />)}
        </g>
        <Arrow d="M92 69 H128" />
        <g transform="translate(142 42)">
          <rect width="63" height="63" className="fig-wire strong" />
          {fine.map((v) => <line key={`fv${v}`} x1={v} y1="0" x2={v} y2="63" className="fig-grid" />)}
          {fine.map((v) => <line key={`fh${v}`} x1="0" y1={v} x2="63" y2={v} className="fig-grid" />)}
        </g>
        <text x="12" y="124" className="fig-label dim">COMMON VOXEL SPACING</text>
      </Panel>

      <Panel x={14} y={168} title="FOREGROUND NORMALIZATION">
        <line x1="20" y1="104" x2="222" y2="104" className="fig-wire" />
        <path d="M24 104 C40 104 48 52 70 54 C92 56 104 96 140 100 C170 103 196 103 214 104" className="fig-wire dashed" />
        <path d="M60 104 C84 104 96 36 122 36 C148 36 160 104 184 104" className="fig-curve" />
        <line x1="122" y1="30" x2="122" y2="108" className="fig-tick" />
        <text x="12" y="124" className="fig-label dim">INTENSITIES SCALED WITHIN THE BRAIN</text>
      </Panel>

      <Panel x={268} y={168} title="CROPPING">
        <rect x="26" y="34" width="120" height="78" className="fig-wire dashed" />
        <g transform="translate(58 36) scale(0.38)">
          {brain
            ? <use href={`#${uid}-crop`} className="fig-fill" />
            : <ellipse cx="77" cy="96" rx="58" ry="76" className="fig-fill" />}
        </g>
        <path d="M54 44 H64 M54 44 V54 M122 44 H112 M122 44 V54 M54 110 H64 M54 110 V100 M122 110 H112 M122 110 V100" className="fig-bracket" />
        <Arrow d="M156 73 H184" />
        <rect x="192" y="44" width="34" height="58" className="fig-wire strong" />
        <text x="12" y="124" className="fig-label dim">CROPPED TO FOREGROUND</text>
      </Panel>
    </Frame>
  )
}

/* 03 ------------------------------------------------------------------- */

const UNET_LEVELS = [0, 1, 2, 3].map((level) => ({
  cy: 112 + level * 42,
  h: 106 - level * 22,
  w: 6 + level * 4,
  x: 50 + level * 44,
}))

function UNetFigure({ animate }: FigureProps) {
  const bottleneck = { cy: 280, h: 24, w: 20 }
  const pairWidth = (w: number) => w * 2 + 4
  const flow = useMemo(() => {
    const points: [number, number][] = [[30, UNET_LEVELS[0].cy]]
    UNET_LEVELS.forEach((level) => points.push([level.x + pairWidth(level.w) / 2, level.cy]))
    points.push([260, bottleneck.cy])
    ;[...UNET_LEVELS].reverse().forEach((level) => points.push([520 - level.x - pairWidth(level.w) / 2, level.cy]))
    points.push([490, UNET_LEVELS[0].cy])
    return `M${points.map(([x, y]) => `${x} ${y}`).join(' L')}`
  }, [bottleneck.cy])

  const pair = (x: number, cy: number, h: number, w: number, key: string) => (
    <g key={key}>
      <rect x={x} y={cy - h / 2} width={w} height={h} className="fig-block" />
      <rect x={x + w + 4} y={cy - h / 2} width={w} height={h} className="fig-block" />
    </g>
  )

  return (
    <Frame label="3D U-Net: encoder, bottleneck and decoder with skip connections">
      {MODALITIES.map((modality, index) => (
        <rect
          key={modality.id}
          x={22 + index * 5}
          y={UNET_LEVELS[0].cy - 53}
          width="3"
          height="106"
          fill={modality.hex}
          opacity=".75"
        />
      ))}
      <Label x={20} y={UNET_LEVELS[0].cy + 70} dim>4 CH</Label>

      {UNET_LEVELS.map((level, index) => {
        const decoderX = 520 - level.x - pairWidth(level.w)
        const skipY = level.cy - level.h / 2 - 9
        return (
          <g key={index}>
            {pair(level.x, level.cy, level.h, level.w, `e${index}`)}
            {pair(decoderX, level.cy, level.h, level.w, `d${index}`)}
            <Arrow d={`M${level.x + pairWidth(level.w)} ${skipY} H${decoderX - 2}`} dashed />
            {index < 3 && (
              <>
                <Arrow d={`M${level.x + pairWidth(level.w) / 2} ${level.cy + level.h / 2 + 2} V${UNET_LEVELS[index + 1].cy} H${UNET_LEVELS[index + 1].x - 3}`} />
                <Arrow d={`M${520 - UNET_LEVELS[index + 1].x} ${UNET_LEVELS[index + 1].cy} H${decoderX + pairWidth(level.w) / 2} V${level.cy + level.h / 2 + 3}`} />
              </>
            )}
          </g>
        )
      })}
      <Arrow d={`M${UNET_LEVELS[3].x + pairWidth(UNET_LEVELS[3].w) / 2} ${UNET_LEVELS[3].cy + UNET_LEVELS[3].h / 2 + 2} V${bottleneck.cy} H${260 - pairWidth(bottleneck.w) / 2 - 3}`} />
      <Arrow d={`M${260 + pairWidth(bottleneck.w) / 2} ${bottleneck.cy} H${520 - UNET_LEVELS[3].x - pairWidth(UNET_LEVELS[3].w) / 2} V${UNET_LEVELS[3].cy + UNET_LEVELS[3].h / 2 + 3}`} />
      {pair(260 - pairWidth(bottleneck.w) / 2, bottleneck.cy, bottleneck.h, bottleneck.w, 'b')}

      {(['edema', 'enhancing', 'core'] as const).map((layer, index) => (
        <rect
          key={layer}
          x={480 + index * 5}
          y={UNET_LEVELS[0].cy - 53}
          width="3"
          height="106"
          fill={LAYERS[layer].hex}
          opacity=".8"
        />
      ))}
      <Label x={500} y={UNET_LEVELS[0].cy + 70} anchor="end" dim>LOGITS</Label>

      <Label x={100} y={306} anchor="middle" dim>ENCODER</Label>
      <Label x={260} y={312} anchor="middle" dim>BOTTLENECK</Label>
      <Label x={420} y={306} anchor="middle" dim>DECODER</Label>
      <Label x={260} y={UNET_LEVELS[0].cy - UNET_LEVELS[0].h / 2 - 15} anchor="middle" dim>SKIP CONNECTIONS</Label>

      {animate && (
        <circle r="3" className="fig-pulse">
          <animateMotion dur="4.2s" repeatCount="indefinite" path={flow} />
        </circle>
      )}
    </Frame>
  )
}

/* 04 ------------------------------------------------------------------- */

function SlidingWindowFigure({ animate }: FigureProps) {
  const columns = [0, 1, 2, 3, 4, 5, 6]
  const rows = [0, 1, 2, 3, 4, 5]
  const windows = [[0, 0], [80, 0], [160, 0], [0, 80], [80, 80], [160, 80], [0, 120], [80, 120], [160, 120]]
  return (
    <Frame label="Sliding-window inference with Gaussian-weighted blending">
      <g transform="translate(30 40)">
        <rect width="280" height="240" className="fig-wire" />
        {columns.map((c) => <line key={`c${c}`} x1={c * 40} y1="0" x2={c * 40} y2="240" className="fig-grid" />)}
        {rows.map((r) => <line key={`r${r}`} x1="0" y1={r * 40} x2="280" y2={r * 40} className="fig-grid" />)}
        {windows.map(([x, y]) => (
          <rect key={`${x}-${y}`} x={x} y={y} width="120" height="120" className="fig-window-ghost" />
        ))}
        <g className={animate ? 'fig-window animate' : 'fig-window'}>
          <rect width="120" height="120" className="fig-window-frame" />
          <rect width="120" height="120" fill="url(#fig-gauss)" />
        </g>
        <text x="0" y="-12" className="fig-label">FULL VOLUME · OVERLAPPING PATCHES</text>
      </g>

      <g transform="translate(350 58)">
        <rect width="120" height="120" className="fig-panel" />
        <rect width="120" height="120" fill="url(#fig-gauss)" />
        <text x="0" y="-12" className="fig-label">PATCH WEIGHT</text>
        <path d="M0 196 C30 196 38 142 60 142 C82 142 90 196 120 196" className="fig-curve" />
        <line x1="0" y1="196" x2="120" y2="196" className="fig-wire" />
        <text x="0" y="222" className="fig-label dim">GAUSSIAN · CENTRE-WEIGHTED</text>
        <text x="0" y="244" className="fig-label dim">BLENDED WHERE PATCHES OVERLAP</text>
      </g>
    </Frame>
  )
}

/* 05 ------------------------------------------------------------------- */

const MAIN_BLOB = 'M60 -6 C82 -46 138 -52 152 -12 C166 26 150 70 110 78 C70 86 30 64 26 30 C22 8 40 20 60 -6 Z'

function PostProcessingFigure({ animate }: FigureProps) {
  const specks = [[176, 40, 9], [18, 116, 7], [168, 112, 6]]
  return (
    <Frame label="Post-processing: connected-component filtering">
      <g transform="translate(20 110)">
        <text x="0" y="-60" className="fig-label">PREDICTED LABEL MAP</text>
        <path d={MAIN_BLOB} className="fig-blob" />
        <text x="84" y="22" className="fig-label dim" textAnchor="middle">C1</text>
        {specks.map(([x, y, r], index) => (
          <g key={index} className={animate ? 'fig-speck animate' : 'fig-speck'} style={{ '--delay': `${index * 0.35}s` } as CSSProperties}>
            <circle cx={x} cy={y} r={r} className="fig-blob" />
            <circle cx={x} cy={y} r={r + 7} className="fig-wire dashed" />
            <text x={x + r + 10} y={y + 3} className="fig-label dim">C{index + 2}</text>
          </g>
        ))}
      </g>

      <Arrow d="M232 160 H286" strong />
      <Label x={259} y={146} anchor="middle" dim>FILTER</Label>

      <g transform="translate(300 110)">
        <text x="0" y="-60" className="fig-label">CLEANED MASK</text>
        <path d={MAIN_BLOB} className="fig-blob strong" />
        {specks.map(([x, y, r], index) => (
          <circle key={index} cx={x} cy={y} r={r} className="fig-removed" />
        ))}
      </g>

      <Label x={20} y={296} dim>CONNECTED COMPONENTS LABELLED · ISOLATED COMPONENTS REMOVED</Label>
    </Frame>
  )
}

/* 06 ------------------------------------------------------------------- */

function ring(count: number, radius: number, cx: number, cy: number, wobble: number) {
  return Array.from({ length: count }, (_, i) => {
    const a = (i / count) * Math.PI * 2
    const r = radius * (1 + wobble * Math.sin(a * 3 + 0.6) + wobble * 0.5 * Math.cos(a * 5))
    return [cx + Math.cos(a) * r, cy + Math.sin(a) * r * 0.92] as [number, number]
  })
}

function meshLines(outer: [number, number][], inner: [number, number][], centre: [number, number]) {
  const segments: string[] = []
  const n = outer.length
  const m = inner.length
  outer.forEach(([x, y], i) => {
    const [nx, ny] = outer[(i + 1) % n]
    segments.push(`M${x.toFixed(1)} ${y.toFixed(1)} L${nx.toFixed(1)} ${ny.toFixed(1)}`)
    const [ix, iy] = inner[Math.round((i / n) * m) % m]
    segments.push(`M${x.toFixed(1)} ${y.toFixed(1)} L${ix.toFixed(1)} ${iy.toFixed(1)}`)
    const [jx, jy] = inner[Math.round(((i + 1) / n) * m) % m]
    segments.push(`M${nx.toFixed(1)} ${ny.toFixed(1)} L${jx.toFixed(1)} ${jy.toFixed(1)}`)
  })
  inner.forEach(([x, y], i) => {
    const [nx, ny] = inner[(i + 1) % m]
    segments.push(`M${x.toFixed(1)} ${y.toFixed(1)} L${nx.toFixed(1)} ${ny.toFixed(1)}`)
    segments.push(`M${x.toFixed(1)} ${y.toFixed(1)} L${centre[0].toFixed(1)} ${centre[1].toFixed(1)}`)
  })
  return segments.join(' ')
}

function MeshFigure(_: FigureProps) {
  const voxels = useMemo(() => {
    const cells: [number, number][] = []
    for (let gx = 0; gx < 13; gx += 1) {
      for (let gy = 0; gy < 13; gy += 1) {
        const x = gx - 6
        const y = gy - 6
        const a = Math.atan2(y, x)
        const r = 5.4 * (1 + 0.1 * Math.sin(a * 3 + 0.6) + 0.05 * Math.cos(a * 5))
        if (Math.hypot(x, y * 1.08) <= r) cells.push([gx, gy])
      }
    }
    return cells
  }, [])
  const dense = useMemo(() => {
    const outer = ring(28, 54, 260, 160, 0.1)
    return meshLines(outer, ring(14, 28, 260, 160, 0.1), [260, 160])
  }, [])
  const sparse = useMemo(() => {
    const outer = ring(11, 54, 430, 160, 0.1)
    return meshLines(outer, ring(5, 26, 430, 160, 0.1), [430, 160])
  }, [])

  return (
    <Frame label="Marching cubes turns the voxel mask into a surface, which is then decimated">
      <g transform="translate(36 101)">
        {voxels.map(([gx, gy]) => (
          <rect key={`${gx}-${gy}`} x={gx * 9} y={gy * 9} width="9" height="9" className="fig-voxel" />
        ))}
      </g>
      <Label x={94} y={250} anchor="middle">VOXEL MASK</Label>

      <Arrow d="M166 160 H194" strong />
      <path d={dense} className="fig-mesh" />
      <Label x={260} y={250} anchor="middle">SURFACE</Label>
      <Label x={180} y={144} anchor="middle" dim>MC</Label>

      <Arrow d="M334 160 H362" strong />
      <path d={sparse} className="fig-mesh strong" />
      <Label x={430} y={250} anchor="middle">DECIMATED MESH</Label>

      <Label x={20} y={40}>MARCHING CUBES → DECIMATION</Label>
      <Label x={20} y={58} dim>ONE SURFACE PER SUB-REGION · BOUNDED TRIANGLE COUNT</Label>
    </Frame>
  )
}

/* 07 ------------------------------------------------------------------- */

const REFERENCE = 'M52 136 C52 86 92 56 136 56 C184 56 220 90 220 136 C220 186 182 214 136 214 C90 214 52 184 52 136 Z'
const PREDICTION = 'M98 162 C96 112 136 84 182 86 C228 88 258 120 258 160 C258 206 222 234 176 234 C130 234 100 208 98 162 Z'

function EvaluationFigure(_: FigureProps) {
  const uid = useId().replace(/:/g, '')
  return (
    <Frame label="Dice measures overlap; HD95 measures boundary distance">
      <defs>
        <clipPath id={`${uid}-ref`}><path d={REFERENCE} /></clipPath>
      </defs>
      <g transform="translate(0 20)">
        <path d={PREDICTION} fill="url(#fig-hatch)" clipPath={`url(#${uid}-ref)`} />
        <path d={REFERENCE} className="fig-wire dashed strong" />
        <path d={PREDICTION} className="fig-curve" />
        <path d="M220 136 L258 160 M216 142 L224 130 M254 166 L262 154" className="fig-measure" />
        <Label x={36} y={46} dim>REFERENCE G</Label>
        <Label x={196} y={258} dim>PREDICTION P</Label>
        <Label x={160} y={156} anchor="middle">P ∩ G</Label>
        <Label x={266} y={140} dim>d</Label>
      </g>

      <g transform="translate(318 64)">
        <text x="0" y="0" className="fig-label">DICE</text>
        <text x="0" y="30" className="fig-formula">2 |P ∩ G|</text>
        <line x1="0" y1="40" x2="104" y2="40" className="fig-wire strong" />
        <text x="0" y="62" className="fig-formula">|P| + |G|</text>
        <text x="0" y="84" className="fig-label dim">OVERLAP · 0–1 · HIGHER IS BETTER</text>

        <text x="0" y="128" className="fig-label">HD95</text>
        <text x="0" y="150" className="fig-label dim">95TH PERCENTILE OF SURFACE</text>
        <text x="0" y="166" className="fig-label dim">DISTANCES d BETWEEN P AND G</text>
        <text x="0" y="188" className="fig-label dim">MILLIMETRES · LOWER IS BETTER</text>
      </g>
    </Frame>
  )
}

export const PIPELINE_FIGURES = [
  MultimodalFigure,
  PreprocessingFigure,
  UNetFigure,
  SlidingWindowFigure,
  PostProcessingFigure,
  MeshFigure,
  EvaluationFigure,
]
