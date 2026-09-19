import { memo, useEffect, useId, useMemo, useState } from 'react'

import { CONTRAST } from '../lib/contrast'
import { LAYERS, LAYER_ORDER, type ModalityId, type TumorLayer } from '../lib/scene'

export type PlaneId = 'AXIAL' | 'CORONAL' | 'SAGITTAL'

export type Plane = {
  id: PlaneId
  axis: string
  mm: number
  viewBox: [number, number, number, number]
  labels: [string, string, string, string]
  brain: string[]
  core: string[]
  edema: string[]
  enhancing: string[]
}

let cache: Promise<Plane[]> | null = null

export function loadSections() {
  if (!cache) {
    cache = fetch('/models/sections.json')
      .then((response) => response.json())
      .then((data: { planes: Plane[] }) => data.planes)
      .catch(() => [])
  }
  return cache
}

/** Real contours taken through the same mesh the hero renders — the outline is
 *  the MNI152 cortical surface cut at the lesion centroid, not an illustration. */
export function useSections() {
  const [planes, setPlanes] = useState<Plane[] | null>(null)
  useEffect(() => {
    let alive = true
    loadSections().then((result) => { if (alive) setPlanes(result) })
    return () => { alive = false }
  }, [])
  return planes
}

const ALL_LAYERS: Record<TumorLayer, boolean> = { core: true, edema: true, enhancing: true }

function SectionViewer({
  plane, overlay, layers, planes, variant = 'full', contrast,
}: {
  plane: PlaneId
  overlay: boolean
  layers?: Record<TumorLayer, boolean>
  planes: Plane[] | null
  variant?: 'full' | 'mark'
  /** Render the schematic grey-level treatment of one input sequence. */
  contrast?: ModalityId
}) {
  const uid = useId().replace(/:/g, '')
  const data = useMemo(
    () => planes?.find((item) => item.id === plane) ?? null,
    [planes, plane],
  )
  const brainPath = useMemo(() => data?.brain.join(' ') ?? '', [data])

  if (!data) {
    return <div className={`section-view section-view-${variant} is-loading`} aria-hidden="true" />
  }

  const [, , width, height] = data.viewBox
  const visible = layers ?? ALL_LAYERS
  const tone = contrast ? CONTRAST[contrast] : null

  return (
    <div className={`section-view section-view-${variant}${tone ? ' section-view-contrast' : ''}`}>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`${contrast ? `${contrast} schematic, ` : ''}${data.axis} section at ${data.mm} millimetres`}
      >
        <defs>
          <radialGradient id={`sv-bg-${uid}`} cx="50%" cy="46%" r="62%">
            <stop offset="0%" stopColor={tone ? '#11171a' : '#28353c'} />
            <stop offset="62%" stopColor={tone ? '#0b1013' : '#141c21'} />
            <stop offset="100%" stopColor="#0a0e12" />
          </radialGradient>
          <clipPath id={`sv-clip-${uid}`}>
            <path d={brainPath} fillRule="evenodd" />
          </clipPath>
          {tone && (
            <filter id={`sv-soft-${uid}`} x="-10%" y="-10%" width="120%" height="120%">
              <feGaussianBlur stdDeviation="1.1" />
            </filter>
          )}
        </defs>

        <rect width={width} height={height} fill={`url(#sv-bg-${uid})`} />

        {tone ? (
          <>
            {/* Fluid first: a thick round stroke closes the sulci so the gaps
                between gyri read as fluid-filled, then tissue is laid over it. */}
            <path d={brainPath} fill={tone.fluid} stroke={tone.fluid} strokeWidth="3" strokeLinejoin="round" filter={`url(#sv-soft-${uid})`} />
            <path d={brainPath} fill={tone.tissue} fillRule="evenodd" />
            <g clipPath={`url(#sv-clip-${uid})`} filter={`url(#sv-soft-${uid})`}>
              {LAYER_ORDER.map((layer) => (
                data[layer]?.length
                  ? <path key={layer} d={data[layer].join(' ')} fill={tone.lesion[layer]} fillRule="evenodd" />
                  : null
              ))}
            </g>
            <path d={brainPath} fill="none" stroke={tone.outline} strokeWidth=".35" fillRule="evenodd" />
          </>
        ) : (
          <>
            {/* Parenchyma: one path, even-odd, so the sulcal spaces stay dark. */}
            <path className="sv-tissue" d={brainPath} fillRule="evenodd" />
            <g clipPath={`url(#sv-clip-${uid})`}>
              <path className="sv-grain" d={brainPath} fillRule="evenodd" />
            </g>
            <path className="sv-outline" d={brainPath} fillRule="evenodd" />
          </>
        )}

        {overlay && LAYER_ORDER.map((layer) => (
          visible[layer] && data[layer]?.length
            ? (
              <path
                key={layer}
                className="sv-region"
                d={data[layer].join(' ')}
                fillRule="evenodd"
                style={{ '--region': LAYERS[layer].hex } as React.CSSProperties}
              />
            )
            : null
        ))}
      </svg>

      {variant === 'full' && (
        <>
          <span className="sv-corner sv-tl">{data.axis.toUpperCase()}</span>
          <span className="sv-corner sv-tr">{data.mm > 0 ? '+' : ''}{data.mm} mm</span>
          <span className="sv-corner sv-bl">{data.labels[0]}</span>
          <span className="sv-corner sv-br">{data.labels[1]}</span>
          <span className="sv-orient sv-top">{data.labels[2]}</span>
          <span className="sv-orient sv-bottom">{data.labels[3]}</span>
        </>
      )}
    </div>
  )
}

export default memo(SectionViewer)
