// @ts-nocheck — Integrated from landing page; uses looser TS settings (no noUncheckedIndexedAccess)
import { useCallback, useRef, useState, type CSSProperties, type PointerEvent } from 'react'

import SectionViewer, { type Plane } from '../SectionViewer'
import { ProvenanceBadge, SectionIntro } from '../ui'
import { useCoarsePointer, useReducedMotion } from '../../lib/hooks'
import { MODALITIES, type ModalityId } from '../../lib/scene'

/** What each sequence is — not what it diagnoses. */
const COPY: Record<ModalityId, { index: string; description: string; trait: string }> = {
  T1: {
    index: '01',
    description: 'A T1-weighted volume. Fluid appears dark and anatomy is sharply delineated, so it serves as the structural reference the other volumes are aligned to.',
    trait: 'Fluid dark · structural reference',
  },
  T1ce: {
    index: '02',
    description: 'A T1-weighted volume acquired after a contrast agent is given. Regions that take up contrast appear brighter than on the pre-contrast T1.',
    trait: 'Acquired post-contrast',
  },
  T2: {
    index: '03',
    description: 'A T2-weighted volume. Fluid appears bright, which makes differences in water content visible across the section.',
    trait: 'Fluid bright',
  },
  FLAIR: {
    index: '04',
    description: 'A T2-weighted volume with the free-fluid signal suppressed, so bright signal adjacent to fluid spaces can be separated from the fluid itself.',
    trait: 'Free-fluid signal suppressed',
  },
}

function ModalityCard({
  id, hex, title, active, dimmed, planes, onSelect, tilt,
}: {
  id: ModalityId
  hex: string
  title: string
  active: boolean
  dimmed: boolean
  planes: Plane[] | null
  onSelect: (id: ModalityId) => void
  tilt: boolean
}) {
  const card = useRef<HTMLButtonElement>(null)

  const onMove = useCallback((event: PointerEvent<HTMLButtonElement>) => {
    const node = card.current
    if (!node || !tilt) return
    const rect = node.getBoundingClientRect()
    const x = (event.clientX - rect.left) / rect.width - 0.5
    const y = (event.clientY - rect.top) / rect.height - 0.5
    node.style.setProperty('--ry', `${(x * 9).toFixed(2)}deg`)
    node.style.setProperty('--rx', `${(-y * 7).toFixed(2)}deg`)
  }, [tilt])

  const onLeave = useCallback(() => {
    card.current?.style.setProperty('--ry', '0deg')
    card.current?.style.setProperty('--rx', '0deg')
  }, [])

  return (
    <button
      ref={card}
      type="button"
      className={`volume-card${active ? ' active' : ''}${dimmed ? ' dimmed' : ''}`}
      style={{ '--tone': hex } as CSSProperties}
      aria-pressed={active}
      aria-controls="modality-detail"
      onClick={() => onSelect(id)}
      onPointerEnter={(event) => { if (event.pointerType === 'mouse') onSelect(id) }}
      onPointerMove={onMove}
      onPointerLeave={onLeave}
      onFocus={() => onSelect(id)}
    >
      <span className="volume-depth" aria-hidden="true"><i /><i /><i /></span>
      <span className="volume-face">
        <span className="volume-top">
          <span>{COPY[id].index}</span>
          <b>{id}</b>
          <i aria-hidden="true" />
        </span>
        <span className="volume-slice">
          <SectionViewer plane="AXIAL" overlay={false} planes={planes} variant="mark" contrast={id} />
          <span className="volume-scan" aria-hidden="true" />
        </span>
        <span className="volume-caption">{title}</span>
      </span>
    </button>
  )
}

export default function ModalityExplorer({ planes }: { planes: Plane[] | null }) {
  const [selected, setSelected] = useState<ModalityId>('T1')
  const [engaged, setEngaged] = useState(false)
  const coarse = useCoarsePointer()
  const reduced = useReducedMotion()
  const current = MODALITIES.find((item) => item.id === selected) ?? MODALITIES[0]

  const select = useCallback((id: ModalityId) => {
    setSelected(id)
    setEngaged(true)
  }, [])

  return (
    <section className="modality-section section-pad" id="modalities" aria-labelledby="modalities-title">
      <div className="modality-heading">
        <SectionIntro
          number="02"
          id="modalities-title"
          eyebrow="MULTIMODAL INPUT"
          title={<>Four volumes.<br />One spatial language.</>}
          copy="The model receives four co-registered MRI volumes of the same anatomy. Each sequence weights the signal differently — select one to compare."
        />
        <ProvenanceBadge title="SCHEMATIC CONTRAST" detail="SAME SECTION · NOT ACQUIRED MRI" />
      </div>

      <div
        className={`volume-grid${engaged ? ' engaged' : ''}`}
        onPointerLeave={() => setEngaged(false)}
      >
        {MODALITIES.map((modality) => (
          <ModalityCard
            key={modality.id}
            id={modality.id}
            hex={modality.hex}
            title={modality.title}
            active={selected === modality.id}
            dimmed={engaged && selected !== modality.id}
            planes={planes}
            onSelect={select}
            tilt={!coarse && !reduced}
          />
        ))}
      </div>

      <div className="modality-readout" id="modality-detail" aria-live="polite">
        <div className="modality-readout-id" style={{ '--tone': current.hex } as CSSProperties}>
          <span>SELECTED · {COPY[current.id].index} / 04</span>
          <strong key={current.id}>{current.id}</strong>
        </div>
        <p key={`${current.id}-copy`}>{COPY[current.id].description}</p>
        <div className="modality-merge" aria-hidden="true">
          <div className="merge-channels">
            {MODALITIES.map((modality) => (
              <i
                key={modality.id}
                className={modality.id === current.id ? 'on' : ''}
                style={{ background: modality.hex }}
              />
            ))}
          </div>
          <span>{COPY[current.id].trait}</span>
          <b>4 VOLUMES → ONE 4-CHANNEL INPUT</b>
        </div>
      </div>
    </section>
  )
}
