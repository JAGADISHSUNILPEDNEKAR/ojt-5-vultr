import { useRef, type CSSProperties } from 'react'

import { SectionIntro } from '../ui'
import { useRevealed } from '../../lib/hooks'

/** Each pillar names the artefacts that make the claim checkable. */
const PILLARS = [
  {
    number: '01', title: 'REPRODUCIBLE', detail: 'Config-driven training and evaluation.',
    trace: ['CONFIG', 'TRAIN', 'EVALUATE'],
    note: 'Runs are defined by configuration, not by hand-edited code.',
  },
  {
    number: '02', title: 'TRACEABLE', detail: 'Checkpoint provenance and documented metrics.',
    trace: ['CHECKPOINT', 'PROVENANCE', 'METRICS'],
    note: 'Every result can be traced to the checkpoint that produced it.',
  },
  {
    number: '03', title: 'INSPECTABLE', detail: '2D slices + 3D mesh + quantitative evaluation.',
    trace: ['2D SLICES', '3D MESH', 'METRICS'],
    note: 'A prediction is reviewed three ways, never as a single number.',
  },
]

export default function Principles() {
  const grid = useRef<HTMLDivElement>(null)
  const revealed = useRevealed(grid, 0.3)
  return (
    <section className="principles-section section-pad" id="principles" aria-labelledby="principles-title">
      <SectionIntro
        number="07"
        id="principles-title"
        eyebrow="TRANSPARENCY / REPRODUCIBILITY"
        title={<>Built to be<br /><em>inspected.</em></>}
        copy="This is a research pipeline, not a black-box AI demonstration."
      />
      <div className={`principle-grid${revealed ? ' revealed' : ''}`} ref={grid}>
        {PILLARS.map((pillar, index) => (
          <article key={pillar.number} style={{ '--delay': `${index * 140}ms` } as CSSProperties}>
            <span>{pillar.number}</span>
            <ol className="principle-trace" aria-label={pillar.trace.join(' to ')}>
              {pillar.trace.map((step) => <li key={step}><i aria-hidden="true" />{step}</li>)}
            </ol>
            <h3>{pillar.title}</h3>
            <p>{pillar.detail}</p>
            <small>{pillar.note}</small>
          </article>
        ))}
      </div>
    </section>
  )
}
