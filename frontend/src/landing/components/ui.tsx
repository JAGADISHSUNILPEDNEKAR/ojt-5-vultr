import type { ReactNode } from 'react'

export function ArrowIcon({ glyph = '↗' }: { glyph?: string }) {
  return <span aria-hidden="true" className="arrow">{glyph}</span>
}

export function SiteMark() {
  return <span className="site-mark" aria-hidden="true"><i /><i /><i /></span>
}

export function SectionIntro({ eyebrow, title, copy, number, id }: {
  eyebrow: string
  title: ReactNode
  copy?: ReactNode
  number?: string
  id?: string
}) {
  return (
    <div className="section-intro">
      <div className="section-kicker"><span>{number}</span>{eyebrow}</div>
      <h2 id={id}>{title}</h2>
      {copy && <p>{copy}</p>}
    </div>
  )
}

/** Small left-ruled label used wherever a figure must say what it is not. */
export function ProvenanceBadge({ title, detail, live = false }: { title: string; detail: string; live?: boolean }) {
  return (
    <div className="preview-badge">
      <i className={live ? 'live' : ''} /> {title}<br /><span>{detail}</span>
    </div>
  )
}
