import { Link } from 'react-router-dom'

import SectionViewer, { type Plane } from '../SectionViewer'
import { ROUTES } from '../../lib/links'
import type { TumorLayer } from '../../lib/scene'
import { DISCLAIMER } from './Disclaimer'

export default function FinalCTA({ planes, layers }: { planes: Plane[] | null; layers: Record<TumorLayer, boolean> }) {
  return (
    <section className="final-section" aria-labelledby="final-title">
      <div className="final-grid" />
      <div className="final-copy">
        <div className="eyebrow"><span className="pulse-dot" /> RUN A CASE</div>
        <h2 id="final-title">Bring a case<br />into focus.</h2>
        <p>Upload a co-registered four-modality MRI case to begin a research analysis workflow.</p>
        <div className="final-actions">
          <Link className="button button-primary" to={ROUTES.upload}>Start an Analysis <span className="arrow">→</span></Link>
          <a className="button button-quiet" href="#pipeline">Explore the Pipeline <span>↑</span></a>
        </div>
        <p className="final-note">
          {DISCLAIMER.label.toUpperCase()} · {DISCLAIMER.text.toUpperCase()}
        </p>
      </div>
      <div className="final-mark" aria-hidden="true">
        <SectionViewer plane="SAGITTAL" overlay layers={layers} planes={planes} variant="mark" contrast="FLAIR" />
      </div>
    </section>
  )
}
