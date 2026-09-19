// @ts-nocheck — Integrated from landing page; uses looser TS settings (no noUncheckedIndexedAccess)
import { useCallback, useEffect, useRef, useState, type CSSProperties, type RefObject } from 'react'

import Visualization from '../Visualization'
import { STAGES, clamp01, type TumorLayer } from '../../lib/scene'

/** The hero pins its visualisation and turns vertical scroll into the ten
 *  states of the pipeline, so the same brain carries the whole narrative.
 *  Progress lives here rather than in App so scrolling the hero never
 *  re-renders the rest of the page. */
function useNarrativeStage(hero: RefObject<HTMLElement>) {
  const [stage, setStage] = useState(0)
  const [progress, setProgress] = useState(0)

  useEffect(() => {
    const node = hero.current
    if (!node) return
    let frame = 0
    const measure = () => {
      frame = 0
      const travel = node.offsetHeight - window.innerHeight
      if (travel <= 120) return
      const next = clamp01(-node.getBoundingClientRect().top / travel)
      setProgress((current) => (Math.abs(current - next) < 0.0005 ? current : next))
      setStage(Math.min(STAGES.length - 1, Math.floor(next * STAGES.length)))
    }
    const onScroll = () => { if (!frame) frame = requestAnimationFrame(measure) }
    measure()
    window.addEventListener('scroll', onScroll, { passive: true })
    window.addEventListener('resize', onScroll)
    return () => {
      if (frame) cancelAnimationFrame(frame)
      window.removeEventListener('scroll', onScroll)
      window.removeEventListener('resize', onScroll)
    }
  }, [hero])

  const goTo = useCallback((index: number) => {
    const node = hero.current
    const travel = node ? node.offsetHeight - window.innerHeight : 0
    if (!node || travel <= 120) {
      // Reduced-motion layout has no scroll track: step the state directly.
      setStage(index)
      setProgress(clamp01((index + 0.001) / STAGES.length))
      return
    }
    window.scrollTo({ top: node.offsetTop + (index / STAGES.length) * travel + 2, behavior: 'smooth' })
  }, [hero])

  return { stage, progress, goTo }
}

export default function HeroSection({ layers, onToggleLayer }: {
  layers: Record<TumorLayer, boolean>
  onToggleLayer: (layer: TumorLayer) => void
}) {
  const heroRef = useRef<HTMLElement>(null)
  const { stage, progress, goTo } = useNarrativeStage(heroRef)
  const total = String(STAGES.length).padStart(2, '0')

  return (
    <section
      className="hero"
      id="overview"
      ref={heroRef}
      aria-labelledby="hero-title"
      style={{ '--stages': STAGES.length } as CSSProperties}
    >
      <div className="hero-inner">
        <div className="hero-copy">
          <div className="eyebrow"><span className="pulse-dot" /> 3D MEDICAL IMAGING · MULTIMODAL AI · RESEARCH PROTOTYPE</div>
          <h1 id="hero-title">See the tumor.<br /><em>Understand</em> the <br />segmentation.</h1>
          <p>An end-to-end research pipeline for 3D brain tumor sub-region segmentation, visualization, and quantitative evaluation.</p>
          <div className="hero-actions">
            <a className="button button-primary" href="#explorer">Explore the 3D Analysis <span className="arrow">→</span></a>
            <a className="button button-quiet" href="#pipeline">View the Pipeline <span>↓</span></a>
          </div>
          <div className="hero-meta" aria-hidden="true">
            <span className="hero-meta-index">{STAGES[stage].number} <em>/ {total}</em></span>
            <i><b style={{ transform: `scaleX(${progress})` }} /></i>
            <span className="hero-meta-title">{STAGES[stage].title}</span>
          </div>
        </div>

        <div className="hero-visual">
          <Visualization
            stage={stage}
            progress={progress}
            layers={layers}
            onToggleLayer={onToggleLayer}
            onStage={goTo}
          />
        </div>
        <div className="hero-scroll" aria-hidden="true"><span>SCROLL TO ADVANCE</span><i /></div>
      </div>
    </section>
  )
}
