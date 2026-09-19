import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'

import { useSections } from './components/SectionViewer'
import { ArrowIcon, SiteMark } from './components/ui'
import ArchitectureDiagram from './components/sections/ArchitectureDiagram'
import Disclaimer, { DISCLAIMER } from './components/sections/Disclaimer'
import EvaluationPreview from './components/sections/EvaluationPreview'
import FinalCTA from './components/sections/FinalCTA'
import HeroSection from './components/sections/HeroSection'
import ModalityExplorer from './components/sections/ModalityExplorer'
import PipelineStory from './components/sections/PipelineStory'
import Principles from './components/sections/Principles'
import ProductFlow from './components/sections/ProductFlow'
import SegmentationPreview from './components/sections/SegmentationPreview'
import TumorExplorer from './components/sections/TumorExplorer'
import { ROUTES } from './lib/links'
import { LAYER_ORDER, type TumorLayer } from './lib/scene'

import './landing.css'

const NAV = [
  { href: '#overview', label: 'Overview' },
  { href: '#pipeline', label: 'Pipeline' },
  { href: '#explorer', label: '3D Explorer' },
  { href: '#evaluation', label: 'Evaluation' },
  { href: '#architecture', label: 'Architecture' },
]

function useActiveSection() {
  const [active, setActive] = useState('#overview')
  useEffect(() => {
    const targets = NAV
      .map((item) => document.querySelector(item.href))
      .filter((node): node is Element => node !== null)
    if (!targets.length || typeof IntersectionObserver === 'undefined') return
    const observer = new IntersectionObserver((entries) => {
      const hit = entries.filter((entry) => entry.isIntersecting)
      if (hit.length) setActive(`#${hit[hit.length - 1]!.target.id}`)
    }, { rootMargin: '-45% 0px -50% 0px' })
    targets.forEach((node) => observer.observe(node))
    return () => observer.disconnect()
  }, [])
  return active
}

export default function LandingApp() {
  const planes = useSections()
  const activeSection = useActiveSection()
  const [layers, setLayers] = useState<Record<TumorLayer, boolean>>({ core: true, edema: true, enhancing: true })

  const toggleLayer = useCallback((layer: TumorLayer) => {
    setLayers((current) => {
      const next = { ...current, [layer]: !current[layer] }
      // Never leave the viewer with nothing to look at.
      return LAYER_ORDER.some((key) => next[key]) ? next : current
    })
  }, [])

  const isolateLayer = useCallback((layer: TumorLayer) => {
    setLayers((current) => {
      const alone = LAYER_ORDER.every((key) => current[key] === (key === layer))
      return alone
        ? { core: true, edema: true, enhancing: true }
        : { core: layer === 'core', edema: layer === 'edema', enhancing: layer === 'enhancing' }
    })
  }, [])

  return (
    <div className="landing-root">
      <a className="skip-link" href="#modalities">Skip the 3D introduction</a>
      <div className="grain" aria-hidden="true" />

      <header className="nav-shell">
        <a href="#overview" className="brand"><SiteMark /><span>Medical Image<br />Segmentation</span></a>
        <nav className="nav-links" aria-label="Primary">
          {NAV.map((item) => (
            <a key={item.href} href={item.href} aria-current={activeSection === item.href ? 'location' : undefined}>
              {item.label}
            </a>
          ))}
        </nav>
        <div className="nav-tail">
          <span className="nav-status" aria-hidden="true">RESEARCH · DECISION-SUPPORT PROTOTYPE</span>
          <Link to={ROUTES.upload} className="nav-cta">Upload a Case <ArrowIcon glyph="→" /></Link>
        </div>
      </header>

      <main>
        <HeroSection layers={layers} onToggleLayer={toggleLayer} />
        <ModalityExplorer planes={planes} />
        <PipelineStory planes={planes} />
        <SegmentationPreview planes={planes} layers={layers} onToggleLayer={toggleLayer} />
        <TumorExplorer layers={layers} onToggleLayer={toggleLayer} onIsolate={isolateLayer} />
        <EvaluationPreview layers={layers} />
        <Principles />
        <ArchitectureDiagram />
        <ProductFlow planes={planes} layers={layers} />
        <FinalCTA planes={planes} layers={layers} />
      </main>

      <footer>
        <div className="footer-brand"><SiteMark /><span>MEDICAL IMAGE SEGMENTATION</span></div>
        <span>ANATOMY: MNI152 / ICBM152 TEMPLATE SURFACE · LESION IS SYNTHETIC · METRICS ILLUSTRATIVE</span>
        <span>{DISCLAIMER.label.toUpperCase()} — {DISCLAIMER.text.toUpperCase()}</span>
        <span>© 2026</span>
      </footer>

      <Disclaimer />
    </div>
  )
}
