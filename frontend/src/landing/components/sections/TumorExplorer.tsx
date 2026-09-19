import { lazy, Suspense, useCallback, useEffect, useRef, useState } from 'react'

import type { SceneHandle } from '../BrainScene'
import { ProvenanceBadge, SectionIntro } from '../ui'
import { useCoarsePointer, useInView, useReducedMotion } from '../../lib/hooks'
import { CASE, LAYERS, LAYER_ORDER, type TumorLayer } from '../../lib/scene'

const BrainScene = lazy(() => import('../BrainScene'))

export default function TumorExplorer({ layers, onToggleLayer, onIsolate }: {
  layers: Record<TumorLayer, boolean>
  onToggleLayer: (layer: TumorLayer) => void
  onIsolate: (layer: TumorLayer) => void
}) {
  const stage = useRef<HTMLDivElement>(null)
  // Mount the second WebGL context only when the visitor gets close, and stop
  // drawing it whenever it is off screen.
  const near = useInView(stage, { margin: '500px 0px', once: true })
  const visible = useInView(stage, { margin: '80px' })
  const coarse = useCoarsePointer()
  const reduced = useReducedMotion()
  const handle = useRef<SceneHandle | null>(null)

  const [hovered, setHovered] = useState<TumorLayer | null>(null)
  const [explode, setExplode] = useState(false)
  const [autoRotate, setAutoRotate] = useState(!reduced)
  const [hint, setHint] = useState(false)
  const hintTimer = useRef(0)

  useEffect(() => { if (reduced) setAutoRotate(false) }, [reduced])
  useEffect(() => () => window.clearTimeout(hintTimer.current), [])

  const showHint = useCallback(() => {
    setHint(true)
    window.clearTimeout(hintTimer.current)
    hintTimer.current = window.setTimeout(() => setHint(false), 1400)
  }, [])

  const shown = LAYER_ORDER.filter((layer) => layers[layer])
  const isolated = shown.length === 1 ? shown[0] : null
  const visibleLabel = shown.length === 3 ? 'All sub-regions' : shown.map((layer) => LAYERS[layer].label).join(' + ')
  const focus = hovered ?? isolated

  return (
    <section className="explorer-section section-pad" id="explorer" aria-labelledby="explorer-title">
      <div className="explorer-copy">
        <SectionIntro
          number="05"
          id="explorer-title"
          eyebrow="3D RECONSTRUCTION · TUMOR EXPLORER"
          title={<>Turn the mask<br />into a structure.</>}
          copy="The predicted sub-regions as decimated surface meshes. Orbit, zoom and pan to see how the enhancing rim wraps the necrotic core and how far the edema extends — relationships a single slice cannot show."
        />

        <div className="layer-controls" role="group" aria-label="Sub-region surfaces">
          <span>SUB-REGION SURFACES</span>
          {LAYER_ORDER.map((layer) => (
            <div
              className={`layer-row ${layers[layer] ? 'active' : ''}`}
              key={layer}
              onMouseEnter={() => setHovered(layer)}
              onMouseLeave={() => setHovered(null)}
            >
              <button
                type="button"
                className="layer-toggle"
                onClick={() => onToggleLayer(layer)}
                aria-pressed={layers[layer]}
              >
                <i style={{ background: LAYERS[layer].hex }} />
                <b>{LAYERS[layer].short}</b>
                <small>{LAYERS[layer].label}</small>
                <span>{CASE.regions[layer].volumeCm3} cm³</span>
              </button>
              <button
                type="button"
                className={`layer-isolate ${isolated === layer ? 'on' : ''}`}
                onClick={() => onIsolate(layer)}
                aria-pressed={isolated === layer}
                aria-label={`${isolated === layer ? 'Show all sub-regions' : `Isolate ${LAYERS[layer].label}`}`}
              >
                {isolated === layer ? 'ALL' : 'ISOLATE'}
              </button>
            </div>
          ))}
        </div>

        <div className="explorer-state">
          <span>SHOWING</span>
          <strong>{visibleLabel}</strong>
          <small>
            {shown.reduce((sum, layer) => sum + CASE.regions[layer].triangles, 0).toLocaleString()} triangles
            · volumes measured from the meshes · synthetic lesion
          </small>
        </div>
      </div>

      <div className="explorer-visual" ref={stage}>
        <div className="scene-shell tumor-scene">
          {near ? (
            <Suspense fallback={<div className="webgl-fallback"><span className="loader-mark" aria-hidden="true" />Loading surfaces…</div>}>
              <BrainScene
                compact
                layers={layers}
                hovered={hovered}
                onHover={setHovered}
                explode={explode}
                autoRotate={autoRotate}
                active={visible}
                coarse={coarse}
                reducedMotion={reduced}
                quality={coarse ? 'low' : 'high'}
                handle={handle}
                onWheelHint={showHint}
              />
            </Suspense>
          ) : (
            <div className="webgl-fallback"><span className="loader-mark" aria-hidden="true" />3D surfaces load on approach</div>
          )}
        </div>

        <div className="explorer-topline">
          <ProvenanceBadge title="INTERACTIVE PREVIEW" detail="NOT LIVE ANALYSIS" />
          <div className="mesh-cursor">
            {coarse ? <>TWO FINGERS TO ORBIT<br /><span>PINCH TO ZOOM</span></> : <>DRAG TO ORBIT · RIGHT-DRAG TO PAN<br /><span>⌘/CTRL + SCROLL TO ZOOM</span></>}
          </div>
        </div>

        {focus && (
          <div className="explorer-hover" role="status">
            <i style={{ background: LAYERS[focus].hex }} />
            <b>{LAYERS[focus].label.toUpperCase()}</b>
            <span>{CASE.regions[focus].volumeCm3} cm³ · {CASE.regions[focus].triangles.toLocaleString()} tri</span>
          </div>
        )}

        <div className={`explorer-hint${hint ? ' show' : ''}`} aria-hidden="true">HOLD ⌘ / CTRL TO ZOOM</div>

        <div className="explorer-toolbar">
          <div className="mesh-meta">
            <span>MARCHING-CUBES SURFACE</span><i /><span>DECIMATED MESH</span>
          </div>
          <div className="instrument-group">
            <button type="button" className={`view-chip ${explode ? 'on' : ''}`} onClick={() => setExplode((value) => !value)} aria-pressed={explode}>
              SEPARATE
            </button>
            <button type="button" className={`view-chip ${autoRotate ? 'on' : ''}`} onClick={() => setAutoRotate((value) => !value)} aria-pressed={autoRotate}>
              ROTATE
            </button>
            <button type="button" className="view-chip stepper" onClick={() => handle.current?.zoom(-1)} aria-label="Zoom out">−</button>
            <button type="button" className="view-chip stepper" onClick={() => handle.current?.zoom(1)} aria-label="Zoom in">＋</button>
            <button type="button" className="view-chip" onClick={() => handle.current?.reset()}>RESET</button>
          </div>
        </div>
      </div>
    </section>
  )
}
