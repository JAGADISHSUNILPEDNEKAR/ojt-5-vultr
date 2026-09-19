import { useRef, type CSSProperties } from 'react'

import { ProvenanceBadge, SectionIntro } from '../ui'
import { useCountUp, useRevealed } from '../../lib/hooks'
import { CASE, ILLUSTRATIVE_METRICS, LAYERS, LAYER_ORDER, type TumorLayer } from '../../lib/scene'

const RING = 2 * Math.PI * 51
/** Axis for the HD95 scale bar; a display range, not a threshold. */
const HD95_AXIS_MM = 10

const mm = (value: string) => Number.parseFloat(value)
const MEAN_DICE = LAYER_ORDER.reduce((sum, layer) => sum + Number(ILLUSTRATIVE_METRICS[layer].dice), 0) / LAYER_ORDER.length
const MEAN_HD95 = LAYER_ORDER.reduce((sum, layer) => sum + mm(ILLUSTRATIVE_METRICS[layer].hd95), 0) / LAYER_ORDER.length

function DiceRing({ start }: { start: boolean }) {
  const value = useCountUp(MEAN_DICE, start)
  return (
    <div className="metric-ring">
      <svg viewBox="0 0 120 120" aria-hidden="true">
        <circle cx="60" cy="60" r="51" />
        <circle className="progress" cx="60" cy="60" r="51" strokeDasharray={`${(value * RING).toFixed(1)} ${RING.toFixed(1)}`} />
      </svg>
      <div>
        <strong>{value.toFixed(2)}</strong>
        <span>MEAN DICE</span>
      </div>
    </div>
  )
}

function DistanceGauge({ start }: { start: boolean }) {
  const value = useCountUp(MEAN_HD95, start)
  return (
    <div className="metric-distance">
      <div className="metric-distance-value">
        <strong>{value.toFixed(1)}</strong><small>mm</small>
      </div>
      <span>MEAN HD95</span>
      <div className="distance-scale" aria-hidden="true">
        <i style={{ width: `${(value / HD95_AXIS_MM) * 100}%` }} />
        {[0, 2, 4, 6, 8, 10].map((tick) => <b key={tick} style={{ left: `${tick * 10}%` }}>{tick}</b>)}
      </div>
    </div>
  )
}

function Row({ layer, start, index, muted }: { layer: TumorLayer; start: boolean; index: number; muted: boolean }) {
  const dice = Number(ILLUSTRATIVE_METRICS[layer].dice)
  const hd95 = mm(ILLUSTRATIVE_METRICS[layer].hd95)
  const shownDice = useCountUp(dice, start, 1200 + index * 180)
  const shownHd = useCountUp(hd95, start, 1200 + index * 180)
  return (
    <div
      className={`eval-table-row ${muted ? 'muted' : ''}`}
      role="row"
      style={{ '--delay': `${index * 90}ms` } as CSSProperties}
    >
      <span role="cell"><i style={{ background: LAYERS[layer].hex }} />{LAYERS[layer].label.toUpperCase()}</span>
      <span role="cell" className="cell-bar">
        <b>{shownDice.toFixed(2)}</b>
        <em><i style={{ width: `${shownDice * 100}%`, background: LAYERS[layer].hex }} /></em>
      </span>
      <span role="cell" className="cell-bar">
        <b>{shownHd.toFixed(1)} mm</b>
        <em><i style={{ width: `${(shownHd / HD95_AXIS_MM) * 100}%` }} /></em>
      </span>
      <span role="cell">{CASE.regions[layer].volumeCm3} cm³</span>
    </div>
  )
}

export default function EvaluationPreview({ layers }: { layers: Record<TumorLayer, boolean> }) {
  const panel = useRef<HTMLDivElement>(null)
  const revealed = useRevealed(panel, 0.2)

  return (
    <section className="evaluation-section section-pad" id="evaluation" aria-labelledby="evaluation-title">
      <div className="evaluation-top">
        <SectionIntro
          number="06"
          id="evaluation-title"
          eyebrow="QUANTITATIVE EVALUATION"
          title={<>Don’t just visualize it.<br /><em>Measure it.</em></>}
          copy="Segmentations are scored against a reference mask with two complementary measures and reviewed next to the volumes they describe. The Dice and HD95 figures below are illustrative example output."
        />
        <ProvenanceBadge title="ILLUSTRATIVE RESULT" detail="EXAMPLE OUTPUT · NOT MODEL PERFORMANCE" />
      </div>

      <div className={`evaluation-panel${revealed ? ' revealed' : ''}`} ref={panel}>
        <div className="metrics-overview">
          <DiceRing start={revealed} />
          <DistanceGauge start={revealed} />
          <dl className="metrics-description">
            <div>
              <dt>DICE <em>↑</em></dt>
              <dd>Volumetric overlap between prediction and reference, from 0 to 1.</dd>
            </div>
            <div>
              <dt>HD95 <em>↓</em></dt>
              <dd>95th-percentile distance between the two boundaries, in millimetres.</dd>
            </div>
          </dl>
        </div>

        <div className="subregion-table" role="table" aria-label="Illustrative per-sub-region evaluation">
          <div className="table-head" role="row">
            <span role="columnheader">SUB-REGION</span>
            <span role="columnheader">DICE ↑</span>
            <span role="columnheader">HD95 ↓ <small>0–{HD95_AXIS_MM} MM AXIS</small></span>
            <span role="columnheader">MESH VOLUME</span>
          </div>
          {LAYER_ORDER.map((layer, index) => (
            <Row key={layer} layer={layer} index={index} start={revealed} muted={!layers[layer]} />
          ))}
        </div>
        <p className="evaluation-footnote">
          EXAMPLE EVALUATION OUTPUT · DICE / HD95 ARE ILLUSTRATIVE · VOLUMES ARE MEASURED FROM THE SYNTHETIC LESION MESHES ON THIS PAGE
        </p>
      </div>
    </section>
  )
}
