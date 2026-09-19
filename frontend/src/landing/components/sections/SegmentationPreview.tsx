import { useState } from 'react'

import SectionViewer, { type Plane, type PlaneId } from '../SectionViewer'
import { ProvenanceBadge, SectionIntro } from '../ui'
import { LAYERS, LAYER_ORDER, type TumorLayer } from '../../lib/scene'

const PLANES: PlaneId[] = ['AXIAL', 'CORONAL', 'SAGITTAL']

export default function SegmentationPreview({ planes, layers, onToggleLayer }: {
  planes: Plane[] | null
  layers: Record<TumorLayer, boolean>
  onToggleLayer: (layer: TumorLayer) => void
}) {
  const [plane, setPlane] = useState<PlaneId>('AXIAL')
  const [overlay, setOverlay] = useState(true)

  return (
    <section className="slices-section section-pad" id="inspection" aria-labelledby="inspection-title">
      <div className="slices-heading">
        <SectionIntro
          number="04"
          id="inspection-title"
          eyebrow="SEGMENTATION · ORTHOGONAL REVIEW"
          title={<>See the difference.<br />Keep the context.</>}
          copy="One section through the lesion centroid on three orthogonal planes: the input on the left, the predicted sub-regions over it on the right. Contours are cut from the same surfaces the 3D views render."
        />
        <ProvenanceBadge title="INTERACTIVE PREVIEW" detail="NOT LIVE ANALYSIS · SYNTHETIC LESION" />
      </div>

      <div className="slice-controls">
        <div className="segmented-control" role="group" aria-label="Section plane">
          {PLANES.map((item) => (
            <button
              type="button"
              className={plane === item ? 'active' : ''}
              onClick={() => setPlane(item)}
              aria-pressed={plane === item}
              key={item}
            >
              {item}
            </button>
          ))}
        </div>
        <button
          type="button"
          className={`overlay-switch ${overlay ? 'active' : ''}`}
          onClick={() => setOverlay(!overlay)}
          aria-pressed={overlay}
        >
          <i aria-hidden="true" /><span>SEGMENTATION OVERLAY</span><b>{overlay ? 'ON' : 'OFF'}</b>
        </button>
      </div>

      <div className="slice-compare">
        <div className="slice-panel">
          <div className="panel-label"><span>01</span><b>MRI SLICE</b><small>FLAIR · SCHEMATIC</small></div>
          <SectionViewer plane={plane} overlay={false} planes={planes} contrast="FLAIR" />
        </div>
        <div className="compare-arrow" aria-hidden="true"><span>PREDICTED<br />MASK</span><i>→</i></div>
        <div className="slice-panel predicted">
          <div className="panel-label"><span>02</span><b>SEGMENTATION OVERLAY</b><small>{overlay ? 'SUB-REGIONS' : 'OVERLAY OFF'}</small></div>
          <SectionViewer plane={plane} overlay={overlay} layers={layers} planes={planes} contrast="FLAIR" />
          <div className="slice-legend" role="group" aria-label="Sub-region visibility">
            {LAYER_ORDER.map((layer) => (
              <button
                type="button"
                key={layer}
                className={layers[layer] ? 'on' : ''}
                onClick={() => onToggleLayer(layer)}
                aria-pressed={layers[layer]}
                disabled={!overlay}
              >
                <i style={{ background: LAYERS[layer].hex }} />{LAYERS[layer].short}
              </button>
            ))}
          </div>
        </div>
      </div>
    </section>
  )
}
