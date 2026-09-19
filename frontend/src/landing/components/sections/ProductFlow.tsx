import type { ReactNode } from 'react'
import { Link } from 'react-router-dom'

import SectionViewer, { type Plane } from '../SectionViewer'
import { ArrowIcon, SectionIntro } from '../ui'
import { ROUTES } from '../../lib/links'
import { ILLUSTRATIVE_METRICS, LAYERS, LAYER_ORDER, MODALITIES, type TumorLayer } from '../../lib/scene'

function Card({ index, title, copy, route, children }: {
  index: string; title: string; copy: string; route: string; children: ReactNode
}) {
  return (
    <Link className="product-card" to={route}>
      <div className="product-card-top"><span>{index}</span><code>{route}</code></div>
      <div className="product-preview">{children}</div>
      <h3>{title}</h3>
      <p>{copy}</p>
      <small>OPEN IN WORKSPACE <ArrowIcon /></small>
    </Link>
  )
}

export default function ProductFlow({ planes, layers }: { planes: Plane[] | null; layers: Record<TumorLayer, boolean> }) {
  return (
    <section className="product-section section-pad" id="product" aria-labelledby="product-title">
      <div className="product-heading">
        <SectionIntro
          number="09"
          id="product-title"
          eyebrow="PRODUCT PREVIEW"
          title={<>One pipeline.<br /><em>Three views.</em></>}
          copy="The workspace follows the research workflow — from data upload to a reviewable, evaluated result."
        />
        <ol className="route-trail" aria-label="Application routes">
          {[ROUTES.home, ROUTES.upload, ROUTES.analysis, ROUTES.results].map((route) => (
            <li key={route}><code>{route}</code></li>
          ))}
        </ol>
      </div>

      <div className="product-cards">
        <Card index="01" title="UPLOAD" copy="Upload the four MRI modalities." route={ROUTES.upload}>
          <span className="preview-caption">FOUR VOLUMES REQUIRED</span>
          <ul className="upload-slots">
            {MODALITIES.map((modality) => (
              <li key={modality.id}>
                <i style={{ background: modality.hex }} />
                <b>{modality.id}</b>
                <span>NIFTI</span>
              </li>
            ))}
          </ul>
        </Card>

        <Card index="02" title="ANALYZE" copy="Inspect 2D slices and the 3D segmentation." route={ROUTES.analysis}>
          <span className="preview-caption">SLICE + MESH REVIEW</span>
          <div className="analyze-split">
            <SectionViewer plane="CORONAL" overlay layers={layers} planes={planes} variant="mark" contrast="FLAIR" />
            <SectionViewer plane="SAGITTAL" overlay layers={layers} planes={planes} variant="mark" contrast="T1ce" />
          </div>
        </Card>

        <Card index="03" title="EVALUATE" copy="Review Dice, HD95, volume and model provenance." route={ROUTES.results}>
          <span className="preview-caption">METRICS + PROVENANCE · ILLUSTRATIVE</span>
          <div className="evaluate-bars" aria-hidden="true">
            {LAYER_ORDER.map((layer) => (
              <div key={layer}>
                <span>{LAYERS[layer].short}</span>
                <em><i style={{ background: LAYERS[layer].hex, width: `${Number(ILLUSTRATIVE_METRICS[layer].dice) * 100}%` }} /></em>
                <b>{ILLUSTRATIVE_METRICS[layer].dice}</b>
              </div>
            ))}
            <p><span>CHECKPOINT</span><b>PROVENANCE RECORDED</b></p>
          </div>
        </Card>
      </div>
    </section>
  )
}
