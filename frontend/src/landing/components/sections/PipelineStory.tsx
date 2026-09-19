// @ts-nocheck — Integrated from landing page; uses looser TS settings (no noUncheckedIndexedAccess)
import { useCallback, useEffect, useRef, useState, type CSSProperties } from 'react'

import type { Plane } from '../SectionViewer'
import { SectionIntro } from '../ui'
import { FigureDefs, PIPELINE_FIGURES } from './PipelineFigures'
import { useInView, useMediaQuery, useReducedMotion } from '../../lib/hooks'
import { clamp01 } from '../../lib/scene'

const STEPS = [
  {
    number: '01', title: 'Multimodal MRI', detail: ['T1', 'T1ce', 'T2', 'FLAIR'],
    input: 'Four MRI volumes · NIfTI', output: 'Four acquired volumes',
  },
  {
    number: '02', title: 'Preprocessing', detail: ['Orientation', 'Resampling', 'Foreground normalization', 'Cropping'],
    input: 'Acquired volumes', output: 'Normalized voxel grid',
  },
  {
    number: '03', title: '3D U-Net', detail: ['Custom architecture', 'InstanceNorm3d', 'Dice + Cross-Entropy'],
    input: '4-channel patch', output: 'Voxel-wise class logits',
  },
  {
    number: '04', title: 'Sliding-window inference', detail: ['Gaussian-weighted blending'],
    input: 'Overlapping patches', output: 'Full-volume prediction',
  },
  {
    number: '05', title: 'Post-processing', detail: ['Connected-component filtering'],
    input: 'Predicted label map', output: 'Cleaned segmentation mask',
  },
  {
    number: '06', title: '3D mesh', detail: ['Marching cubes', 'Decimated surface mesh'],
    input: 'Sub-region masks', output: 'Decimated surfaces',
  },
  {
    number: '07', title: 'Evaluation', detail: ['Dice', 'Hausdorff95'],
    input: 'Prediction + reference', output: 'Quantitative report',
  },
]

function StepFigure({ index, planes, animate }: { index: number; planes: Plane[] | null; animate: boolean }) {
  const Figure = PIPELINE_FIGURES[index]
  return <Figure planes={planes} animate={animate} />
}

function StageCard({ index, planes, animate }: { index: number; planes: Plane[] | null; animate: boolean }) {
  const card = useRef<HTMLLIElement>(null)
  const visible = useInView(card, { margin: '-15% 0px' })
  const step = STEPS[index]
  return (
    <li ref={card} className={`pipeline-card${visible ? ' active' : ''}`}>
      <div className="pipeline-card-head">
        <span>{step.number}</span>
        <strong>{step.title}</strong>
      </div>
      <p>{step.detail.join(' · ')}</p>
      <div className="pipeline-card-figure">
        <StepFigure index={index} planes={planes} animate={animate && visible} />
      </div>
      <div className="stage-io"><span>{step.input}</span><i aria-hidden="true" /><b>{step.output}</b></div>
    </li>
  )
}

export default function PipelineStory({ planes }: { planes: Plane[] | null }) {
  const section = useRef<HTMLElement>(null)
  const compact = useMediaQuery('(max-width: 980px)')
  const reduced = useReducedMotion()
  const scrollDriven = !compact && !reduced
  const [active, setActive] = useState(0)
  const [progress, setProgress] = useState(0)
  const onScreen = useInView(section)

  useEffect(() => {
    const node = section.current
    if (!node || !scrollDriven) return
    let frame = 0
    const measure = () => {
      frame = 0
      const travel = node.offsetHeight - window.innerHeight
      if (travel <= 0) return
      const next = clamp01(-node.getBoundingClientRect().top / travel)
      setProgress(next)
      setActive(Math.min(STEPS.length - 1, Math.floor(next * STEPS.length)))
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
  }, [scrollDriven])

  const goTo = useCallback((index: number) => {
    const node = section.current
    if (!node || !scrollDriven) {
      setActive(index)
      return
    }
    const travel = node.offsetHeight - window.innerHeight
    window.scrollTo({ top: node.offsetTop + ((index + 0.5) / STEPS.length) * travel, behavior: 'smooth' })
  }, [scrollDriven])

  const step = STEPS[active]
  const railFill = scrollDriven ? progress : (active + 1) / STEPS.length

  return (
    <section
      className={`pipeline-section${scrollDriven ? ' is-scroll' : ''}`}
      id="pipeline"
      ref={section}
      aria-labelledby="pipeline-title"
      style={{ '--steps': STEPS.length } as CSSProperties}
    >
      <FigureDefs />
      <div className="pipeline-sticky">
        <div className="pipeline-heading">
          <SectionIntro
            number="03"
            id="pipeline-title"
            eyebrow="COMPUTATIONAL PIPELINE"
            title={<>A measurable path<br />from volume to mesh.</>}
            copy="Every stage is explicit: a research workflow that can be inspected from input preparation through quantitative evaluation."
          />
          {!compact && (
            <p className="pipeline-side-note" aria-hidden="true">
              STAGE <b>{step.number}</b> / 07<br />
              <span>{scrollDriven ? 'SCROLL OR SELECT A STAGE' : 'SELECT A STAGE'}</span>
            </p>
          )}
        </div>

        {compact ? (
          <ol className="pipeline-cards">
            {STEPS.map((item, index) => (
              <StageCard key={item.number} index={index} planes={planes} animate={!reduced} />
            ))}
          </ol>
        ) : (
          <div className="pipeline-body">
            <ol className="pipeline-rail" style={{ '--fill': railFill } as CSSProperties}>
              {STEPS.map((item, index) => (
                <li key={item.number}>
                  <button
                    type="button"
                    className={`rail-step${index === active ? ' active' : ''}${index < active ? ' passed' : ''}`}
                    onClick={() => goTo(index)}
                    aria-current={index === active ? 'step' : undefined}
                  >
                    <span className="rail-node" aria-hidden="true" />
                    <span className="rail-number">{item.number}</span>
                    <strong>{item.title}</strong>
                    <small>{item.detail.join(' · ')}</small>
                  </button>
                </li>
              ))}
            </ol>

            <figure className="pipeline-view" aria-live="polite">
              <div className="pipeline-view-head">
                <span>{step.number}</span>
                <b>{step.title.toUpperCase()}</b>
                <div className="pipeline-tags">
                  {step.detail.map((tag) => <i key={tag}>{tag}</i>)}
                </div>
              </div>
              <div className="pipeline-view-figure">
                {STEPS.map((item, index) => (
                  <div
                    key={item.number}
                    className={`pipeline-figure-item${index === active ? ' active' : ''}`}
                    aria-hidden={index !== active}
                  >
                    {Math.abs(index - active) <= 1 && (
                      <StepFigure index={index} planes={planes} animate={!reduced && onScreen && index === active} />
                    )}
                  </div>
                ))}
              </div>
              <figcaption className="stage-io">
                <span>IN · {step.input}</span>
                <i aria-hidden="true" />
                <b>OUT · {step.output}</b>
              </figcaption>
            </figure>
          </div>
        )}
      </div>
    </section>
  )
}
