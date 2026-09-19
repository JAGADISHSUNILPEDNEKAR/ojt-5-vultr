// @ts-nocheck — Integrated from landing page; uses looser TS settings (no noUncheckedIndexedAccess)
import { useEffect, useRef, useState, type RefObject } from 'react'

function subscribeMedia(query: string, onChange: (matches: boolean) => void) {
  const list = window.matchMedia(query)
  onChange(list.matches)
  const listener = () => onChange(list.matches)
  list.addEventListener('change', listener)
  return () => list.removeEventListener('change', listener)
}

export function useMediaQuery(query: string) {
  const [matches, setMatches] = useState(() => (
    typeof window !== 'undefined' && window.matchMedia(query).matches
  ))
  useEffect(() => subscribeMedia(query, setMatches), [query])
  return matches
}

export const useReducedMotion = () => useMediaQuery('(prefers-reduced-motion: reduce)')
export const useCoarsePointer = () => useMediaQuery('(pointer: coarse)')

/**
 * True while the element is within `margin` of the viewport and the document
 * is visible. Used to pause WebGL rendering and to defer mounting canvases.
 */
export function useInView<T extends Element>(
  ref: RefObject<T>,
  { margin = '0px', once = false, threshold = 0 }: { margin?: string; once?: boolean; threshold?: number } = {},
) {
  const [inView, setInView] = useState(false)
  const [pageVisible, setPageVisible] = useState(true)

  useEffect(() => {
    const node = ref.current
    if (!node || typeof IntersectionObserver === 'undefined') {
      setInView(true)
      return
    }
    const observer = new IntersectionObserver(([entry]) => {
      setInView(entry.isIntersecting)
      if (entry.isIntersecting && once) observer.disconnect()
    }, { rootMargin: margin, threshold })
    observer.observe(node)
    return () => observer.disconnect()
  }, [ref, margin, once, threshold])

  useEffect(() => {
    if (once) return
    const update = () => setPageVisible(document.visibilityState !== 'hidden')
    update()
    document.addEventListener('visibilitychange', update)
    return () => document.removeEventListener('visibilitychange', update)
  }, [once])

  return inView && pageVisible
}

/** Latches to true the first time the element enters the viewport. */
export function useRevealed<T extends Element>(ref: RefObject<T>, threshold = 0.25) {
  return useInView(ref, { once: true, threshold })
}

/** Eases a number from 0 to `target` once `start` is true. */
export function useCountUp(target: number, start: boolean, duration = 1400) {
  const reduced = useReducedMotion()
  const [value, setValue] = useState(0)
  const frame = useRef(0)

  useEffect(() => {
    if (!start) return
    if (reduced) {
      setValue(target)
      return
    }
    const began = performance.now()
    const tick = (now: number) => {
      const t = Math.min(1, (now - began) / duration)
      const eased = 1 - Math.pow(1 - t, 3)
      setValue(target * eased)
      if (t < 1) frame.current = requestAnimationFrame(tick)
    }
    frame.current = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame.current)
  }, [target, start, duration, reduced])

  return value
}
