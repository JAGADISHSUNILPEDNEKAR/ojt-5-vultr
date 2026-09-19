import type { ModalityId, TumorLayer } from './scene'

/**
 * Schematic grey-level treatment for the four input sequences. It encodes only
 * the textbook behaviour each sequence is named for — fluid dark on T1 and
 * FLAIR, fluid bright on T2, contrast uptake on T1ce — applied to the same
 * contours. It is an illustration of "four co-registered volumes", not
 * acquired MRI, and is labelled that way wherever it appears.
 */
export type Contrast = {
  /** cerebrospinal fluid: sulci, ventricles, subarachnoid space */
  fluid: string
  tissue: string
  outline: string
  lesion: Record<TumorLayer, string>
}

export const CONTRAST: Record<ModalityId, Contrast> = {
  T1: {
    fluid: '#0d1113',
    tissue: '#7a8386',
    outline: 'rgba(196, 208, 210, .38)',
    lesion: { edema: 'rgba(38, 44, 47, .32)', enhancing: 'rgba(52, 58, 61, .34)', core: 'rgba(16, 20, 22, .62)' },
  },
  T1ce: {
    fluid: '#0d1113',
    tissue: '#7a8386',
    outline: 'rgba(196, 208, 210, .38)',
    lesion: { edema: 'rgba(38, 44, 47, .28)', enhancing: 'rgba(238, 242, 242, .82)', core: 'rgba(14, 18, 20, .78)' },
  },
  T2: {
    fluid: '#aab4b7',
    tissue: '#555d60',
    outline: 'rgba(222, 230, 232, .5)',
    lesion: { edema: 'rgba(204, 213, 215, .56)', enhancing: 'rgba(150, 159, 161, .42)', core: 'rgba(226, 233, 235, .78)' },
  },
  FLAIR: {
    fluid: '#0c1012',
    tissue: '#697275',
    outline: 'rgba(170, 182, 185, .3)',
    lesion: { edema: 'rgba(224, 231, 233, .72)', enhancing: 'rgba(172, 180, 182, .46)', core: 'rgba(86, 94, 97, .52)' },
  },
}
