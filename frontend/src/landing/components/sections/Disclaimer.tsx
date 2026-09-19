export const DISCLAIMER = {
  label: 'Research / decision-support prototype',
  text: 'Not a diagnostic device. Not clinically validated.',
} as const

/** Persistent status strip. It is a note, not an alert: always readable,
 *  never alarming, and present at every scroll position. */
export default function Disclaimer() {
  return (
    <aside className="persistent-disclaimer" role="note" aria-label="Disclaimer">
      <i aria-hidden="true" />
      <b>{DISCLAIMER.label}</b>
      <span>{DISCLAIMER.text}</span>
    </aside>
  )
}
