/**
 * Fixed sentences shared with backend/app/dicom/contract.py.
 * The study disclaimer itself comes from the server. These constants exist
 * so the display note and the required sentences cannot drift from §7.14 and §7.17.
 */

export const DISCLAIMER_PREFIX =
  "This study was converted and preprocessed to the input contract the models were trained on: ";

export const DISCLAIMER_REST =
  "Preprocessing changes the images the models see. Segmentation accuracy on studies converted this way has not been separately validated against the published evaluation, which used already-preprocessed research data. Check the input-similarity result for this case before relying on anything below.";

export const DISPLAY_CALIBRATION_NOTE =
  "This viewer runs on an uncalibrated display. It does not implement the DICOM Part 14 Grayscale Standard Display Function, and the browser's own colour management is outside its control. Subtle low-contrast findings may not be visible here that are visible on a calibrated diagnostic display. This is a limitation of the platform, not a setting.";
