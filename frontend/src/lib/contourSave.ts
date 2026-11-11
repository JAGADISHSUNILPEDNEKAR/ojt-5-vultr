/**
 * Serialize a working correction through the Item 9 writer.
 *
 * The object passed to `writeNifti` borrows the model volume's shape, affine,
 * spacing and retained header, and substitutes the working voxel buffer.
 * The model volume's own `data` array is not replaced and not written.
 */

import type { NiftiVolume } from "../types/viewer";
import { MaskEditError, unexpectedWireLabels } from "./maskEdit";
import { writeNifti } from "./niftiWriter";

export function buildCorrectionBytes(model: NiftiVolume, working: Float32Array): Uint8Array {
  if (working.length !== model.data.length) {
    throw new MaskEditError("The working mask length does not match the model mask.");
  }
  if (
    working.length !== model.shape[0] * model.shape[1] * model.shape[2]
  ) {
    throw new MaskEditError("The working mask length does not match the model mask shape.");
  }
  const unexpected = unexpectedWireLabels(working);
  if (unexpected.length > 0) {
    throw new MaskEditError(
      `The working mask contains label ${unexpected.join(", ")} outside {0, 1, 2, 4}. ` +
        "It was not remapped and was not written.",
    );
  }
  return writeNifti({ ...model, data: working }, { role: "correction", gzip: true });
}

export function correctionUploadFile(model: NiftiVolume, working: Float32Array): File {
  const bytes = buildCorrectionBytes(model, working);
  const payload = new ArrayBuffer(bytes.byteLength);
  new Uint8Array(payload).set(bytes);
  return new File([payload], "correction.nii.gz", { type: "application/gzip" });
}
