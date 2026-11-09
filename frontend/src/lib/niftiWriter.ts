/**
 * Write a parsed NIfTI volume back to `.nii` or `.nii.gz` bytes.
 *
 * The header is the one the reader retained. It is not rebuilt from spacing,
 * and the affine is not recomputed. Unchanged voxels are the original payload
 * bytes. An edited volume is re-encoded into the source datatype only when
 * every stored value survives the reader's float32 view exactly.
 *
 * Correction masks use the canonical BraTS wire labels already stored on the
 * volume (`BRATS_LABELS`: 0 background, 1 NCR, 2 edema, 4 enhancing tumour).
 * This does not apply a second mapping. `labelConvention.ts` explains how a
 * ground-truth file's 3 or 4 was read for scoring; a correction is not that
 * path, and label 3 is rejected here because `correction_service.py` rejects it.
 */

import * as nifti from "nifti-reader-js";
import * as pako from "pako";

import {
  NIFTI_DATATYPE,
  bitsForNiftiDatatype,
  decodeLittleEndianVoxels,
  niftiAffine,
  niftiVersionOf,
  readNiftiSrows,
} from "./nifti";
import { BRATS_LABELS, type NiftiSource, type NiftiVolume } from "../types/viewer";

export class NiftiWriteError extends Error {
  readonly code: string;

  constructor(code: string, message: string) {
    super(message);
    this.name = "NiftiWriteError";
    this.code = code;
  }
}

export interface WriteNiftiOptions {
  /** Gzip the NIfTI bytes. Correction uploads are stored as `.nii.gz` and need this. */
  gzip?: boolean;
  /**
   * `correction` requires every voxel to be a canonical BraTS label
   * `{0, 1, 2, 4}`. `volume` writes the stored values as they are.
   */
  role?: "volume" | "correction";
}

const REWRITABLE = new Set<number>([
  NIFTI_DATATYPE.UINT8,
  NIFTI_DATATYPE.INT16,
  NIFTI_DATATYPE.INT32,
  NIFTI_DATATYPE.FLOAT32,
  NIFTI_DATATYPE.UINT16,
]);

const SINGULAR_DET = 1e-12;

/**
 * Serialize `volume` to NIfTI bytes. Does not modify `volume`.
 * Returns the uncompressed file, or a gzip stream when `gzip` is set.
 */
export function writeNifti(volume: NiftiVolume, options?: WriteNiftiOptions): Uint8Array {
  const role = options?.role ?? "volume";
  if (role !== "volume" && role !== "correction") {
    throw new NiftiWriteError("INVALID_ROLE", "NIfTI write role must be volume or correction.");
  }
  const source = volume.source;
  if (!source) {
    throw new NiftiWriteError(
      "MISSING_SOURCE",
      "This volume has no retained NIfTI header, so it cannot be written without inventing one.",
    );
  }

  const header = rereadHeader(source);
  assertSourceMatchesHeader(source, header);
  if (!header.littleEndian) {
    throw new NiftiWriteError(
      "UNSUPPORTED_ENDIAN",
      "Big-endian NIfTI is not supported. The reader does not byte-swap voxel values, so they cannot be written back exactly.",
    );
  }
  const datatype = header.datatypeCode;
  const bits = bitsForNiftiDatatype(datatype);
  if (bits === null) {
    throw new NiftiWriteError(
      "UNSUPPORTED_DATATYPE",
      `NIfTI datatype ${datatype} is not supported.`,
    );
  }
  if (header.numBitsPerVoxel !== bits) {
    throw new NiftiWriteError(
      "MALFORMED_SOURCE",
      "NIfTI datatype and bits per voxel do not match.",
    );
  }

  assertRankAndShape(volume, header);
  assertSpacing(volume, header);
  assertAffine(volume, source, header);
  assertFiniteGeometry(source, header);
  assertVoxelLayout(volume, source, bits);

  if (role === "correction") {
    assertCorrectionLabels(volume.data);
  }

  const payload = voxelPayload(volume.data, source, datatype);
  const niftiBytes = new Uint8Array(source.headerBytes.length + payload.length);
  niftiBytes.set(source.headerBytes, 0);
  niftiBytes.set(payload, source.headerBytes.length);

  if (options?.gzip === true) {
    return pako.gzip(niftiBytes, { level: 6 });
  }
  return niftiBytes;
}

function rereadHeader(source: NiftiSource): nifti.NIFTI1 | nifti.NIFTI2 {
  if (source.headerBytes.byteLength < 348) {
    throw new NiftiWriteError("MALFORMED_SOURCE", "NIfTI header is truncated.");
  }
  const copy = new ArrayBuffer(source.headerBytes.byteLength);
  new Uint8Array(copy).set(source.headerBytes);
  try {
    const header = nifti.readHeader(copy);
    if (!header) {
      throw new NiftiWriteError("MALFORMED_SOURCE", "NIfTI header could not be read.");
    }
    return header;
  } catch (error) {
    if (error instanceof NiftiWriteError) throw error;
    throw new NiftiWriteError("MALFORMED_SOURCE", "NIfTI header could not be read.");
  }
}

function assertSourceMatchesHeader(source: NiftiSource, header: nifti.NIFTI1 | nifti.NIFTI2): void {
  const version = niftiVersionOf(header.magic);
  if (version === null) {
    throw new NiftiWriteError(
      "UNSUPPORTED_VERSION",
      "Only single-file NIfTI-1 (n+1) and NIfTI-2 (n+2) can be written.",
    );
  }
  if (source.version !== version || source.littleEndian !== header.littleEndian) {
    throw new NiftiWriteError(
      "MALFORMED_SOURCE",
      "Retained NIfTI version or byte order does not match the header bytes.",
    );
  }
  if (!Number.isInteger(header.vox_offset) || header.vox_offset !== source.headerBytes.byteLength) {
    throw new NiftiWriteError(
      "MALFORMED_SOURCE",
      "NIfTI vox_offset does not match the retained header.",
    );
  }
  const mismatches: string[] = [];
  if (source.datatypeCode !== header.datatypeCode) mismatches.push("datatype");
  if (source.bitsPerVoxel !== header.numBitsPerVoxel) mismatches.push("bitpix");
  if (source.voxOffset !== header.vox_offset) mismatches.push("vox_offset");
  if (!sameNumbers(source.dims, header.dims, 8)) mismatches.push("dim");
  if (!sameNumbers(source.pixDims, header.pixDims, 8)) mismatches.push("pixdim");
  if (!Object.is(source.sclSlope, header.scl_slope)) mismatches.push("scl_slope");
  if (!Object.is(source.sclInter, header.scl_inter)) mismatches.push("scl_inter");
  if (source.xyztUnits !== header.xyzt_units) mismatches.push("xyzt_units");
  if (source.qformCode !== header.qform_code) mismatches.push("qform_code");
  if (source.sformCode !== header.sform_code) mismatches.push("sform_code");
  if (!Object.is(source.quaternionB, header.quatern_b)) mismatches.push("quatern_b");
  if (!Object.is(source.quaternionC, header.quatern_c)) mismatches.push("quatern_c");
  if (!Object.is(source.quaternionD, header.quatern_d)) mismatches.push("quatern_d");
  if (!Object.is(source.qoffsetX, header.qoffset_x)) mismatches.push("qoffset_x");
  if (!Object.is(source.qoffsetY, header.qoffset_y)) mismatches.push("qoffset_y");
  if (!Object.is(source.qoffsetZ, header.qoffset_z)) mismatches.push("qoffset_z");
  let srows: ReturnType<typeof readNiftiSrows>;
  try {
    srows = readNiftiSrows(source.headerBytes, version, header.littleEndian);
  } catch {
    throw new NiftiWriteError("MALFORMED_SOURCE", "NIfTI srow fields could not be read.");
  }
  if (
    !sameNumbers(source.srowX, srows.srowX, 4) ||
    !sameNumbers(source.srowY, srows.srowY, 4) ||
    !sameNumbers(source.srowZ, srows.srowZ, 4)
  ) {
    mismatches.push("srow");
  }
  if (mismatches.length > 0) {
    throw new NiftiWriteError(
      "MALFORMED_SOURCE",
      `Retained NIfTI fields do not match the header bytes: ${mismatches.join(", ")}.`,
    );
  }
}

function assertRankAndShape(volume: NiftiVolume, header: nifti.NIFTI1 | nifti.NIFTI2): void {
  const dims = header.dims;
  const rank = dims[0];
  if (rank === undefined || !Number.isInteger(rank) || rank < 3) {
    throw new NiftiWriteError("INVALID_DIMENSION", "A NIfTI volume must be 3D.");
  }
  for (let axis = 4; axis < 8; axis++) {
    const extra = dims[axis] ?? 0;
    if (extra !== 0 && extra !== 1) {
      throw new NiftiWriteError(
        "UNSUPPORTED_RANK",
        "Only 3D NIfTI volumes are supported. Extra axes must be empty or singleton.",
      );
    }
  }
  for (let axis = 0; axis < 3; axis++) {
    const declared = dims[axis + 1];
    const shape = volume.shape[axis];
    if (
      declared === undefined ||
      shape === undefined ||
      !Number.isInteger(declared) ||
      !Number.isInteger(shape) ||
      declared < 1 ||
      shape < 1 ||
      declared !== shape
    ) {
      throw new NiftiWriteError(
        "INVALID_DIMENSION",
        "NIfTI dimensions are missing, non-positive, or do not match the volume shape.",
      );
    }
  }
}

function assertSpacing(volume: NiftiVolume, header: nifti.NIFTI1 | nifti.NIFTI2): void {
  for (let axis = 1; axis <= 3; axis++) {
    const pixdim = header.pixDims[axis];
    const spacing = volume.spacing[axis - 1];
    if (pixdim === undefined || spacing === undefined || !Number.isFinite(pixdim) || !Number.isFinite(spacing)) {
      throw new NiftiWriteError(
        "NON_FINITE_GEOMETRY",
        "NIfTI voxel spacing is not finite.",
      );
    }
    if (pixdim === 0 || spacing <= 0) {
      throw new NiftiWriteError(
        "INVALID_SPACING",
        "NIfTI voxel spacing must be finite and non-zero on all three axes.",
      );
    }
    if (!Object.is(spacing, Math.abs(pixdim))) {
      throw new NiftiWriteError(
        "INVALID_SPACING",
        "Volume spacing does not match the retained NIfTI pixdim.",
      );
    }
  }
}

function assertAffine(
  volume: NiftiVolume,
  source: NiftiSource,
  header: nifti.NIFTI1 | nifti.NIFTI2,
): void {
  if (volume.affine.length !== 16 || source.affine.length !== 16) {
    throw new NiftiWriteError("INVALID_AFFINE", "NIfTI affine must be a 4×4 matrix.");
  }
  const fromHeader = niftiAffine(header);
  if (!sameNumbers(volume.affine, source.affine, 16) || !sameNumbers(volume.affine, fromHeader, 16)) {
    throw new NiftiWriteError(
      "INVALID_AFFINE",
      "Volume affine does not match the retained NIfTI header.",
    );
  }
  for (let i = 0; i < 16; i++) {
    if (!Number.isFinite(volume.affine[i])) {
      throw new NiftiWriteError("NON_FINITE_GEOMETRY", "NIfTI affine is not finite.");
    }
  }
  const determinant = det3(volume.affine);
  if (!Number.isFinite(determinant) || Math.abs(determinant) < SINGULAR_DET) {
    throw new NiftiWriteError(
      "INVALID_AFFINE",
      "NIfTI affine is singular; voxel-to-world orientation is undefined.",
    );
  }
  if (header.sform_code > 0) {
    const sformDet = det3FromRows(source.srowX, source.srowY, source.srowZ);
    if (!Number.isFinite(sformDet) || Math.abs(sformDet) < SINGULAR_DET) {
      throw new NiftiWriteError(
        "INVALID_AFFINE",
        "NIfTI sform is singular; voxel-to-world orientation is undefined.",
      );
    }
  }
}

function assertFiniteGeometry(source: NiftiSource, header: nifti.NIFTI1 | nifti.NIFTI2): void {
  const scalars = [
    source.quaternionB,
    source.quaternionC,
    source.quaternionD,
    source.qoffsetX,
    source.qoffsetY,
    source.qoffsetZ,
  ];
  for (const value of scalars) {
    if (!Number.isFinite(value)) {
      throw new NiftiWriteError(
        "NON_FINITE_GEOMETRY",
        "NIfTI quaternion or offset is not finite.",
      );
    }
  }
  for (let i = 0; i < 8; i++) {
    const pixdim = header.pixDims[i];
    if (pixdim === undefined || !Number.isFinite(pixdim)) {
      throw new NiftiWriteError("NON_FINITE_GEOMETRY", "NIfTI pixdim is not finite.");
    }
  }
  const rows = [source.srowX, source.srowY, source.srowZ];
  for (const row of rows) {
    for (const value of row) {
      if (!Number.isFinite(value)) {
        throw new NiftiWriteError("NON_FINITE_GEOMETRY", "NIfTI srow is not finite.");
      }
    }
  }
}

function assertVoxelLayout(volume: NiftiVolume, source: NiftiSource, bits: number): void {
  const count = volume.shape[0] * volume.shape[1] * volume.shape[2];
  if (!Number.isSafeInteger(count) || count < 1) {
    throw new NiftiWriteError("INVALID_DIMENSION", "NIfTI dimensions do not describe a volume.");
  }
  if (volume.data.length !== count) {
    throw new NiftiWriteError(
      "VOXEL_COUNT_MISMATCH",
      "Voxel array length does not match the NIfTI dimensions.",
    );
  }
  const expectedBytes = count * (bits / 8);
  if (source.voxelBytes.byteLength !== expectedBytes) {
    throw new NiftiWriteError(
      "VOXEL_COUNT_MISMATCH",
      "Retained voxel payload length does not match the NIfTI dimensions and datatype.",
    );
  }
}

function assertCorrectionLabels(data: Float32Array): void {
  const unexpected: number[] = [];
  let nonFinite = false;
  for (let i = 0; i < data.length; i++) {
    const value = data[i];
    if (value === undefined || !Number.isFinite(value)) {
      nonFinite = true;
      break;
    }
    if (!isCanonicalLabel(value) && unexpected.length < 8 && !unexpected.includes(value)) {
      unexpected.push(value);
    }
  }
  if (nonFinite) {
    throw new NiftiWriteError(
      "NON_FINITE_VOXEL",
      "A correction mask contains a non-finite voxel.",
    );
  }
  if (unexpected.length > 0) {
    throw new NiftiWriteError(
      "INVALID_LABEL",
      `Correction labels must be the canonical BraTS set {0, 1, 2, 4}. Found ${unexpected.join(", ")}.`,
    );
  }
}

function isCanonicalLabel(value: number): boolean {
  return (
    Number.isInteger(value) &&
    (value === BRATS_LABELS.BACKGROUND ||
      value === BRATS_LABELS.NCR ||
      value === BRATS_LABELS.ED ||
      value === BRATS_LABELS.ET)
  );
}

function voxelPayload(data: Float32Array, source: NiftiSource, datatype: number): Uint8Array {
  if (matchesStored(data, source.voxelBytes, datatype)) {
    return source.voxelBytes;
  }
  if (datatype === NIFTI_DATATYPE.FLOAT64 || !REWRITABLE.has(datatype) || !encodesLosslessly(source.voxelBytes, datatype, data.length)) {
    throw new NiftiWriteError(
      "NOT_EXACTLY_REPRESENTABLE",
      "These stored voxels cannot be rewritten from the parsed float32 values without changing them.",
    );
  }
  return encodeVoxels(data, datatype);
}

function matchesStored(data: Float32Array, voxelBytes: Uint8Array, datatype: number): boolean {
  let decoded: Float32Array;
  try {
    decoded = decodeLittleEndianVoxels(voxelBytes, datatype, data.length);
  } catch {
    return false;
  }
  if (decoded.length !== data.length) return false;
  for (let i = 0; i < data.length; i++) {
    if (!Object.is(data[i], decoded[i])) return false;
  }
  return true;
}

function encodesLosslessly(voxelBytes: Uint8Array, datatype: number, count: number): boolean {
  try {
    const decoded = decodeLittleEndianVoxels(voxelBytes, datatype, count);
    return bytesEqual(encodeVoxels(decoded, datatype), voxelBytes);
  } catch {
    return false;
  }
}

function encodeVoxels(data: Float32Array, datatype: number): Uint8Array {
  const bits = bitsForNiftiDatatype(datatype);
  if (bits === null) {
    throw new NiftiWriteError("UNSUPPORTED_DATATYPE", `NIfTI datatype ${datatype} is not supported.`);
  }
  const bytes = new Uint8Array(data.length * (bits / 8));
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < data.length; i++) {
    const value = data[i];
    if (value === undefined || !Number.isFinite(value)) {
      throw new NiftiWriteError("NON_FINITE_VOXEL", "NIfTI voxel value is not finite.");
    }
    writeVoxel(view, datatype, i * (bits / 8), value);
  }
  return bytes;
}

function writeVoxel(view: DataView, datatype: number, offset: number, value: number): void {
  switch (datatype) {
    case NIFTI_DATATYPE.UINT8:
      if (!isExactInteger(value, 0, 255)) refuseValue(datatype);
      view.setUint8(offset, value);
      return;
    case NIFTI_DATATYPE.INT16:
      if (!isExactInteger(value, -32768, 32767)) refuseValue(datatype);
      view.setInt16(offset, value, true);
      return;
    case NIFTI_DATATYPE.UINT16:
      if (!isExactInteger(value, 0, 65535)) refuseValue(datatype);
      view.setUint16(offset, value, true);
      return;
    case NIFTI_DATATYPE.INT32:
      if (!isExactInteger(value, -2147483648, 2147483647) || Math.fround(value) !== value) {
        refuseValue(datatype);
      }
      view.setInt32(offset, value, true);
      return;
    case NIFTI_DATATYPE.FLOAT32:
      view.setFloat32(offset, value, true);
      return;
    default:
      throw new NiftiWriteError("UNSUPPORTED_DATATYPE", `NIfTI datatype ${datatype} is not supported.`);
  }
}

function isExactInteger(value: number, min: number, max: number): boolean {
  return Number.isInteger(value) && value >= min && value <= max;
}

function refuseValue(datatype: number): never {
  throw new NiftiWriteError(
    "NOT_EXACTLY_REPRESENTABLE",
    `A voxel value cannot be stored exactly in NIfTI datatype ${datatype}.`,
  );
}

function det3(affine: ArrayLike<number>): number {
  const a = affine[0] ?? NaN;
  const b = affine[1] ?? NaN;
  const c = affine[2] ?? NaN;
  const d = affine[4] ?? NaN;
  const e = affine[5] ?? NaN;
  const f = affine[6] ?? NaN;
  const g = affine[8] ?? NaN;
  const h = affine[9] ?? NaN;
  const i = affine[10] ?? NaN;
  return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
}

function det3FromRows(
  x: readonly number[],
  y: readonly number[],
  z: readonly number[],
): number {
  return det3([
    x[0] ?? NaN, x[1] ?? NaN, x[2] ?? NaN, 0,
    y[0] ?? NaN, y[1] ?? NaN, y[2] ?? NaN, 0,
    z[0] ?? NaN, z[1] ?? NaN, z[2] ?? NaN, 0,
    0, 0, 0, 1,
  ]);
}

function sameNumbers(left: ArrayLike<number>, right: ArrayLike<number>, length: number): boolean {
  for (let i = 0; i < length; i++) {
    if (!Object.is(left[i], right[i])) return false;
  }
  return true;
}

function bytesEqual(left: Uint8Array, right: Uint8Array): boolean {
  if (left.byteLength !== right.byteLength) return false;
  for (let i = 0; i < left.byteLength; i++) {
    if (left[i] !== right[i]) return false;
  }
  return true;
}
