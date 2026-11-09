/**
 * Minimal NIfTI byte fixtures for parser and writer tests.
 * This is not a writer. It only lays down the header fields a test asks for.
 */

export const DT = {
  UINT8: 2,
  INT16: 4,
  INT32: 8,
  FLOAT32: 16,
  FLOAT64: 64,
  UINT16: 512,
  UINT32: 768,
} as const;

const BITS: Record<number, number> = {
  [DT.UINT8]: 8,
  [DT.INT16]: 16,
  [DT.INT32]: 32,
  [DT.FLOAT32]: 32,
  [DT.FLOAT64]: 64,
  [DT.UINT16]: 16,
  [DT.UINT32]: 32,
};

export interface NiftiBytesOptions {
  shape?: [number, number, number];
  datatype?: number;
  values?: ArrayLike<number>;
  /** Extra leading-axis length. Values must already include every volume. */
  dim4?: number;
  pixdim?: number[];
  qformCode?: number;
  sformCode?: number;
  quaternion?: [number, number, number];
  qoffset?: [number, number, number];
  /** Three rows of four columns. Omitted rows stay zero. */
  srows?: number[][];
  slope?: number;
  inter?: number;
  xyztUnits?: number;
  littleEndian?: boolean;
  /** When set, the file ends at vox_offset and has no voxel bytes. */
  truncateVoxels?: boolean;
}

const ROTATED_SROWS: number[][] = [
  [0, -1.25, 0, 12.5],
  [0.8, 0, 0, -7.25],
  [0, 0, 2.5, 30],
];

/** Non-identity orientation, anisotropic spacing, non-zero translation. */
export function rotatedAffineBytes(overrides: NiftiBytesOptions = {}): ArrayBuffer {
  return nifti1Bytes({
    pixdim: [1, 0.8, 1.25, 2.5, 1, 1, 1, 1],
    qformCode: 1,
    sformCode: 2,
    quaternion: [0.5, 0.25, -0.125],
    qoffset: [1, 2, 3],
    srows: ROTATED_SROWS,
    xyztUnits: 10,
    ...overrides,
  });
}

export function nifti1Bytes(options: NiftiBytesOptions = {}): ArrayBuffer {
  const littleEndian = options.littleEndian !== false;
  const shape = options.shape ?? [4, 4, 4];
  const datatype = options.datatype ?? DT.FLOAT32;
  const bits = BITS[datatype];
  if (bits === undefined) {
    throw new Error(`test fixture datatype ${datatype} has no bit width`);
  }
  const dim4 = options.dim4 ?? 1;
  const count = shape[0] * shape[1] * shape[2] * dim4;
  const values = options.values ?? defaultValues(datatype, count);
  if (!options.truncateVoxels && values.length !== count) {
    throw new Error(`fixture has ${values.length} values for ${count} voxels`);
  }
  const voxOffset = 352;
  const payloadBytes = options.truncateVoxels ? 0 : count * (bits / 8);
  const buffer = new ArrayBuffer(voxOffset + payloadBytes);
  const view = new DataView(buffer);
  view.setInt32(0, 348, littleEndian);
  view.setUint8(38, "r".charCodeAt(0));
  const dims = [3, shape[0], shape[1], shape[2], dim4, 1, 1, 1];
  if (dim4 > 1) dims[0] = 4;
  for (let i = 0; i < 8; i++) view.setInt16(40 + i * 2, dims[i] ?? 0, littleEndian);
  view.setInt16(70, datatype, littleEndian);
  view.setInt16(72, bits, littleEndian);
  const pixdim = options.pixdim ?? [1, 1, 1, 1, 1, 1, 1, 1];
  for (let i = 0; i < 8; i++) view.setFloat32(76 + i * 4, pixdim[i] ?? 0, littleEndian);
  view.setFloat32(108, voxOffset, littleEndian);
  view.setFloat32(112, options.slope ?? 1, littleEndian);
  view.setFloat32(116, options.inter ?? 0, littleEndian);
  view.setUint8(123, options.xyztUnits ?? 2);
  view.setInt16(252, options.qformCode ?? 1, littleEndian);
  view.setInt16(254, options.sformCode ?? 1, littleEndian);
  const quaternion = options.quaternion ?? [0, 0, 0];
  const qoffset = options.qoffset ?? [0, 0, 0];
  view.setFloat32(256, quaternion[0], littleEndian);
  view.setFloat32(260, quaternion[1], littleEndian);
  view.setFloat32(264, quaternion[2], littleEndian);
  view.setFloat32(268, qoffset[0], littleEndian);
  view.setFloat32(272, qoffset[1], littleEndian);
  view.setFloat32(276, qoffset[2], littleEndian);
  const srows = options.srows ?? identitySrows(pixdim);
  for (let row = 0; row < 3; row++) {
    const cells = srows[row] ?? [0, 0, 0, 0];
    for (let col = 0; col < 4; col++) {
      view.setFloat32(280 + (row * 4 + col) * 4, cells[col] ?? 0, littleEndian);
    }
  }
  view.setUint8(344, 0x6e);
  view.setUint8(345, 0x2b);
  view.setUint8(346, 0x31);
  if (!options.truncateVoxels) writeValues(view, voxOffset, datatype, values, littleEndian);
  return buffer;
}

/** Small NIfTI-2 volume. srows are doubles; the reader uses them as the affine. */
export function nifti2Bytes(values: ArrayLike<number> = [0, 1, 2, 4]): ArrayBuffer {
  const shape = [2, 2, 1] as const;
  const count = shape[0] * shape[1] * shape[2];
  if (values.length !== count) throw new Error("nifti2 fixture voxel count");
  const voxOffset = 544;
  const buffer = new ArrayBuffer(voxOffset + count);
  const view = new DataView(buffer);
  view.setInt32(0, 540, true);
  const magic = [0x6e, 0x2b, 0x32, 0x00, 0x0d, 0x0a, 0x1a, 0x0a];
  magic.forEach((byte, index) => view.setUint8(4 + index, byte));
  view.setInt16(12, DT.UINT8, true);
  view.setInt16(14, 8, true);
  const dims = [3, shape[0], shape[1], shape[2], 1, 1, 1, 1];
  for (let i = 0; i < 8; i++) view.setBigInt64(16 + i * 8, BigInt(dims[i] ?? 0), true);
  const pixdim = [1, 0.8, 1.25, 2.5, 1, 1, 1, 1];
  for (let i = 0; i < 8; i++) view.setFloat64(104 + i * 8, pixdim[i] ?? 0, true);
  view.setBigInt64(168, BigInt(voxOffset), true);
  view.setFloat64(176, 1, true);
  view.setFloat64(184, 0, true);
  view.setInt32(344, 0, true);
  view.setInt32(348, 1, true);
  view.setFloat64(352, 0, true);
  view.setFloat64(360, 0, true);
  view.setFloat64(368, Math.fround(Math.SQRT1_2), true);
  view.setFloat64(376, 12.5, true);
  view.setFloat64(384, -7.25, true);
  view.setFloat64(392, 30, true);
  const srows = ROTATED_SROWS;
  for (let row = 0; row < 3; row++) {
    const cells = srows[row] ?? [0, 0, 0, 0];
    for (let col = 0; col < 4; col++) {
      view.setFloat64(400 + (row * 4 + col) * 8, cells[col] ?? 0, true);
    }
  }
  view.setInt32(500, 10, true);
  writeValues(view, voxOffset, DT.UINT8, values, true);
  return buffer;
}

function identitySrows(pixdim: number[]): number[][] {
  return [
    [pixdim[1] ?? 1, 0, 0, 0],
    [0, pixdim[2] ?? 1, 0, 0],
    [0, 0, pixdim[3] ?? 1, 0],
  ];
}

function defaultValues(datatype: number, count: number): number[] {
  const values: number[] = [];
  for (let i = 0; i < count; i++) {
    if (datatype === DT.UINT8 || datatype === DT.INT16 || datatype === DT.UINT16) {
      values.push(i % 5 === 4 ? 4 : i % 5);
    } else {
      values.push(i + 0.5);
    }
  }
  return values;
}

function writeValues(
  view: DataView,
  offset: number,
  datatype: number,
  values: ArrayLike<number>,
  littleEndian: boolean,
): void {
  for (let i = 0; i < values.length; i++) {
    const value = values[i] ?? 0;
    const at = offset + i * ((BITS[datatype] ?? 8) / 8);
    switch (datatype) {
      case DT.UINT8:
        view.setUint8(at, value);
        break;
      case DT.INT16:
        view.setInt16(at, value, littleEndian);
        break;
      case DT.UINT16:
        view.setUint16(at, value, littleEndian);
        break;
      case DT.INT32:
      case DT.UINT32:
        view.setInt32(at, value, littleEndian);
        break;
      case DT.FLOAT32:
        view.setFloat32(at, value, littleEndian);
        break;
      case DT.FLOAT64:
        view.setFloat64(at, value, littleEndian);
        break;
      default:
        throw new Error(`cannot encode datatype ${datatype}`);
    }
  }
}
