import { describe, expect, it } from "vitest";
import * as pako from "pako";

import { parseNiftiBuffer } from "./nifti";
import { DT, nifti1Bytes, rotatedAffineBytes } from "../test/niftiBytes";

function bufferOf(bytes: ArrayBuffer): ArrayBuffer {
  return bytes;
}

describe("parseNiftiBuffer", () => {
  it("reads shape, spacing and affine without scaling stored voxels", () => {
    const parsed = parseNiftiBuffer(
      nifti1Bytes({
        shape: [2, 2, 2],
        datatype: DT.UINT8,
        values: [0, 1, 2, 4, 0, 1, 2, 4],
        slope: 2,
        inter: -3,
        pixdim: [1, 0.8, -1.5, 2.5, 1, 1, 1, 1],
        xyztUnits: 10,
      }),
    );

    expect(parsed.shape).toEqual([2, 2, 2]);
    expect([...parsed.spacing]).toEqual([Math.fround(0.8), 1.5, 2.5]);
    expect([...parsed.data]).toEqual([0, 1, 2, 4, 0, 1, 2, 4]);
    expect(parsed.source?.sclSlope).toBe(2);
    expect(parsed.source?.sclInter).toBe(-3);
    expect(parsed.source?.pixDims[2]).toBe(-1.5);
    expect(parsed.source?.xyztUnits).toBe(10);
  });

  it("keeps a non-identity affine, including translation, and does not resample", () => {
    const parsed = parseNiftiBuffer(rotatedAffineBytes({ shape: [2, 2, 2], values: [1, 2, 3, 4, 5, 6, 7, 8] }));

    expect(parsed.affine[3]).toBe(12.5);
    expect(parsed.affine[7]).toBe(-7.25);
    expect(parsed.affine[11]).toBe(30);
    expect(parsed.affine[0]).toBe(0);
    expect(parsed.affine[1]).toBe(-1.25);
    expect(parsed.affine[4]).toBe(Math.fround(0.8));
    expect(parsed.affine[10]).toBe(2.5);
    expect([...parsed.data]).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
    expect(parsed.source?.qformCode).toBe(1);
    expect(parsed.source?.sformCode).toBe(2);
    expect(parsed.source?.quaternionB).toBe(0.5);
    expect(parsed.source?.qoffsetX).toBe(1);
    expect(parsed.source?.srowX).toEqual([0, -1.25, 0, 12.5]);
  });

  it("decompresses gzip before reading the header", () => {
    const raw = new Uint8Array(nifti1Bytes({ shape: [2, 2, 2], datatype: DT.INT16, values: [0, 1, 2, 4, 0, 0, 0, 0] }));
    const gzipped = pako.gzip(raw);
    const parsed = parseNiftiBuffer(gzipped.buffer.slice(gzipped.byteOffset, gzipped.byteOffset + gzipped.byteLength));

    expect(parsed.shape).toEqual([2, 2, 2]);
    expect([...parsed.data]).toEqual([0, 1, 2, 4, 0, 0, 0, 0]);
    expect(parsed.source?.datatypeCode).toBe(DT.INT16);
    expect(parsed.source?.littleEndian).toBe(true);
  });

  it("rejects a volume that is not 3D", () => {
    const bytes = nifti1Bytes({ shape: [4, 4, 1] });
    new DataView(bytes).setInt16(40, 2, true);
    expect(() => parseNiftiBuffer(bufferOf(bytes))).toThrow(/3D/);
  });

  it("rejects a file whose voxel payload was cut off", () => {
    expect(() => parseNiftiBuffer(nifti1Bytes({ truncateVoxels: true }))).toThrow(/truncated/i);
  });
});
