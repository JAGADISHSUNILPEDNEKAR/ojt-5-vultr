import { readFileSync, writeFileSync } from "node:fs";

import { describe, expect, it } from "vitest";
import * as pako from "pako";

import { parseNiftiBuffer } from "./nifti";
import { NiftiWriteError, writeNifti } from "./niftiWriter";
import { BRATS_LABELS, type NiftiVolume } from "../types/viewer";
import {
  DT,
  nifti1Bytes,
  nifti2Bytes,
  rotatedAffineBytes,
} from "../test/niftiBytes";

function fileBuffer(bytes: Uint8Array): ArrayBuffer {
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
}

function parsed(bytes: ArrayBuffer): NiftiVolume {
  return parseNiftiBuffer(bytes);
}

function roundTrip(volume: NiftiVolume, role?: "volume" | "correction"): NiftiVolume {
  return parsed(fileBuffer(writeNifti(volume, { role })));
}

function requireSource(volume: NiftiVolume) {
  const source = volume.source;
  if (!source) throw new Error("fixture was not parsed from NIfTI");
  return source;
}

function sameVoxels(left: ArrayLike<number>, right: ArrayLike<number>): void {
  expect(right.length).toBe(left.length);
  for (let i = 0; i < left.length; i++) {
    expect(Object.is(left[i], right[i])).toBe(true);
  }
}

function expectGeometry(again: NiftiVolume, original: NiftiVolume): void {
  const before = requireSource(original);
  const after = requireSource(again);
  expect(again.shape).toEqual(original.shape);
  expect([...again.spacing]).toEqual([...original.spacing]);
  sameVoxels(again.affine, original.affine);
  sameVoxels(again.data, original.data);
  expect(after.version).toBe(before.version);
  expect(after.littleEndian).toBe(before.littleEndian);
  expect(after.datatypeCode).toBe(before.datatypeCode);
  expect(after.bitsPerVoxel).toBe(before.bitsPerVoxel);
  expect(after.voxOffset).toBe(before.voxOffset);
  expect(after.qformCode).toBe(before.qformCode);
  expect(after.sformCode).toBe(before.sformCode);
  expect(after.quaternionB).toBe(before.quaternionB);
  expect(after.quaternionC).toBe(before.quaternionC);
  expect(after.quaternionD).toBe(before.quaternionD);
  expect(after.qoffsetX).toBe(before.qoffsetX);
  expect(after.qoffsetY).toBe(before.qoffsetY);
  expect(after.qoffsetZ).toBe(before.qoffsetZ);
  expect([...after.srowX]).toEqual([...before.srowX]);
  expect([...after.srowY]).toEqual([...before.srowY]);
  expect([...after.srowZ]).toEqual([...before.srowZ]);
  expect([...after.pixDims]).toEqual([...before.pixDims]);
  expect(after.xyztUnits).toBe(before.xyztUnits);
  expect(Object.is(after.sclSlope, before.sclSlope)).toBe(true);
  expect(Object.is(after.sclInter, before.sclInter)).toBe(true);
  expect([...after.headerBytes]).toEqual([...before.headerBytes]);
  expect([...after.voxelBytes]).toEqual([...before.voxelBytes]);
}

function expectUnchangedFile(volume: NiftiVolume, bytes: Uint8Array): void {
  const source = requireSource(volume);
  expect([...bytes.subarray(0, source.voxOffset)]).toEqual([...source.headerBytes]);
  expect([...bytes.subarray(source.voxOffset)]).toEqual([...source.voxelBytes]);
}

function failure(run: () => void): NiftiWriteError {
  try {
    run();
  } catch (error) {
    expect(error).toBeInstanceOf(NiftiWriteError);
    const writeError = error as NiftiWriteError;
    expect(writeError.message).not.toMatch(/[/\\]/);
    return writeError;
  }
  throw new Error("writeNifti returned instead of rejecting the input");
}

const LABELS = [0, 1, 2, 4, 0, 1, 2, 4];

describe("writeNifti round trip", () => {
  it("preserves a non-identity affine, orientation, translation and anisotropic spacing", () => {
    const volume = parsed(rotatedAffineBytes());
    const again = roundTrip(volume);

    expectGeometry(again, volume);
    expect(again.affine[3]).toBe(12.5);
    expect(again.affine[7]).toBe(-7.25);
    expect(again.affine[11]).toBe(30);
    expect(again.affine[1]).toBe(-1.25);
    expect(again.affine[4]).toBe(Math.fround(0.8));
    expect([...again.spacing]).toEqual([Math.fround(0.8), Math.fround(1.25), 2.5]);
    expect(requireSource(again).qoffsetX).toBe(1);
    expect(requireSource(again).quaternionB).toBe(0.5);
    expect(requireSource(again).xyztUnits).toBe(10);
    expectUnchangedFile(volume, writeNifti(volume));
  });

  it("preserves a qform-only orientation, including a negative qfac, and leaves srows untouched", () => {
    const volume = parsed(
      nifti1Bytes({
        shape: [2, 2, 2],
        datatype: DT.FLOAT32,
        values: [1, 2, 3, 4, 5, 6, 7, 8],
        pixdim: [-1, 0.8, 1.25, 2.5, 1, 1, 1, 1],
        qformCode: 1,
        sformCode: 0,
        quaternion: [0, 0, 0],
        qoffset: [4, 5, 6],
        srows: [
          [0, 0, 0, 0],
          [0, 0, 0, 0],
          [0, 0, 0, 0],
        ],
      }),
    );

    expect(volume.affine[10]).toBe(-2.5);
    expect(volume.affine[3]).toBe(4);
    expect(requireSource(volume).srowX).toEqual([0, 0, 0, 0]);
    expectGeometry(roundTrip(volume), volume);
  });

  it("round-trips NIfTI-2 header fields and voxel bytes", () => {
    const volume = parsed(nifti2Bytes());
    expect(requireSource(volume).version).toBe(2);
    expect(volume.affine[3]).toBe(12.5);
    expect(requireSource(volume).quaternionD).toBe(Math.fround(Math.SQRT1_2));
    expect(requireSource(volume).xyztUnits).toBe(10);
    expectGeometry(roundTrip(volume), volume);
    expectUnchangedFile(volume, writeNifti(volume));
  });
});

describe("unchanged voxel payload", () => {
  it.each([
    ["uint8", DT.UINT8, [0, 1, 2, 4, 9, 255, 0, 3]],
    ["int16", DT.INT16, [0, 1, -2, 4, 3, 32767, -32768, 8]],
    ["uint16", DT.UINT16, [0, 1, 2, 4, 3, 65535, 256, 7]],
    ["int32", DT.INT32, [0, 1, -2, 4, 3, 1000, -1000, 8]],
    ["float32", DT.FLOAT32, [0, 0.1, -2.5, 4, Math.fround(1 / 3), 1e6, -0, 8]],
  ])("copies %s voxels byte for byte", (_name, datatype, values) => {
    const volume = parsed(nifti1Bytes({ shape: [2, 2, 2], datatype, values }));
    expectUnchangedFile(volume, writeNifti(volume));
    sameVoxels(roundTrip(volume).data, volume.data);
  });

  it("copies an int32 value that float32 cannot represent", () => {
    const values = [16777217, 1, 2, 4, 0, 0, 0, 0];
    const volume = parsed(nifti1Bytes({ shape: [2, 2, 2], datatype: DT.INT32, values }));
    expect(volume.data[0]).not.toBe(16777217);
    expectUnchangedFile(volume, writeNifti(volume));
    const edited = new Float32Array(volume.data);
    edited[1] = 5;
    const error = failure(() => writeNifti({ ...volume, data: edited }));
    expect(error.code).toBe("NOT_EXACTLY_REPRESENTABLE");
  });

  it("copies float64 payload bytes and refuses to rewrite them from float32", () => {
    const volume = parsed(
      nifti1Bytes({ shape: [2, 2, 2], datatype: DT.FLOAT64, values: [0.1, 1, 2, 4, -0.1, 0, 7, 8] }),
    );
    expectUnchangedFile(volume, writeNifti(volume));
    const edited = new Float32Array(volume.data);
    edited[1] = 5;
    expect(failure(() => writeNifti({ ...volume, data: edited })).code).toBe("NOT_EXACTLY_REPRESENTABLE");
  });

  it("does not apply scl_slope when writing voxels back", () => {
    const volume = parsed(
      nifti1Bytes({
        shape: [2, 2, 2],
        datatype: DT.UINT8,
        values: LABELS,
        slope: 2,
        inter: -3,
      }),
    );
    expect([...volume.data]).toEqual(LABELS);
    const written = writeNifti(volume);
    expectUnchangedFile(volume, written);
    expect(new DataView(fileBuffer(written)).getFloat32(112, true)).toBe(2);
    expect(new DataView(fileBuffer(written)).getFloat32(116, true)).toBe(-3);
  });

  it("re-encodes an edited float32 voxel without changing the others or the header", () => {
    const volume = parsed(
      nifti1Bytes({ shape: [2, 2, 2], datatype: DT.FLOAT32, values: [0, 0.1, 2, 4, 5, 6, 7, 8] }),
    );
    const data = new Float32Array(volume.data);
    data[0] = 42;
    const written = writeNifti({ ...volume, data });
    const source = requireSource(volume);
    expect([...written.subarray(0, source.voxOffset)]).toEqual([...source.headerBytes]);
    const view = new DataView(fileBuffer(written));
    expect(view.getFloat32(source.voxOffset, true)).toBe(42);
    expect(view.getFloat32(source.voxOffset + 4, true)).toBe(Math.fround(0.1));
    expect(roundTrip({ ...volume, data }).data[0]).toBe(42);
  });
});

describe("BraTS correction labels", () => {
  it.each([
    ["uint8", DT.UINT8],
    ["int16", DT.INT16],
  ])("writes canonical %s labels as stored bytes", (_name, datatype) => {
    const volume = parsed(nifti1Bytes({ shape: [2, 2, 2], datatype, values: LABELS }));
    const written = writeNifti(volume, { role: "correction" });
    expectUnchangedFile(volume, written);
    const again = roundTrip(volume, "correction");
    expect([...again.data]).toEqual(LABELS);
  });

  it("preserves label 3 on a volume and rejects it on a correction", () => {
    const volume = parsed(
      nifti1Bytes({ shape: [2, 2, 2], datatype: DT.UINT8, values: [0, 1, 2, 3, 4, 0, 0, 0] }),
    );
    expectUnchangedFile(volume, writeNifti(volume));
    expect(roundTrip(volume).data[3]).toBe(3);
    const error = failure(() => writeNifti(volume, { role: "correction" }));
    expect(error.code).toBe("INVALID_LABEL");
    expect(error.message).toContain("3");
    expect(error.message).toContain("{0, 1, 2, 4}");
  });

  it("rejects a label outside every BraTS set", () => {
    const volume = parsed(
      nifti1Bytes({ shape: [2, 2, 2], datatype: DT.INT16, values: [0, 1, 2, 4, 7, 0, 0, 0] }),
    );
    const error = failure(() => writeNifti(volume, { role: "correction" }));
    expect(error.code).toBe("INVALID_LABEL");
    expect(error.message).toContain("7");
  });

  it("rejects a non-integer voxel on a correction", () => {
    const volume = parsed(
      nifti1Bytes({ shape: [2, 2, 2], datatype: DT.FLOAT32, values: [0, 1, 2, 4, 1.5, 0, 0, 0] }),
    );
    expect(failure(() => writeNifti(volume, { role: "correction" })).code).toBe("INVALID_LABEL");
  });

  it("writes an edited canonical label in the original datatype", () => {
    const volume = parsed(nifti1Bytes({ shape: [2, 2, 2], datatype: DT.INT16, values: LABELS }));
    const data = new Float32Array(volume.data);
    data[0] = BRATS_LABELS.ET;
    const written = writeNifti({ ...volume, data }, { role: "correction" });
    const source = requireSource(volume);
    expect([...written.subarray(0, source.voxOffset)]).toEqual([...source.headerBytes]);
    expect(new DataView(fileBuffer(written)).getInt16(source.voxOffset, true)).toBe(BRATS_LABELS.ET);
    expect([...volume.data]).toEqual(LABELS);
  });
});

describe("gzip", () => {
  it("inflates to the same NIfTI bytes and parses to the same geometry", () => {
    const volume = parsed(rotatedAffineBytes({ shape: [2, 2, 2], datatype: DT.INT16, values: LABELS }));
    const plain = writeNifti(volume);
    const gzipped = writeNifti(volume, { gzip: true });

    expect(gzipped[0]).toBe(0x1f);
    expect(gzipped[1]).toBe(0x8b);
    const inflated = pako.inflate(gzipped);
    expect([...inflated]).toEqual([...plain]);
    const again = parsed(fileBuffer(gzipped));
    expectGeometry(again, volume);
  });
});

describe("input immutability", () => {
  it("does not modify the header, affine, dimensions, spacing or voxels", () => {
    const volume = parsed(rotatedAffineBytes({ shape: [2, 2, 2], datatype: DT.INT16, values: LABELS }));
    const source = requireSource(volume);
    const dataRef = volume.data;
    const affineRef = volume.affine;
    const headerRef = source.headerBytes;
    const voxelRef = source.voxelBytes;
    const srow = [...source.srowX];
    const before = {
      data: new Float32Array(volume.data),
      affine: new Float64Array(volume.affine),
      header: new Uint8Array(source.headerBytes),
      voxels: new Uint8Array(source.voxelBytes),
      shape: [...volume.shape],
      spacing: [...volume.spacing],
    };

    writeNifti(volume, { gzip: true, role: "correction" });

    expect(volume.data).toBe(dataRef);
    expect(volume.affine).toBe(affineRef);
    expect(source.headerBytes).toBe(headerRef);
    expect(source.voxelBytes).toBe(voxelRef);
    expect([...volume.data]).toEqual([...before.data]);
    expect([...volume.affine]).toEqual([...before.affine]);
    expect([...source.headerBytes]).toEqual([...before.header]);
    expect([...source.voxelBytes]).toEqual([...before.voxels]);
    expect([...volume.shape]).toEqual(before.shape);
    expect([...volume.spacing]).toEqual(before.spacing);
    expect([...source.srowX]).toEqual(srow);
  });
});

describe("rejected inputs", () => {
  const volume = () => parsed(nifti1Bytes({ shape: [2, 2, 2], datatype: DT.UINT8, values: LABELS }));

  it("rejects a volume with no retained header", () => {
    const { source: _source, ...bare } = volume();
    expect(failure(() => writeNifti(bare)).code).toBe("MISSING_SOURCE");
  });

  it("rejects a non-positive dimension", () => {
    expect(failure(() => writeNifti({ ...volume(), shape: [0, 2, 2] })).code).toBe("INVALID_DIMENSION");
  });

  it("rejects a voxel array whose length does not match the dimensions", () => {
    const current = volume();
    expect(failure(() => writeNifti({ ...current, data: current.data.slice(0, 3) })).code).toBe(
      "VOXEL_COUNT_MISMATCH",
    );
  });

  it("rejects a payload that is shorter than the header declares", () => {
    const current = volume();
    const source = requireSource(current);
    expect(
      failure(() =>
        writeNifti({
          ...current,
          source: { ...source, voxelBytes: source.voxelBytes.slice(0, 2) },
        }),
      ).code,
    ).toBe("VOXEL_COUNT_MISMATCH");
  });

  it("rejects an unsupported datatype", () => {
    const current = parsed(
      nifti1Bytes({ shape: [2, 2, 2], datatype: DT.UINT32, values: [0, 0, 0, 0, 0, 0, 0, 0] }),
    );
    expect(failure(() => writeNifti(current)).code).toBe("UNSUPPORTED_DATATYPE");
  });

  it("rejects big-endian NIfTI", () => {
    const current = parsed(
      nifti1Bytes({
        shape: [1, 1, 1],
        datatype: DT.UINT8,
        values: [4],
        littleEndian: false,
      }),
    );
    expect(requireSource(current).littleEndian).toBe(false);
    expect(failure(() => writeNifti(current)).code).toBe("UNSUPPORTED_ENDIAN");
  });

  it("rejects a true 4D volume", () => {
    const current = parsed(
      nifti1Bytes({
        shape: [2, 2, 2],
        datatype: DT.UINT8,
        dim4: 2,
        values: [...LABELS, ...LABELS],
      }),
    );
    expect(failure(() => writeNifti(current)).code).toBe("UNSUPPORTED_RANK");
  });

  it("rejects an affine that no longer matches the header", () => {
    const current = volume();
    const affine = new Float64Array(current.affine);
    affine[0] = 5;
    expect(failure(() => writeNifti({ ...current, affine })).code).toBe("INVALID_AFFINE");
  });

  it("rejects a singular affine", () => {
    const current = parsed(
      nifti1Bytes({
        shape: [2, 2, 2],
        datatype: DT.UINT8,
        values: LABELS,
        sformCode: 2,
        srows: [
          [1, 0, 0, 0],
          [1, 0, 0, 0],
          [0, 0, 1, 0],
        ],
      }),
    );
    expect(failure(() => writeNifti(current)).code).toBe("INVALID_AFFINE");
  });

  it("rejects zero spacing", () => {
    const current = parsed(
      nifti1Bytes({
        shape: [2, 2, 2],
        datatype: DT.UINT8,
        values: LABELS,
        pixdim: [1, 0, 1, 1, 1, 1, 1, 1],
        sformCode: 1,
        srows: [
          [1, 0, 0, 0],
          [0, 1, 0, 0],
          [0, 0, 1, 0],
        ],
      }),
    );
    expect(failure(() => writeNifti(current)).code).toBe("INVALID_SPACING");
  });

  it("rejects spacing that was changed in memory", () => {
    const current = volume();
    expect(failure(() => writeNifti({ ...current, spacing: [2, 1, 1] })).code).toBe("INVALID_SPACING");
  });

  it("rejects a non-finite quaternion offset", () => {
    const current = parsed(
      nifti1Bytes({
        shape: [2, 2, 2],
        datatype: DT.UINT8,
        values: LABELS,
        qoffset: [Number.NaN, 0, 0],
      }),
    );
    expect(failure(() => writeNifti(current)).code).toBe("NON_FINITE_GEOMETRY");
  });

  it("rejects a non-finite srow", () => {
    const current = parsed(
      nifti1Bytes({
        shape: [2, 2, 2],
        datatype: DT.UINT8,
        values: LABELS,
        sformCode: 2,
        srows: [
          [Number.NaN, 0, 0, 0],
          [0, 1, 0, 0],
          [0, 0, 1, 0],
        ],
      }),
    );
    expect(failure(() => writeNifti(current)).code).toBe("NON_FINITE_GEOMETRY");
  });

  it("rejects a non-finite voxel when the payload has to be rewritten", () => {
    const current = volume();
    const data = new Float32Array(current.data);
    data[0] = Number.NaN;
    expect(failure(() => writeNifti({ ...current, data })).code).toBe("NON_FINITE_VOXEL");
  });

  it("rejects a truncated header", () => {
    const current = volume();
    const source = requireSource(current);
    expect(
      failure(() =>
        writeNifti({
          ...current,
          source: { ...source, headerBytes: source.headerBytes.slice(0, 16) },
        }),
      ).code,
    ).toBe("MALFORMED_SOURCE");
  });

  it("rejects retained fields that no longer match the header bytes", () => {
    const current = volume();
    const source = requireSource(current);
    expect(
      failure(() =>
        writeNifti({
          ...current,
          source: { ...source, datatypeCode: DT.FLOAT32 },
        }),
      ).code,
    ).toBe("MALFORMED_SOURCE");
  });
});

const bridgeIn = process.env.NIFTI_WRITER_IN;
const bridgeOut = process.env.NIFTI_WRITER_OUT;
const bridgeEdited = process.env.NIFTI_WRITER_EDITED;

describe.skipIf(!bridgeIn || !bridgeOut || !bridgeEdited)("backend bridge", () => {
  it("backend bridge writes correction NIfTIs", () => {
    const file = readFileSync(bridgeIn!);
    const volume = parsed(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength));
    writeFileSync(bridgeOut!, writeNifti(volume, { gzip: true, role: "correction" }));
    const data = new Float32Array(volume.data);
    const current = data[0] ?? 0;
    data[0] = current === BRATS_LABELS.NCR ? BRATS_LABELS.ED : BRATS_LABELS.NCR;
    writeFileSync(bridgeEdited!, writeNifti({ ...volume, data }, { gzip: true, role: "correction" }));
    expectGzipNifti(bridgeOut!);
    expectGzipNifti(bridgeEdited!);
  });
});

function expectGzipNifti(path: string): void {
  const compressed = readFileSync(path);
  expect(compressed[0]).toBe(0x1f);
  expect(compressed[1]).toBe(0x8b);
  const inflated = pako.inflate(compressed);
  expect(inflated.byteLength).toBeGreaterThan(348);
  expect(String.fromCharCode(inflated[344] ?? 0, inflated[345] ?? 0, inflated[346] ?? 0)).toBe("n+1");
}
