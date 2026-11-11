import { act, renderHook, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { useContourEditing } from "./useContourEditing";
import { uploadCorrection } from "../lib/api";
import { applySliceTool } from "../lib/maskEdit";
import { parseNiftiBuffer } from "../lib/nifti";
import { RAW_ORIENTATION } from "../lib/sliceExtraction";
import { ApiError, type CorrectionInfo } from "../types/api";
import { BRATS_LABELS, type NiftiVolume } from "../types/viewer";
import { DT, nifti1Bytes } from "../test/niftiBytes";

vi.mock("../lib/api", () => ({
  uploadCorrection: vi.fn(),
  fetchCorrectedSegmentation: vi.fn(),
}));

function readBlob(blob: Blob): Promise<ArrayBuffer> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as ArrayBuffer);
    reader.onerror = () => reject(reader.error);
    reader.readAsArrayBuffer(blob);
  });
}

function modelVolume(): NiftiVolume {
  const values = Array.from({ length: 8 }, () => 0);
  values[1] = 1;
  return parseNiftiBuffer(nifti1Bytes({ shape: [2, 2, 2], datatype: DT.UINT8, values }));
}

function saved(overrides: Partial<CorrectionInfo> = {}): CorrectionInfo {
  return {
    available: true,
    corrected_at: "2026-01-01T00:00:00Z",
    voxels_added: 1,
    voxels_removed: 0,
    voxels_relabelled: 0,
    note: null,
    sha256: "abc",
    base_segmentation_sha256: "base-sha",
    measurements: null,
    grade_and_type_recomputed: false,
    detail: "NOT recomputed",
    ...overrides,
  };
}

describe("useContourEditing", () => {
  beforeEach(() => {
    vi.mocked(uploadCorrection).mockReset();
  });

  it("keeps the model mask immutable through paint, undo, a failed save, and a successful save", async () => {
    const model = modelVolume();
    const before = model.data.slice();
    const header = model.source!.headerBytes.slice();
    const { result } = renderHook(() => useContourEditing({
      resultId: "result-1",
      modelVolume: model,
      correctionAvailable: false,
      modelSegmentationSha: "base-sha",
    }));

    act(() => result.current.enter());
    const working = result.current.working!;
    expect(working).not.toBe(model.data);
    const gesture = applySliceTool({
      working,
      shape: model.shape,
      geometry: RAW_ORIENTATION.planes.axial,
      sliceIndex: 0,
      pixels: [{ column: 0, row: 0 }],
      tool: "brush",
      label: BRATS_LABELS.ET,
    });
    act(() => result.current.commit(gesture));
    expect(result.current.dirty).toBe(true);
    expect(Array.from(model.data)).toEqual(Array.from(before));

    act(() => result.current.undo());
    expect(result.current.dirty).toBe(false);
    act(() => result.current.redo());
    expect(result.current.dirty).toBe(true);

    vi.mocked(uploadCorrection).mockRejectedValue(new ApiError("network down", 0, "NETWORK_ERROR"));
    await act(async () => {
      await result.current.save("margin");
    });
    expect(result.current.dirty).toBe(true);
    expect(result.current.saveError).toMatch(/network down/);
    expect(result.current.working![0]).toBe(BRATS_LABELS.ET);
    expect(Array.from(model.data)).toEqual(Array.from(before));

    vi.mocked(uploadCorrection).mockResolvedValue(saved());
    await act(async () => {
      await result.current.save("margin");
    });
    await waitFor(() => expect(result.current.dirty).toBe(false));
    expect(result.current.gradeRecomputed).toBe(false);
    expect(result.current.baseSha).toBe("base-sha");
    expect(uploadCorrection).toHaveBeenLastCalledWith("result-1", expect.any(File), "margin");
    const file = vi.mocked(uploadCorrection).mock.calls.at(-1)![1] as File;
    const parsed = parseNiftiBuffer(await readBlob(file));
    expect(parsed.data[0]).toBe(BRATS_LABELS.ET);
    expect(parsed.shape).toEqual(model.shape);
    expect(Array.from(model.data)).toEqual(Array.from(before));
    expect(Array.from(model.source!.headerBytes)).toEqual(Array.from(header));
  });
});
