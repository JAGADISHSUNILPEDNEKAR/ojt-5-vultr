import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { ApiError, type ReferenceVolumeView } from "../../types/api";
import { ReferenceSequencePanel } from "./ReferenceSequencePanel";

vi.mock("../../lib/api", () => ({
  uploadReferenceVolume: vi.fn(),
  deleteReferenceVolume: vi.fn(),
}));

import { uploadReferenceVolume } from "../../lib/api";

const view: ReferenceVolumeView = {
  present: true,
  disclaimer: "rendered beside the pane, not in this form",
  volume: {
    reference_id: "ref-1",
    reference_type: "rcbv",
    reference_label: "rCBV",
    original_filename: "map.nii.gz",
    size_bytes: 10,
    content_sha256: "abc",
    shape: [8, 8, 8],
    spacing: [1, 1, 1],
    geometry_compatible: false,
    geometry_detail: "Different spacing. It is withheld rather than resampled.",
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
  },
};

function renderPanel(overrides: Partial<Parameters<typeof ReferenceSequencePanel>[0]> = {}) {
  const props = {
    caseId: "case-1",
    view,
    error: null,
    replacedModality: null,
    displayWindow: null,
    windowing: false,
    onUploaded: vi.fn(),
    onRemoved: vi.fn(),
    onError: vi.fn(),
    onShow: vi.fn(),
    onReturn: vi.fn(),
    onWindowChange: vi.fn(),
    ...overrides,
  };
  render(<ReferenceSequencePanel {...props} />);
  return props;
}

describe("ReferenceSequencePanel", () => {
  it("names the stored type and the geometry result the reader has to see", () => {
    renderPanel();
    expect(screen.getByTestId("reference-record")).toHaveTextContent("rCBV");
    expect(screen.getByTestId("reference-geometry")).toHaveTextContent(/withheld rather than resampled/i);
    expect(screen.getByRole("button", { name: "Show in place of T2" })).toBeInTheDocument();
    expect(screen.queryByText(/rendered beside the pane/i)).not.toBeInTheDocument();
  });

  it("shows an upload error and does not infer a type from the file name", async () => {
    const user = userEvent.setup();
    vi.mocked(uploadReferenceVolume).mockRejectedValue(
      new ApiError("ADC is not a NIfTI volume this application can read.", 422, "INVALID_NIFTI"),
    );
    const props = renderPanel({ view: { present: false, disclaimer: "", volume: null } });

    const type = screen.getByTestId("reference-type");
    expect(type).toHaveDisplayValue("Select type");
    await user.selectOptions(type, "adc");
    const file = new File([new Uint8Array([1, 2, 3])], "t1ce.nii.gz");
    await user.upload(screen.getByTestId("reference-file"), file);
    await user.click(screen.getByRole("button", { name: "Upload reference volume" }));

    expect(uploadReferenceVolume).toHaveBeenCalledWith("case-1", file, "adc");
    expect(props.onError).toHaveBeenCalledWith(
      "ADC is not a NIfTI volume this application can read.",
    );
    expect(props.onUploaded).not.toHaveBeenCalled();
  });
});
