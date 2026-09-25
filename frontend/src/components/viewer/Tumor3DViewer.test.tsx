import { describe, expect, it, vi, beforeEach } from "vitest";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

// jsdom has no WebGL: the canvas is replaced by a probe. Rendering itself is
// covered by the volumeRendering / meshGeneration / cameraFraming unit tests.
vi.mock("@react-three/fiber", () => ({
  Canvas: () => <div data-testid="three-canvas" />,
  useFrame: vi.fn(),
  useThree: () => ({ camera: {}, size: { width: 1, height: 1 }, invalidate: vi.fn() }),
}));

vi.mock("@react-three/drei", () => ({
  OrbitControls: () => null,
  GizmoHelper: () => null,
  GizmoViewport: () => null,
}));

import { Tumor3DViewer, DISPLAY_PRESETS, sourceDescription } from "./Tumor3DViewer";
import type { Modality, NiftiVolume } from "../../types/viewer";
import { BRATS_LABELS } from "../../types/viewer";
import type { EvaluationInfo } from "../../types/api";

const IDENTITY = new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

/** Segmentation with disjoint cubes: ED 3³ = 27, ET 3³ = 27, NCR 2³ = 8 voxels. */
function segVolume(labels: number[] = [1, 2, 4], size = 10, spacing: [number, number, number] = [1, 1, 1]): NiftiVolume {
  const data = new Float32Array(size * size * size);
  const fill = (label: number, from: number, to: number) => {
    if (!labels.includes(label)) return;
    for (let x = from; x <= to; x++)
      for (let y = from; y <= to; y++)
        for (let z = from; z <= to; z++) data[x + y * size + z * size * size] = label;
  };
  fill(BRATS_LABELS.ED, 1, 3);
  fill(BRATS_LABELS.ET, 4, 6);
  fill(BRATS_LABELS.NCR, 7, 8);
  return { data, shape: [size, size, size], affine: IDENTITY, spacing };
}

/** Skull-stripped MRI stand-in on the same 10³ grid: a tissue ball. */
function mriVolume(value = 600, size = 10): NiftiVolume {
  const data = new Float32Array(size * size * size);
  const c = size / 2;
  for (let z = 0; z < size; z++)
    for (let y = 0; y < size; y++)
      for (let x = 0; x < size; x++)
        if ((x - c) ** 2 + (y - c) ** 2 + (z - c) ** 2 <= (c - 1) ** 2)
          data[x + y * size + z * size * size] = value + x;
  return { data, shape: [size, size, size], affine: IDENTITY, spacing: [1, 1, 1] };
}

function allModalities(): Record<Modality, NiftiVolume> {
  return { t1: mriVolume(100), t1ce: mriVolume(200), t2: mriVolume(300), flair: mriVolume(400) };
}

const onClose = vi.fn();

function renderViewer(props: Partial<Parameters<typeof Tumor3DViewer>[0]> = {}) {
  return render(
    <Tumor3DViewer
      segVolume={segVolume()}
      mriVolume={null}
      loading={false}
      error={null}
      onClose={onClose}
      {...props}
    />,
  );
}

beforeEach(() => vi.clearAllMocks());

describe("Tumor3DViewer layout and navigation", () => {
  it("renders the workspace header and closes via the back button and Escape", async () => {
    const user = userEvent.setup();
    renderViewer();
    expect(screen.getByRole("dialog", { name: /3d tumor viewer/i })).toBeInTheDocument();
    expect(screen.getByText("3D Segmentation")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Close 3D viewer" }));
    expect(onClose).toHaveBeenCalledTimes(1);
    fireEvent.keyDown(window, { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(2);
  });

  it("toggles auto-rotation and resets the view", async () => {
    const user = userEvent.setup();
    renderViewer();
    const rotate = screen.getByRole("button", { name: /toggle auto-rotation/i });
    expect(rotate).toHaveAttribute("aria-pressed", "false");
    await user.click(rotate);
    expect(rotate).toHaveAttribute("aria-pressed", "true");
    await user.click(screen.getByRole("button", { name: "Reset view" }));
    expect(rotate).toHaveAttribute("aria-pressed", "false");
  });

  it("shows the case id and how many modalities are loaded", () => {
    renderViewer({ caseId: "case-123", modalityVolumes: { flair: mriVolume() } });
    expect(screen.getByText("case-123")).toBeInTheDocument();
    expect(screen.getByText(/1\/4 MRI modalities loaded/)).toBeInTheDocument();
  });
});

describe("Tumor3DViewer data provenance", () => {
  it("describes single-modality and fused sources explicitly", () => {
    expect(sourceDescription("flair")).toBe("Brain rendered from patient FLAIR voxels");
    expect(sourceDescription("fused")).toBe("Brain rendered from patient T1 + T1ce + T2 + FLAIR voxels");
  });

  it("labels the brain as patient MRI and the tumor as the model prediction", () => {
    renderViewer({ mriVolume: mriVolume(), modality: "t2", segmentationKind: "real" });
    const provenance = screen.getByTestId("provenance");
    expect(provenance).toHaveTextContent("Brain: Patient MRI · T2");
    expect(provenance).toHaveTextContent("Segmentation: Model prediction");
    expect(provenance).toHaveTextContent("Brain rendered from patient T2 voxels");
  });

  it("labels synthetic segmentations as such", () => {
    renderViewer({ segmentationKind: "synthetic" });
    expect(screen.getByTestId("provenance")).toHaveTextContent("Synthetic (mock) output");
  });

  it("switches the rendered source from a thumbnail and from the MRI source menu", async () => {
    const user = userEvent.setup();
    renderViewer({ mriVolume: mriVolume(), modality: "flair", modalityVolumes: allModalities() });
    await user.click(screen.getByRole("button", { name: "Render brain from T1ce" }));
    expect(screen.getByTestId("provenance")).toHaveTextContent("Brain rendered from patient T1ce voxels");
    expect(screen.getByRole("button", { name: "Render brain from T1ce" })).toHaveAttribute("aria-pressed", "true");

    await user.selectOptions(screen.getByLabelText("MRI source for brain rendering"), "fused");
    expect(screen.getByTestId("provenance")).toHaveTextContent(
      "Brain rendered from patient T1 + T1ce + T2 + FLAIR voxels",
    );
  });

  it("keeps fusion unavailable until all four modalities are loaded", () => {
    renderViewer({ mriVolume: mriVolume(), modality: "flair", modalityVolumes: { flair: mriVolume() } });
    expect(screen.getByRole("button", { name: /all four modalities fused/i })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Render brain from T1" })).toBeDisabled();
  });

  it("prepares the selected MRI from its voxels and reports its grid", async () => {
    renderViewer({ mriVolume: mriVolume(), modality: "flair" });
    await waitFor(() =>
      expect(screen.getByText(/Brain rendered from patient FLAIR voxels · 10×10×10/)).toBeInTheDocument(),
    );
  });

  it("hides the brain rather than misplacing the tumor when grids differ", async () => {
    const other = { ...mriVolume(), affine: new Float64Array([2, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]) };
    renderViewer({ mriVolume: other, modality: "flair" });
    expect(await screen.findAllByText(/Brain hidden — Segmentation affine/)).not.toHaveLength(0);
  });
});

describe("Tumor3DViewer segmentation regions", () => {
  it("shows nested BraTS regions by default and can switch to the stored labels", async () => {
    const user = userEvent.setup();
    renderViewer();
    expect(screen.getByRole("button", { name: /Whole tumor \(WT\)/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Tumor core \(TC\)/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Enhancing tumor \(ET\)/ })).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "ED · NCR · ET" }));
    expect(screen.getByRole("button", { name: /Edema \(ED\)/ })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Necrotic core \(NCR\)/ })).toBeInTheDocument();
  });

  it("disables regions that the segmentation does not contain", () => {
    renderViewer({ segVolume: segVolume([BRATS_LABELS.ED]) });
    expect(screen.getByRole("button", { name: /Whole tumor \(WT\)/ })).not.toBeDisabled();
    expect(screen.getByRole("button", { name: /Tumor core \(TC\)/ })).toBeDisabled();
    expect(screen.getByRole("button", { name: /Enhancing tumor \(ET\)/ })).toBeDisabled();
    expect(screen.getByRole("switch", { name: "Show Tumor core" })).toBeDisabled();
  });

  it("isolates a region and returns to all regions on a second click", async () => {
    const user = userEvent.setup();
    renderViewer();
    const et = screen.getByRole("button", { name: /Enhancing tumor \(ET\)/ });
    await user.click(et);
    expect(et).toHaveAttribute("aria-pressed", "true");
    expect(within(et).getByText("Isolated")).toBeInTheDocument();
    await user.click(et);
    expect(et).toHaveAttribute("aria-pressed", "false");
  });

  it("controls visibility and opacity per region independently", async () => {
    const user = userEvent.setup();
    renderViewer();
    const wtSwitch = screen.getByRole("switch", { name: "Show Whole tumor" });
    await user.click(wtSwitch);
    expect(wtSwitch).not.toBeChecked();
    expect(screen.getByLabelText("Whole tumor opacity")).toBeDisabled();
    expect(screen.getByLabelText("Tumor core opacity")).not.toBeDisabled();

    fireEvent.change(screen.getByLabelText("Tumor core opacity"), { target: { value: "0.33" } });
    expect(screen.getByText("0.33")).toBeInTheDocument();
  });
});

describe("Tumor3DViewer measurements", () => {
  it("reports volumes from voxel counts × voxel spacing", () => {
    // 2 × 1 × 1.5 mm = 3 mm³ per voxel. WT = 62 voxels, TC = 35, ET = 27.
    renderViewer({ segVolume: segVolume([1, 2, 4], 10, [2, 1, 1.5]) });
    const stats = screen.getByLabelText("Tumor volumes");
    expect(stats).toHaveTextContent(`Whole tumor (WT)${((62 * 3) / 1000).toFixed(2)} cm³`);
    expect(stats).toHaveTextContent(`Tumor core (TC)${((35 * 3) / 1000).toFixed(2)} cm³`);
    expect(stats).toHaveTextContent(`Enhancing tumor (ET)${((27 * 3) / 1000).toFixed(2)} cm³`);
  });

  it("says ground truth is unavailable instead of showing a score", async () => {
    const user = userEvent.setup();
    renderViewer({ evaluation: null });
    expect(screen.getByLabelText("Tumor volumes")).toHaveTextContent("Ground-truth comparison unavailable");
    await user.click(screen.getByRole("tab", { name: "Measurements" }));
    expect(screen.getByText(/Ground-truth comparison unavailable for this case/)).toBeInTheDocument();
  });

  it("shows Dice and HD95 only from the result's evaluation", async () => {
    const user = userEvent.setup();
    const evaluation: EvaluationInfo = {
      available: true,
      ground_truth_available: true,
      per_class: [
        { class_name: "NCR", label: 1, dice: { value: 0.81, both_empty: false }, hd95: { value_mm: 3.2, defined: true, reason: null } },
        { class_name: "ED", label: 2, dice: { value: 0.87, both_empty: false }, hd95: { value_mm: 4.5, defined: true, reason: null } },
        { class_name: "ET", label: 4, dice: { value: 0.79, both_empty: false }, hd95: null },
      ],
      mean_dice: null,
      mean_hd95: null,
    };
    renderViewer({ evaluation });
    expect(screen.getByLabelText("Tumor volumes")).toHaveTextContent("Dice (NCR / ED / ET)0.81 / 0.87 / 0.79");
    await user.click(screen.getByRole("tab", { name: "Measurements" }));
    expect(screen.getByText("0.870")).toBeInTheDocument();
    expect(screen.getByText("4.50 mm")).toBeInTheDocument();
  });

  it("lists voxel counts per region in the measurements tab", async () => {
    const user = userEvent.setup();
    renderViewer();
    await user.click(screen.getByRole("tab", { name: "Measurements" }));
    const table = screen.getAllByRole("table")[0]!;
    expect(within(table).getByText("62")).toBeInTheDocument(); // WT
    expect(within(table).getByText("35")).toBeInTheDocument(); // TC
  });
});

describe("Tumor3DViewer view options and presets", () => {
  it("applies presets and marks the active one", async () => {
    const user = userEvent.setup();
    renderViewer();
    const tumorOnly = screen.getByRole("button", { name: DISPLAY_PRESETS.tumor!.label });
    await user.click(tumorOnly);
    expect(tumorOnly).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("switch", { name: "Show brain" })).not.toBeChecked();

    // Changing any setting leaves the preset.
    await user.click(screen.getByRole("switch", { name: "Show brain" }));
    expect(tumorOnly).toHaveAttribute("aria-pressed", "false");
  });

  it("drives the shared slice positions from the 3D panel", async () => {
    const user = userEvent.setup();
    const onSliceChange = vi.fn();
    renderViewer({
      slices: { axial: { index: 2, total: 10 }, coronal: { index: 3, total: 10 }, sagittal: { index: 4, total: 10 } },
      onSliceChange,
    });
    await user.click(screen.getByRole("switch", { name: "Crosshair" }));
    fireEvent.change(screen.getByLabelText("axial slice"), { target: { value: "6" } });
    expect(onSliceChange).toHaveBeenCalledWith("axial", 6);

    // Centre on the whole-tumor voxel centroid of the synthetic segmentation.
    await user.click(screen.getByRole("button", { name: "Center slices on tumor" }));
    expect(onSliceChange).toHaveBeenCalledWith("axial", 4);
  });

  it("explains an empty segmentation instead of drawing nothing", () => {
    renderViewer({ segVolume: segVolume([]) });
    expect(screen.getByText("The segmentation contains no tumor voxels to render.")).toBeInTheDocument();
  });
});
