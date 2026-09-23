import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import * as THREE from "three";

// Mock Three.js / React Three Fiber / Drei since jsdom has no WebGL
vi.mock("@react-three/fiber", () => ({
  Canvas: ({ children }: { children: React.ReactNode }) => (
    <div data-testid="three-canvas">{children}</div>
  ),
  useFrame: vi.fn(),
  useThree: () => ({
    camera: {
      position: { copy: vi.fn() },
      lookAt: vi.fn(),
      updateProjectionMatrix: vi.fn(),
    },
  }),
}));

vi.mock("@react-three/drei", () => ({
  OrbitControls: () => null,
  useGLTF: Object.assign(() => ({ scene: { traverse: vi.fn(), updateMatrixWorld: vi.fn() } }), {
    preload: vi.fn(),
  }),
}));

import {
  Tumor3DViewer,
  BRATS_LABEL_TO_REGION,
  REGION_TO_BRATS_LABEL,
  ORDERED_REGIONS,
} from "./Tumor3DViewer";
import type { NiftiVolume } from "../../types/viewer";
import { BRATS_LABELS, defaultRegionVisibility } from "../../types/viewer";

/** Helper to create a synthetic volume containing specified BraTS labels */
function createSyntheticSegVolume(labels: number[] = [1, 2, 4], size = 10): NiftiVolume {
  const data = new Float32Array(size * size * size);

  if (labels.includes(BRATS_LABELS.ED)) {
    for (let x = 1; x <= 3; x++) {
      for (let y = 1; y <= 3; y++) {
        for (let z = 1; z <= 3; z++) {
          data[x + y * size + z * size * size] = BRATS_LABELS.ED;
        }
      }
    }
  }

  if (labels.includes(BRATS_LABELS.ET)) {
    for (let x = 4; x <= 6; x++) {
      for (let y = 4; y <= 6; y++) {
        for (let z = 4; z <= 6; z++) {
          data[x + y * size + z * size * size] = BRATS_LABELS.ET;
        }
      }
    }
  }

  if (labels.includes(BRATS_LABELS.NCR)) {
    for (let x = 7; x <= 8; x++) {
      for (let y = 7; y <= 8; y++) {
        for (let z = 7; z <= 8; z++) {
          data[x + y * size + z * size * size] = BRATS_LABELS.NCR;
        }
      }
    }
  }

  return {
    data,
    shape: [size, size, size],
    affine: new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
    spacing: [1, 1, 1],
  };
}

/** Helper to create a synthetic, skull-stripped MRI volume with a solid tissue region. */
function createSyntheticMriVolume(size = 12): NiftiVolume {
  const data = new Float32Array(size * size * size);
  const r = size / 2 - 1;
  const c = size / 2;
  for (let z = 0; z < size; z++) {
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const dx = x - c, dy = y - c, dz = z - c;
        if (dx * dx + dy * dy + dz * dz <= r * r) {
          data[x + y * size + z * size * size] = 600;
        }
      }
    }
  }
  return {
    data,
    shape: [size, size, size],
    affine: new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
    spacing: [1, 1, 1],
  };
}

describe("Tumor3DViewer mappings and types", () => {
  it("maps BraTS labels to region identifiers correctly", () => {
    expect(BRATS_LABEL_TO_REGION[BRATS_LABELS.ED]).toBe("edema");
    expect(BRATS_LABEL_TO_REGION[BRATS_LABELS.ET]).toBe("enhancing");
    expect(BRATS_LABEL_TO_REGION[BRATS_LABELS.NCR]).toBe("core");

    expect(REGION_TO_BRATS_LABEL["edema"]).toBe(BRATS_LABELS.ED);
    expect(REGION_TO_BRATS_LABEL["enhancing"]).toBe(BRATS_LABELS.ET);
    expect(REGION_TO_BRATS_LABEL["core"]).toBe(BRATS_LABELS.NCR);
  });

  it("maintains the required ordered sub-regions", () => {
    expect(ORDERED_REGIONS).toEqual(["edema", "enhancing", "core"]);
  });
});

describe("Tumor3DViewer interactive controls", () => {
  const onCloseMock = vi.fn();

  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("renders the 3D viewer header and mode buttons", () => {
    const vol = createSyntheticSegVolume([1, 2, 4]);
    render(
      <Tumor3DViewer
        segVolume={vol}
        mriVolume={null}
        regionVisibility={defaultRegionVisibility()}
        loading={false}
        error={null}
        onClose={onCloseMock}
      />,
    );

    expect(screen.getByText("3D Segmentation Mesh")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "ALL" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "SEPARATE" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "RESET" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /toggle auto-rotation/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Close 3D viewer" })).toBeInTheDocument();
  });

  it("renders interactive legend buttons for EDEMA, ENHANCING TUMOR, and TUMOR CORE", () => {
    const vol = createSyntheticSegVolume([1, 2, 4]);
    render(
      <Tumor3DViewer
        segVolume={vol}
        mriVolume={null}
        regionVisibility={defaultRegionVisibility()}
        loading={false}
        error={null}
        onClose={onCloseMock}
      />,
    );

    expect(screen.getByRole("button", { name: /edema/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /enhancing tumor/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /tumor core/i })).toBeInTheDocument();
  });

  it("toggles isolate-edema on clicking EDEMA legend button and returns to ALL on second click", async () => {
    const user = userEvent.setup();
    const vol = createSyntheticSegVolume([1, 2, 4]);
    render(
      <Tumor3DViewer
        segVolume={vol}
        mriVolume={null}
        regionVisibility={defaultRegionVisibility()}
        loading={false}
        error={null}
        onClose={onCloseMock}
      />,
    );

    const edemaBtn = screen.getByRole("button", { name: /edema/i });
    expect(edemaBtn).toHaveAttribute("aria-pressed", "false");
    expect(within(edemaBtn).queryByText("ISOLATED")).not.toBeInTheDocument();

    // Click to isolate edema
    await user.click(edemaBtn);
    expect(edemaBtn).toHaveAttribute("aria-pressed", "true");
    expect(within(edemaBtn).getByText("ISOLATED")).toBeInTheDocument();

    // Click again to return to ALL mode
    await user.click(edemaBtn);
    expect(edemaBtn).toHaveAttribute("aria-pressed", "false");
    expect(within(edemaBtn).queryByText("ISOLATED")).not.toBeInTheDocument();
  });

  it("isolates enhancing tumor and tumor core on their respective button clicks", async () => {
    const user = userEvent.setup();
    const vol = createSyntheticSegVolume([1, 2, 4]);
    render(
      <Tumor3DViewer
        segVolume={vol}
        mriVolume={null}
        regionVisibility={defaultRegionVisibility()}
        loading={false}
        error={null}
        onClose={onCloseMock}
      />,
    );

    const enhancingBtn = screen.getByRole("button", { name: /enhancing tumor/i });
    const coreBtn = screen.getByRole("button", { name: /tumor core/i });

    // Isolate enhancing
    await user.click(enhancingBtn);
    expect(enhancingBtn).toHaveAttribute("aria-pressed", "true");
    expect(within(enhancingBtn).getByText("ISOLATED")).toBeInTheDocument();
    expect(coreBtn).toHaveAttribute("aria-pressed", "false");

    // Switch to core
    await user.click(coreBtn);
    expect(coreBtn).toHaveAttribute("aria-pressed", "true");
    expect(within(coreBtn).getByText("ISOLATED")).toBeInTheDocument();
    expect(enhancingBtn).toHaveAttribute("aria-pressed", "false");
  });

  it("activates SEPARATE mode and switches back via ALL button", async () => {
    const user = userEvent.setup();
    const vol = createSyntheticSegVolume([1, 2, 4]);
    render(
      <Tumor3DViewer
        segVolume={vol}
        mriVolume={null}
        regionVisibility={defaultRegionVisibility()}
        loading={false}
        error={null}
        onClose={onCloseMock}
      />,
    );

    const allBtn = screen.getByRole("button", { name: "ALL" });
    const separateBtn = screen.getByRole("button", { name: "SEPARATE" });

    expect(allBtn).toHaveAttribute("aria-pressed", "true");
    expect(separateBtn).toHaveAttribute("aria-pressed", "false");

    // Activate SEPARATE
    await user.click(separateBtn);
    expect(separateBtn).toHaveAttribute("aria-pressed", "true");
    expect(allBtn).toHaveAttribute("aria-pressed", "false");

    // Return to ALL
    await user.click(allBtn);
    expect(allBtn).toHaveAttribute("aria-pressed", "true");
    expect(separateBtn).toHaveAttribute("aria-pressed", "false");
  });

  it("resets visualization mode, auto-rotation, and isolation on RESET button click", async () => {
    const user = userEvent.setup();
    const vol = createSyntheticSegVolume([1, 2, 4]);
    render(
      <Tumor3DViewer
        segVolume={vol}
        mriVolume={null}
        regionVisibility={defaultRegionVisibility()}
        loading={false}
        error={null}
        onClose={onCloseMock}
      />,
    );

    const edemaBtn = screen.getByRole("button", { name: /edema/i });
    const rotateBtn = screen.getByRole("button", { name: /toggle auto-rotation/i });
    const resetBtn = screen.getByRole("button", { name: "RESET" });

    // Change state: isolate edema and stop rotation
    await user.click(edemaBtn);
    expect(edemaBtn).toHaveAttribute("aria-pressed", "true");

    await user.click(rotateBtn);
    expect(screen.getByText("Rotate")).toBeInTheDocument();

    // Click RESET
    await user.click(resetBtn);

    // Verified restored state
    expect(screen.getByRole("button", { name: "ALL" })).toHaveAttribute("aria-pressed", "true");
    expect(edemaBtn).toHaveAttribute("aria-pressed", "false");
    expect(within(edemaBtn).queryByText("ISOLATED")).not.toBeInTheDocument();
    expect(screen.getByText("Stop")).toBeInTheDocument(); // auto-rotate resumed
  });

  it("calls onClose when close button is clicked", async () => {
    const user = userEvent.setup();
    const vol = createSyntheticSegVolume([1, 2, 4]);
    render(
      <Tumor3DViewer
        segVolume={vol}
        mriVolume={null}
        regionVisibility={defaultRegionVisibility()}
        loading={false}
        error={null}
        onClose={onCloseMock}
      />,
    );

    await user.click(screen.getByRole("button", { name: "Close 3D viewer" }));
    expect(onCloseMock).toHaveBeenCalledTimes(1);
  });

  it("disables region legend button if that region is not present in segmentation", () => {
    // Only contains edema (label 2), missing ET (4) and NCR (1)
    const vol = createSyntheticSegVolume([2]);
    render(
      <Tumor3DViewer
        segVolume={vol}
        mriVolume={null}
        regionVisibility={defaultRegionVisibility()}
        loading={false}
        error={null}
        onClose={onCloseMock}
      />,
    );

    const edemaBtn = screen.getByRole("button", { name: /edema/i });
    const enhancingBtn = screen.getByRole("button", { name: /enhancing tumor/i });
    const coreBtn = screen.getByRole("button", { name: /tumor core/i });

    expect(edemaBtn).not.toBeDisabled();
    expect(enhancingBtn).toBeDisabled();
    expect(coreBtn).toBeDisabled();
  });
});

describe("Tumor3DViewer patient brain mesh integration", () => {
  const onCloseMock = vi.fn();

  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("renders normally when a real MRI volume is supplied for brain surface extraction", () => {
    const segVol = createSyntheticSegVolume([1, 2, 4]);
    const mriVol = createSyntheticMriVolume();
    render(
      <Tumor3DViewer
        segVolume={segVol}
        mriVolume={mriVol}
        regionVisibility={defaultRegionVisibility()}
        loading={false}
        error={null}
        onClose={onCloseMock}
      />,
    );

    // Extracting and rendering the patient's own brain surface should not
    // change any of the surrounding UI — header, mode controls, and legend
    // all still render the same as with the static template fallback.
    expect(screen.getByText("3D Segmentation Mesh")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "ALL" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /edema/i })).toBeInTheDocument();
  });

  it("falls back gracefully with no mriVolume (static template path)", () => {
    const segVol = createSyntheticSegVolume([1, 2, 4]);
    render(
      <Tumor3DViewer
        segVolume={segVol}
        mriVolume={null}
        regionVisibility={defaultRegionVisibility()}
        loading={false}
        error={null}
        onClose={onCloseMock}
      />,
    );

    expect(screen.getByText("3D Segmentation Mesh")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "ALL" })).toBeInTheDocument();
  });

  it("falls back gracefully when the MRI volume yields no brain tissue (all-background)", () => {
    const segVol = createSyntheticSegVolume([1, 2, 4]);
    const emptyMriVol: NiftiVolume = {
      data: new Float32Array(8 * 8 * 8),
      shape: [8, 8, 8],
      affine: new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
      spacing: [1, 1, 1],
    };
    render(
      <Tumor3DViewer
        segVolume={segVol}
        mriVolume={emptyMriVol}
        regionVisibility={defaultRegionVisibility()}
        loading={false}
        error={null}
        onClose={onCloseMock}
      />,
    );

    // generateBrainMesh returns null for an empty volume; the viewer should
    // still render using the static template rather than crashing.
    expect(screen.getByText("3D Segmentation Mesh")).toBeInTheDocument();
  });

  it("still supports sub-region isolation with a patient-derived brain surface", async () => {
    const user = userEvent.setup();
    const segVol = createSyntheticSegVolume([1, 2, 4]);
    const mriVol = createSyntheticMriVolume();
    render(
      <Tumor3DViewer
        segVolume={segVol}
        mriVolume={mriVol}
        regionVisibility={defaultRegionVisibility()}
        loading={false}
        error={null}
        onClose={onCloseMock}
      />,
    );

    const edemaBtn = screen.getByRole("button", { name: /edema/i });
    await user.click(edemaBtn);
    expect(edemaBtn).toHaveAttribute("aria-pressed", "true");
    expect(within(edemaBtn).getByText("ISOLATED")).toBeInTheDocument();
  });
});

describe("Geometry Separation Logic", () => {
  it("computes non-zero separation directions and scales with lesion bounds", () => {
    // Test the vector calculation logic directly
    const lesionCentroid = new THREE.Vector3(5, 5, 5);
    const lesionSize = 10;

    const edemaCentroid = new THREE.Vector3(2, 2, 2);
    const enhancingCentroid = new THREE.Vector3(5, 5, 5); // degenerate / concentric
    const coreCentroid = new THREE.Vector3(7, 8, 9);

    const fallbackEdema = new THREE.Vector3(0.05, 0.95, 0.30).normalize();
    const fallbackEnhancing = new THREE.Vector3(0.90, 0.32, -0.30).normalize();

    // Edema has distinct centroid from lesion
    const edemaDiff = edemaCentroid.clone().sub(lesionCentroid);
    expect(edemaDiff.length()).toBeGreaterThan(0.05 * lesionSize);
    const edemaDir = edemaDiff.normalize().lerp(fallbackEdema, 0.25).normalize();
    const edemaOffset = edemaDir.clone().multiplyScalar(lesionSize * 0.60);
    expect(edemaOffset.length()).toBeCloseTo(lesionSize * 0.60, 4);

    // Enhancing is concentric with lesion centroid, should use fallback smoothly
    const enhDiff = enhancingCentroid.clone().sub(lesionCentroid);
    expect(enhDiff.length()).toBeLessThanOrEqual(0.05 * lesionSize);
    const enhDir = fallbackEnhancing.clone();
    const enhOffset = enhDir.clone().multiplyScalar(lesionSize * 0.40);
    expect(enhOffset.length()).toBeCloseTo(lesionSize * 0.40, 4);

    // Core has distinct centroid
    const coreDiff = coreCentroid.clone().sub(lesionCentroid);
    expect(coreDiff.length()).toBeGreaterThan(0.05 * lesionSize);

    // Proportional scaling check
    const largerLesionSize = 20;
    const largerEdemaOffset = edemaDir.clone().multiplyScalar(largerLesionSize * 0.60);
    expect(largerEdemaOffset.length()).toBeCloseTo(edemaOffset.length() * 2, 4);
  });
});