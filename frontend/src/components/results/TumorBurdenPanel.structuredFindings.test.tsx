/**
 * Structured findings in the tumour burden panel.
 *
 * Copy assertions read the clipboard payload, not only the button label.
 * The burden table's own cells are checked in the same render so the block
 * cannot replace them.
 */

import { describe, expect, it, vi, afterEach } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";

const originalClipboard = Object.getOwnPropertyDescriptor(navigator, "clipboard");

function setClipboard(value: { writeText: ReturnType<typeof vi.fn> } | undefined) {
  Object.defineProperty(navigator, "clipboard", {
    configurable: true,
    value,
  });
}

import { TumorBurdenPanel } from "./TumorBurdenPanel";
import { realMeasurements } from "../../test/measurementFixtures";
import {
  FINDINGS_NOT_RECORDED,
  FINDINGS_UNAVAILABLE,
  formatStructuredFindings,
} from "../../lib/structuredFindings";

const composites = realMeasurements.composites!;
const derived = realMeasurements.derived!;
const provenance = {
  modelVersion: "unet3d-ep19-daebd45d19f8",
  checkpointId: "daebd45d19f8",
};

const expected = formatStructuredFindings({ composites, derived, provenance });

function renderPanel(
  overrides: Partial<{
    composites: typeof composites | null;
    derived: typeof derived | null;
    provenance: typeof provenance | null;
  }> = {},
) {
  return render(
    <TumorBurdenPanel
      composites={overrides.composites === undefined ? composites : overrides.composites}
      derived={overrides.derived === undefined ? derived : overrides.derived}
      provenance={overrides.provenance === undefined ? provenance : overrides.provenance}
    />,
  );
}

describe("TumorBurdenPanel structured findings", () => {
  afterEach(() => {
    if (originalClipboard) {
      Object.defineProperty(navigator, "clipboard", originalClipboard);
    } else {
      Reflect.deleteProperty(navigator, "clipboard");
    }
  });

  it("shows the formatter output, provenance first, in the same view as the disclaimer", () => {
    renderPanel();

    const block = screen.getByTestId("structured-findings-block");
    expect(block.textContent).toBe(expected);
    expect(block.textContent?.split("\n")[0]).toMatch(/^Automated, mask-derived measurements from /);
    expect(block).toHaveTextContent(
      "Values only — this block contains no interpretation, impression or comparison.",
    );
    expect(block).toHaveTextContent("Verify against the images before use.");
    expect(block.compareDocumentPosition(screen.getByTestId("structured-findings-copy"))).toBeTruthy();
  });

  it("leaves the existing burden measurements in place", () => {
    renderPanel();

    const whole = composites.find((region) => region.key === "WT")!;
    const row = within(screen.getByTestId("burden-row-WT"));
    expect(row.getByText(whole.volume_cm3.toFixed(2))).toBeInTheDocument();
    expect(row.getByText(`${whole.extent!.max_3d_mm.toFixed(1)} mm`)).toBeInTheDocument();
    expect(row.getByText(`${whole.extent!.bidimensional_product_mm2.toFixed(0)} mm²`)).toBeInTheDocument();
    expect(screen.getByTestId("derived-et-present")).toHaveTextContent("Present");
    expect(screen.getByText(/not a RANO measurement/i)).toBeInTheDocument();
  });

  it("copies the full block, including unavailable fields and the disclaimer", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    setClipboard({ writeText });
    const withoutShape = composites.map((region) => ({
      ...region,
      centroid_scanner_mm: null,
      extent: region.key === "ET" ? null : region.extent,
    }));
    const text = formatStructuredFindings({
      composites: withoutShape,
      derived: {
        enhancing_tumor_present: false,
        necrotic_fraction_of_core: null,
        edema_to_core_ratio: 0,
      },
      provenance: null,
    });
    renderPanel({
      composites: withoutShape,
      derived: {
        enhancing_tumor_present: false,
        necrotic_fraction_of_core: null,
        edema_to_core_ratio: 0,
      },
      provenance: null,
    });

    fireEvent.click(screen.getByTestId("structured-findings-copy"));

    expect(writeText).toHaveBeenCalledTimes(1);
    const copied = writeText.mock.calls[0]?.[0] as string;
    expect(copied).toBe(text);
    expect(copied).toBe(screen.getByTestId("structured-findings-block").textContent);
    expect(copied.startsWith(`Automated, mask-derived measurements from ${FINDINGS_NOT_RECORDED}, checkpoint ${FINDINGS_NOT_RECORDED}.`)).toBe(true);
    expect(copied).toContain("ET maximal diameter: unavailable");
    expect(copied).toContain("Necrotic fraction: unavailable");
    expect(copied).toContain("Edema-to-core ratio: 0.00");
    expect(copied).toContain(`Centroid (WT, scanner space): ${FINDINGS_UNAVAILABLE}`);
    expect(copied).toContain("no interpretation, impression or comparison");
    expect(copied).toContain("Verify against the images before use.");
    expect(await screen.findByTestId("structured-findings-copied")).toHaveTextContent("Copied.");
  });

  it("reports a clipboard failure and leaves the block unchanged", async () => {
    const writeText = vi.fn().mockRejectedValue(new Error("denied"));
    setClipboard({ writeText });
    renderPanel();

    fireEvent.click(screen.getByTestId("structured-findings-copy"));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "The findings block could not be copied.",
    );
    expect(screen.getByTestId("structured-findings-block").textContent).toBe(expected);
    expect(screen.queryByTestId("structured-findings-copied")).not.toBeInTheDocument();
  });

  it("reports a failure when the clipboard API is missing", async () => {
    setClipboard(undefined);
    renderPanel();

    fireEvent.click(screen.getByTestId("structured-findings-copy"));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "The findings block could not be copied.",
    );
    expect(screen.getByTestId("structured-findings-block").textContent).toBe(expected);
  });
});
