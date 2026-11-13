/**
 * PathologyDialog tests.
 *
 * Two things this form must get right: every marker offers "not tested" and
 * "not recorded" as separate answers, because collapsing them would make an
 * untested gene read as a wildtype result; and the diagnosis field warns against
 * pasting a report, since this application has no PHI handling.
 */

import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

vi.mock("../../lib/api", () => ({
  savePathology: vi.fn(),
}));

import { PathologyDialog } from "./PathologyDialog";
import { savePathology } from "../../lib/api";
import { ApiError } from "../../types/api";
import { pathologyRecord } from "../../test/timelineFixtures";

function renderDialog(existing: Parameters<typeof PathologyDialog>[0]["existing"] = null) {
  const onSaved = vi.fn();
  const onCancel = vi.fn();
  render(
    <PathologyDialog
      subjectId="subject-1"
      existing={existing}
      onSaved={onSaved}
      onCancel={onCancel}
    />,
  );
  return { onSaved, onCancel };
}

describe("PathologyDialog", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(savePathology).mockResolvedValue({} as never);
  });

  it("warns against pasting a report or entering identifiers", () => {
    renderDialog();

    expect(screen.getByText(/do not paste the pathology report/i)).toBeInTheDocument();
    expect(screen.getByText(/no PHI handling and no de-identification/i)).toBeInTheDocument();
  });

  it("says that nothing recorded alters a model output", () => {
    renderDialog();

    expect(screen.getByText(/nothing recorded here alters a model output/i)).toBeInTheDocument();
  });

  it("offers not-tested and not-recorded as separate answers on every marker", () => {
    renderDialog();

    for (const id of [
      "pathology-idh_status",
      "pathology-codeletion_1p19q",
      "pathology-mgmt_promoter",
      "pathology-atrx_status",
      "pathology-tert_promoter",
      "pathology-egfr_amplification",
      "pathology-cdkn2a_b_deletion",
      "pathology-h3k27m",
    ]) {
      const select = within(document.getElementById(id)!.parentElement!).getByRole("combobox");
      const options = Array.from(select.querySelectorAll("option")).map((o) => o.value);
      // Collapsing these would make an untested gene read as a wildtype result.
      expect(options).toContain("not_tested");
      expect(options).toContain("unknown");
    }
  });

  it("explains why those two answers differ", () => {
    renderDialog();

    expect(
      screen.getByText(/a marker nobody looked at is not a marker that came back\s+negative/i),
    ).toBeInTheDocument();
  });

  it("saves the entered profile", async () => {
    const { onSaved } = renderDialog();

    await userEvent.type(
      screen.getByLabelText(/diagnosis line/i),
      "Glioblastoma, IDH-wildtype",
    );
    await userEvent.selectOptions(screen.getByLabelText(/tumour family/i), "adult_diffuse_glioma");
    await userEvent.selectOptions(screen.getByLabelText(/WHO grade/i), "4");
    await userEvent.selectOptions(screen.getByLabelText("IDH1/2"), "wildtype");
    await userEvent.type(screen.getByLabelText(/Ki-67/i), "30");
    await userEvent.click(screen.getByRole("button", { name: /save pathology/i }));

    await waitFor(() =>
      expect(savePathology).toHaveBeenCalledWith(
        "subject-1",
        expect.objectContaining({
          diagnosis: "Glioblastoma, IDH-wildtype",
          tumour_family: "adult_diffuse_glioma",
          who_grade: 4,
          idh_status: "wildtype",
          ki67_percent: 30,
        }),
      ),
    );
    expect(onSaved).toHaveBeenCalled();
  });

  it("defaults every marker to not recorded rather than to a result", async () => {
    renderDialog();

    await userEvent.click(screen.getByRole("button", { name: /save pathology/i }));

    await waitFor(() =>
      expect(savePathology).toHaveBeenCalledWith(
        "subject-1",
        expect.objectContaining({
          idh_status: "unknown",
          codeletion_1p19q: "unknown",
          h3k27m: "unknown",
          tumour_family: "unknown",
          who_grade: null,
        }),
      ),
    );
  });

  it("sends nulls rather than empty strings or zeroes", async () => {
    renderDialog();

    await userEvent.click(screen.getByRole("button", { name: /save pathology/i }));

    await waitFor(() =>
      expect(savePathology).toHaveBeenCalledWith(
        "subject-1",
        expect.objectContaining({ diagnosis: null, ki67_percent: null, report_date: null }),
      ),
    );
  });

  it("pre-fills an existing record without its server-only fields", async () => {
    renderDialog(pathologyRecord());

    expect(screen.getByLabelText(/diagnosis line/i)).toHaveValue(
      "Astrocytoma, IDH-mutant, CNS WHO grade 3",
    );
    expect(screen.getByLabelText(/WHO grade/i)).toHaveValue("3");
    expect(screen.getByLabelText("IDH1/2")).toHaveValue("mutant");

    await userEvent.click(screen.getByRole("button", { name: /save pathology/i }));
    await waitFor(() => {
      const payload = vi.mocked(savePathology).mock.calls[0]![1] as Record<string, unknown>;
      // subject_id and updated_at belong to the server, not the form.
      expect(payload).not.toHaveProperty("subject_id");
      expect(payload).not.toHaveProperty("updated_at");
    });
  });

  it("surfaces a save failure without reporting success", async () => {
    vi.mocked(savePathology).mockRejectedValue(
      new ApiError("No subject exists for the given identifier.", 404, "SUBJECT_NOT_FOUND"),
    );
    const { onSaved } = renderDialog();

    await userEvent.click(screen.getByRole("button", { name: /save pathology/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent(/no subject exists/i);
    expect(onSaved).not.toHaveBeenCalled();
  });
});
