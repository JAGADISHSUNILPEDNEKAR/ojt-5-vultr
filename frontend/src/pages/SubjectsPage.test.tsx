/**
 * SubjectsPage tests.
 *
 * Two things carry weight here: the label field must warn against entering
 * patient-identifying information, because this application has no PHI handling;
 * and deleting a subject must never be allowed to read as deleting imaging.
 */

import { describe, expect, it, vi, beforeEach } from "vitest";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";

vi.mock("../lib/api", () => ({
  fetchSubjects: vi.fn(),
  createSubject: vi.fn(),
  fetchSubjectTimeline: vi.fn(),
  fetchSubjectRano: vi.fn(),
  deleteSubject: vi.fn(),
  updateSubject: vi.fn(),
  fetchCaseRano: vi.fn(),
  saveCaseRano: vi.fn(),
  fetchTreatmentEvents: vi.fn(),
  addTreatmentEvent: vi.fn(),
  updateTreatmentEvent: vi.fn(),
  deleteTreatmentEvent: vi.fn(),
  fetchPathology: vi.fn(),
  savePathology: vi.fn(),
  deletePathology: vi.fn(),
  fetchResection: vi.fn(),
  fetchClinicalContext: vi.fn(async () => ({
    has_record: false,
    context: null,
    disclaimer:
      "Entered by a user and displayed for reference. The grade and tumour-type models are image-only: they take no demographic or clinical covariates and did not see any of these values. Nothing on this result is adjusted for them.",
    age_unit: "years",
    steroid_dose_unit: "mg/day dexamethasone-equivalent",
  })),
  saveClinicalContext: vi.fn(),
  deleteClinicalContext: vi.fn(),
}));

import { SubjectsPage } from "./SubjectsPage";
import {
  createSubject,
  deleteSubject,
  fetchPathology,
  fetchResection,
  fetchSubjectRano,
  fetchSubjectTimeline,
  fetchSubjects,
  fetchTreatmentEvents,
} from "../lib/api";
import { ApiError } from "../types/api";
import {
  growingTimeline,
  pathologyAbsent,
  ranoSeries,
  subject,
} from "../test/timelineFixtures";

function renderList() {
  return render(
    <MemoryRouter initialEntries={["/app/subjects"]}>
      <Routes>
        <Route path="/app/subjects" element={<SubjectsPage />} />
      </Routes>
    </MemoryRouter>,
  );
}

function renderDetail() {
  return render(
    <MemoryRouter initialEntries={["/app/subjects/subject-1"]}>
      <Routes>
        <Route path="/app/subjects/:subjectId" element={<SubjectsPage />} />
        <Route path="/app/subjects" element={<p>list</p>} />
      </Routes>
    </MemoryRouter>,
  );
}

describe("SubjectsPage — list", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("warns against entering patient-identifying information", async () => {
    vi.mocked(fetchSubjects).mockResolvedValue({ subjects: [], total: 0 });
    renderList();

    // The application has no de-identification, no audit log and no roles, so
    // the form must not invite a name or an MRN.
    expect(await screen.findByText(/do not enter a patient name/i)).toBeInTheDocument();
    expect(screen.getByText(/no PHI handling/i)).toBeInTheDocument();
    expect(screen.getByPlaceholderText("SUBJ-001")).toBeInTheDocument();
  });

  it("lists subjects with their study and dated counts", async () => {
    vi.mocked(fetchSubjects).mockResolvedValue({
      subjects: [subject({ case_count: 3, dated_case_count: 2 })],
      total: 1,
    });
    renderList();

    const row = await screen.findByTestId("subject-subject-1");
    expect(within(row).getByText("SUBJ-001")).toBeInTheDocument();
    expect(within(row).getByText(/3 studies/)).toBeInTheDocument();
    expect(within(row).getByText(/2 dated/)).toBeInTheDocument();
  });

  it("says when a subject has too few dated studies to show a change", async () => {
    vi.mocked(fetchSubjects).mockResolvedValue({
      subjects: [subject({ case_count: 2, dated_case_count: 1 })],
      total: 1,
    });
    renderList();

    expect(
      await screen.findByText(/two dated studies are needed to state a change/i),
    ).toBeInTheDocument();
  });

  it("creates a subject and reloads the list", async () => {
    vi.mocked(fetchSubjects)
      .mockResolvedValueOnce({ subjects: [], total: 0 })
      .mockResolvedValueOnce({ subjects: [subject()], total: 1 });
    vi.mocked(createSubject).mockResolvedValue(subject());
    renderList();

    await screen.findByText(/no subjects yet/i);
    await userEvent.type(screen.getByLabelText(/new subject/i), "SUBJ-001");
    await userEvent.click(screen.getByRole("button", { name: /add subject/i }));

    await waitFor(() => expect(createSubject).toHaveBeenCalledWith("SUBJ-001"));
    expect(await screen.findByTestId("subject-subject-1")).toBeInTheDocument();
  });

  it("refuses to submit a blank label without calling the API", async () => {
    vi.mocked(fetchSubjects).mockResolvedValue({ subjects: [], total: 0 });
    renderList();

    await screen.findByText(/no subjects yet/i);
    await userEvent.type(screen.getByLabelText(/new subject/i), "   ");
    await userEvent.click(screen.getByRole("button", { name: /add subject/i }));

    expect(createSubject).not.toHaveBeenCalled();
    expect(screen.getByRole("alert")).toHaveTextContent(/enter a study identifier/i);
  });
});

describe("SubjectsPage — timeline", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(fetchSubjectRano).mockResolvedValue(ranoSeries());
    vi.mocked(fetchTreatmentEvents).mockResolvedValue({
      events: [],
      radiotherapy_end_dates: [],
      radiotherapy_window_source: "none",
    });
    vi.mocked(fetchPathology).mockResolvedValue(pathologyAbsent());
    vi.mocked(fetchResection).mockResolvedValue({
      subject: subject(),
      assessments: [],
      surgery_count: 0,
      note: "no surgeries",
    });
  });

  it("renders the subject's timeline", async () => {
    vi.mocked(fetchSubjectTimeline).mockResolvedValue(growingTimeline());
    renderDetail();

    expect(await screen.findByRole("heading", { name: "SUBJ-001" })).toBeInTheDocument();
    expect(screen.getByTestId("tumor-board-entry")).toHaveAttribute(
      "href",
      "/app/cases/case-baseline/tumor-board",
    );
    expect(screen.getByTestId("timeline-row-case-followup")).toBeInTheDocument();
    expect(screen.getByText(/2 with an acquisition date/i)).toBeInTheDocument();
  });

  it("surfaces a refusal to delete a subject that still has studies", async () => {
    vi.mocked(fetchSubjectTimeline).mockResolvedValue(growingTimeline());
    vi.mocked(deleteSubject).mockRejectedValue(
      new ApiError(
        "This subject still has 2 studies attached. Detach or delete them first; " +
          "deleting a subject never deletes imaging.",
        409,
        "SUBJECT_HAS_CASES",
      ),
    );
    renderDetail();

    await screen.findByRole("heading", { name: "SUBJ-001" });
    await userEvent.click(screen.getByRole("button", { name: /delete subject/i }));

    // The user must learn that the grouping, not the imaging, was the target.
    expect(await screen.findByText(/never deletes imaging/i)).toBeInTheDocument();
    expect(screen.getByTestId("timeline-row-case-baseline")).toBeInTheDocument();
  });

  it("reports a timeline that could not be loaded", async () => {
    vi.mocked(fetchSubjectTimeline).mockRejectedValue(
      new ApiError("No subject exists for the given identifier.", 404, "SUBJECT_NOT_FOUND"),
    );
    renderDetail();

    expect(await screen.findByText(/could not load subject/i)).toBeInTheDocument();
  });
});
