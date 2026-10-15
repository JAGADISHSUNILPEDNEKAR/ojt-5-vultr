import { fireEvent, render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";

import { UploadPage } from "./UploadPage";

function renderUpload() {
  return render(
    <MemoryRouter>
      <UploadPage />
    </MemoryRouter>,
  );
}

describe("UploadPage", () => {
  it("renders four required modality slots and optional seg", () => {
    renderUpload();
    expect(document.getElementById("modality-t1")).toBeTruthy();
    expect(document.getElementById("modality-t1ce")).toBeTruthy();
    expect(document.getElementById("modality-t2")).toBeTruthy();
    expect(document.getElementById("modality-flair")).toBeTruthy();
    expect(document.getElementById("modality-seg")).toBeTruthy();
  });

  it("shows missing modality error on submit", () => {
    renderUpload();
    expect(screen.getByText(/Missing required modalities/)).toHaveTextContent("T1");
    const form = document.querySelector("form");
    expect(form).toBeTruthy();
    fireEvent.submit(form as HTMLFormElement);
    expect(screen.getByRole("alert")).toHaveTextContent("Required modality 'T1' is missing.");
  });

  it("names the BraTS 2023 filename suffix beside each slot", () => {
    renderUpload();
    // A BraTS-Africa study ships -t1n/-t1c/-t2w/-t2f, which do not read as the
    // slot names; the pairing has to be on the page, not in the reader's head.
    const flair = document.getElementById("modality-flair")?.closest("div");
    expect(flair).toHaveTextContent("…-t2f.nii[.gz]");
    const t1ce = document.getElementById("modality-t1ce")?.closest("div");
    expect(t1ce).toHaveTextContent("…-t1c.nii[.gz]");
  });

  it("says all three label conventions are accepted for the segmentation", () => {
    renderUpload();
    const copy = screen.getByText(/BraTS-SSA/);
    expect(copy).toHaveTextContent(
      /number(ing)? enhancing\s+tumour 4 \(2021\) or 3 \(2023 and 2024\)/i,
    );
    // 4 means enhancing tumour in 2021 and a resection cavity in 2024. A
    // reader uploading a post-treatment mask has to know which one this
    // service scores before they read a Dice table.
    expect(copy).toHaveTextContent(/resection cavity at 4/i);
  });

  it("rejects an invalid extension in the T1 slot", () => {
    renderUpload();
    const input = document.getElementById("modality-t1") as HTMLInputElement;
    const file = new File([new Uint8Array([1, 2, 3])], "scan.png", { type: "image/png" });
    fireEvent.change(input, { target: { files: [file] } });
    expect(screen.getByRole("alert")).toHaveTextContent(".nii");
  });
});
