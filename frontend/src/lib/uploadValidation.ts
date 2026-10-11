export const REQUIRED_MODALITIES = ["t1", "t1ce", "t2", "flair"] as const;
export const OPTIONAL_MODALITIES = ["seg"] as const;

export type RequiredModality = (typeof REQUIRED_MODALITIES)[number];
export type Modality = RequiredModality | "seg";

export const MODALITY_LABELS: Record<Modality, string> = {
  t1: "T1",
  t1ce: "T1ce",
  t2: "T2",
  flair: "FLAIR",
  seg: "seg (optional)",
};

/**
 * The filename suffix each slot carries in BraTS 2023 and later — the naming
 * BraTS-Africa (BraTS-SSA) ships in. The 2021 suffixes (`t1`, `t1ce`, `t2`,
 * `flair`) already read as the slot names; these do not, and nobody pairing
 * `BraTS-SSA-00009-000-t2f.nii` with the FLAIR slot should have to know the
 * table by heart. Shown as a hint only: the slot decides the modality, never
 * the filename.
 */
export const BRATS2023_FILENAME_SUFFIX: Record<Modality, string> = {
  t1: "t1n",
  t1ce: "t1c",
  t2: "t2w",
  flair: "t2f",
  seg: "seg",
};

export function hasAllowedNiftiExtension(filename: string): boolean {
  const name = filename.replaceAll("\\", "/").split("/").pop()?.toLowerCase() ?? "";
  return name.endsWith(".nii.gz") || name.endsWith(".nii");
}

export function missingRequiredModalities(files: Partial<Record<Modality, File | null>>): RequiredModality[] {
  return REQUIRED_MODALITIES.filter((modality) => !files[modality]);
}
