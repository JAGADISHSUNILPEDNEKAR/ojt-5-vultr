# De-identification on ingest

**Status:** target.md item 17.
**Profile:** `ingest-nifti-v1` version `1`.
**Inventory in the application:** `/app/deidentification/ingest-nifti-v1`
**API:** `GET /api/v1/deidentification/profiles/ingest-nifti-v1`

This is de-identification, not anonymisation. The profile does not claim that every identifier has been removed. It does not claim HIPAA Safe Harbor, Expert Determination, GDPR compliance, or any other regulatory certification.

Item 17 does not implement DICOM ingestion, DICOM private-tag processing, DICOMweb, or clinical preprocessing. Those remain target.md item 20. A future DICOM profile would be a new profile identifier. It would not be a silent edit of `ingest-nifti-v1`.

## What the profile does

The profile runs inside case upload (`CaseService.add_file`), which is the path used by the session upload route, the token upload route, and predict/evaluate ingest. It rewrites the stored NIfTI before the file is accepted. A packet rendered later does not do this work.

`packet-v1` is a different profile. It sanitizes the tumor board document at presentation. It does not edit the stored volume. A packet that names `packet-v1` is not evidence that `ingest-nifti-v1` ran.

## Fields cleared

The previous contents are not stored. The bytes are set to NUL.

| Field | Where |
|---|---|
| `data_type` | NIfTI-1, 10 bytes at offset 4 |
| `db_name` | NIfTI-1, 18 bytes at offset 14 |
| `descrip` | NIfTI-1 offset 148, NIfTI-2 offset 240, 80 bytes |
| `aux_file` | NIfTI-1 offset 228, NIfTI-2 offset 320, 24 bytes |
| `intent_name` | NIfTI-1 offset 328, NIfTI-2 offset 508, 16 bytes |
| `unused_str` | NIfTI-2, 15 bytes at offset 525 |
| `extension_payload` | `edata` of a well-formed NIfTI extension |
| `pre_voxel_gap` | Non-zero bytes between the header and the voxels that are not a well-formed extension list |
| gzip wrapper | A `.nii.gz` object is recompressed with an empty gzip header |

Extension `esize` and `ecode` stay, so the voxel offset does not move. The payload is not parsed. A DICOM object sitting in an extension is cleared as bytes. It is not read as DICOM.

## Fields retained

These stay because the image and its geometry depend on them: `dim`, `datatype`, `bitpix`, `pixdim`, `xyzt_units`, qform and sform codes, quaternion, qoffset, srow, `scl_slope`, `scl_inter`, calibration min and max, slice timing, `toffset`, numeric intent code and parameters, `vox_offset`, magic, endianness, and the voxel array.

`toffset` is the NIfTI time-axis offset, not a calendar date. It is not rewritten. Study dates entered on the case are a separate field and are not part of this profile.

The profile does not resample, register, normalise, or change the four-modality contract (T1, T1ce, T2, FLAIR). It does not start inference.

## What is rejected

If the profile cannot check the extra metadata, the upload is not stored. The API returns `422` `METADATA_REQUIRES_REVIEW`. The detail says the metadata requires review. It does not echo the filename or the header text.

Rejected cases:

- An extension block whose size is not a positive multiple of 16, or which overruns the voxel offset.
- Non-zero reserved bytes in the 4-byte extension flag.
- Bytes after the voxel array.
- A bit depth that is not a positive multiple of 8, because the voxel length cannot be checked.

A file that is not NIfTI-1 or NIfTI-2 still fails as `INVALID_NIFTI`, as before.

## Filenames

The name the client sends is used only to tell `.nii` from `.nii.gz`. It is not stored, not returned, and not written into case metadata. The stored name is the modality (`t1.nii` or `t1.nii.gz`) inside the case directory. Path components in the upload name are not used as a path. A filename carried in the gzip header is dropped when the container is recompressed.

Rows created before this profile may still hold a client name in `case_files.original_filename`. The case API returns the storage basename, not that column.

## Provenance

`cases.ingest_deidentification_json` is null when no profile was recorded. That includes every case stored before this profile. The API then reports:

- status `not_recorded`
- no profile id, version, or timestamp
- no §7.13 sentence

A new upload that passes records:

- profile `ingest-nifti-v1`, version `1`
- status `applied`
- `passed: true`
- the time of the latest accepted volume
- the categories sanitized for the NIfTI versions stored
- per-slot field names and extension ecodes, never the removed text
- `unsupported_fields: []`, because a file with unsupported metadata was not stored

The column is additive. Existing rows are not rewritten and are not labelled as if this profile had been applied.

A result's `input_sha256` is the SHA-256 of each stored modality file after this profile, which is the file inference reads. It is not the hash of the pre-profile upload, because that upload is not kept.

## Tumor board packet

The preview and the PDF both come from the packet service.

- `deidentification` remains packet-v1. It cannot be turned off.
- `ingest_deidentification` is the ingest record, or an explicit `not_recorded` view.

When a profile was applied, both surfaces include the profile id, the version, the sanitized categories, the residual limitations, and the §7.13 sentence. The PDF uses the same sentence. Helvetica cannot draw U+2014, so the PDF composer maps that em dash to ` - `, as it already does for §7.6. The API and the pages keep the em dash.

When no ingest profile is recorded, the packet says so and does not invent a profile or a link. It also says that packet-v1 does not establish that the source NIfTI was de-identified at ingestion.

## §7.13

For a case where `ingest-nifti-v1` version `1` was applied:

> De-identification profile ingest-nifti-v1 version 1 removed the identifiers listed in /app/deidentification/ingest-nifti-v1. This is de-identification, not anonymisation: residual identifiability from image content — facial structure in particular — and from dates and rare findings is not eliminated. Do not treat the output as anonymous data.

## Residual identifiability

Image content is unchanged. Facial structure can remain identifying. Dates and rare findings are not removed. A subject label, a treatment note, or a pathology line is user-entered text; this profile does not edit those records. Packet profile `packet-v1` may omit or scrub some of that text when a packet is assembled.

## Reference volumes

Item 15 stores a reference NIfTI as the submitted bytes. This profile does not rewrite that file. An identifier in a reference-volume header remains in that file. That is a limit of the item 15 contract, not a second ingest policy for the four study volumes. Reference volumes are not model inputs.

## Audit

Accepted volumes record `case.ingest_deidentified`. A rejection for unsafe metadata records `case.ingest_rejected`. The detail carries the profile label and a reason code, not header text or a filename. The hash chain is the operational trail from item 16. It is not described as immutable or as a regulatory record.
