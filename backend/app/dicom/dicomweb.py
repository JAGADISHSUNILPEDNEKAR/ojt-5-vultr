"""Optional DICOMweb (QIDO-RS, WADO-RS) client.

The application is not a PACS. C-FIND and C-MOVE are not implemented.
When ``DICOMWEB_BASE_URL`` is unset, callers get a configuration refusal
and the DICOM file upload path still works. Patient names in a QIDO
response are discarded before the result is returned.
"""

from __future__ import annotations

from typing import Any

import httpx


class DicomwebError(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def qido_studies(
    base_url: str,
    *,
    token: str | None,
    client: httpx.Client,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Return study rows without patient names."""
    url = base_url.rstrip("/") + "/studies"
    response = _get(client, url, token, params={"limit": str(limit), "includefield": "00080061"})
    payload = response.json()
    if not isinstance(payload, list):
        raise DicomwebError("retrieval_failed")
    studies = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        studies.append(
            {
                "study_instance_uid": _value(item, "0020000D"),
                "study_date": _value(item, "00080020"),
                "modalities_in_study": _values(item, "00080061"),
                "series_count": _int_value(item, "00201206"),
            }
        )
    return [row for row in studies if row["study_instance_uid"]]


def qido_series(
    base_url: str,
    study_uid: str,
    *,
    token: str | None,
    client: httpx.Client,
) -> list[dict[str, Any]]:
    url = base_url.rstrip("/") + f"/studies/{study_uid}/series"
    response = _get(client, url, token)
    payload = response.json()
    if not isinstance(payload, list):
        raise DicomwebError("retrieval_failed")
    series = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        series.append(
            {
                "series_instance_uid": _value(item, "0020000E"),
                "series_description": _value(item, "0008103E"),
                "modality": _value(item, "00080060"),
                "instance_count": _int_value(item, "00201209"),
            }
        )
    return [row for row in series if row["series_instance_uid"]]


def wado_series_instances(
    base_url: str,
    study_uid: str,
    series_uid: str,
    *,
    token: str | None,
    client: httpx.Client,
    expected_count: int | None,
) -> list[bytes]:
    """Retrieve each instance as application/dicom.

    A short response, compared with the QIDO count, is a partial transfer.
    """
    listed = qido_instances(base_url, study_uid, series_uid, token=token, client=client)
    if expected_count is not None and len(listed) != expected_count:
        raise DicomwebError("partial_transfer")
    blobs: list[bytes] = []
    for sop_uid in listed:
        url = (
            base_url.rstrip("/")
            + f"/studies/{study_uid}/series/{series_uid}/instances/{sop_uid}"
        )
        response = _get(client, url, token, accept="application/dicom")
        if not response.content:
            raise DicomwebError("partial_transfer")
        blobs.append(response.content)
    if expected_count is not None and len(blobs) != expected_count:
        raise DicomwebError("partial_transfer")
    return blobs


def qido_instances(
    base_url: str,
    study_uid: str,
    series_uid: str,
    *,
    token: str | None,
    client: httpx.Client,
) -> list[str]:
    url = base_url.rstrip("/") + f"/studies/{study_uid}/series/{series_uid}/instances"
    response = _get(client, url, token)
    payload = response.json()
    if not isinstance(payload, list):
        raise DicomwebError("retrieval_failed")
    uids = []
    for item in payload:
        if isinstance(item, dict):
            uid = _value(item, "00080018")
            if uid:
                uids.append(uid)
    return uids


def _get(
    client: httpx.Client,
    url: str,
    token: str | None,
    *,
    params: dict[str, str] | None = None,
    accept: str = "application/dicom+json",
) -> httpx.Response:
    headers = {"Accept": accept}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        response = client.get(url, params=params, headers=headers)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise DicomwebError("retrieval_failed") from exc
    return response


def _value(dataset: dict, tag: str) -> str | None:
    values = _values(dataset, tag)
    return values[0] if values else None


def _values(dataset: dict, tag: str) -> list[str]:
    element = dataset.get(tag)
    if not isinstance(element, dict):
        return []
    raw = element.get("Value")
    if not isinstance(raw, list):
        return []
    return [str(item) for item in raw if item not in (None, "")]


def _int_value(dataset: dict, tag: str) -> int | None:
    text = _value(dataset, tag)
    if text is None:
        return None
    try:
        return int(text)
    except ValueError:
        return None
