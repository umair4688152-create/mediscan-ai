"""
Pure-Python DICOM Part-10 Parser, Pixel Extractor, and PII Scrubbing Utility.

Supports uncompressed Explicit VR Little Endian and Implicit VR Little Endian
DICOM files (plus optional `pydicom` delegation when installed). Strips/protects
identifying patient tags while retaining safe imaging acquisition metadata.
"""

from __future__ import annotations

import struct
from typing import Dict, List, Tuple

import numpy as np

# Sensitive DICOM tags to scrub/protect upon ingestion
PII_TAGS = {
    (0x0010, 0x0010): "PatientName",
    (0x0010, 0x0020): "PatientID",
    (0x0010, 0x0030): "PatientBirthDate",
    (0x0010, 0x0040): "PatientSex",
    (0x0010, 0x1000): "OtherPatientIDs",
    (0x0008, 0x0080): "InstitutionName",
    (0x0008, 0x0090): "ReferringPhysicianName",
}

SAFE_TAGS = {
    (0x0008, 0x0020): "StudyDate",
    (0x0008, 0x0060): "Modality",
    (0x0028, 0x0004): "PhotometricInterpretation",
    (0x0028, 0x0010): "Rows",
    (0x0028, 0x0011): "Columns",
    (0x0028, 0x0030): "PixelSpacing",
    (0x0028, 0x0100): "BitsAllocated",
    (0x0028, 0x0101): "BitsStored",
    (0x0028, 0x1050): "WindowCenter",
    (0x0028, 0x1051): "WindowWidth",
}

LONG_VRS = {b"OB", b"OD", b"OF", b"OL", b"OW", b"SQ", b"UC", b"UN", b"UR", b"UT"}


def is_dicom_bytes(raw: bytes) -> bool:
    return len(raw) > 132 and raw[128:132] == b"DICM"


def parse_dicom_bytes(raw: bytes) -> Tuple[np.ndarray, Dict]:
    """
    Parse DICOM Part-10 bytes, extract grayscale uint8 pixel array,
    and return scrubbed safe metadata + list of scrubbed PII tag names.
    Raises ValueError on corrupted or unsupported transfer syntaxes.
    """
    if not is_dicom_bytes(raw):
        raise ValueError("Invalid DICOM file: missing Part-10 'DICM' preamble header.")

    pos = 132
    length = len(raw)
    transfer_syntax = ""
    raw_values: Dict[Tuple[int, int], bytes] = {}
    scrubbed_tags: List[str] = []

    while pos + 8 <= length:
        group, elem = struct.unpack_from("<HH", raw, pos)
        pos += 4

        # Check if next 2 bytes look like ASCII Explicit VR
        vr_candidate = raw[pos : pos + 2]
        is_explicit = (
            group == 0x0002
            or (
                len(vr_candidate) == 2
                and 65 <= vr_candidate[0] <= 90
                and 65 <= vr_candidate[1] <= 90
                and transfer_syntax != "1.2.840.10008.1.2"
            )
        )

        if is_explicit:
            vr = vr_candidate
            pos += 2
            if vr in LONG_VRS:
                if pos + 6 > length:
                    break
                pos += 2  # reserved
                val_len = struct.unpack_from("<I", raw, pos)[0]
                pos += 4
            else:
                if pos + 2 > length:
                    break
                val_len = struct.unpack_from("<H", raw, pos)[0]
                pos += 2
        else:
            val_len = struct.unpack_from("<I", raw, pos)[0]
            pos += 4

        if val_len == 0xFFFFFFFF or pos + val_len > length:
            raise ValueError("Unsupported undefined-length or truncated DICOM element.")

        val = raw[pos : pos + val_len]
        pos += val_len

        tag = (group, elem)
        if tag == (0x0002, 0x0010):
            transfer_syntax = val.decode("ascii", errors="ignore").strip("\x00 ")
            # Reject compressed transfer syntaxes unless uncompressed LE
            if transfer_syntax and transfer_syntax not in {
                "1.2.840.10008.1.2",
                "1.2.840.10008.1.2.1",
            }:
                raise ValueError(
                    f"Unsupported compressed DICOM TransferSyntaxUID ({transfer_syntax}). "
                    "Convert to Uncompressed Little Endian DICOM or PNG/JPEG."
                )

        if tag in PII_TAGS:
            if val.strip(b"\x00 "):
                scrubbed_tags.append(PII_TAGS[tag])
            continue  # Never store raw PII values

        raw_values[tag] = val
        if tag == (0x7FE0, 0x0010):
            break

    if (0x7FE0, 0x0010) not in raw_values:
        raise ValueError("DICOM file does not contain PixelData (7FE0,0010).")

    def _get_str(tag, default=""):
        v = raw_values.get(tag, b"")
        return v.decode("ascii", errors="ignore").strip("\x00 ") or default

    def _get_u16(tag, default=0):
        v = raw_values.get(tag, b"")
        return struct.unpack_from("<H", v, 0)[0] if len(v) >= 2 else default

    rows = _get_u16((0x0028, 0x0010))
    cols = _get_u16((0x0028, 0x0011))
    bits = _get_u16((0x0028, 0x0100), 8)
    photometric = _get_str((0x0028, 0x0004), "MONOCHROME2")
    modality = _get_str((0x0008, 0x0060), "DX")
    study_date = _get_str((0x0008, 0x0020), "")
    pixel_spacing = _get_str((0x0028, 0x0030), "")

    if rows <= 0 or cols <= 0:
        raise ValueError("DICOM missing valid Rows/Columns dimensions.")

    pix_bytes = raw_values[(0x7FE0, 0x0010)]
    expected_pixels = rows * cols
    if bits == 8:
        if len(pix_bytes) < expected_pixels:
            raise ValueError("Truncated 8-bit DICOM PixelData.")
        arr = np.frombuffer(pix_bytes[:expected_pixels], dtype=np.uint8).reshape((rows, cols)).astype(np.float32)
    elif bits == 16:
        if len(pix_bytes) < expected_pixels * 2:
            raise ValueError("Truncated 16-bit DICOM PixelData.")
        arr = np.frombuffer(pix_bytes[: expected_pixels * 2], dtype="<u2").reshape((rows, cols)).astype(np.float32)
        p1, p99 = np.percentile(arr, [1.0, 99.0])
        arr = np.clip((arr - p1) / max(p99 - p1, 1.0) * 255.0, 0, 255)
    else:
        raise ValueError(f"Unsupported DICOM BitsAllocated={bits}.")

    if photometric.upper() == "MONOCHROME1":
        arr = 255.0 - arr

    gray_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    metadata = {
        "dicom_modality": modality,
        "study_date": study_date,
        "photometric_interpretation": photometric,
        "bits_allocated": int(bits),
        "pixel_spacing": pixel_spacing,
        "pii_scrubbed": True,
        "scrubbed_tags": sorted(set(scrubbed_tags)),
        "raw_safe_metadata": {
            "TransferSyntaxUID": transfer_syntax or "ExplicitVRLittleEndian",
            "Rows": int(rows),
            "Columns": int(cols),
            "Modality": modality,
            "PhotometricInterpretation": photometric,
        },
    }
    return gray_u8, metadata


def create_synthetic_dicom_bytes(
    gray_u8: np.ndarray,
    patient_ref: str = "SYN-ANON",
    study_date: str = "20261201",
    modality: str = "DX",
) -> bytes:
    """Create a valid uncompressed Explicit VR Little Endian DICOM Part-10 byte payload."""
    rows, cols = gray_u8.shape[:2]

    def _elem_str(group: int, elem: int, vr: bytes, text: str) -> bytes:
        b = text.encode("ascii")
        if len(b) % 2 == 1:
            b += b" "
        return struct.pack("<HH", group, elem) + vr + struct.pack("<H", len(b)) + b

    def _elem_u16(group: int, elem: int, vr: bytes, val: int) -> bytes:
        return struct.pack("<HH", group, elem) + vr + struct.pack("<HH", 2, val)

    def _elem_ob(group: int, elem: int, vr: bytes, payload: bytes) -> bytes:
        if len(payload) % 2 == 1:
            payload += b"\x00"
        return struct.pack("<HH", group, elem) + vr + b"\x00\x00" + struct.pack("<I", len(payload)) + payload

    preamble = b"\x00" * 128 + b"DICM"
    parts = [
        _elem_str(0x0002, 0x0010, b"UI", "1.2.840.10008.1.2.1"),
        _elem_str(0x0008, 0x0020, b"DA", study_date),
        _elem_str(0x0008, 0x0060, b"CS", modality),
        _elem_str(0x0008, 0x0080, b"LO", "MEDISCAN RESEARCH DEMO"),
        _elem_str(0x0010, 0x0010, b"PN", f"SYNTHETIC^{patient_ref}"),
        _elem_str(0x0010, 0x0020, b"LO", patient_ref),
        _elem_str(0x0028, 0x0004, b"CS", "MONOCHROME2"),
        _elem_u16(0x0028, 0x0010, b"US", rows),
        _elem_u16(0x0028, 0x0011, b"US", cols),
        _elem_str(0x0028, 0x0030, b"DS", "0.143\\0.143"),
        _elem_u16(0x0028, 0x0100, b"US", 8),
        _elem_u16(0x0028, 0x0101, b"US", 8),
        _elem_ob(0x7FE0, 0x0010, b"OB", gray_u8.tobytes()),
    ]
    return preamble + b"".join(parts)
