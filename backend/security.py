"""
Security, Password Hashing, JWT (HS256), Encrypt-then-MAC at-rest helper, and RBAC.
Zero third-party cryptographic dependencies required; uses Python stdlib `hashlib`,
`hmac`, and `secrets`.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Dict, Iterable, List, Optional

from backend.config import DATA_ENCRYPTION_KEY, JWT_EXPIRES_MINUTES, JWT_SECRET_KEY

ROLE_PERMISSIONS: Dict[str, List[str]] = {
    "administrator": [
        "users:manage",
        "settings:manage",
        "models:manage",
        "audit:read",
        "dashboard:read",
        "patients:read",
        "examinations:read",
        "images:read",
        "predictions:read",
        "reports:read",
    ],
    "radiologist": [
        "dashboard:read",
        "patients:read",
        "examinations:read",
        "examinations:write",
        "images:upload",
        "images:read",
        "predictions:read",
        "predictions:run",
        "reviews:write",
        "reviews:signoff",
        "reports:generate",
        "reports:finalize",
        "reports:read",
    ],
    "healthcare_staff": [
        "dashboard:read",
        "patients:read",
        "patients:write",
        "examinations:read",
        "examinations:write",
        "images:upload",
        "images:read",
        "predictions:read",
        "predictions:run",
        "reports:generate_preliminary",
        "reports:read",
    ],
}


def hash_password(password: str, iterations: int = 200_000) -> str:
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("ascii"), iterations)
    return f"pbkdf2_sha256${iterations}${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        alg, iters_s, salt, hex_dk = stored_hash.split("$", 3)
        if alg != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt.encode("ascii"), int(iters_s)
        )
        return hmac.compare_digest(dk.hex(), hex_dk)
    except Exception:
        return False


def _b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64u_decode(s: str) -> bytes:
    pad = "=" * ((4 - len(s) % 4) % 4)
    return base64.urlsafe_b64decode(s + pad)


def create_jwt(payload: Dict, expires_minutes: int = JWT_EXPIRES_MINUTES) -> str:
    now = int(time.time())
    claims = {
        **payload,
        "iat": now,
        "exp": now + expires_minutes * 60,
    }
    header_b64 = _b64u_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64u_encode(json.dumps(claims, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = hmac.new(JWT_SECRET_KEY.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{_b64u_encode(sig)}"


def decode_jwt(token: str) -> Optional[Dict]:
    try:
        parts = token.strip().split(".")
        if len(parts) != 3:
            return None
        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(JWT_SECRET_KEY.encode("utf-8"), signing_input, hashlib.sha256).digest()
        provided_sig = _b64u_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            return None
        claims = json.loads(_b64u_decode(payload_b64).decode("utf-8"))
        if int(claims.get("exp", 0)) < int(time.time()):
            return None
        return claims
    except Exception:
        return None


def _derive_keys() -> tuple[bytes, bytes]:
    master = hashlib.sha256(DATA_ENCRYPTION_KEY.encode("utf-8")).digest()
    enc_key = hmac.new(master, b"enc", hashlib.sha256).digest()
    mac_key = hmac.new(master, b"mac", hashlib.sha256).digest()
    return enc_key, mac_key


def _keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
    blocks = []
    counter = 0
    while sum(len(b) for b in blocks) < length:
        blocks.append(hmac.new(enc_key, nonce + counter.to_bytes(8, "big"), hashlib.sha256).digest())
        counter += 1
    return b"".join(blocks)[:length]


def encrypt_text(plaintext: str) -> str:
    """Encrypt sensitive fields at rest using Encrypt-then-MAC (SHA-256 CTR + HMAC-SHA256)."""
    if not plaintext:
        return ""
    enc_key, mac_key = _derive_keys()
    nonce = secrets.token_bytes(16)
    pt_bytes = plaintext.encode("utf-8")
    ks = _keystream(enc_key, nonce, len(pt_bytes))
    ct = bytes(a ^ b for a, b in zip(pt_bytes, ks))
    tag = hmac.new(mac_key, nonce + ct, hashlib.sha256).digest()
    return "enc1:" + base64.b64encode(nonce + tag + ct).decode("ascii")


def decrypt_text(ciphertext: str) -> str:
    if not ciphertext:
        return ""
    if not ciphertext.startswith("enc1:"):
        return ciphertext
    raw = base64.b64decode(ciphertext[5:])
    nonce, tag, ct = raw[:16], raw[16:48], raw[48:]
    enc_key, mac_key = _derive_keys()
    expected_tag = hmac.new(mac_key, nonce + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected_tag):
        raise ValueError("Encrypted field integrity check failed.")
    ks = _keystream(enc_key, nonce, len(ct))
    pt = bytes(a ^ b for a, b in zip(ct, ks))
    return pt.decode("utf-8")


def has_permission(role_name: str, required_perms: Iterable[str]) -> bool:
    perms = set(ROLE_PERMISSIONS.get(role_name, []))
    return any(p in perms for p in required_perms)
