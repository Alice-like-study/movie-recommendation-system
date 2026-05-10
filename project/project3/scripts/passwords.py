"""密码哈希与校验（仅标准库，与 users.password_hash 字段格式一致）。"""
from __future__ import annotations

import hashlib
import secrets

_ITERATIONS = 210_000


def hash_password(plain: str) -> str:
    if not isinstance(plain, str) or len(plain) < 6:
        raise ValueError("密码长度至少 6 位")
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256", plain.encode("utf-8"), salt.encode("ascii"), _ITERATIONS
    )
    return f"{salt}${_ITERATIONS}${dk.hex()}"


def verify_password(plain: str, stored: str) -> bool:
    try:
        salt, iters, hexd = stored.split("$", 2)
        n = int(iters)
        dk = hashlib.pbkdf2_hmac(
            "sha256", plain.encode("utf-8"), salt.encode("ascii"), n
        )
        return secrets.compare_digest(dk.hex(), hexd)
    except (ValueError, AttributeError):
        return False
