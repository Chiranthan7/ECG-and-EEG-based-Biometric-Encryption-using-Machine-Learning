"""Biometric template -> AES-256 key, and AES-CBC encryption of the per-user secret (unchanged from the notebook).

Note: the key is derived from the enrolled (stored) mean template, not from the live signal. This is a prototype of
key binding, not a fuzzy extractor; see the README's limitations.
"""
import hashlib

import numpy as np
from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes
from Crypto.Util.Padding import pad, unpad

from .config import KEY_SALT


def build_person_templates(X, y):
    """Mean feature vector per person."""
    return {int(pid): X[y == pid].mean(axis=0) for pid in sorted(np.unique(y))}


def template_to_key(template, salt: bytes = KEY_SALT) -> bytes:
    t = np.asarray(template, float)
    t_min, t_max = t.min(), t.max()
    t_norm = (t - t_min) / (t_max - t_min + 1e-12)
    t_int = (t_norm * 255).astype(np.uint8)
    return hashlib.sha256(t_int.tobytes() + salt).digest()  # 32 bytes


def encrypt_message(key: bytes, plaintext: str):
    iv = get_random_bytes(16)
    cipher = AES.new(key, AES.MODE_CBC, iv)
    return iv, cipher.encrypt(pad(plaintext.encode("utf-8"), AES.block_size))


def decrypt_message(iv: bytes, ciphertext: bytes, key: bytes) -> str:
    cipher = AES.new(key, AES.MODE_CBC, iv)
    return unpad(cipher.decrypt(ciphertext), AES.block_size).decode("utf-8")
