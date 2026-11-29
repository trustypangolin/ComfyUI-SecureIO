"""CEIO: encrypted container for pipeline images and videos (plan 10 §14, node request 06 SEC1).

Library + CLI. Needs `cryptography` >= 49 (native HPKE); run it with the ComfyUI venv python.

v1 (one recipient; still written when there is only one), big-endian:
    "CEIO" | version=1 u8 | suite u8 | flags u8 | key_id 16 | chunk_size u32     <- header (27 bytes)
    hpke_blob 80  = HPKE enc (32) || HPKE-sealed 32-byte file key (48)
    payload       = AES-256-GCM STREAM chunks of: u32 meta_len | meta JSON | body
    HPKE info = b"CEIO-v1" || SHA-256(header); chunk aad = SHA-256(header).

v2 (several recipients, e.g. a short-lived leaf plus a long-lived recovery key):
    "CEIO" | version=2 u8 | suite u8 | flags u8 | n u8 | chunk_size u32        <- fixed part (12 bytes)
    key_id 16 * n                                                               <- recipients, in order
    hpke_blob 80 * n                                                            <- the file key sealed to each
    payload       = as v1
    hh = SHA-256(fixed part || all key_ids); HPKE info = b"CEIO-v2" || hh; chunk aad = hh.
    Any one recipient's private key opens the file; the recipients' key_ids are the only cleartext.

v3 (decoy): two payloads, each with its own file key, so one key opens the real image and another a decoy:
    "CEIO" | 3 u8 | suite u8 | flags u8 | n_slots u8 | n_payloads=2 u8 | chunk_size u32 | payload_len u64  <- 21 bytes
    key_id 16 * n_slots                         <- real recipients, decoy recipients and filler slots, shuffled
    slot_blob 81 * n_slots = HPKE enc (32) || HPKE-sealed (file key 32 || payload index 1) (49)
    payload 0, payload 1, each exactly payload_len bytes (random order; a missing decoy is random bytes)
    payload plaintext = u32 meta_len | meta JSON | u64 body_len | body | zero padding, padded to one length
    hh = SHA-256(fixed part || key_ids); HPKE info = b"CEIO-v3" || hh; chunk aad = hh || payload index.
    Filler slots seal random bytes to throwaway keys, so every slot looks alike; which payload a key opens is
    only inside its slot. Holding one key shows the slot count and the padded length, nothing else.

Chunk i: nonce = i (11 bytes) || last (0x00/0x01). Nothing descriptive is outside the ciphertext.

CLI:
    ceio.py keygen --export KEYFILE          # TEST ONLY: writes a private key to disk
    ceio.py encrypt --recipient PUB [--recipient PUB2 ...] IN [--name N] [-o OUT] [--text]
                    [--decoy FILE --decoy-recipient PUB]     # v3: the decoy key opens FILE instead
    ceio.py decrypt --key KEYFILE IN [-o OUT]    # any recipient's key
    ceio.py inspect IN
"""
import argparse
import base64
import hashlib
import json
import os
import random
import secrets
import struct
import sys

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hpke, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

MAGIC, VERSION, VERSION_MULTI, VERSION_DECOY, SUITE_X25519_AES256GCM = b"CEIO", 1, 2, 3, 1
FLAG_INPUT, FLAG_VIDEO, FLAG_TEXT = 1, 2, 4   # FLAG_TEXT: a UTF-8 prompt (LoadEncryptedText)
HEADER = struct.Struct(">4sBBB16sI")          # v1: 27 bytes
HEADER_V2 = struct.Struct(">4sBBBBI")         # v2 fixed part: 12 bytes
HEADER_V3 = struct.Struct(">4sBBBBBIQ")       # v3 fixed part: 21 bytes
HPKE_BLOB_LEN = 32 + 32 + 16
SLOT_BLOB_LEN = 32 + 33 + 16                  # v3: file key + payload index
SLOTS_V3 = 4
HEAD_READ = 4096                              # enough bytes for any header plus its key blocks
KEY_ID_LEN = 16
MAX_RECIPIENTS = 16
CHUNK = 64 * 1024
TAG = 16
_SUITE = hpke.Suite(hpke.KEM.X25519, hpke.KDF.HKDF_SHA256, hpke.AEAD.AES_256_GCM)


class CeioError(Exception):
    """Any format or authentication failure. Never partially trusted."""


# ------------------------------------------------------------------ keys

def generate_keypair():
    """Private key stays inside OpenSSL; only the public key is exported."""
    sk = X25519PrivateKey.generate()
    return sk, public_bytes(sk.public_key())


def public_bytes(pk):
    return pk.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def parse_public(b64):
    try:
        raw = base64.b64decode(b64, validate=True)
    except ValueError as e:
        raise CeioError(f"recipient is not base64: {e}") from None
    if len(raw) != 32:
        raise CeioError(f"recipient must be a 32-byte X25519 public key, got {len(raw)} bytes")
    return X25519PublicKey.from_public_bytes(raw)


def key_id_for(pub_raw):
    return hashlib.sha256(pub_raw).digest()[:16]


# ------------------------------------------------------------------ container

def _nonce(i, last):
    if i >= 1 << 88:
        raise CeioError("too many chunks")
    return i.to_bytes(11, "big") + (b"\x01" if last else b"\x00")


def _chunks(file_key, plain, hh, chunk_size):
    aead = AESGCM(file_key)
    n = max(1, -(-len(plain) // chunk_size))
    return [aead.encrypt(_nonce(i, i == n - 1), plain[i * chunk_size:(i + 1) * chunk_size], hh) for i in range(n)]


def seal(body, meta, recipient_pub, flags=0, key_id=None, chunk_size=CHUNK, extra_recipients=()):
    """Encrypt `body` (bytes) plus `meta` (dict, stays inside the ciphertext) to an X25519 public key.
    With `extra_recipients` (more X25519 public keys) the file is v2 and any of them can open it."""
    mj = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode()
    plain = struct.pack(">I", len(mj)) + mj + body
    file_key = AESGCM.generate_key(256)
    if not extra_recipients:
        pub_raw = public_bytes(recipient_pub)
        header = HEADER.pack(MAGIC, VERSION, SUITE_X25519_AES256GCM, flags, key_id or key_id_for(pub_raw),
                             chunk_size)
        hh = hashlib.sha256(header).digest()
        blob = _SUITE.encrypt(file_key, recipient_pub, info=b"CEIO-v1" + hh)
        assert len(blob) == HPKE_BLOB_LEN
        return b"".join([header, blob] + _chunks(file_key, plain, hh, chunk_size))

    pubs = [recipient_pub, *extra_recipients]
    ids = [key_id_for(public_bytes(p)) for p in pubs]
    if len(set(ids)) != len(ids):
        raise CeioError("the same key is listed twice as a recipient")
    if len(pubs) > MAX_RECIPIENTS:
        raise CeioError(f"at most {MAX_RECIPIENTS} recipients")
    header = HEADER_V2.pack(MAGIC, VERSION_MULTI, SUITE_X25519_AES256GCM, flags, len(pubs), chunk_size) + b"".join(ids)
    hh = hashlib.sha256(header).digest()
    blobs = [_SUITE.encrypt(file_key, p, info=b"CEIO-v2" + hh) for p in pubs]
    assert all(len(b) == HPKE_BLOB_LEN for b in blobs)
    return b"".join([header] + blobs + _chunks(file_key, plain, hh, chunk_size))


def _pad_len(n):
    """Padded plaintext length: steps of 64 KiB, or about 1/16 of the size for large files."""
    step = max(CHUNK, 1 << (n // 16).bit_length())
    return max(1, -(-n // step)) * step


def _v3_plain(body, meta):
    mj = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode()
    return struct.pack(">I", len(mj)) + mj + struct.pack(">Q", len(body)) + body


def seal_decoy(body, meta, recipients, decoy=None, flags=0, chunk_size=CHUNK, slots=SLOTS_V3):
    """v3: `body`/`meta` open with any of `recipients` (X25519 public keys); `decoy` = (body, meta, [public keys])
    opens with the decoy keys instead. Without a decoy the second payload is random bytes, so a v3 file never shows
    whether it has one. Slots beyond the real recipients are filled with throwaway keys."""
    real = _v3_plain(body, meta)
    fake = _v3_plain(decoy[0], decoy[1]) if decoy else None
    real_pubs, fake_pubs = list(recipients), list(decoy[2]) if decoy else []
    if not real_pubs or (decoy and not fake_pubs):
        raise CeioError("each payload needs at least one recipient")
    if len(real_pubs) + len(fake_pubs) > slots or slots > MAX_RECIPIENTS:
        raise CeioError(f"{len(real_pubs) + len(fake_pubs)} recipients don't fit in {slots} slots")
    plain_len = _pad_len(max(len(real), len(fake or b"")))
    n_chunks = -(-plain_len // chunk_size)
    payload_len = plain_len + n_chunks * TAG
    real_idx = secrets.randbelow(2)
    entries = [(p, real_idx, True) for p in real_pubs] + [(p, 1 - real_idx, True) for p in fake_pubs]
    entries += [(X25519PrivateKey.generate().public_key(), secrets.randbelow(2), False)
                for _ in range(slots - len(entries))]
    random.SystemRandom().shuffle(entries)
    ids = [key_id_for(public_bytes(p)) for p, _, _ in entries]
    if len(set(ids)) != len(ids):
        raise CeioError("the same key is listed twice as a recipient")
    header = HEADER_V3.pack(MAGIC, VERSION_DECOY, SUITE_X25519_AES256GCM, flags, slots, 2, chunk_size,
                            payload_len) + b"".join(ids)
    hh = hashlib.sha256(header).digest()
    file_keys = [AESGCM.generate_key(256), AESGCM.generate_key(256)]
    blobs = [_SUITE.encrypt((file_keys[i] if real_slot else os.urandom(32)) + bytes([i]), p, info=b"CEIO-v3" + hh)
             for p, i, real_slot in entries]
    assert all(len(b) == SLOT_BLOB_LEN for b in blobs)
    payloads = [None, None]
    for i, plain in ((real_idx, real), (1 - real_idx, fake)):
        if plain is None:
            payloads[i] = os.urandom(payload_len)       # indistinguishable from ciphertext
        else:
            payloads[i] = b"".join(_chunks(file_keys[i], plain + bytes(plain_len - len(plain)), hh + bytes([i]),
                                           chunk_size))
        assert len(payloads[i]) == payload_len
    return b"".join([header] + blobs + payloads)


def _open_chunks(file_key, payload, step, aad):
    aead = AESGCM(file_key)
    if not payload:
        raise CeioError("no payload")
    n = -(-len(payload) // step)
    parts = []
    for i in range(n):
        try:
            parts.append(aead.decrypt(_nonce(i, i == n - 1), payload[i * step:(i + 1) * step], aad))
        except InvalidTag:
            raise CeioError(f"chunk {i} failed authentication (tampered, reordered or truncated)") from None
    return b"".join(parts)


def read_header(data):
    """Cleartext header fields. `key_id` is the first recipient; `key_ids` lists all of them."""
    if len(data) < 6:
        raise CeioError("file too short for CEIO")
    if data[:4] != MAGIC:
        raise CeioError("not a CEIO file")
    ver = data[4]
    if ver == VERSION:
        if len(data) < HEADER.size + HPKE_BLOB_LEN + TAG:
            raise CeioError("file too short for CEIO")
        _, _, suite, flags, key_id, chunk_size = HEADER.unpack_from(data)
        key_ids, header_len, n = [key_id.hex()], HEADER.size, 1
    elif ver == VERSION_MULTI:
        if len(data) < HEADER_V2.size:
            raise CeioError("file too short for CEIO")
        _, _, suite, flags, n, chunk_size = HEADER_V2.unpack_from(data)
        if not 1 <= n <= MAX_RECIPIENTS:
            raise CeioError(f"bad recipient count {n}")
        header_len = HEADER_V2.size + KEY_ID_LEN * n
        if len(data) < header_len + HPKE_BLOB_LEN * n + TAG:
            raise CeioError("file too short for CEIO")
        key_ids = [data[HEADER_V2.size + KEY_ID_LEN * i:HEADER_V2.size + KEY_ID_LEN * (i + 1)].hex() for i in range(n)]
    elif ver == VERSION_DECOY:
        if len(data) < HEADER_V3.size:
            raise CeioError("file too short for CEIO")
        _, _, suite, flags, n, n_payloads, chunk_size, payload_len = HEADER_V3.unpack_from(data)
        if not 1 <= n <= MAX_RECIPIENTS or n_payloads != 2:
            raise CeioError(f"bad slot / payload count {n} / {n_payloads}")
        header_len = HEADER_V3.size + KEY_ID_LEN * n
        if len(data) < header_len + SLOT_BLOB_LEN * n:
            raise CeioError("file too short for CEIO")
        key_ids = [data[HEADER_V3.size + KEY_ID_LEN * i:HEADER_V3.size + KEY_ID_LEN * (i + 1)].hex() for i in range(n)]
    else:
        raise CeioError(f"unsupported CEIO version {ver}")
    if suite != SUITE_X25519_AES256GCM:
        raise CeioError(f"unsupported CEIO suite {suite}")
    if not 1024 <= chunk_size <= 1 << 24:
        raise CeioError(f"bad chunk size {chunk_size}")
    h = {"version": ver, "suite": suite, "flags": flags, "key_id": key_ids[0], "key_ids": key_ids,
         "recipients": n, "chunk_size": chunk_size, "header_len": header_len}
    if ver == VERSION_DECOY:
        h.update(payloads=n_payloads, payload_len=payload_len)
    return h


def _open_v3(data, h, private_key):
    header = data[:h["header_len"]]
    hh = hashlib.sha256(header).digest()
    mine = key_id_for(public_bytes(private_key.public_key())).hex()
    if mine not in h["key_ids"]:
        raise CeioError(f"this key (key_id {mine}) is not one of the file's recipients {h['key_ids']}")
    at = h["header_len"] + SLOT_BLOB_LEN * h["key_ids"].index(mine)
    try:
        slot = _SUITE.decrypt(data[at:at + SLOT_BLOB_LEN], private_key, info=b"CEIO-v3" + hh)
    except Exception:
        raise CeioError("cannot decrypt: wrong key, or header / key block altered") from None
    file_key, idx = slot[:32], slot[32]
    if len(slot) != 33 or idx > 1:
        raise CeioError("bad key slot")
    start = h["header_len"] + SLOT_BLOB_LEN * h["recipients"] + idx * h["payload_len"]
    if len(data) != h["header_len"] + SLOT_BLOB_LEN * h["recipients"] + 2 * h["payload_len"]:
        raise CeioError("file length doesn't match its header (truncated or extended)")
    plain = _open_chunks(file_key, data[start:start + h["payload_len"]], h["chunk_size"] + TAG, hh + bytes([idx]))
    (ml,) = struct.unpack_from(">I", plain)
    if 4 + ml + 8 > len(plain):
        raise CeioError("bad metadata length")
    (bl,) = struct.unpack_from(">Q", plain, 4 + ml)
    if 12 + ml + bl > len(plain):
        raise CeioError("bad body length")
    return json.loads(plain[4:4 + ml]), plain[12 + ml:12 + ml + bl]


def open_(data, private_key):
    """-> (meta dict, body bytes). Raises CeioError on any tampering or wrong key.
    For v2, the key may be any of the recipients."""
    h = read_header(data)
    if h["version"] == VERSION_DECOY:
        return _open_v3(data, h, private_key)
    header = data[:h["header_len"]]
    hh = hashlib.sha256(header).digest()
    if h["version"] == VERSION:
        blob, info, payload_at = data[HEADER.size:HEADER.size + HPKE_BLOB_LEN], b"CEIO-v1" + hh, \
            HEADER.size + HPKE_BLOB_LEN
    else:
        mine = key_id_for(public_bytes(private_key.public_key())).hex()
        if mine not in h["key_ids"]:
            raise CeioError(f"this key (key_id {mine}) is not one of the file's recipients {h['key_ids']}")
        i = h["key_ids"].index(mine)
        at = h["header_len"] + HPKE_BLOB_LEN * i
        blob, info, payload_at = data[at:at + HPKE_BLOB_LEN], b"CEIO-v2" + hh, \
            h["header_len"] + HPKE_BLOB_LEN * h["recipients"]
    try:
        file_key = _SUITE.decrypt(blob, private_key, info=info)
    except Exception:
        raise CeioError("cannot decrypt: wrong key, or header / key block altered") from None
    plain = _open_chunks(file_key, data[payload_at:], h["chunk_size"] + TAG, hh)
    (ml,) = struct.unpack_from(">I", plain)
    if 4 + ml > len(plain):
        raise CeioError("bad metadata length")
    return json.loads(plain[4:4 + ml]), plain[4 + ml:]


# ------------------------------------------------------------------ CLI

def _load_key(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return X25519PrivateKey.from_private_bytes(base64.b64decode(d["private"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keygen", help="TEST ONLY: write a keypair to a file")
    k.add_argument("--export", required=True, help="key file to write (holds the PRIVATE key)")
    e = sub.add_parser("encrypt")
    e.add_argument("--recipient", required=True, action="append", help="base64 X25519 public key (repeatable)")
    e.add_argument("input")
    e.add_argument("--name", help="name stored inside the ciphertext (default: input file name)")
    e.add_argument("-o", "--output")
    e.add_argument("--text", action="store_true", help="IN is a UTF-8 prompt: set the text flag (LoadEncryptedText)")
    e.add_argument("--decoy", help="v3: a decoy file that --decoy-recipient's key opens instead")
    e.add_argument("--decoy-recipient", action="append", default=[], help="base64 X25519 public key (repeatable)")
    d = sub.add_parser("decrypt")
    d.add_argument("--key", required=True)
    d.add_argument("input")
    d.add_argument("-o", "--output", help="default: the stored name next to the input")
    i = sub.add_parser("inspect")
    i.add_argument("input")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "keygen":
            sk = X25519PrivateKey.generate()
            raw = sk.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                                   serialization.NoEncryption())
            pub = base64.b64encode(public_bytes(sk.public_key())).decode()
            with open(a.export, "x", encoding="utf-8") as f:
                json.dump({"warning": "TEST KEY - private key on disk", "private": base64.b64encode(raw).decode(),
                           "public": pub}, f)
            print(pub)
        elif a.cmd == "encrypt":
            with open(a.input, "rb") as f:
                body = f.read()
            name = a.name or os.path.basename(a.input)
            out = a.output or a.input + ".ceio"
            pubs = [parse_public(r) for r in a.recipient]
            flags, meta = 0, {"name": name}
            if a.text:
                body.decode("utf-8-sig")                     # refuse non-UTF-8 before sealing
                flags, meta["mime"] = FLAG_TEXT, "text/plain; charset=utf-8"
            if bool(a.decoy) != bool(a.decoy_recipient):
                raise CeioError("--decoy and --decoy-recipient go together")
            if a.decoy:
                decoy = (open(a.decoy, "rb").read(), {"name": os.path.basename(a.decoy)},
                         [parse_public(r) for r in a.decoy_recipient])
                sealed = seal_decoy(body, meta, pubs, decoy, flags=flags)
            else:
                sealed = seal(body, meta, pubs[0], flags=flags, extra_recipients=pubs[1:])
            with open(out, "xb") as f:
                f.write(sealed)
            print(out)
        elif a.cmd == "decrypt":
            meta, body = open_(open(a.input, "rb").read(), _load_key(a.key))
            out = a.output or os.path.join(os.path.dirname(a.input), os.path.basename(meta.get("name", "decrypted.bin")))
            with open(out, "xb") as f:
                f.write(body)
            print(out)
            print(json.dumps({k: v for k, v in meta.items() if k not in ("prompt", "workflow", "secure_text")}, ensure_ascii=False))
        elif a.cmd == "inspect":
            with open(a.input, "rb") as f:
                print(json.dumps(read_header(f.read(HEAD_READ))))
    except (CeioError, FileExistsError, OSError, UnicodeDecodeError) as ex:
        print(f"ceio: {ex}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
