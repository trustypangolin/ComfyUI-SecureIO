"""
Encrypted prompts: keep prompt text out of the job JSON, the queue and /history.

A prompt is a UTF-8 text file sealed as a .ceio with the text flag (make it on the host with
SecureIOEncryptFolder, media "texts", or `ceio.py encrypt --text`). The job then holds only a file name.

- SecureIOEncryptedTextEncode (recommended): decrypts the text and encodes it with `clip`, all inside the node,
  exactly as CLIPTextEncode does. The text never becomes a value in the graph, so it can't show up in another
  node's error report: when any node fails, ComfyUI sends that node's input values (`current_inputs`) over the
  websocket and keeps them in /history.
- LoadEncryptedText: decrypts to a STRING, for nodes that need the text itself (MiniMax prompt widgets, a
  saver's `secure_text`). The string is a normal graph value from then on: an error in any node it's wired into
  reports it in `current_inputs`. Use only where the encode node can't be used.

Neither node returns the text to the UI, puts it in INFO or logs it. Key choice and the cert check are the same
as LoadEncryptedImageWithMetadata, and so is delete_leaf_after_use: give each prompt its own leaf
(SecureIOEncryptFolder does), or a second loader using the same leaf finds it gone.
"""

import hashlib
import os

import folder_paths

from . import ceio
from .loaders import (IMAGE_WIRED, _list_ceio_inputs, _list_keys, _resolve_ceio_path, _resolve_input, _resolve_key,
                      _PSEUDO_KEYS, open_sealed, sealed_names, wipe_leaf)

CATEGORY = "SecureIO"
TEXT_MIME = "text/plain; charset=utf-8"
MAX_TEXT_BYTES = 1 << 20   # a prompt, not a document


def _text_inputs():
    return {
        "required": {
            "text_file": (_list_ceio_inputs(), {"tooltip": "A text .ceio under the input folder (ignored when ceio_path is wired)."}),
            "key": (_list_keys(), {"tooltip": "(match key_id): the R:\\leaf key that is one of the file's recipients. (recovery key): the long-lived recovery key. (decoy key): opens a v3 file's decoy. Or pick a *.ceio.json. Ignored when key_file is wired. The key's .crt must chain to the root."}),
            "delete_leaf_after_use": ("BOOLEAN", {"default": True, "tooltip": "After a successful decrypt, delete the leaf key and its .crt from the key dir. Give each prompt its own leaf, or another loader using the same leaf will find it gone."}),
        },
        "optional": {
            "ceio_path": ("STRING", {"forceInput": True, "tooltip": "Overrides text_file: a .ceio path in input/ or output/."}),
            "key_file": ("STRING", {"forceInput": True, "tooltip": "Overrides key: a *.ceio.json name or path inside the key dir."}),
        },
    }


def open_text(text_file="", key="", delete_leaf_after_use=True, ceio_path=None, key_file=None):
    """Decrypt a text .ceio in memory. -> (text, name, sha256, key_id, info). INFO never holds the text."""
    path = _resolve_ceio_path(ceio_path)[0] if ceio_path else _resolve_input(text_file)
    with open(path, "rb") as f:
        data = f.read()
    header = ceio.read_header(data)
    if not header["flags"] & ceio.FLAG_TEXT:
        raise ValueError(f"{os.path.basename(path)} is not a text .ceio (no text flag)")
    meta, body, key_path, key_id, cert_line, how = open_sealed(path, data, header, key, key_file)
    if len(body) > MAX_TEXT_BYTES:
        raise ValueError(f"{os.path.basename(path)}: text is {len(body)} bytes, more than {MAX_TEXT_BYTES}")
    try:
        text = body.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError(f"{os.path.basename(path)} is not UTF-8 text") from None   # no excerpt of the bytes
    name, _ = sealed_names(path, meta, header)
    sha = hashlib.sha256(body).hexdigest()
    wiped = wipe_leaf(key_path) if delete_leaf_after_use else "kept (delete_leaf_after_use off)"
    info = "\n".join([
        "decrypted in memory (text not shown, not logged, not returned to the UI)",
        f"file      : {path}",
        f"header    : CEIO v{header['version']}, {header['recipients']} recipient(s), flags {header['flags']}",
        *[f"recipient : {k}{'   <== opened with this key' if k == key_id else ''}" for k in header["key_ids"]],
        f"key file  : {key_path} ({how})",
        f"cert      : {cert_line}",
        f"after use : {wiped}",
        f"text      : {len(text)} characters, sha256 {sha}",
    ])
    return text, name, sha, key_id, info


def _is_changed(text_file="", key="", **_linked):
    m = hashlib.sha256((key or "").encode())
    m.update("|".join(_list_keys()).encode())
    try:
        with open(_resolve_input(text_file), "rb") as f:
            m.update(f.read())
    except (OSError, ValueError):
        pass
    return m.hexdigest()


def _validate(text_file, key):
    try:
        if text_file and text_file != IMAGE_WIRED:
            if not os.path.isfile(_resolve_input(text_file)):
                return f"Invalid text file: {text_file}"
        if key and key not in _PSEUDO_KEYS:
            _resolve_key(key)
    except ValueError as e:
        return str(e)
    return True


class SecureIOEncryptedTextEncode:
    @classmethod
    def INPUT_TYPES(cls):
        spec = _text_inputs()
        spec["required"] = {"clip": ("CLIP", {"tooltip": "The text encoder, as for CLIPTextEncode."}), **spec["required"]}
        return spec

    RETURN_TYPES = ("CONDITIONING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("conditioning", "NAME", "SHA256", "KEY_ID", "INFO")
    FUNCTION = "encode"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Decrypts a text .ceio and encodes it with clip, like CLIPTextEncode, inside this one node: the "
                   "prompt text never appears in the job, /history or another node's error report.")

    def encode(self, clip, text_file="", key="", delete_leaf_after_use=True, ceio_path=None, key_file=None):
        if clip is None:
            raise RuntimeError("clip input is invalid: None")
        text, name, sha, key_id, info = open_text(text_file, key, delete_leaf_after_use, ceio_path, key_file)
        try:
            cond = clip.encode_from_tokens_scheduled(clip.tokenize(text))
        except Exception as e:
            # Re-raise without the original message or chain: a tokenizer error could quote the text.
            raise RuntimeError(f"text encoding failed ({type(e).__name__}); text sha256 {sha}") from None
        finally:
            del text
        return (cond, name, sha, key_id, info)

    @classmethod
    def IS_CHANGED(cls, clip=None, text_file="", key="", **linked):
        return _is_changed(text_file, key)

    @classmethod
    def VALIDATE_INPUTS(cls, text_file, key):
        return _validate(text_file, key)


class LoadEncryptedText:
    @classmethod
    def INPUT_TYPES(cls):
        return _text_inputs()

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("text", "NAME", "SHA256", "KEY_ID", "INFO")
    FUNCTION = "execute"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Decrypts a text .ceio to a STRING in memory. Prefer Encrypted Text Encode: once the text is a "
                   "STRING, an error in any node it feeds puts it in that error report.")

    def execute(self, text_file="", key="", delete_leaf_after_use=True, ceio_path=None, key_file=None):
        return open_text(text_file, key, delete_leaf_after_use, ceio_path, key_file)

    @classmethod
    def IS_CHANGED(cls, text_file="", key="", **linked):
        return _is_changed(text_file, key)

    @classmethod
    def VALIDATE_INPUTS(cls, text_file, key):
        return _validate(text_file, key)


NODE_CLASS_MAPPINGS = {"SecureIOEncryptedTextEncode": SecureIOEncryptedTextEncode,
                       "LoadEncryptedText": LoadEncryptedText}
NODE_DISPLAY_NAME_MAPPINGS = {"SecureIOEncryptedTextEncode": "SecureIO: Encrypted Text Encode (CLIP)",
                              "LoadEncryptedText": "Load Encrypted Text"}
