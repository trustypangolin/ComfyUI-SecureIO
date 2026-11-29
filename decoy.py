"""
Decoys and opaque names (CEIO v3), shared by the savers and SecureIOEncryptFolder.

- A decoy is a boring picture (e.g. a landscape) sealed in the same file as the real image, to the decoy key, which
  is left lying around on purpose. Whoever finds that key and uses it gets the decoy. The real image needs the
  real leaf or the recovery key.
- Image decoys are fitted (cropped + resized) to the real image's size and saved in the real image's format, so
  their padded sizes and metadata look alike. Video decoys are used as they are (padding covers the difference).
  A decoy carries no prompt or workflow (those would describe the real job).
- Opaque names: the file on disk is <random>.ceio directly in the stage folder. The real name and subfolder are
  sealed inside (meta "name" / "rel_dir") and the loaders give them back as BASE_FILENAME / STEM / REL_DIR.
"""

import io
import os
import secrets

from PIL import Image, ImageOps

import folder_paths

from . import ceio

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi"}
_PIL_FORMAT = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP", ".tif": "TIFF", ".tiff": "TIFF",
               ".bmp": "BMP"}
_MIME = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp", "TIFF": "image/tiff", "BMP": "image/bmp"}

DECOY_INPUTS = {
    "decoy_recipient": ("STRING", {"forceInput": True, "tooltip": "Decoy public key (from Decoy Key). When wired, the file is CEIO v3 and the decoy key opens a picture from decoy_folder instead of the real one."}),
    "decoy_folder": ("STRING", {"default": "decoys", "tooltip": "Folder under input/ with boring pictures (and videos, for video files). One is picked at random per file."}),
    "opaque_names": ("BOOLEAN", {"default": False, "tooltip": "Save as <random>.ceio straight in the stage folder; the real name and subfolder are sealed inside. Also makes the file CEIO v3."}),
}


def opaque_name():
    return secrets.token_hex(12) + ".ceio"


def _decoy_files(folder, video):
    base = folder_paths.get_input_directory()
    path = os.path.abspath(os.path.join(base, (folder or "").strip() or "decoys"))
    if not folder_paths.is_within_directory(base, path) or not os.path.isdir(path):
        raise ValueError(f"decoy_folder {folder!r} is not a folder inside input/")
    exts = VIDEO_EXTS if video else IMAGE_EXTS
    found = sorted(os.path.join(path, f) for f in os.listdir(path) if os.path.splitext(f)[1].lower() in exts)
    if not found:
        raise ValueError(f"no decoy {'videos' if video else 'images'} in input/{folder}")
    return found


def fit_image(src_bytes, width, height, ext):
    """Decoy picture cropped/resized to width x height, encoded like a file with extension `ext`."""
    fmt = _PIL_FORMAT.get(ext.lower(), "PNG")
    with Image.open(io.BytesIO(src_bytes)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im = ImageOps.fit(im, (int(width), int(height)), Image.LANCZOS)
        buf = io.BytesIO()
        kw = {"PNG": {"compress_level": 4}, "JPEG": {"quality": 92}, "WEBP": {"quality": 90}}.get(fmt, {})
        im.save(buf, format=fmt, **kw)
    return buf.getvalue(), _MIME[fmt]


def make_decoy(decoy_folder, decoy_recipient, video, width, height, ext):
    """-> (body, meta, [public key]) for ceio.seal_decoy, or None when no decoy key is wired."""
    if not (decoy_recipient and decoy_recipient.strip()):
        return None
    pub = ceio.parse_public(decoy_recipient)
    src = secrets.choice(_decoy_files(decoy_folder, video))
    with open(src, "rb") as f:
        raw = f.read()
    stem, src_ext = os.path.splitext(os.path.basename(src))
    if video:
        import av
        with av.open(io.BytesIO(raw)) as c:
            cc = c.streams.video[0].codec_context
            w, h = cc.width, cc.height
        mime = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm",
                ".mkv": "video/x-matroska"}.get(src_ext.lower(), "application/octet-stream")
        meta = {"name": stem + src_ext.lower(), "mime": mime, "width": w, "height": h, "restore": {"encrypted": True}}
        return raw, meta, [pub]
    body, mime = fit_image(raw, width, height, ext)
    meta = {"name": stem + ext.lower(), "mime": mime, "width": int(width), "height": int(height),
            "restore": {"encrypted": True}}
    return body, meta, [pub]


def seal(body, meta, pub, extra, flags, decoy, opaque):
    """v3 when there is a decoy or opaque names are on (a v3 file never shows whether it has a decoy); else v1/v2."""
    if decoy is None and not opaque:
        return ceio.seal(body, meta, pub, flags=flags, extra_recipients=extra)
    return ceio.seal_decoy(body, meta, [pub, *extra], decoy, flags=flags)
