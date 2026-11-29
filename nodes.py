"""
Encrypted savers (node request 06, SEC2 / SEC3).

Both write output/<stage>/<mirror_dir>/<stem><suffix>.<ext>.ceio, sealed to the client's
X25519 public key (`recipient`). The server can never decrypt what it saved. PNG / MP4 bytes
are built in memory only; prompt, workflow and `restore` metadata live inside the ciphertext.
No preview images are returned to the UI.
"""

import io
import json
import os

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import folder_paths

from . import ceio, decoy
from .decoy import DECOY_INPUTS
from .paths import IF_EXISTS_OPTIONS, clean_name_part, stage_output_path, write_atomic

try:
    from comfy.cli_args import args as _comfy_args
except ImportError:
    _comfy_args = None

CATEGORY = "SecureIO"


def _metadata_allowed(embed_workflow):
    return embed_workflow and not (_comfy_args is not None and _comfy_args.disable_metadata)


def _parse_restore(extra_metadata):
    if not extra_metadata or not extra_metadata.strip():
        return {}
    try:
        value = json.loads(extra_metadata)
    except json.JSONDecodeError as e:
        raise ValueError(f"extra_metadata is not valid JSON: {e}") from e
    return value if isinstance(value, dict) else {"value": value}


def _restore(extra_metadata, original, original_sha256, require_original, label):
    """The sealed 'restore' dict. With original/original_sha256 wired (as DockerCPU's SaveImageWithFilename
    does) it also carries schema 1 + provenance, so LoadEncryptedImageWithMetadata can read ORIGINAL back."""
    restore = _parse_restore(extra_metadata)
    if original is not None or original_sha256 is not None or require_original:
        restore["schema"] = 1
        restore["original"] = (original or "").strip() or None
        restore["original_sha256"] = (original_sha256 or "").strip() or None
        if require_original and not (restore["original"] and restore["original_sha256"]):
            raise ValueError(f"restore provenance: no library original for {restore.get('source') or label}; "
                             "run tools/resolve_original.py")
    restore["encrypted"] = True
    return restore


def _names(stem, suffix, ext, count):
    stem = clean_name_part(stem, "stem").strip()
    if not stem:
        raise ValueError("stem is empty; wire STEM from the loader or type a name")
    suffix = clean_name_part(suffix, "suffix")
    if count == 1:
        return [f"{stem}{suffix}.{ext}"]
    width = max(2, len(str(count - 1)))
    return [f"{stem}{suffix}_{i:0{width}d}.{ext}" for i in range(count)]


def _check_targets(paths, if_exists):
    if if_exists == "error":
        for path in paths:
            if os.path.exists(path):
                raise FileExistsError(f"Output file already exists: {path} (set if_exists to overwrite or skip)")


def _ui_entry(path):
    sub = os.path.relpath(os.path.dirname(path), folder_paths.get_output_directory()).replace("\\", "/")
    return {"filename": os.path.basename(path), "subfolder": "" if sub == "." else sub, "type": "output"}


COMMON_INPUTS = {
    "recipient": ("STRING", {"default": "", "tooltip": "Client's X25519 public key (base64). Only its private key can decrypt the output."}),
    "stage": ("STRING", {"default": "00_test", "tooltip": "Top-level folder under output, e.g. dataset_prep/01_isolate."}),
    "mirror_dir": ("STRING", {"default": "", "tooltip": "Subfolder under the stage, e.g. MIRROR_DIR from the loader."}),
    "stem": ("STRING", {"default": "", "tooltip": "Filename without extension, e.g. STEM from the loader."}),
    "if_exists": (IF_EXISTS_OPTIONS, {"default": "error"}),
    "embed_workflow": ("BOOLEAN", {"default": True, "tooltip": "Store prompt + workflow INSIDE the ciphertext."}),
}
OPTIONAL_INPUTS = {
    "suffix": ("STRING", {"default": "", "tooltip": "Appended to the stem, e.g. _p01_head."}),
    "extra_metadata": ("STRING", {"default": "", "multiline": True, "tooltip": "JSON stored (encrypted) as the 'restore' metadata."}),
    "original": ("STRING", {"forceInput": True, "tooltip": "ORIGINAL from the loader; sealed into 'restore' (null when empty)."}),
    "original_sha256": ("STRING", {"forceInput": True, "tooltip": "ORIGINAL_SHA256 from the loader; sealed into 'restore' (null when empty)."}),
    "require_original": ("BOOLEAN", {"default": False, "tooltip": "Raise and save nothing when original or original_sha256 is empty."}),
    "recovery_recipient": ("STRING", {"forceInput": True, "tooltip": "Optional second X25519 public key (base64), e.g. the recovery key: the file is then CEIO v2 and either key opens it."}),
    "secure_text": ("STRING", {"forceInput": True, "tooltip": "A prompt from Load Encrypted Text: stored INSIDE the ciphertext (with embed_workflow), so the output records the real prompt and not only the .ceio name in the job."}),
    **DECOY_INPUTS,
}


def _target(stage, mirror_dir, name, opaque):
    """(path, meta extras). Opaque: <random>.ceio in the stage folder, with the subfolder sealed inside."""
    if opaque:
        return stage_output_path(stage, "", decoy.opaque_name()), {"rel_dir": mirror_dir.strip()}
    return stage_output_path(stage, mirror_dir, name + ".ceio"), {}


def _recipients(recipient, recovery_recipient):
    """(primary public key, extra public keys). An empty/unwired recovery_recipient keeps the file v1."""
    pub = ceio.parse_public(recipient)
    extra = (ceio.parse_public(recovery_recipient),) if recovery_recipient and recovery_recipient.strip() else ()
    return pub, extra


class SaveEncryptedImageWithFilename:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), **COMMON_INPUTS}, "optional": dict(OPTIONAL_INPUTS),
                "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("saved_path",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY
    DESCRIPTION = "Saves images as output/<stage>/<mirror_dir>/<stem><suffix>.png.ceio, encrypted to `recipient`. No previews."

    def save(self, images, recipient, stage, mirror_dir, stem, if_exists="error", embed_workflow=True,
             suffix="", extra_metadata="", original=None, original_sha256=None, require_original=False,
             recovery_recipient=None, decoy_recipient=None, decoy_folder="decoys", opaque_names=False,
             secure_text=None, prompt=None, extra_pnginfo=None):
        pub, extra = _recipients(recipient, recovery_recipient)
        restore = _restore(extra_metadata, original, original_sha256, require_original,
                           "/".join(p for p in (mirror_dir.strip(), stem + suffix) if p))
        names = _names(stem, suffix, "png", len(images))
        targets = [_target(stage, mirror_dir, n, opaque_names) for n in names]
        paths = [t[0] for t in targets]
        _check_targets(paths, if_exists)

        info = PngInfo()
        if _metadata_allowed(embed_workflow):
            if prompt is not None:
                info.add_text("prompt", json.dumps(prompt))
            for key, value in (extra_pnginfo or {}).items():
                info.add_text(key, json.dumps(value))
            if secure_text is not None:
                info.add_text("secure_text", secure_text)
        info.add_text("restore", json.dumps(restore))

        ui = []
        for image, name, (path, extras) in zip(images, names, targets):
            arr = np.clip(np.round(image.cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="PNG", pnginfo=info, compress_level=4)
            meta = {"name": name, "mime": "image/png", "width": int(arr.shape[1]), "height": int(arr.shape[0]),
                    "restore": restore, **extras}
            fake = decoy.make_decoy(decoy_folder, decoy_recipient, False, arr.shape[1], arr.shape[0], ".png")
            write_atomic(path, decoy.seal(buf.getvalue(), meta, pub, extra, 0, fake, opaque_names), if_exists)
            buf.close()
            ui.append(_ui_entry(path))
        return {"ui": {"ceio": ui}, "result": ("\n".join(paths),)}


class SaveEncryptedVideoWithFilename:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": dict(COMMON_INPUTS),
                "optional": {
                    "video": ("VIDEO", {"tooltip": "A VIDEO (built-in nodes). Or wire images (+ fps, audio) instead."}),
                    "images": ("IMAGE", {"tooltip": "Frames, e.g. MiniMax H3 or VideoHelperSuite output. Used when video isn't wired."}),
                    "audio": ("AUDIO", {"tooltip": "Soundtrack for images (ignored when video is wired)."}),
                    "fps": ("FLOAT", {"default": 24.0, "min": 0.01, "max": 1000.0, "step": 0.01, "tooltip": "Frame rate for images."}),
                    "crf": ("INT", {"default": 19, "min": 0, "max": 51, "tooltip": "H.264 quality: lower = better and larger; 0 = lossless."}),
                    **OPTIONAL_INPUTS},
                "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("saved_path",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY
    DESCRIPTION = ("Saves a video (VIDEO, or IMAGE frames + fps + audio) as output/<stage>/<mirror_dir>/<stem><suffix>"
                   ".mp4.ceio (H.264, built in memory), encrypted to `recipient`.")

    def save(self, recipient, stage, mirror_dir, stem, if_exists="error", embed_workflow=True, video=None,
             images=None, audio=None, fps=24.0, crf=19, suffix="", extra_metadata="", original=None,
             original_sha256=None, require_original=False, recovery_recipient=None, decoy_recipient=None,
             decoy_folder="decoys", opaque_names=False, secure_text=None, prompt=None, extra_pnginfo=None):
        from fractions import Fraction

        from comfy_api.latest import InputImpl, Types

        if video is None:
            if images is None:
                raise ValueError("wire either video, or images (+ fps, audio)")
            video = InputImpl.VideoFromComponents(Types.VideoComponents(
                images=images, audio=audio, frame_rate=Fraction(fps).limit_denominator(1001)))
        pub, extra = _recipients(recipient, recovery_recipient)
        restore = _restore(extra_metadata, original, original_sha256, require_original,
                           "/".join(p for p in (mirror_dir.strip(), stem + suffix) if p))
        (name,) = _names(stem, suffix, "mp4", 1)
        path, extras = _target(stage, mirror_dir, name, opaque_names)
        _check_targets([path], if_exists)

        metadata = {}
        if _metadata_allowed(embed_workflow):
            metadata.update(extra_pnginfo or {})
            if prompt is not None:
                metadata["prompt"] = prompt
            if secure_text is not None:
                metadata["secure_text"] = secure_text
        metadata["restore"] = restore

        buf = io.BytesIO()   # never a file: the plaintext MP4 exists only in RAM
        video.save_to(buf, format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264, metadata=metadata,
                      crf=float(crf))
        w, h = video.get_dimensions()
        meta = {"name": name, "mime": "video/mp4", "width": int(w), "height": int(h), "restore": restore, **extras}
        fake = decoy.make_decoy(decoy_folder, decoy_recipient, True, w, h, ".mp4")
        write_atomic(path, decoy.seal(buf.getvalue(), meta, pub, extra, ceio.FLAG_VIDEO, fake, opaque_names),
                     if_exists)
        buf.close()
        return {"ui": {"ceio": [_ui_entry(path)]}, "result": (path,)}


NODE_CLASS_MAPPINGS = {
    "SaveEncryptedImageWithFilename": SaveEncryptedImageWithFilename,
    "SaveEncryptedVideoWithFilename": SaveEncryptedVideoWithFilename,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "SaveEncryptedImageWithFilename": "Save Encrypted Image With Filename",
    "SaveEncryptedVideoWithFilename": "Save Encrypted Video With Filename",
}
