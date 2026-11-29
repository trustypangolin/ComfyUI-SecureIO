"""
Encrypted video loaders. Decrypt in memory and decode with PyAV from a BytesIO: nothing plaintext touches disk,
and no ffmpeg subprocess or file path is involved.

Outputs fit all three node families:
- VIDEO                      ComfyUI built-in video nodes (VideoFromFile over the decrypted bytes, full clip)
- IMAGE frames + AUDIO + fps MiniMax H3 nodes and VideoHelperSuite processing nodes
- video_info (VHS_VIDEOINFO) VideoHelperSuite's info dict (source_* / loaded_* fps, frame count, duration, size)
frame_load_cap / skip_first_frames / select_every_nth (as in VideoHelperSuite's loader) apply to IMAGE and AUDIO
only; VIDEO is always the whole clip. A video without an audio track gives silent audio of the same length.

LoadEncryptedVideoFromFolder decodes ONE video per queued run (pick it with `index`; set the widget to increment
and queue N runs), so memory stays at one clip.
"""

import hashlib
import io
import os

import numpy as np
import torch

import folder_paths

from . import ceio
from .batch import _resolve_folder, ceio_files
from .loaders import (IMAGE_WIRED, KEY_DECOY, KEY_MATCH, KEY_RECOVERY, _PSEUDO_KEYS, _carried_original,
                      _list_ceio_inputs, _list_keys, _resolve_ceio_path, _resolve_input, _resolve_key, join_rel,
                      open_sealed, sealed_names, wipe_leaf)

CATEGORY = "SecureIO"
SILENT_RATE = 44100

FRAME_INPUTS = {
    "frame_load_cap": ("INT", {"default": 0, "min": 0, "max": 100000, "tooltip": "Max frames to decode into IMAGE. 0 = all."}),
    "skip_first_frames": ("INT", {"default": 0, "min": 0, "max": 100000}),
    "select_every_nth": ("INT", {"default": 1, "min": 1, "max": 1000}),
}
RETURN_TYPES = ("VIDEO", "IMAGE", "AUDIO", "FLOAT", "INT", "VHS_VIDEOINFO", "STRING", "STRING", "STRING", "STRING",
                "STRING", "STRING", "STRING", "STRING")
RETURN_NAMES = ("video", "IMAGE", "audio", "fps", "frame_count", "video_info", "BASE_FILENAME", "STEM", "REL_DIR",
                "SHA256", "ORIGINAL", "ORIGINAL_SHA256", "KEY_ID", "INFO")


def decode(body, frame_load_cap=0, skip_first_frames=0, select_every_nth=1):
    """Decrypted container bytes -> (frames [N,H,W,3] float32, audio dict, loaded_fps, info dict)."""
    import av

    with av.open(io.BytesIO(body)) as c:
        if not c.streams.video:
            raise ValueError("no video stream in the decrypted file")
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        src_fps = float(vs.average_rate) if vs.average_rate else 24.0
        frames, idx = [], 0
        for frame in c.decode(vs):
            if idx >= skip_first_frames and (idx - skip_first_frames) % select_every_nth == 0:
                frames.append(torch.from_numpy(frame.to_ndarray(format="rgb24")))
                if frame_load_cap and len(frames) >= frame_load_cap:
                    idx += 1
                    break
            idx += 1
        src_w, src_h = vs.codec_context.width, vs.codec_context.height
        src_count = vs.frames or idx
    if not frames:
        raise ValueError(f"no frames selected (skip_first_frames={skip_first_frames}, cap={frame_load_cap})")
    images = torch.stack(frames).float().div_(255.0)
    del frames
    loaded_fps = src_fps / select_every_nth
    start = skip_first_frames / src_fps
    length = images.shape[0] * select_every_nth / src_fps

    with av.open(io.BytesIO(body)) as c:
        if c.streams.audio:
            a = c.streams.audio[0]
            rs = av.AudioResampler(format="fltp", layout=a.layout.name, rate=a.rate)
            chunks = [r.to_ndarray() for f in c.decode(a) for r in rs.resample(f)]
            chunks += [r.to_ndarray() for r in rs.resample(None)]
            rate = int(a.rate)
            wave = np.concatenate(chunks, axis=1) if chunks else np.zeros((a.channels or 1, 0), np.float32)
            wave = wave[:, int(start * rate):int((start + length) * rate)]
            audio = {"waveform": torch.from_numpy(np.ascontiguousarray(wave, dtype=np.float32)).unsqueeze(0),
                     "sample_rate": rate}
            audio_note = f"{wave.shape[0]} ch {rate} Hz"
        else:
            audio = {"waveform": torch.zeros(1, 1, int(length * SILENT_RATE)), "sample_rate": SILENT_RATE}
            audio_note = "no audio track (silent audio returned)"
    info = {"source_fps": src_fps, "source_frame_count": src_count, "source_duration": src_count / src_fps,
            "source_width": src_w, "source_height": src_h, "loaded_fps": loaded_fps,
            "loaded_frame_count": int(images.shape[0]), "loaded_duration": images.shape[0] / loaded_fps,
            "loaded_width": int(images.shape[2]), "loaded_height": int(images.shape[1])}
    return images, audio, loaded_fps, info, audio_note


def load_one(path, base, key, key_file, delete_leaf_after_use, frame_load_cap, skip_first_frames, select_every_nth):
    from comfy_api.latest import InputImpl

    with open(path, "rb") as f:
        data = f.read()
    header = ceio.read_header(data)
    if header["flags"] & ceio.FLAG_TEXT or not header["flags"] & ceio.FLAG_VIDEO:
        raise ValueError(f"{os.path.basename(path)} holds an image, not a video; use Load Encrypted Image")
    meta, body, key_path, key_id, cert_line, how = open_sealed(path, data, header, key, key_file)
    del data
    images, audio, fps, vinfo, audio_note = decode(body, frame_load_cap, skip_first_frames, select_every_nth)
    video = InputImpl.VideoFromFile(io.BytesIO(body))
    sha = hashlib.sha256(body).hexdigest()
    wiped = wipe_leaf(key_path) if delete_leaf_after_use else "kept (delete_leaf_after_use off)"
    plain, sealed_rel = sealed_names(path, meta, header)
    rel = join_rel(os.path.relpath(os.path.dirname(path), base).replace("\\", "/"), sealed_rel)
    restore = meta.get("restore") if isinstance(meta.get("restore"), dict) else {}
    info = "\n".join([
        "decrypted and decoded in memory (nothing plaintext written)",
        f"file      : {path}",
        f"header    : CEIO v{header['version']}, {header['recipients']} slot(s), video",
        *[f"recipient : {k}{'   <== opened with this key' if k == key_id else ''}" for k in header["key_ids"]],
        f"key file  : {key_path} ({how})",
        f"cert      : {cert_line}",
        f"after use : {wiped}",
        f"video     : {vinfo['source_width']}x{vinfo['source_height']}, {vinfo['source_frame_count']} frames "
        f"@ {vinfo['source_fps']:.3f} fps; loaded {vinfo['loaded_frame_count']} @ {fps:.3f} fps",
        f"audio     : {audio_note}",
        f"sha256    : {sha}",
        f"restore   : {restore}",
    ])
    return (video, images, audio, fps, int(images.shape[0]), vinfo, plain, plain.rsplit(".", 1)[0],
            rel, sha, *_carried_original(restore), key_id, info)


class LoadEncryptedVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "video": (_list_ceio_inputs(), {"tooltip": "A video .ceio under input/ (ignored when ceio_path is wired)."}),
            "key": (_list_keys(), {"tooltip": "(match key_id): the file's own leaf in R:\\leaf. (recovery key): the recovery key."}),
            "delete_leaf_after_use": ("BOOLEAN", {"default": True}),
            **FRAME_INPUTS,
        }, "optional": {
            "ceio_path": ("STRING", {"forceInput": True}),
            "key_file": ("STRING", {"forceInput": True}),
        }}

    RETURN_TYPES, RETURN_NAMES = RETURN_TYPES, RETURN_NAMES
    FUNCTION = "execute"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Decrypts a video .ceio in memory. VIDEO for built-in nodes; IMAGE frames + AUDIO + fps for MiniMax "
                   "H3 and VideoHelperSuite; video_info for VideoHelperSuite.")

    def execute(self, video="", key="", delete_leaf_after_use=True, frame_load_cap=0, skip_first_frames=0,
                select_every_nth=1, ceio_path=None, key_file=None):
        if ceio_path:
            path, base = _resolve_ceio_path(ceio_path)
        else:
            path, base = _resolve_input(video), folder_paths.get_input_directory()
        return load_one(path, base, key, key_file, delete_leaf_after_use, frame_load_cap, skip_first_frames,
                        select_every_nth)

    @classmethod
    def IS_CHANGED(cls, video="", key="", **kw):
        m = hashlib.sha256(f"{key}|{sorted(kw.items())}|{'|'.join(_list_keys())}".encode())
        try:
            st = os.stat(_resolve_input(video))
            m.update(f"{video}|{st.st_size}|{st.st_mtime_ns}".encode())
        except (OSError, ValueError):
            pass
        return m.hexdigest()

    @classmethod
    def VALIDATE_INPUTS(cls, video, key):
        try:
            if video and video != IMAGE_WIRED and not os.path.isfile(_resolve_input(video)):
                return f"Invalid video file: {video}"
            if key and key not in _PSEUDO_KEYS:
                _resolve_key(key)
        except ValueError as e:
            return str(e)
        return True


def _video_files(root, folder, recursive):
    return ceio_files(_resolve_folder(root, folder), recursive, video=True)


class LoadEncryptedVideoFromFolder:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "root": (["output", "input"], {"default": "output"}),
            "folder": ("STRING", {"default": "secure/encrypted_in"}),
            "recursive": ("BOOLEAN", {"default": True}),
            "index": ("INT", {"default": 0, "min": 0, "max": 1000000, "control_after_generate": True,
                              "tooltip": "Which video (sorted by path). Set to increment and queue one run per video."}),
            "key": ([KEY_MATCH, KEY_RECOVERY, KEY_DECOY], {}),
            "delete_leaf_after_use": ("BOOLEAN", {"default": True}),
            **FRAME_INPUTS,
        }}

    RETURN_TYPES = RETURN_TYPES + ("INT", "INT")
    RETURN_NAMES = RETURN_NAMES + ("index", "count")
    FUNCTION = "execute"
    CATEGORY = CATEGORY
    DESCRIPTION = "Decrypts ONE video .ceio from a folder per queued run (by index), so memory stays at one clip."

    @classmethod
    def IS_CHANGED(cls, root, folder, recursive, index, key, **kw):
        try:
            files = _video_files(root, folder, recursive)
        except ValueError as e:
            return str(e)
        m = hashlib.sha256(f"{index}|{key}|{sorted(kw.items())}|{len(files)}|{'|'.join(_list_keys())}".encode())
        if index < len(files):
            st = os.stat(files[index])
            m.update(f"{files[index]}|{st.st_size}|{st.st_mtime_ns}".encode())
        return m.hexdigest()

    def execute(self, root, folder, recursive, index, key, delete_leaf_after_use, frame_load_cap=0,
                skip_first_frames=0, select_every_nth=1):
        files = _video_files(root, folder, recursive)
        if not files:
            raise ValueError(f"no video .ceio files in {root}/{folder}")
        if index >= len(files):
            raise ValueError(f"index {index} is past the last video (there are {len(files)}: 0..{len(files) - 1})")
        out = load_one(files[index], _resolve_folder(root, folder), key, None, delete_leaf_after_use,
                       frame_load_cap, skip_first_frames, select_every_nth)
        return out + (index, len(files))


NODE_CLASS_MAPPINGS = {"LoadEncryptedVideo": LoadEncryptedVideo,
                       "LoadEncryptedVideoFromFolder": LoadEncryptedVideoFromFolder}
NODE_DISPLAY_NAME_MAPPINGS = {"LoadEncryptedVideo": "Load Encrypted Video",
                              "LoadEncryptedVideoFromFolder": "Load Encrypted Video From Folder (one per run)"}
