# ComfyUI-SecureIO

Encrypted outputs for ComfyUI: the server writes only ciphertext that it can't decrypt itself. Plus encrypted prompt loading (see Prompts), and an encrypted image loader for inputs, which decrypts with a leaf key kept on the RAM disk, or with a long-lived recovery key.

## Nodes

| Node | Writes |
|---|---|
| `SaveEncryptedImageWithFilename` | `output/<stage>/<mirror_dir>/<stem><suffix>.png.ceio` |
| `SaveEncryptedVideoWithFilename` | `output/<stage>/<mirror_dir>/<stem><suffix>.mp4.ceio` (H.264) |

- **Inputs** are those of [ComfyUI-API-DockerCPU](https://github.com/trustypangolin/ComfyUI-API-DockerCPU)'s `SaveImageWithFilename`, plus `recipient`: the client's X25519 public key, base64.
- **`recovery_recipient`** (optional socket): a second X25519 public key, e.g. the recovery key. When wired, the file is CEIO v2 and either key opens it. Unwired, the file stays v1.
- **What gets encrypted:** the PNG or MP4 is built in memory and sealed. Prompt, workflow and `restore` metadata go inside the ciphertext.
- **What the server keeps:** the job keeps no secret, and no preview images are returned.
- **Decrypting:** `python ceio.py decrypt --key KEYFILE file.png.ceio`, with any recipient's key.

| Loader / tool | Reads |
|---|---|
| `LoadEncryptedImageWithMetadata` | a `.ceio` image (v1 or v2), decrypted in memory |
| `SecureIOInspectCeio` | only the cleartext header: version, flags, each recipient's key_id, and which local key matches it |

- **Key choice:**
  - `(match key_id)`: the key in the key dir (default `R:\leaf`, `SECUREIO_KEY_DIR`) whose key_id is one of the file's recipients. The header holds only those 16-byte fingerprints, no path or name.
  - `(recovery key)`: the recovery key (default `G:\Ai\build\ca\test-root\recovery.ceio.json`, `SECUREIO_RECOVERY_KEY`).
  - a `*.ceio.json` picked in the dropdown, or a wired `key_file` (inside the key dir).
- **`delete_leaf_after_use`** (default on): after a successful decrypt, the leaf key and its `.crt` are overwritten and deleted from the key dir. Savers seal with public keys only, so nothing later needs it. The recovery key and anything outside the key dir are never deleted. Overwriting doesn't guarantee erasure on an SSD; keep leaves on a RAM disk (or in memory only).
- **Cert check before decrypting:** the key's `<name>.crt` must sit next to it, chain to the root cert (`SECUREIO_ROOT_CERT`, default the test root's `root.crt`), be a key-agreement cert and hold the key's own public key. **Cert dates are not enforced**: anyone holding a private key can decrypt outside this node anyway, so ending access means destroying the key.
- **Outputs:** the same 14, in the same order, as DockerCPU's `LoadImageWithMetadata`, so it is a drop-in swap; then `KEY_ID` (the key that opened it) and `INFO`. Names have `.ceio` removed; `SHA256` hashes the decrypted bytes; `ORIGINAL` / `ORIGINAL_SHA256` come only from the provenance sealed in the file.
- **Wired inputs:** `ceio_path` (a `.ceio` in `input/` or `output/`, e.g. a saver's `saved_path`) and `key_file` override the dropdowns; leave the dropdowns on `(use ceio_path)` / `(use key_file)`.
- **What it doesn't cover:** downstream savers and previews still write whatever they normally write. Use the encrypted savers if the outputs must stay sealed too.

### Video

| Node | Does |
|---|---|
| `SaveEncryptedVideoWithFilename` | Takes a `VIDEO` **or** `images` (+ `fps`, `audio`), e.g. straight from MiniMax H3 or VideoHelperSuite. Encodes H.264 MP4 in memory (`crf`, 0 = lossless) and seals it with the video flag. Same recipient / recovery / provenance inputs as the image saver. |
| `LoadEncryptedVideo` | Decrypts and decodes a video `.ceio` in memory with PyAV (no ffmpeg subprocess, no temp file). Outputs `video` (`VIDEO`, the whole clip, for built-in nodes), `IMAGE` frames + `audio` + `fps` + `frame_count` (MiniMax H3, VideoHelperSuite), `video_info` (VideoHelperSuite's `VHS_VIDEOINFO`), then name / provenance / `KEY_ID` / `INFO`. `frame_load_cap`, `skip_first_frames`, `select_every_nth` apply to the frames and audio only. A video without audio gives silent audio of the same length. Same key options as the image loader. |
| `LoadEncryptedVideoFromFolder` | **One video per queued run**, picked by `index` (set it to increment and queue N runs), so memory stays at one clip. Adds `index` and `count` outputs. |

- Replace VideoHelperSuite's **Load Video** (needs a file path) and **Video Combine** (writes plaintext to output, or to temp even with saving off) with these. Its processing nodes work unchanged on the frames, audio and `video_info`.
- Decoded frames are the memory cost: 124 frames at 768×1344 are about 1.5 GB as float32. Whole files are decrypted in memory, which suits clips, not multi-GB videos.
- `SecureIOEncryptFolder` has a `media` option (`images`, `videos`, `images and videos`, `texts`). Videos are sealed as their original bytes. The image folder loader skips video files and the video folder loader skips images.

### Prompts

Normally the prompt text sits in plaintext in the job JSON, the queue and `/history`. With these nodes the job holds only a `.ceio` name.

| Node | Does |
|---|---|
| `SecureIOEncryptedTextEncode` | **Use this one where you can.** It takes `clip` and a text `.ceio`, and decrypts and encodes inside one node, the same way `CLIPTextEncode` does. Outputs `conditioning`, `NAME`, `SHA256`, `KEY_ID`, `INFO`. The text never becomes a value in the graph. |
| `LoadEncryptedText` | Decrypts to a `STRING` (`text`, then the same `NAME` / `SHA256` / `KEY_ID` / `INFO`), for nodes that need the text itself, such as MiniMax prompt widgets or a saver's `secure_text`. |

- **Making a prompt file (host):**
  - `SecureIOEncryptFolder` with `media` = `texts`: each UTF-8 `.txt` is sealed to a leaf of its own plus the recovery key.
  - Or the CLI: `python ceio.py encrypt --text --recipient PUB prompt.txt`.
  - Text files carry the **text flag** (`FLAG_TEXT` = 4) in the cleartext header, so the folder loaders skip them and the image and video loaders refuse them.
  - Decoys aren't supported for text.
- **Why the encode node is better:** when any node fails, ComfyUI puts that node's input values (`current_inputs`) in the error, sends it over the websocket and keeps it in `/history` (`execution.py`). With the encode node the prompt is never a node input. Its own encoder errors are re-raised with only the exception type and the text's SHA256. A `STRING` from `LoadEncryptedText` leaks this way if any node it's wired into fails.
- **What neither node does:** neither returns the text to the UI, puts it in `INFO` or logs it.
- **Keys:** the same choices and cert check as the image loader. `delete_leaf_after_use` is on by default, so give each prompt its own leaf (the folder encrypt does). Otherwise a second loader using the same leaf finds it gone.
- **`secure_text` on both savers** (optional socket): wire `LoadEncryptedText.text` into it to store the real prompt **inside** the ciphertext: a PNG `secure_text` chunk, or MP4 metadata. Without it, the output records only the prompt file's name. It follows `embed_workflow`. `LoadEncryptedImageWithMetadata` returns it in `Metadata RAW`, and `ceio.py decrypt` leaves it out of its printout.
- **What this doesn't cover:**
  - Prompt-enhance or LLM nodes (`TextGenerate`, LocalLLM), ShowText and PreviewAny get the text and may display or log it. Keep them out of secure workflows.
  - The worker holds the plaintext in RAM while it runs.
  - The executor cache holds the conditioning (or the string) until `POST /free`.

### Decoys and opaque names (CEIO v3, proof of concept)

The idea: leave a key lying around on purpose. Whoever finds it and decrypts gets boring landscapes and moves on. The real images need the leaf (gone after use) or the recovery key (host only).

| Node / input | Does |
|---|---|
| `SecureIODecoyKey` | **TEST ONLY.** The decoy key, created once at `SECUREIO_DECOY_KEY` (default `<test root>\private.ceio.json`) and never deleted. Its file and cert don't say "decoy". |
| `decoy_recipient`, `decoy_folder` (savers, `SecureIOEncryptFolder`) | Seal a second payload for the decoy key: a random picture from `input/<decoy_folder>`, fitted to the real image's size and saved in its format, with no prompt, workflow or provenance. Video files take a decoy video from the same folder, as is. |
| `opaque_names` | Save as `<24 hex>.ceio` directly in the stage folder. The real name and subfolder are sealed inside, and the loaders return them as `BASE_FILENAME` / `STEM` / `REL_DIR`, so mirrored saving downstream still works. `SecureIOEncryptFolder` also gives leaves neutral names and leaves the real names out of `info`. |
| `(decoy key)` (loader key choice) | Opens the decoy payload. `(match key_id)` never picks the decoy key, even if it sits in the key dir, and `delete_leaf_after_use` never deletes it. |

**What a v3 file shows:**
- **Without a key:** the version and that there are 4 slots and 2 payloads of the same length.
- **With the decoy key:** also the decoy and how much zero padding it has. The padding hints at the other payload's size, which is why decoys are fitted to the real image's size.

Slots and payloads are shuffled. Unused slots are sealed to throwaway keys. A file without a decoy has a random second payload, so v3 files look alike whether or not they have one.

**Limits:** this is camouflage for casual snooping. It doesn't hold up against anyone who reads this repo, the worker (which sees the real image by design) or someone watching ComfyUI's memory. The stage folder name is still cleartext.

| Folder / B2 node | Does |
|---|---|
| `SecureIOEncryptFolder` | **HOST ONLY, test keys.** Seals each image's original bytes in an input folder to a **new leaf of its own** (into the key dir) plus the recovery key → `output/<stage>/<input folder>/<name>.ceio`. |
| `LoadEncryptedImagesFromFolder` | Every `.ceio` under a folder in `output/` or `input/`, decrypted in memory, as lists (one entry per file, like `LoadImagesFromFolderWithMetadata`). Key: `(match key_id)` (each file's own leaf, deleted after use by default) or `(recovery key)`. `REL_DIR` is relative to that folder, for mirrored saving. All files are held in memory at once. |
| `SecureIOUploadToB2` | Uploads a saver's `.ceio` from `output/` to B2 (S3 API; `B2_KEY_ID`, `B2_APP_KEY`, `B2_ENDPOINT` from the environment). |
| `SecureIODownloadFromB2` | Downloads every `.ceio` under a B2 prefix into `output/<stage>/`. |

Both B2 nodes refuse anything that doesn't parse as a CEIO file, in either direction, and refuse an empty prefix.

Workflows in `Photo-Restore/secure/`: `host_only_encrypt_folder_batch_v1` → `vast_b2_save_image_batch_v1` (the worker's job; no previews) → `host_only_decrypt_folder_batch_v1`.

| Test node | Does |
|---|---|
| `SecureIOIssueTestLeaf` | **TEST ONLY.** Issues a new X25519 leaf, signed by the test root (`G:\Ai\build\ca\test-root`, override `SECUREIO_TEST_ROOT`), into the key dir. Its cert dates (7 days) are informational. Outputs `key_file`, `cert_path`, `recipient`, `key_id`, `info`. |
| `SecureIOTestRecoveryKey` | **TEST ONLY.** The recovery key next to the test root, created on first use; after that it reads only `recovery.crt` (public), never the private key or the root key. Outputs `recipient`, `key_id`, `info`. |

Both read the test root key inside ComfyUI, so never point them at a real root. Where the real root and recovery keys live is still to be decided.

Workflows that run on a remote worker must not contain preview nodes (see the project CLAUDE.md).

## Format

`ceio.py` is the CEIO container, usable as a library or a CLI: HPKE X25519 / HKDF-SHA256 / AES-256-GCM sealing a file key, then 64 KiB AES-256-GCM STREAM chunks. v1 has one recipient; v2 has up to 16 (the file key sealed once per recipient), and their key_ids are the only cleartext. v3 holds two padded payloads with a file key each; each slot seals a file key plus which payload it opens (CLI: `encrypt ... --decoy FILE --decoy-recipient PUB`). Its docstring has the byte layout.

## Tests

`python tests/test_nodes_offline.py <ComfyUI dir> <scratch dir>`, run with the ComfyUI venv. It doesn't need the server.

## Rules

- CPU-only.
- Dependencies: `cryptography>=49`, already in the venv.
- No network, except the two B2 nodes, which only move CEIO ciphertext.
- Never writes plaintext image bytes to disk. (Plaintext output on the host is done by an ordinary saver, e.g. DockerCPU's `SaveImageWithFilename`, never by this pack.)
- Refuses paths outside `output/` or inside `input/`.
