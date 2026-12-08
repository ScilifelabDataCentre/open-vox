# AGENTS.md — Open Vox (ovox)

## Purpose
Open Vox (`ovox`) transcribes audio and video to text and supports custom/self-hosted
speech-to-text (STT) models. It is published on PyPI as a CLI. A job server and a
browser add-on will follow later.

## Architecture (one core, two modes)
The same CLI commands work in two modes:

- **Direct mode** (default, the public PyPI use case): local `ffmpeg` extracts the
  audio, then the CLI calls the user's own STT endpoint with their own API key.
  No server is needed.
- **Server mode** (`--server URL` or config, later): the CLI extracts audio locally
  (~10 MB per hour), uploads it to the job API and polls for the result. Browsers
  upload raw video, and the server handles both.

Both modes share one core pipeline:
`validate input → extract/normalise audio (ffmpeg) → chunk → STT per chunk → stitch → format output`

Keep the core free of CLI and HTTP-server concerns so the server can wrap it later as
a thin job layer.

Design decisions are in docs/design/; read them before changing the pipeline”

## Status

CLI Direct mode is in progress.

Done so far: the repository structure with a basic CLI, media-file validation
and the API-key check (`ovox check`); audio extraction and the chunk command
(`ovox chunk`, with `--dry-run`/`--plan-only`/`--json` and a manifest); and
transcription and the end-to-end pipeline (`ovox transcribe`, with
`--dry-run`/`--resume`/`-o`/`--json`): plain STT requests with
retries/backoff, bounded concurrency, a work folder for resume, word-matching
merge of hard-cut overlaps, and text-only output (segments JSON when the
endpoint returns segments). All have unit and integration tests; the STT
endpoint is faked with a local `http.server` in the integration tests.
Live end-to-end tests (`pytest -m live`, excluded from the default run)
transcribe the committed speech clip in `tests/data/audio/` against the real
endpoint and check it against the expected `.txt`; with `OVOX_TEST_MEDIA_DIR`
set they cover your own files too (`pytest -m "live and local_media"`).

**Config and API-key check**: load settings from `.env` and the environment.
   Add a command (`ovox check`) that makes a cheap authenticated
   call to the STT endpoint and reports a clear OK or failure.

**Input validation**: the file exists, is readable and non-empty, and `ffprobe`
   finds at least one audio stream. Give clear errors for missing files, for
   unsupported or corrupt media, and for video files without audio. Check that
   `ffmpeg` and `ffprobe` are on PATH.

**Audio extraction**: convert to mono, 16 kHz, compressed (for example MP3) in a temp dir, and always clean up.
There are a few runtime dependencies, including ffmpeg.
Add tests including one that runs real ffmpeg.
Also, build SttConfig from your existing settings loader and reuse whatever HTTP helper ovox check uses.

Audio extraction (audio.py)
Describing how it should work: ffmpeg takes the first audio stream only and outputs mono MP3. That works out to about 14 MB per hour of audio.
Everything happens inside workdir(), a TemporaryDirectory context manager. It cleans up on success, on exceptions and on Ctrl-C.
If ffmpeg fails, the error shows the last few lines of its stderr. There are timeouts, and an empty output file counts as an error.

**Chunking**: split under the endpoint's size and duration limits, preferably on
   silence and with a small overlap.

**Transcription**: call the STT endpoint for each chunk, with retries/backoff and
   bounded concurrency.

**Stitching**: merge chunk results, offset timestamps and de-duplicate the overlaps.

**Output formats**: `txt`, `srt`, `vtt`, `json`.

**`--json` timing output**: report per-stage timings (probe, extract, chunk, STT,
   stitch). These are used to benchmark direct mode against server mode later and
   to see where time goes (upload, queueing, STT).


## Current epic: CLI direct mode
Build and harden direct mode before any server work.

## Note about timestamps
Voxtral on vLLM doesn't provide timestamps, and Open WebUI silently drops the options. So the beta is text-only.
However, the implementation should work or give an option for a model host that does not work with words and segments in the response. That means text-only merge, and no segments JSON or subtitles. Timestamps are a bonus when the endpoint provides them, and longer term ask for timestamps to be passed through the gateway.

## Future work, later (not now):

- Define the job API contract as an OpenAPI spec from FastAPI, so the browser add-on can be developed against a stub in parallel.
- Speaker diarization: detecting multiple speakers. Two options: the STT endpoint does it vs a separate diarization step.
- putting ChunkSpec’s fields in a clearer order
- skipping chunks that are entirely silence
- Two runs on the same file at once. A lock file in the work folder would prevent this; it can wait until after the beta.
- Re-run behaviour: if only settings changed, with chunks already done, can add a --restart flag.

## Known Issues
Make a note whether each issue should be addressed soon or delayed.
-

## Conventions
- Python, packaged via `pyproject.toml`. Check it for the actual layout, entry
  point and dependencies before adding new ones.
- Keep dependencies few. Call `ffmpeg`/`ffprobe` through `subprocess` (no shell
  strings) and parse `ffprobe -print_format json`.
- Secrets live in `.env` only. `.env` stays git-ignored; keep `.env.example`
  updated whenever a setting is added.
- Use typed functions and small modules. Errors shown to users should be
  actionable messages with non-zero exit codes, not tracebacks.
- Write tests with `pytest`. Mock the STT HTTP calls, and generate tiny media
  fixtures with ffmpeg (for example a 2 s sine tone, plus a video with no audio)
  rather than committing large files. Tests must pass without network access or
  a real API key.
- Run tests before considering a task done.

## Don'ts
- Don't stray from the core task given. Any refactoring or other changes should first be explicitly asked.
- Don't build server-mode or browser code during this epic.
- Don't commit real media, transcripts or keys.
- Don't hard-code a single STT vendor. Keep the endpoint and model configurable
  (an OpenAI-compatible `/v1/audio/transcriptions` is a sensible first target).
- Don't make any commits or other git work other than git reads.
