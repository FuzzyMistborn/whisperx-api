"""
WhisperX Transcription API · v1.11.0
(OpenAI-compatible)

•  GPU-only WhisperX wrapper with optional alignment & diarisation
•  Pool of N instances per model (TRANSCRIBE_CONCURRENCY) – true parallel
   transcriptions on a single big GPU (e.g. L40s); TTL-based eviction
•  OpenAI-compatible `usage` object (type=duration, seconds) on JSON responses
•  Detailed logging (freeVRAM, used=±MB, step timings)
•  `/v1/models`
      – online:  every Faster-Whisper variant + "downloaded" flag
      – offline: only variants that truly exist on disk
•  Offline mode now returns HTTP 400 when the requested model isn't cached
•  TF32 permanently disabled (reproducibility)
"""

# ───────── CUDA / TF32 OFF ─────────
import contextlib
import dataclasses
import json
import math
import os, time, logging, threading, tempfile, gc, torch, asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from enum import Enum
from pathlib import Path
from typing import Dict, Any, Tuple

import whisperx, srt, webvtt
from fastapi import Depends, FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse
from huggingface_hub.errors import LocalEntryNotFoundError
from urllib.parse import quote_plus

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)8s  %(message)s")

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
assert torch.cuda.is_available(), "CUDA GPU required"

DEVICE       = "cuda"
COMPUTE_TYPE = "float16"
# Configurable via env; default lowered to 8 to reduce VRAM pressure.
# WhisperX batch_size=16 (the old default) over-allocates activation memory
# and is the primary cause of "CUDA out of memory" on jobs that work fine
# with stock WhisperX (which uses lower or adaptive batch sizes).
BATCH_SIZE   = int(os.getenv("BATCH_SIZE", "8"))
EXECUTOR     = ThreadPoolExecutor(max_workers=int(os.getenv("MAX_THREADS", "4")))
FW_THREADS   = int(os.getenv("FASTER_WHISPER_THREADS", "0"))  # 0 ⇒ not forwarded

MAX_PROMPT_CHARS = 600  # prompts share the decoder's limited token window

_MB = 1024 * 1024
def free_mb() -> int:
    return torch.cuda.mem_get_info()[0] // _MB

async def run_sync(func, *a, **kw):
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(EXECUTOR, lambda: func(*a, **kw))

# ───────── Faster-Whisper catalogue ─────────
_MODELS = {
    "tiny.en":          "Systran/faster-whisper-tiny.en",
    "tiny":             "Systran/faster-whisper-tiny",
    "base.en":          "Systran/faster-whisper-base.en",
    "base":             "Systran/faster-whisper-base",
    "small.en":         "Systran/faster-whisper-small.en",
    "small":            "Systran/faster-whisper-small",
    "medium.en":        "Systran/faster-whisper-medium.en",
    "medium":           "Systran/faster-whisper-medium",
    "large-v1":         "Systran/faster-whisper-large-v1",
    "large-v2":         "Systran/faster-whisper-large-v2",
    "large-v3":         "Systran/faster-whisper-large-v3",
    "large":            "Systran/faster-whisper-large-v3",
    "distil-large-v2":  "Systran/faster-distil-whisper-large-v2",
    "distil-medium.en": "Systran/faster-distil-whisper-medium.en",
    "distil-small.en":  "Systran/faster-distil-whisper-small.en",
    "distil-large-v3":  "Systran/faster-distil-whisper-large-v3",
    "large-v3-turbo":   "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "turbo":            "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}

class ModelId(str, Enum):
    TINY_EN = "tiny.en"
    TINY = "tiny"
    BASE_EN = "base.en"
    BASE = "base"
    SMALL_EN = "small.en"
    SMALL = "small"
    MEDIUM_EN = "medium.en"
    MEDIUM = "medium"
    LARGE_V1 = "large-v1"
    LARGE_V2 = "large-v2"
    LARGE_V3 = "large-v3"
    LARGE = "large"
    DISTIL_LARGE_V2 = "distil-large-v2"
    DISTIL_MEDIUM_EN = "distil-medium.en"
    DISTIL_SMALL_EN = "distil-small.en"
    DISTIL_LARGE_V3 = "distil-large-v3"
    LARGE_V3_TURBO = "large-v3-turbo"
    TURBO = "turbo"

class ResponseFormat(str, Enum):
    JSON = "json"
    TEXT = "text"
    SRT = "srt"
    VTT = "vtt"
    VERBOSE_JSON = "verbose_json"

@dataclass(frozen=True)
class ASROptions:
    beam_size: int | None
    patience: float | None
    length_penalty: float | None
    best_of: int | None

# ───────── Cache-scan helpers ─────────
def _cache_roots() -> list[Path]:
    """Return every plausible HF cache directory that exists."""
    roots: set[Path] = set()
    if "HF_HOME" in os.environ:
        roots.add(Path(os.environ["HF_HOME"]))
    if "XDG_CACHE_HOME" in os.environ:
        roots.add(Path(os.environ["XDG_CACHE_HOME"]) / "huggingface" / "hub")
    roots.update({
        Path.home() / ".cache/huggingface/hub",
        Path("/root/.cache/huggingface/hub"),
        Path("/.cache/huggingface/hub"),
    })
    return [r for r in roots if r.exists()]

def local_sizes() -> list[str]:
    """Return model IDs whose snapshot exists under any cache root."""
    cached: list[str] = []
    for mid, repo in _MODELS.items():
        org, name = repo.split("/", 1)
        fragment = f"models--{org}--{quote_plus(name)}"
        if any((root / fragment).exists() for root in _cache_roots()):
            cached.append(mid)
    return cached

# ───────── Runtime flags ─────────
OFFLINE  = os.getenv("LOCAL_ONLY_MODELS", "0") == "1"
TTL_SEC  = int(os.getenv("MODEL_TTL_SEC", "600"))
HF_TOKEN = os.getenv("HF_TOKEN", "").strip() or None
DIARIZATION_MODEL = os.getenv("DIARIZATION_MODEL", "").strip() or None
TRANSCRIBE_CONCURRENCY = max(1, int(os.getenv("TRANSCRIBE_CONCURRENCY", "1")))

if OFFLINE:
    os.environ["HF_HUB_OFFLINE"] = "1"

if TRANSCRIBE_CONCURRENCY > 1:
    logging.warning(
        "TRANSCRIBE_CONCURRENCY=%d — each pool slot loads a full model copy into VRAM. "
        "Ensure sufficient GPU memory (large-v3 uses ~5-6 GB per instance).",
        TRANSCRIBE_CONCURRENCY,
    )

# Set to True the first time any model is loaded in this process lifetime.
# Prevents the idle-exit logic from triggering on a fresh container that has
# never served a job (caches are empty at startup, which would otherwise
# immediately satisfy the exit condition on the first sweep tick).
_any_model_loaded = False

# Warmup flags
WARMUP_MODEL = os.getenv("WARMUP_MODEL", "")
WARMUP_ALIGN_LANGS = [lang.strip() for lang in os.getenv("WARMUP_ALIGN_LANGS", "en").split(",")]
WARMUP_DIARIZE = os.getenv("WARMUP_DIARIZE", "0") == "1"

# ASR configuration
DEFAULT_ASR_CONFIG = {
    "large-v3": {
        "beam_size": 5,
        "patience": 1.0,
        "length_penalty": 1.0,
        "best_of": 5
    }
}
ASR_CONFIG_JSON = os.getenv("ASR_CONFIG_JSON")
ASR_CONFIG = json.loads(ASR_CONFIG_JSON) if ASR_CONFIG_JSON else DEFAULT_ASR_CONFIG

app = FastAPI(title="WhisperX Transcription API", version="1.11.0")

@app.on_event("startup")
async def on_startup():
    await warmup()

# ───────── TTL caches (align / diarize) ─────────
class TTLCache(dict):
    """Dict with TTL eviction & VRAM-usage logging."""
    def __init__(self, label: str): super().__init__(); self.label = label
    def get(self, k):
        v = super().get(k)
        if v is None:
            return None
        super().__setitem__(k, (v[0], time.time()))
        return v[0]
    def put(self, k, obj): super().__setitem__(k, (obj, time.time()))
    def sweep(self, ttl: int):
        now = time.time()
        evicted = []
        for k, (obj, ts) in list(self.items()):
            if now - ts > ttl:
                del self[k]
                del obj  # explicitly drop model reference before empty_cache()
                evicted.append(k)
        # Flush CUDA cache once after all evictions rather than per-entry.
        # gc.collect() first ensures any lingering Python-level refs are gone
        # so empty_cache() can actually return the memory to the driver pool.
        if evicted:
            gc.collect()
            torch.cuda.empty_cache()
            key_label = {"align": "lang", "diarize": "model"}[self.label]
            for k in evicted:
                logging.info("[%s_model_unload]  %s=%s  freeVRAM=%d MB",
                             self.label, key_label, k, free_mb())

A_CACHE, D_CACHE = TTLCache("align"), TTLCache("diarize")

# ───────── Whisper instance pools ─────────
class WhisperPool:
    """Pool of N whisper instances for one (model_id, asr_options) key.

    - `asyncio.Lock` serialises concurrent first-loads (so 5 simultaneous
      cold requests don't all try to load the model 5 times).
    - `asyncio.Queue` holds the warm instances; `acquire()` is an async
      context manager that hands one out and returns it on exit.
    - `last_used` is bumped on every acquire/release; the sweeper evicts the
      whole pool when it has been idle for `MODEL_TTL_SEC`.
    """

    def __init__(self, cache_key: Tuple[str, "ASROptions"], size: int):
        self.cache_key = cache_key
        self.model_id = cache_key[0]
        self.asr_options = cache_key[1]
        self.size = size
        self.instances: list = []
        self.available: asyncio.Queue = asyncio.Queue()
        self.load_lock = asyncio.Lock()
        self.last_used = time.time()

    def _load_one(self):
        options_dict = {
            k: v for k, v in self.asr_options.__dict__.items()
            if v is not None and v != 0 and v != 0.0
        }
        load_kw = dict(
            compute_type=COMPUTE_TYPE,
            local_files_only=OFFLINE,
            device=DEVICE,
            asr_options=options_dict,
        )
        if FW_THREADS:
            load_kw["threads"] = FW_THREADS
        try:
            model = whisperx.load_model(self.model_id, **load_kw)
            global _any_model_loaded
            _any_model_loaded = True
            return model
        except LocalEntryNotFoundError:
            raise HTTPException(
                status_code=400,
                detail=(f"Model '{self.model_id}' is not cached locally and "
                        "LOCAL_ONLY_MODELS=1 prevents downloading.")
            ) from None

    async def ensure_loaded(self):
        """Make sure the pool has `size` instances. Safe under concurrency."""
        if len(self.instances) >= self.size:
            return
        async with self.load_lock:
            while len(self.instances) < self.size:
                idx = len(self.instances) + 1
                log_key = f"{self.model_id} #{idx}/{self.size} asr_opts={self.asr_options}"
                before = free_mb(); _load_start("whisper", log_key)
                model = await run_sync(self._load_one)
                self.instances.append(model)
                await self.available.put(model)
                _load_end("whisper", log_key, before)

    @contextlib.asynccontextmanager
    async def acquire(self):
        await self.ensure_loaded()
        model = await self.available.get()
        self.last_used = time.time()
        try:
            yield model
        finally:
            self.last_used = time.time()
            await self.available.put(model)

    def is_idle(self) -> bool:
        """True iff every instance is in the available queue (no one using)."""
        return self.available.qsize() == len(self.instances) == self.size

    def evict(self):
        """Drop all model references and free CUDA memory.

        Caller must ensure no one is currently using an instance from this pool.
        Drains the queue first so we hold the only remaining references before
        deleting, ensuring empty_cache() can actually return memory to the driver.
        """
        # Drain the queue first so we hold the only references.
        try:
            while True:
                self.available.get_nowait()
        except asyncio.QueueEmpty:
            pass
        # Explicitly delete each model to trigger CUDA deallocation.
        for model in self.instances:
            del model
        self.instances.clear()
        gc.collect()
        torch.cuda.empty_cache()


WHISPER_POOLS: Dict[Tuple[str, "ASROptions"], WhisperPool] = {}
_POOLS_LOCK = threading.Lock()  # protects WHISPER_POOLS dict mutations only

def get_whisper_pool(model_id: str, asr_options: "ASROptions") -> WhisperPool:
    """Return (creating if needed) the pool for this (model, options) key."""
    cache_key = (model_id, asr_options)
    with _POOLS_LOCK:
        pool = WHISPER_POOLS.get(cache_key)
        if pool is None:
            pool = WhisperPool(cache_key, TRANSCRIBE_CONCURRENCY)
            WHISPER_POOLS[cache_key] = pool
        return pool

@contextlib.contextmanager
def prompt_options(whisper, prompt: str | None = None, hotwords: str | None = None):
    """Apply a per-request prompt/hotwords to an acquired instance, then restore.

    Avoids loading another model copy for each distinct prompt. Only safe while
    the caller holds the instance exclusively (see WhisperPool.acquire).
    """
    changes = {key: value.strip() for key, value in
               (("initial_prompt", prompt), ("hotwords", hotwords))
               if value and value.strip()}
    if not changes:
        yield
        return
    original = whisper.options
    whisper.options = dataclasses.replace(original, **changes)
    try:
        yield
    finally:
        whisper.options = original

# ───────── Logging helpers ─────────
def _log(tag: str, fname: str, msg: str = "", *a):
    logging.info("[%s] %s  freeVRAM=%d MB " + msg,
                 tag, Path(fname).name, free_mb(), *a)

def _load_start(lbl: str, key: str):
    logging.info("[%s_model_load_start]  %s=%s  freeVRAM=%d MB",
                 lbl, "model" if lbl in ("whisper", "diarize") else "lang", key, free_mb())

def _load_end(lbl: str, key: str, before: int):
    delta = before - free_mb()
    logging.info("[%s_model_load_end]    %s=%s  used=%+d MB  freeVRAM=%d MB",
                 lbl, "model" if lbl in ("whisper", "diarize") else "lang",
                 key, delta, free_mb())

# ───────── Loaders ─────────
# Async-safe locks – protect first-time load from event-loop blocking and
# concurrent double initialisation.  The actual load is offloaded to a
# worker thread via run_sync so the event loop stays responsive.
_ALIGN_LOAD_LOCKS: Dict[str, asyncio.Lock] = {}
_DIAR_LOAD_LOCKS: Dict[str, asyncio.Lock] = {}
_LOADERS_DICT_LOCK = threading.Lock()  # guards dict mutations only

def _get_async_lock(d: Dict[str, asyncio.Lock], key: str) -> asyncio.Lock:
    with _LOADERS_DICT_LOCK:
        lock = d.get(key)
        if lock is None:
            lock = asyncio.Lock()
            d[key] = lock
        return lock

async def load_align(lang: str):
    key = lang or "default"
    pair = A_CACHE.get(key)
    if pair:
        return pair
    async with _get_async_lock(_ALIGN_LOAD_LOCKS, key):
        pair = A_CACHE.get(key)  # re-check inside lock
        if pair:
            return pair
        before = free_mb(); _load_start("align", key)
        model, meta = await run_sync(
            whisperx.load_align_model, language_code=lang or "en", device=DEVICE)
        global _any_model_loaded
        _any_model_loaded = True
        A_CACHE.put(key, (model, meta)); _load_end("align", key, before)
        return model, meta

async def load_diar(model_name: str | None = None):
    """Load diarization pipeline; cache per model name."""
    diar_model_name = model_name or DIARIZATION_MODEL or "pyannote/speaker-diarization-3.1"
    pip = D_CACHE.get(diar_model_name)
    if pip:
        return pip
    async with _get_async_lock(_DIAR_LOAD_LOCKS, diar_model_name):
        pip = D_CACHE.get(diar_model_name)  # re-check inside lock
        if pip:
            return pip
        before = free_mb(); _load_start("diarize", diar_model_name)
        try:
            from whisperx.diarize import DiarizationPipeline as _DP
        except ImportError:
            from whisperx.diarization import DiarizationPipeline as _DP

        def _make_diar_pipeline():
            # WhisperX renamed the HF token kwarg across versions:
            #   old: use_auth_token  →  newer: hf_token  →  current: token
            # Try each in order, fall back gracefully.
            # Do NOT pass cache_dir — env vars HUGGINGFACE_HUB_CACHE / HF_HOME
            # already point to the right location; overriding with TORCH_HOME
            # sends pyannote to the wrong path.
            kw = dict(model_name=diar_model_name, device=DEVICE)
            for token_kwarg in ("token", "hf_token", "use_auth_token"):
                try:
                    return _DP(**{token_kwarg: HF_TOKEN}, **kw)
                except TypeError:
                    continue
            return _DP(**kw)

        try:
            pip = await run_sync(_make_diar_pipeline)
        except LocalEntryNotFoundError:
            raise HTTPException(
                status_code=400,
                detail=(f"Diarization model '{diar_model_name}' is not cached locally and "
                        "LOCAL_ONLY_MODELS=1 prevents downloading.")
            ) from None
        global _any_model_loaded
        _any_model_loaded = True
        D_CACHE.put(diar_model_name, pip); _load_end("diarize", diar_model_name, before)
        return pip

# ───────── Warmup ─────────
async def warmup():
    """Pre-loads default models for faster first-request processing.

    Disabled by default (WARMUP_MODEL="") to avoid holding VRAM when the
    container is idle. Set WARMUP_MODEL to a valid model ID to enable.

    Failures on individual steps are logged as warnings and never crash the
    server – a missing model during warmup is recoverable (it will be loaded
    on first request, or fail there with a proper HTTP 400/500).
    """
    if not WARMUP_MODEL:
        logging.info("Warmup disabled (WARMUP_MODEL not set).")
        return
    if WARMUP_MODEL not in _MODELS:
        logging.warning("WARMUP_MODEL '%s' not found in _MODELS, skipping.", WARMUP_MODEL)
        return

    logging.info("Warming up...")
    asr_config = ASR_CONFIG.get(WARMUP_MODEL, {})
    asr_options = ASROptions(
        beam_size=asr_config.get("beam_size"),
        patience=asr_config.get("patience"),
        length_penalty=asr_config.get("length_penalty"),
        best_of=asr_config.get("best_of"),
    )
    try:
        await get_whisper_pool(WARMUP_MODEL, asr_options).ensure_loaded()
    except Exception as e:
        logging.warning("Warmup: failed to load whisper model '%s': %s", WARMUP_MODEL, e)

    for lang in WARMUP_ALIGN_LANGS:
        if not lang:
            continue
        try:
            await load_align(lang)
        except Exception as e:
            logging.warning("Warmup: failed to load align model for lang '%s': %s", lang, e)

    if WARMUP_DIARIZE:
        try:
            await load_diar()
        except Exception as e:
            logging.warning("Warmup: failed to load diarization model: %s", e)

    logging.info("Warmup complete.")

# ───────── /v1/models ─────────
def is_cached(mid: str) -> bool:
    # Disk cache OR a pool already has at least one loaded instance.
    if mid in local_sizes():
        return True
    return any(key[0] == mid and pool.instances
               for key, pool in WHISPER_POOLS.items())

@app.get("/v1/models")
def models():
    ids = (m for m in _MODELS) if not OFFLINE else (m for m in _MODELS if is_cached(m))
    return {"data": [
        {"id": m, "object": "model", "created": 0, "owned_by": "you",
         "downloaded": is_cached(m)}
        for m in ids
    ]}

# ───────── Text helpers ─────────
def split_segments_by_speaker(segments: list[dict]) -> list[dict]:
    """Splits segments into smaller segments whenever the speaker changes at a sentence boundary."""
    if not segments or "words" not in segments[0] or not segments[0]["words"]:
        return segments

    new_segments = []
    for segment in segments:
        if "words" not in segment or not segment["words"]:
            new_segments.append(segment)
            continue

        # Fall back to segment-level speaker for words that lack one.
        # This handles the case where diarization doesn't cover the full audio
        # and some words are left without a speaker attribution.
        seg_speaker = segment.get("speaker")
        current_speaker = segment["words"][0].get("speaker") or seg_speaker
        current_words = []
        for i, word in enumerate(segment["words"]):
            speaker = word.get("speaker") or seg_speaker

            is_new_sentence = False
            if i > 0:
                prev_word = segment["words"][i-1]["word"]
                if prev_word.endswith(('.', '?', '!')):
                    is_new_sentence = True
            else:
                is_new_sentence = True

            if speaker != current_speaker and is_new_sentence and current_words:
                new_segments.append({
                    "start": current_words[0]["start"],
                    "end": current_words[-1]["end"],
                    "text": " ".join(w["word"] for w in current_words),
                    "speaker": current_speaker,
                    "words": current_words,
                })
                current_words = []

            current_speaker = speaker
            current_words.append(word)

        if current_words:
            new_segments.append({
                "start": current_words[0]["start"],
                "end": current_words[-1]["end"],
                "text": " ".join(w["word"] for w in current_words),
                "speaker": current_speaker,
                "words": current_words,
            })

    return new_segments

def _tagged(seg):
    out, cur = [], None
    for s in seg:
        if s.get("speaker") != cur:
            out.append(f"[{s['speaker']}]" if s.get("speaker") else "")
            cur = s.get("speaker")
        out.append(s["text"].strip())
    return " ".join(out).strip()

def standardize(raw, spk=False):
    if isinstance(raw, dict) and "segments" in raw:
        seg = raw["segments"]
        if spk:
            seg = split_segments_by_speaker(seg)
        txt = _tagged(seg) if spk else raw.get("text") or " ".join(s["text"].strip() for s in seg)
        return {"text": txt, "segments": seg, "language": raw.get("language")}
    if isinstance(raw, list):
        if spk:
            raw = split_segments_by_speaker(raw)
        txt = _tagged(raw) if spk else " ".join(s["text"].strip() for s in raw)
        return {"text": txt, "segments": raw, "language": None}
    return {"text": "", "segments": [], "language": None}

def srt_from(seg):
    return srt.compose([srt.Subtitle(i+1,
                                     timedelta(seconds=s["start"]),
                                     timedelta(seconds=s["end"]),
                                     (f"[{s['speaker']}] " if s.get("speaker") else "") +
                                     s["text"].strip())
                        for i, s in enumerate(seg)])

def vtt_from(seg):
    v = webvtt.WebVTT()
    for s in seg:
        v.captions.append(webvtt.Caption(
            start=webvtt.Caption.time_to_webvtt(s["start"]),
            end  = webvtt.Caption.time_to_webvtt(s["end"]),
            text=(f"[{s['speaker']}] " if s.get("speaker") else "") + s["text"].strip()))
    return v.content

# ───────── Sweeper thread ─────────
def _sweep_pools():
    """Evict whisper pools that have been idle longer than TTL_SEC."""
    now = time.time()
    with _POOLS_LOCK:
        keys = list(WHISPER_POOLS.keys())
    for key in keys:
        pool = WHISPER_POOLS.get(key)
        if pool is None:
            continue
        if now - pool.last_used <= TTL_SEC:
            continue
        if not pool.is_idle():
            continue
        with _POOLS_LOCK:
            # re-check under lock; another thread may have just acquired
            if pool.is_idle() and now - pool.last_used > TTL_SEC:
                WHISPER_POOLS.pop(key, None)
                pool.evict()
                torch.cuda.empty_cache()
                logging.info("[whisper_pool_unload]  model=%s  size=%d  freeVRAM=%d MB",
                             pool.model_id, pool.size, free_mb())

def _sweep():
    while True:
        time.sleep(60)
        _sweep_pools()
        A_CACHE.sweep(TTL_SEC)
        D_CACHE.sweep(TTL_SEC)
        gc.collect()
        # Use len() explicitly rather than truthiness to avoid any dict
        # subclass edge cases with `not cache`.
        with _POOLS_LOCK:
            pools_empty = len(WHISPER_POOLS) == 0
        a_empty = len(A_CACHE) == 0
        d_empty = len(D_CACHE) == 0
        logging.info(
            "[sweep] pools_empty=%s a_cache_keys=%s d_cache_keys=%s freeVRAM=%d MB",
            pools_empty, list(A_CACHE.keys()), list(D_CACHE.keys()), free_mb(),
        )
        # If all models have been evicted, exit the process so the CUDA
        # context is fully released back to the driver — empty_cache() alone
        # doesn't free PyTorch's reserved memory pool.  Docker's restart
        # policy (restart: unless-stopped) will bring the container back up
        # automatically, ready for the next job with a clean CUDA context.
        if pools_empty and a_empty and d_empty and _any_model_loaded:
            logging.info(
                "All models evicted and CUDA context idle — exiting process "
                "to release VRAM. Docker will restart the container."
            )
            os._exit(0)
threading.Thread(target=_sweep, daemon=True).start()

# ───────── Pipeline ─────────
async def process(path, model, lang, do_align, do_diar, trans_kw, diar_kw, diar_model_name: str | None,
                  prompt: str | None = None, hotwords: str | None = None):
    fname = Path(path).name
    try:
        wav = await run_sync(whisperx.load_audio, path)
    except Exception as e:
        logging.error("Error loading audio file %s: %s", fname, e, exc_info=True)
        raise HTTPException(status_code=400, detail=f"Error loading audio file: {e}")

    audio_sec = len(wav) / 16000
    t0 = time.perf_counter()

    try:
        # ── transcription ──────────────────────────────────────────────────
        _log("transcribe_start", fname, "model=%s", model)
        asr_config = ASR_CONFIG.get(model, {})
        asr_options = ASROptions(
            beam_size=asr_config.get("beam_size"),
            patience=asr_config.get("patience"),
            length_penalty=asr_config.get("length_penalty"),
            best_of=asr_config.get("best_of"),
        )
        pool = get_whisper_pool(model, asr_options)
        async with pool.acquire() as whisper:
            transcribe_kw = dict(trans_kw)
            if lang:
                transcribe_kw["language"] = lang
                _log("transcribe_opts", fname, "lang=%s", lang)
            else:
                _log("transcribe_opts", fname, "lang=auto")
            with prompt_options(whisper, prompt, hotwords):
                raw = await run_sync(whisper.transcribe, wav, **transcribe_kw)

        res = standardize(raw)
        del raw  # release raw result dict; segments are in res
        # Clear CUDA cache after transcription so alignment has more headroom.
        torch.cuda.empty_cache()
        _log("transcribe_end", fname, "Δ=%.2fs", time.perf_counter() - t0)

        # ── alignment ──────────────────────────────────────────────────────
        if do_align:
            t = time.perf_counter(); lang_used = res.get("language") or lang
            _log("align_start", fname, "lang=%s", lang_used)
            model_a, meta = await load_align(lang_used)
            res = standardize(await run_sync(
                whisperx.align, res["segments"], model_a, meta, wav, DEVICE))
            # Clear cache after alignment so diarization has more headroom.
            torch.cuda.empty_cache()
            _log("align_end", fname, "Δ=%.2fs", time.perf_counter() - t)

        # ── diarisation ────────────────────────────────────────────────────
        if do_diar:
            t = time.perf_counter(); _log("diarize_start", fname)
            diar_pipe = await load_diar(diar_model_name)
            spk = await run_sync(diar_pipe, wav, **diar_kw)
            res = standardize(await run_sync(
                whisperx.assign_word_speakers, spk, res), spk=True)
            _log("diarize_end", fname, "Δ=%.2fs", time.perf_counter() - t)

    except HTTPException:
        raise
    except Exception as e:
        logging.error("Error during processing of %s: %s", fname, e, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error during processing: {e}")
    finally:
        # Always release the audio array and flush the CUDA allocator,
        # regardless of success or failure.  This is the main guard against
        # VRAM leaks across requests.
        del wav
        torch.cuda.empty_cache()

    wall = time.perf_counter() - t0
    logging.info("[summary] %s Δ=%.2fs audio=%.2fs speed=%.1fx",
                 fname, wall, audio_sec, audio_sec / wall if wall else 0)
    res["duration"] = round(audio_sec, 2)
    return res

# ───────── KW builders ─────────
def build_transcribe_kwargs(batch, word_ts, vad, vad_thr):
    # Guard against None and against the falsy-zero bug: batch=0 previously
    # fell through `batch or BATCH_SIZE` and silently used the default.
    kw = {"batch_size": batch if batch is not None else BATCH_SIZE}
    if vad:
        kw["vad_filter"] = True
        # Guard against None rather than truthiness so vad_threshold=0 is
        # forwarded correctly (it is a valid probability threshold).
        if vad_thr is not None:
            kw["vad_parameters"] = {"threshold": vad_thr}
    if word_ts: kw["word_timestamps"] = True
    return kw

def build_diar_kwargs(min_spk, max_spk):
    d = {}
    # Only forward non-None, positive values.  Defaults of None (not 0) in the
    # form params ensure we never send min_speakers=0 to pyannote, which would
    # be interpreted as "zero speakers allowed" rather than "unconstrained".
    if min_spk is not None and min_spk > 0:
        d["min_speakers"] = min_spk
    if max_spk is not None and max_spk > 0:
        d["max_speakers"] = max_spk
    return d

def _usage(res):
    """OpenAI-compatible usage object (duration variant, in seconds).

    LiteLLM's TranscriptionUsageDurationObject validates `seconds` as int.
    Use math.ceil() to round up fractional durations correctly — the previous
    `int(...) + 1` always added a full extra second regardless of the fraction.
    """
    return {"type": "duration", "seconds": math.ceil(res.get("duration", 0))}

def _fmt(res, fmt):
    """Format transcription results according to the requested response format."""
    if isinstance(fmt, ResponseFormat):
        fmt = fmt.value
    text, seg = res["text"], res["segments"]
    if fmt == "text":
        return PlainTextResponse(text)
    if fmt == "srt":
        return PlainTextResponse(srt_from(seg), media_type="text/srt")
    if fmt == "vtt":
        return PlainTextResponse(vtt_from(seg), media_type="text/vtt")
    if fmt == "verbose_json":
        # OpenAI verbose_json includes top-level `duration`; we add `usage` too.
        return JSONResponse({**res, "usage": _usage(res)})
    return JSONResponse({"text": text, "usage": _usage(res)})

# ───────── Dependencies ─────────
def common_form_params(
    model: ModelId = Form("large-v3-turbo", description="Faster-Whisper model ID (see `/v1/models`)."),
    align: bool = Form(False, description="Word-level alignment via Wav2Vec2."),
    diarize: bool = Form(False, description="Speaker diarisation with `[SPK_n]` tags."),
    response_format: ResponseFormat = Form("json", description="Response format (`json`, `text`, `srt`, `vtt`, `verbose_json`)."),
    batch_size: int | None = Form(None, description=f"Whisper batch size (default: {BATCH_SIZE}, set via BATCH_SIZE env var)."),
    word_timestamps: bool = Form(False, description="Include word timestamps (needs new FW build)."),
    vad_filter: bool = Form(False, description="Apply VAD before transcription."),
    vad_threshold: float | None = Form(None, description="VAD probability threshold (default: 0.5 when vad_filter=True)."),
    min_speakers: int | None = Form(None, description="Lower bound for diarisation clustering."),
    max_speakers: int | None = Form(None, description="Upper bound for diarisation clustering."),
    prompt: str | None = Form(
        None, max_length=MAX_PROMPT_CHARS,
        description="Text used to guide style and spelling (Whisper initial_prompt)."),
    hotwords: str | None = Form(
        None, max_length=MAX_PROMPT_CHARS,
        description="Names or terms to favour."),
    diarization_model: str | None = Form(
        None,
        description="Override diarization model (e.g. 'pyannote/speaker-diarization-3.1'). "
                    "Defaults to env DIARIZATION_MODEL or 'pyannote/speaker-diarization-3.1'"
    ),
):
    return dict(
        model=model, align=align, diarize=diarize, response_format=response_format,
        batch_size=batch_size, word_timestamps=word_timestamps,
        vad_filter=vad_filter, vad_threshold=vad_threshold,
        min_speakers=min_speakers, max_speakers=max_speakers,
        diarization_model=diarization_model, prompt=prompt, hotwords=hotwords,
    )

# ───────── Endpoints ─────────
@app.post("/v1/audio/transcriptions")
async def transcriptions(
    file: UploadFile = File(..., description="Binary audio (any FFmpeg-decodable format)."),
    language: str | None = Form(None, description="Force language code; autodetect when omitted."),
    params: dict = Depends(common_form_params),
):
    """Transcribes an audio file."""
    with tempfile.NamedTemporaryFile(suffix=".audio", delete=False) as tmp:
        tmp.write(await file.read())
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp_path = tmp.name

    try:
        # Sanitize language: treat empty strings or 'auto'/'detect' as None
        lang = (language or "").strip() or None
        if lang and lang.lower() in ("auto", "detect", "autodetect"):
            lang = None
        res = await process(
            tmp_path, params["model"], lang, params["align"], params["diarize"],
            build_transcribe_kwargs(
                params["batch_size"], params["word_timestamps"],
                params["vad_filter"], params["vad_threshold"]),
            build_diar_kwargs(params["min_speakers"], params["max_speakers"]),
            params["diarization_model"],
            params["prompt"], params["hotwords"],
        )
    finally:
        # Manually manage deletion so the file is guaranteed to exist for the
        # entire duration of the async process() call (delete=False above).
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    return _fmt(res, params["response_format"])

@app.post("/v1/audio/translations")
async def translations(
    file: UploadFile = File(..., description="Binary audio (any FFmpeg-decodable format)."),
    params: dict = Depends(common_form_params),
):
    """Translates an audio file to English."""
    with tempfile.NamedTemporaryFile(suffix=".audio", delete=False) as tmp:
        tmp.write(await file.read())
        tmp.flush()
        os.fsync(tmp.fileno())
        tmp_path = tmp.name

    try:
        res = await process(
            tmp_path, params["model"], None, params["align"], params["diarize"],
            build_transcribe_kwargs(
                params["batch_size"], params["word_timestamps"],
                params["vad_filter"], params["vad_threshold"]),
            build_diar_kwargs(params["min_speakers"], params["max_speakers"]),
            params["diarization_model"],
            params["prompt"], params["hotwords"],
        )
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    return _fmt(res, params["response_format"])
