# Local LLM Translator (FastAPI + LM Studio)

Translates text via a locally hosted LLM served by **LM Studio**, using its
OpenAI-compatible REST API. Supports switching between `qwen/qwen3-8b` and
`qwen3.5-9b`.

## 1. Prerequisites

1. **LM Studio** installed, with both models downloaded.
2. In LM Studio:
   - Go to the **Developer** tab (left sidebar) → **Local Server**.
   - Load `qwen/qwen3-8b` (and/or `qwen3.5-9b`) — LM Studio can hot-swap
     the loaded model per request if "Just-in-Time model loading" is
     enabled in Settings, otherwise load whichever model you'll call first.
   - Click **Start Server**. By default it runs at `http://localhost:1234`.
   - Confirm the exact model identifier shown in LM Studio matches what's
     in `.env` (`MODEL_QWEN3_8B`, `MODEL_QWEN35_9B`) — these must match
     exactly, character for character.

## 2. Project structure

```
translator-api/
├── app/
│   ├── __init__.py
│   ├── main.py            # FastAPI app, CORS, /health, mounts static/
│   ├── config.py          # env-driven settings, model name mapping
│   ├── schemas.py         # request/response Pydantic models
│   ├── llm_client.py      # talks to LM Studio via OpenAI SDK (sync + streaming)
│   └── routers/
│       ├── __init__.py
│       └── translate.py   # /api/translate, /api/translate/stream,
│                           # /api/translate/batch, /api/models
├── static/
│   └── index.html          # zero-build browser test UI
├── requirements.txt
├── .env
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## 3. Install & run

```bash
cd translator-api
python -m venv .venv
source .venv/bin/activate    # Windows: .venv\Scripts\activate

pip install -r requirements.txt

uvicorn app.main:app --reload --port 8000
```

- Interactive API docs: **http://localhost:8000/docs**
- Test UI in your browser: **http://localhost:8000/** (talks to the API via fetch, supports both normal and streaming translation)

### Docker instead

```bash
docker compose up --build
```

This runs the API in a container while pointing at LM Studio on your host
machine (`host.docker.internal:1234`). On Linux, `extra_hosts` in
`docker-compose.yml` handles the DNS mapping automatically.

## 4. Usage

### Check health / confirm LM Studio wiring
```bash
curl http://localhost:8000/health
```

### List available model keys
```bash
curl http://localhost:8000/api/models
```

### Translate
```bash
curl -X POST http://localhost:8000/api/translate \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Where is the nearest train station?",
    "target_language": "German",
    "model": "qwen3-8b"
  }'
```

Response:
```json
{
  "translated_text": "Wo ist der nächste Bahnhof?",
  "detected_source_language": "English",
  "model_used": "qwen/qwen3-8b",
  "target_language": "German"
}
```

To use the other model, pass `"model": "qwen3.5-9b"`. Omit `"model"`
entirely to use whatever `DEFAULT_MODEL_KEY` is set to in `.env`.

### Streaming translation (SSE)

```bash
curl -N -X POST http://localhost:8000/api/translate/stream \
  -H "Content-Type: application/json" \
  -d '{"text": "This is a longer paragraph to translate.", "target_language": "Italian"}'
```

Emits `data: {"delta": "..."}` events as tokens arrive, then
`data: {"done": true}`. Streaming mode skips JSON-mode parsing (plain text
only), since structured JSON can't be usefully streamed chunk-by-chunk.

### Batch translation

```bash
curl -X POST http://localhost:8000/api/translate/batch \
  -H "Content-Type: application/json" \
  -d '{
    "texts": ["Good morning", "See you tomorrow", "Thank you very much"],
    "target_language": "Spanish"
  }'
```

Processes up to 50 texts per request, 3 at a time concurrently
(`BATCH_CONCURRENCY` in `app/routers/translate.py`) — local single-GPU LM
Studio setups usually serialize inference anyway, so this avoids flooding
the server while still overlapping some request/response overhead. Each
item reports its own error independently rather than failing the whole
batch.

## 5. How it's wired to LM Studio

- `app/llm_client.py` creates an `AsyncOpenAI` client pointed at
  `LMSTUDIO_BASE_URL` (default `http://localhost:1234/v1`), which is the
  exact endpoint LM Studio's local server exposes — it mimics OpenAI's
  `/v1/chat/completions` API, so the official `openai` Python SDK works
  unmodified, just with `base_url` overridden.
- `app/config.py` maps short API-facing keys (`qwen3-8b`, `qwen3.5-9b`) to
  the literal model identifiers LM Studio expects in the `model` field of
  a chat completion request.
- The system prompt instructs the model to return strict JSON
  (`translated_text` + `detected_source_language`), and `llm_client.py`
  parses it defensively (stripping stray markdown fences) since small
  local models occasionally wrap JSON in code fences.

## 6. Large-text chunking

Any request with `text` longer than `CHUNK_MAX_CHARACTERS` (default 3000,
set in `.env`) is automatically split and translated in pieces instead of
being sent as one oversized request that could exceed the local model's
context window. No client-side changes are needed — this is transparent to
callers of `/api/translate`, `/api/translate/stream`, and
`/api/translate/batch`.

**How splitting works** (`app/chunking.py`):
- Text is split on sentence boundaries (`.`, `!`, `?`, and their Arabic/
  Persian/CJK equivalents `؟ ۔ 。！？`), then packed greedily into chunks up
  to `CHUNK_MAX_CHARACTERS` each — sentences are never cut in half. A
  single run-on "sentence" longer than the limit (e.g. no punctuation at
  all) falls back to a whitespace-safe hard split.
- Each chunk after the first carries up to `CHUNK_OVERLAP_CHARACTERS`
  (default 300) of trailing text from the *previous* chunk, sent to the
  model as a `PREVIOUS CONTEXT (reference only, do NOT translate or repeat
  this)` block. This keeps terminology, tone, and pronouns consistent
  across chunk boundaries — **without** ever asking the model to translate
  the same text twice.

  This is a deliberate design choice over a more literal "overlapping
  output" approach: translated text doesn't line up character-for-character
  the way source text does, so de-duplicating translated overlap after the
  fact is unreliable across languages. Using the overlap as untranslated
  context sidesteps that problem entirely.
- On the non-streaming path (`translate_text`), the source language is
  detected once (from the first chunk, or from the user-supplied
  `source_language`) and then locked in for every subsequent chunk, so
  detection can't disagree between chunks of the same document.
- On the streaming path, chunks are translated and streamed strictly in
  order (never concurrently, so output order is guaranteed), but — since
  streaming mode skips structured JSON output — source-language locking
  isn't applied; each chunk detects independently unless `source_language`
  was given explicitly in the request.

**Response metadata**: `TranslateResponse` now includes `chunked: bool` and
`chunk_count: int`, so callers can tell whether/how a translation was
split. The browser UI at `/` shows this (e.g. "Translated in 3 chunks") in
the meta line under the output.

**Tuning & troubleshooting**: the defaults (`CHUNK_MAX_CHARACTERS=1200`,
`CHUNK_OVERLAP_CHARACTERS=120`) are conservative on purpose — they assume a
4096-token context window and account for non-Latin scripts (Persian,
Arabic, Chinese, etc.) tokenizing far less efficiently than English on some
tokenizers (observed as low as ~1 character per token, vs. ~3-4 for
English). Combined with this app's ~3000-character system prompt, an
English-tuned chunk size can silently overflow the model's context window
once you translate a large non-Latin document.

If you see an error mentioning **"context length"**, **`n_ctx`**, or
**`n_keep`** (LM Studio/llama.cpp's actual error for this), it means a
single chunk was still too large for the model's *currently configured*
context window. Two ways to fix it, either works alone:
1. **Raise the context length in LM Studio** — Developer tab → Local Server
   → when loading/reloading the model, increase **Context Length** (e.g.
   4096 → 8192 or 16384; Qwen3-8B/Qwen3.5-9B support much larger natively).
   This lets you also raise `CHUNK_MAX_CHARACTERS` for fewer, faster chunks.
2. **Lower `CHUNK_MAX_CHARACTERS` further** in `.env` (e.g. to 800) if you
   can't or don't want to change LM Studio's context length.

If translations feel inconsistent across paragraph boundaries in very long
documents, raise `CHUNK_OVERLAP_CHARACTERS` instead (independent of the
above).

## 7. Next steps (not included yet, ask if you want them)

- Rate limiting / auth if exposing beyond localhost.
- MCP server wrapper instead of/alongside the REST API, if you want this
  callable as an MCP tool from Claude Desktop or other MCP clients.
- Automatic language detection endpoint separate from translation.
- Persisted translation history / caching identical requests.
- Unit tests (pytest) mocking the LM Studio client.
