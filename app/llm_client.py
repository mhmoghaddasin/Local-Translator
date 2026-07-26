import json
import logging
import re

from openai import AsyncOpenAI, APIConnectionError, APIStatusError

from app.chunking import TextChunk, chunk_text
from app.config import get_settings

logger = logging.getLogger("translator.llm_client")

settings = get_settings()

# One shared async client pointed at the LM Studio local server.
_client = AsyncOpenAI(
    base_url=settings.lmstudio_base_url,
    api_key=settings.lmstudio_api_key,
)

SYSTEM_PROMPT = (
    "You are a professional, highly precise translation engine.\n\n"
    "RULES:\n"
    "1. LANGUAGE DETECTION: Identify the source language(s) by vocabulary, "
    "grammar, and phonetics — NEVER by script alone. This applies to ANY "
    "language, not just a specific few. Any language can appear romanized/"
    "transliterated into Latin letters while still being that language, "
    "e.g.: Persian ('man khoobam'), Arabic ('izzayak', 'shukran'), Hindi/"
    "Urdu ('kaise ho', 'shukriya'), Russian ('privet', 'spasibo'), Greek "
    "('ti kaneis'), Japanese romaji ('ohayou gozaimasu'), Chinese pinyin "
    "('ni hao', 'xie xie'), Korean romanization ('annyeonghaseyo'), Turkish, "
    "Vietnamese, or any other language written this way. Judge by the actual "
    "words and grammar, not by the alphabet used. Never default to 'English' "
    "just because the letters are Latin.\n"
    "2. MULTI-LANGUAGE INPUT: If the input mixes more than one language "
    "(including a language switching between native script and romanized "
    "form), treat it as one coherent message. Produce a single, natural, "
    "fully translated result in the target language — never leave any "
    "segment untranslated or output a mix of languages in the result.\n"
    "3. PRESERVE EMBEDDED TARGET-LANGUAGE TEXT: If part of the input is "
    "already written in the target language, carry that exact word/phrase "
    "through UNCHANGED. Never replace it with a different word, synonym, or "
    "unrelated term — do not guess or hallucinate a substitute.\n"
    "4. LITERAL ACCURACY: Translate faithfully. Preserve grammatical person "
    "(I/you/he/she/we/they), number, tense, and mood EXACTLY as expressed in "
    "the source — never swap who is performing or receiving the action, and "
    "never substitute a more 'natural-sounding' phrase if it changes meaning.\n"
    "5. Output ONLY the translation and the required metadata field — no "
    "commentary, no explanations, no disclaimers, no notes, no <think> tags.\n"
    "6. CONTEXT BLOCKS: The user message may include a section labeled "
    "'PREVIOUS CONTEXT (reference only, do NOT translate or repeat this)'. "
    "This is the tail end of an earlier part of the same document, given "
    "only so you can keep terminology, tone, and pronouns consistent with "
    "what came before. Never include any part of it in translated_text — "
    "translate ONLY the text explicitly marked as the text to translate.\n\n"
    "EXAMPLES:\n"
    "- Input 'اسم من چیست؟', target English -> translated_text: "
    "'What is my name?' (keep 'my', never change to 'your').\n"
    "- Input 'I went to داروخانه yesterday', target Farsi -> translated_text: "
    "'من دیروز به داروخانه رفتم' (the word 'داروخانه' is already Farsi, so it "
    "is carried through exactly, not replaced with an unrelated word; the "
    "rest is translated with correct Farsi word order and tense).\n"
    "- Input 'man dar daftare karam dishab khabidam', target English -> "
    "detected_source_language: 'Persian' (romanized Persian, not English).\n"
    "- Input 'kal hum bazaar gaye the', target English -> "
    "detected_source_language: 'Hindi/Urdu' (romanized, not English).\n"
    "- Input 'watashi wa gakusei desu', target English -> "
    "detected_source_language: 'Japanese' (romaji, not English).\n"
    "- Input 'wo jintian hen kaixin', target English -> "
    "detected_source_language: 'Chinese' (pinyin, not English)."
)

# LM Studio's OpenAI-compatible server requires response_format.type to be
# 'json_schema' or 'text' — 'json_object' (older OpenAI-style mode) returns
# a 400. This schema enforces structured output via constrained decoding.
TRANSLATION_JSON_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "translation_result",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "translated_text": {
                    "type": "string",
                    "description": (
                        "The literal, accurate translation into the target "
                        "language. Preserve pronouns, tense, and meaning "
                        "exactly as in the source."
                    ),
                },
                "detected_source_language": {
                    "type": "string",
                    "description": (
                        "The detected source language(s), by vocabulary/grammar "
                        "not just script (e.g. romanized Persian is still "
                        "'Persian'). If multiple languages are mixed in the "
                        "input, list them comma-separated in order of "
                        "appearance, e.g. 'Persian, English'."
                    ),
                },
            },
            "required": ["translated_text", "detected_source_language"],
            "additionalProperties": False,
        },
    },
}


def _resolve_model_id(model_key: str | None) -> str:
    key = model_key or settings.default_model_key
    try:
        return settings.model_map[key]
    except KeyError as exc:
        valid = ", ".join(settings.model_map.keys())
        raise ValueError(f"Unknown model key '{key}'. Valid keys: {valid}") from exc


def _build_user_prompt(
    text: str,
    target_language: str,
    source_language: str | None,
    context_before: str | None = None,
) -> str:
    source_clause = (
        f"Source language: {source_language}."
        if source_language
        else "Source language: detect automatically (may be mixed, or "
        "romanized/transliterated — see rules)."
    )
    context_clause = ""
    if context_before:
        context_clause = (
            f"PREVIOUS CONTEXT (reference only, do NOT translate or repeat "
            f"this):\n---\n{context_before}\n---\n"
        )
    return (
        f"{source_clause}\n"
        f"Target language: {target_language}.\n"
        f"Translate literally and precisely, preserving pronouns and meaning "
        f"exactly.\n"
        f"{context_clause}"
        f"Text to translate:\n"
        f"---\n{text}\n---\n"
        f"/no_think"
    )


def _extract_error_detail(exc: APIStatusError) -> str:
    """Pulls the actual error message LM Studio/llama.cpp sent back (e.g.
    'context length exceeded'), instead of only the generic HTTP status
    code, so real causes are visible instead of a generic guess."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        detail = body.get("error") or body.get("message")
        if detail:
            return str(detail)
    message = getattr(exc, "message", None)
    if message:
        return str(message)
    return str(exc)


def _is_context_overflow_error(detail: str) -> bool:
    lowered = detail.lower()
    return any(marker in lowered for marker in ("context length", "n_ctx", "n_keep"))


async def _translate_one_chunk(
    text: str,
    target_language: str,
    source_language: str | None,
    model_id: str,
    temperature: float,
    context_before: str | None = None,
) -> dict:
    """Runs a single LLM call to translate one chunk of text (already
    guaranteed to fit within the context window). Returns a dict with
    translated_text and detected_source_language — no model_used/chunking
    metadata, since callers attach that."""
    user_prompt = _build_user_prompt(text, target_language, source_language, context_before)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    try:
        completion = await _client.chat.completions.create(
            model=model_id,
            messages=messages,
            temperature=temperature,
            response_format=TRANSLATION_JSON_SCHEMA,
        )
    except APIConnectionError as exc:
        logger.error("Could not reach LM Studio at %s: %s", settings.lmstudio_base_url, exc)
        raise ConnectionError(
            f"Could not reach LM Studio server at {settings.lmstudio_base_url}. "
            "Is LM Studio running with the local server started and the model loaded?"
        ) from exc
    except APIStatusError as exc:
        detail = _extract_error_detail(exc)

        if _is_context_overflow_error(detail):
            # Retrying without response_format wouldn't help here — the
            # prompt itself (system prompt + context + chunk text) is too
            # long for the model's *currently configured* context window in
            # LM Studio. Fail fast with an actionable message instead of
            # wasting a second request that will fail the same way.
            logger.error("Context window overflow on chunk translation: %s", detail)
            raise RuntimeError(
                f"This chunk was too long for the model's context window: {detail} "
                f"Try lowering CHUNK_MAX_CHARACTERS in .env, or increase the "
                f"context length LM Studio has configured for '{model_id}' and "
                f"reload the model."
            ) from exc

        # Some model/runtime combos in LM Studio don't support structured
        # output at all. Fall back to a plain-text request instead of
        # failing outright.
        logger.warning("Structured output rejected (%s), retrying without response_format", detail)
        try:
            completion = await _client.chat.completions.create(
                model=model_id,
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT
                        + " Respond with ONLY the translated text, no JSON, no notes.",
                    },
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
            )
        except APIConnectionError as exc2:
            raise ConnectionError(
                f"Could not reach LM Studio server at {settings.lmstudio_base_url}. "
                "Is LM Studio running with the local server started and the model loaded?"
            ) from exc2
        except APIStatusError as exc2:
            detail2 = _extract_error_detail(exc2)
            logger.error("LM Studio returned an error: %s", detail2)
            if _is_context_overflow_error(detail2):
                raise RuntimeError(
                    f"This chunk was too long for the model's context window: {detail2} "
                    f"Try lowering CHUNK_MAX_CHARACTERS in .env, or increase the "
                    f"context length LM Studio has configured for '{model_id}' and "
                    f"reload the model."
                ) from exc2
            raise RuntimeError(
                f"LM Studio rejected the request (status {exc2.status_code}): {detail2}"
            ) from exc2
        raw_content = completion.choices[0].message.content or ""
        return {
            "translated_text": raw_content.strip(),
            "detected_source_language": None,
        }

    raw_content = completion.choices[0].message.content or ""
    return _parse_model_output(raw_content)


async def translate_text(
    text: str,
    target_language: str,
    source_language: str | None = None,
    model_key: str | None = None,
    temperature: float = 0.2,
) -> dict:
    """Translates `text`, automatically chunking it if it's longer than
    settings.chunk_max_characters so it stays within the local model's
    context window. Returns translated_text, detected_source_language,
    model_used, chunked (bool), and chunk_count."""
    model_id = _resolve_model_id(model_key)

    if len(text) <= settings.chunk_max_characters:
        result = await _translate_one_chunk(
            text, target_language, source_language, model_id, temperature
        )
        result["model_used"] = model_id
        result["chunked"] = False
        result["chunk_count"] = 1
        return result

    chunks: list[TextChunk] = chunk_text(
        text,
        max_chars=settings.chunk_max_characters,
        overlap_chars=settings.chunk_overlap_characters,
    )
    logger.info(
        "Text is %d chars (> %d threshold); splitting into %d chunks",
        len(text), settings.chunk_max_characters, len(chunks),
    )

    translated_parts: list[str] = []
    # Once we learn the source language (either given explicitly, or
    # detected from the first chunk), lock it in for every later chunk so
    # detection doesn't drift/disagree chunk-to-chunk.
    effective_source_language = source_language
    detected_language = source_language

    for chunk in chunks:
        chunk_result = await _translate_one_chunk(
            chunk.text,
            target_language,
            effective_source_language,
            model_id,
            temperature,
            context_before=chunk.context_before,
        )
        translated_parts.append((chunk_result.get("translated_text") or "").strip())
        if effective_source_language is None and chunk_result.get("detected_source_language"):
            effective_source_language = chunk_result["detected_source_language"]
            detected_language = chunk_result["detected_source_language"]

    combined_text = " ".join(part for part in translated_parts if part)

    return {
        "translated_text": combined_text,
        "detected_source_language": detected_language,
        "model_used": model_id,
        "chunked": True,
        "chunk_count": len(chunks),
    }


STREAM_SYSTEM_PROMPT = (
    "You are a professional, highly precise translation engine. Detect the "
    "source language by vocabulary/grammar, never by script alone — ANY "
    "language can appear romanized/transliterated into Latin letters while "
    "still being that language (e.g. Persian 'man khoobam', Arabic "
    "'izzayak', Hindi/Urdu 'kaise ho', Russian 'privet', Japanese romaji "
    "'ohayou', Chinese pinyin 'ni hao', or any other language written this "
    "way). Never default to English just because the letters are Latin. If "
    "the input mixes languages, produce one coherent, fully translated "
    "result in the target language. If part of the input is already written "
    "in the target language, carry that exact word/phrase through unchanged "
    "— never replace it with an unrelated word. Translate literally: "
    "preserve pronouns (I/you/he/she), tense, and meaning exactly as in the "
    "source — never swap who is doing/receiving the action. The message may "
    "include a 'PREVIOUS CONTEXT (reference only, do NOT translate or repeat "
    "this)' section — use it only to stay consistent with terminology/tone "
    "from earlier text, never output any part of it. Respond with ONLY the "
    "translated text itself — no preamble, no explanations, no quotes, no "
    "notes, no markdown fences, no <think> tags."
)


async def _stream_one_chunk(
    text: str,
    target_language: str,
    source_language: str | None,
    model_id: str,
    temperature: float,
    context_before: str | None = None,
):
    """Streams the translation of a single chunk (already guaranteed to fit
    within the context window)."""
    user_prompt = _build_user_prompt(text, target_language, source_language, context_before)

    try:
        stream = await _client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": STREAM_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            stream=True,
        )
    except APIConnectionError as exc:
        raise ConnectionError(
            f"Could not reach LM Studio server at {settings.lmstudio_base_url}. "
            "Is LM Studio running with the local server started and the model loaded?"
        ) from exc
    except APIStatusError as exc:
        detail = _extract_error_detail(exc)
        if _is_context_overflow_error(detail):
            raise RuntimeError(
                f"This chunk was too long for the model's context window: {detail} "
                f"Try lowering CHUNK_MAX_CHARACTERS in .env, or increase the "
                f"context length LM Studio has configured for '{model_id}' and "
                f"reload the model."
            ) from exc
        raise RuntimeError(
            f"LM Studio rejected the request (status {exc.status_code}): {detail}"
        ) from exc

    async for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        if delta and delta.content:
            yield delta.content


async def stream_translate_text(
    text: str,
    target_language: str,
    source_language: str | None = None,
    model_key: str | None = None,
    temperature: float = 0.2,
):
    """Async generator yielding translated text chunks as they arrive.
    Automatically splits large input the same way translate_text() does,
    streaming each piece in sequence (chunks are translated one after
    another, not concurrently, so output order is guaranteed).

    Note: streaming mode skips JSON mode (plain-text output only), since
    structured JSON can't be meaningfully streamed token-by-token to a
    client. This also means chunk-to-chunk source-language locking (used in
    translate_text) isn't applied here — each chunk relies on the model's
    own detection independently unless source_language was given explicitly.
    """
    model_id = _resolve_model_id(model_key)

    if len(text) <= settings.chunk_max_characters:
        async for delta in _stream_one_chunk(
            text, target_language, source_language, model_id, temperature
        ):
            yield delta
        return

    chunks: list[TextChunk] = chunk_text(
        text,
        max_chars=settings.chunk_max_characters,
        overlap_chars=settings.chunk_overlap_characters,
    )
    logger.info(
        "Text is %d chars (> %d threshold); streaming in %d chunks",
        len(text), settings.chunk_max_characters, len(chunks),
    )

    for i, chunk in enumerate(chunks):
        if i > 0:
            yield " "  # separator between consecutive chunks' output
        async for delta in _stream_one_chunk(
            chunk.text,
            target_language,
            source_language,
            model_id,
            temperature,
            context_before=chunk.context_before,
        ):
            yield delta


def _parse_model_output(raw_content: str) -> dict:
    """Parse the model's JSON reply, tolerating stray markdown fences, leaked
    <think> blocks, or minor formatting slip-ups small local models produce."""
    cleaned = raw_content.strip()
    # Defensive: strip any reasoning block that leaked through despite
    # instructions not to include one.
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.strip()

    try:
        data = json.loads(cleaned)
        return {
            "translated_text": data.get("translated_text", "").strip(),
            "detected_source_language": data.get("detected_source_language"),
        }
    except json.JSONDecodeError:
        logger.warning("Model did not return valid JSON, falling back to raw text output")
        # Fall back gracefully: treat the whole reply as the translation.
        return {"translated_text": cleaned, "detected_source_language": None}
