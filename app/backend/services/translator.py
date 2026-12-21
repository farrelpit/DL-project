"""Batch Machine Translation Service (KO / JA / ZH / EN -> ID / EN) with Cache & Optional Offline MarianMT."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from backend.schemas import BubbleResult


_GOOGLE_LANG_MAP: Dict[str, str] = {
    "ja": "ja",
    "ko": "ko",
    "zh": "zh-CN",
    "en": "en",
    "id": "id",
}

_MYMEMORY_LANG_MAP: Dict[str, str] = {
    "ja": "ja-JP",
    "ko": "ko-KR",
    "zh": "zh-CN",
    "en": "en-GB",
    "id": "id-ID",
}

_MARIAN_MODELS: Dict[Tuple[str, str], str] = {
    ("en", "id"): "Helsinki-NLP/opus-mt-en-id",
    ("id", "en"): "Helsinki-NLP/opus-mt-id-en",
    ("ja", "en"): "Helsinki-NLP/opus-mt-ja-en",
    ("ko", "en"): "Helsinki-NLP/opus-mt-ko-en",
    ("zh", "en"): "Helsinki-NLP/opus-mt-zh-en",
}

_BATCH_DELIMITER = "\n§\n"

_QUOTE_CHARS = "\"'“”‘’「」『』"


_CJK_PUNCT_MAP = str.maketrans(
    {
        "\u30fb": " · ",
        "\u3001": ", ",
        "\u3002": ". ",
        "\u300c": '"',
        "\u300d": '"',
        "\u300e": '"',
        "\u300f": '"',
        "\uff01": "!",
        "\uff1f": "?",
        "\uff1a": ":",
        "\uff0c": ",",
        "\uff0e": ".",
        "\u3000": " ",
    }
)


def _clean_spurious_quotes(src_text: str, tgt_text: str) -> str:
    """Clean leaked CJK punctuation and strip outer quotes added by batch MT when source had none."""
    src = (src_text or "").strip()
    tgt = (tgt_text or "").translate(_CJK_PUNCT_MAP)
    tgt = " ".join(tgt.split()).strip()
    if not tgt:
        return tgt
    src_has_quotes = (src[0] in _QUOTE_CHARS or src[-1] in _QUOTE_CHARS) if src else False
    if src_has_quotes:
        return tgt
    while len(tgt) >= 2 and (
        (tgt[0] == '"' and tgt[-1] == '"')
        or (tgt[0] == "“" and tgt[-1] == "”")
        or (tgt[0] == "'" and tgt[-1] == "'")
    ):
        tgt = tgt[1:-1].strip()
    return tgt


class TranslationError(RuntimeError):
    """Raised when translation backend fails."""


class TranslatorService:
    """Translates comic bubble text (ko/ja/zh/en -> id/en) via batched Google Translator or offline MarianMT."""

    def __init__(self) -> None:
        self._cache: Dict[Tuple[str, str, str, str], str] = {}
        self._lock = threading.Lock()
        self._marian_cache: Dict[str, Tuple[Any, Any]] = {}
        self._google_cooldown_until: float = 0.0

    def _translate_gtx_single(self, text: str, g_src: str, g_tgt: str) -> str:
        """Fallback to Google's lightweight gtx JSON endpoint when mobile scrape hits HTTP 429."""
        import httpx

        resp = httpx.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": g_src, "tl": g_tgt, "dt": "t", "q": text},
            timeout=10.0,
        )
        resp.raise_for_status()
        data = resp.json()
        segments = data[0] if isinstance(data, list) and data else []
        return "".join(str(seg[0]) for seg in segments if isinstance(seg, list) and seg and seg[0]).strip()

    def _translate_mymemory_batch(self, texts: List[str], src: str, tgt: str) -> List[str]:
        """Fallback to MyMemoryTranslator (via deep-translator) when Google endpoints return HTTP 429."""
        from deep_translator import MyMemoryTranslator

        m_src = _MYMEMORY_LANG_MAP.get(src, "en-GB")
        m_tgt = _MYMEMORY_LANG_MAP.get(tgt, tgt)
        translator = MyMemoryTranslator(source=m_src, target=m_tgt)

        # MyMemory limit is ~500 chars/query; batch small pages into 1 request when short enough
        if len(texts) > 1:
            joined = _BATCH_DELIMITER.join(t.replace("§", " ") for t in texts)
            if len(joined) <= 450:
                try:
                    out = str(translator.translate(joined) or "").strip()
                    parts = [p.strip() for p in out.split("§")]
                    if len(parts) == len(texts) and all(parts):
                        return parts
                except Exception:
                    pass

        results: List[str] = []
        for t in texts:
            out = str(translator.translate(t[:480]) or t).strip()
            results.append(out)
        return results

    def _translate_google_batch(self, texts: List[str], src: str, tgt: str) -> List[str]:
        from deep_translator import GoogleTranslator

        g_src = _GOOGLE_LANG_MAP.get(src, "auto")
        g_tgt = _GOOGLE_LANG_MAP.get(tgt, tgt)
        translator = GoogleTranslator(source=g_src, target=g_tgt)

        joined = _BATCH_DELIMITER.join(t.replace("§", " ") for t in texts) if len(texts) > 1 else texts[0]
        now = time.monotonic()

        if now >= self._google_cooldown_until:
            # 1. Try single-request batched call via deep-translator GoogleTranslator
            if len(joined) < 4200:
                try:
                    translated_joined = str(translator.translate(joined) or "").strip()
                    if len(texts) == 1:
                        if translated_joined:
                            return [translated_joined]
                    else:
                        parts = [p.strip() for p in translated_joined.split("§")]
                        if len(parts) == len(texts) and all(parts):
                            return parts
                except Exception:
                    pass

            # 2. Try single-request batched call via Google gtx JSON endpoint
            if len(joined) < 4200:
                try:
                    translated_joined = self._translate_gtx_single(joined, g_src, g_tgt)
                    if len(texts) == 1:
                        if translated_joined:
                            return [translated_joined]
                    else:
                        parts = [p.strip() for p in translated_joined.split("§")]
                        if len(parts) == len(texts) and all(parts):
                            return parts
                except Exception:
                    self._google_cooldown_until = time.monotonic() + 300.0

        # 3. Seamless fallback to MyMemoryTranslator
        last_exc: Exception | None = None
        try:
            return self._translate_mymemory_batch(texts, src, tgt)
        except Exception as exc:
            last_exc = exc

        # 4. Final per-item Google fallback
        try:
            results = translator.translate_batch(texts)
            return [str(r or orig).strip() for r, orig in zip(results, texts)]
        except Exception as exc:
            last_exc = exc

        raise TranslationError(
            f"Terjemahan online ('google') gagal: {last_exc}. "
            "Periksa koneksi internet atau beralih ke engine 'Local MarianMT (Offline)'."
        ) from last_exc

    def _get_marian(self, model_name: str) -> Tuple[Any, Any]:
        with self._lock:
            cached = self._marian_cache.get(model_name)
            if cached is not None:
                return cached
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            model.eval()
            self._marian_cache[model_name] = (tokenizer, model)
            return tokenizer, model

    def _run_marian_single_hop(self, texts: List[str], src: str, tgt: str) -> List[str]:
        import torch

        model_name = _MARIAN_MODELS.get((src, tgt))
        if not model_name:
            raise TranslationError(f"Pasangan bahasa MarianMT ({src} -> {tgt}) tidak didukung.")

        tokenizer, model = self._get_marian(model_name)
        encoded = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=256)
        with torch.no_grad():
            generated = model.generate(**encoded, max_new_tokens=256)
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        return [d.strip() for d in decoded]

    def _translate_marian_batch(self, texts: List[str], src: str, tgt: str) -> List[str]:
        try:
            if src == tgt:
                return list(texts)
            if (src, tgt) in _MARIAN_MODELS:
                return self._run_marian_single_hop(texts, src, tgt)
            # 2-hop pivot via English for ja/ko/zh -> id
            if (src, "en") in _MARIAN_MODELS and ("en", tgt) in _MARIAN_MODELS:
                intermediate = self._run_marian_single_hop(texts, src, "en")
                return self._run_marian_single_hop(intermediate, "en", tgt)
            raise TranslationError(f"Pasangan bahasa offline MarianMT ({src} -> {tgt}) tidak tersedia.")
        except TranslationError:
            raise
        except Exception as exc:
            raise TranslationError(f"Terjemahan lokal MarianMT gagal: {exc}") from exc

    def translate_bubbles(
        self,
        bubbles: List[BubbleResult],
        source_lang: str,
        target_lang: str,
        engine: str = "google",
        detected_source_lang: Optional[str] = None,
    ) -> Tuple[float, int, Optional[str]]:
        """Translate all non-skipped bubbles in-place; returns (translate_ms, cache_hits, effective_src)."""
        t0 = time.perf_counter()
        effective_src = detected_source_lang if source_lang == "auto" else source_lang
        if effective_src not in {"ko", "ja", "zh", "en"}:
            effective_src = "en"

        active_bubbles = [b for b in bubbles if not b.skipped and b.normalized_text.strip()]
        if not active_bubbles:
            return round((time.perf_counter() - t0) * 1000.0, 2), 0, (detected_source_lang if source_lang == "auto" else source_lang)

        # Same source and target language (e.g., detected 'en' -> target 'en'): pass-through cleanly
        if effective_src == target_lang:
            for b in active_bubbles:
                b.translated_text = b.normalized_text
            return round((time.perf_counter() - t0) * 1000.0, 2), len(active_bubbles), effective_src

        cache_hits = 0
        uncached_bubbles: List[BubbleResult] = []
        uncached_texts: List[str] = []

        for b in active_bubbles:
            key = (engine, effective_src, target_lang, b.normalized_text)
            if key in self._cache:
                b.translated_text = self._cache[key]
                cache_hits += 1
            else:
                uncached_bubbles.append(b)
                uncached_texts.append(b.normalized_text)

        if uncached_texts:
            if engine == "marian_local":
                translated_list = self._translate_marian_batch(uncached_texts, effective_src, target_lang)
            else:
                translated_list = self._translate_google_batch(uncached_texts, effective_src, target_lang)

            for b, src_txt, tgt_txt in zip(uncached_bubbles, uncached_texts, translated_list):
                cleaned_tgt = _clean_spurious_quotes(src_txt, tgt_txt)
                b.translated_text = cleaned_tgt
                self._cache[(engine, effective_src, target_lang, src_txt)] = cleaned_tgt

        translate_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return translate_ms, cache_hits, effective_src


translator_service = TranslatorService()
