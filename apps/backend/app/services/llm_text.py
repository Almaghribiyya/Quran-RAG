import re

from app.services.llm_prompts import QURAN_QA_PROMPT, QURAN_QA_PROMPT_WITH_HISTORY


def format_prompt(
    konteks: str,
    pertanyaan: str,
    riwayat: str = "",
    is_first_turn: bool = True,
    answer_mode: str = "tematik",
) -> str:
    if riwayat:
        return QURAN_QA_PROMPT_WITH_HISTORY.format(
            konteks=konteks,
            pertanyaan=pertanyaan,
            riwayat=riwayat,
            is_first_turn=str(is_first_turn).lower(),
            answer_mode=answer_mode,
        )
    return QURAN_QA_PROMPT.format(
        konteks=konteks,
        pertanyaan=pertanyaan,
        is_first_turn=str(is_first_turn).lower(),
        answer_mode=answer_mode,
    )


def clean_refined_query(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    cleaned = cleaned.replace("\n", " ").strip()
    cleaned = re.sub(r"^keluaran\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^query\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:180]


def clean_style_output(text: str) -> str:
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned
