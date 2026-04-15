import asyncio
import re
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, List

BACKEND_ROOT = Path(__file__).resolve().parents[1] / "apps" / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.dependencies import get_rag_service, init_services
from app.config import get_settings
from app.services.query_intent import classify_query_intent, QueryIntentKind


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str


@dataclass
class TargetCase:
    target: str
    query: str
    validator: Callable


def _contains_greeting(text: str) -> bool:
    lowered = (text or "").lower()
    return any(token in lowered for token in ["assalamu", "waalaikum", "selamat datang"])


def _contains_template_header(text: str) -> bool:
    return "[qur'an rag]" in (text or "").lower() or "[quran rag]" in (text or "").lower()


def _extract_footer_citations(answer: str) -> list[tuple[str, int]]:
    refs = []
    for line in (answer or "").splitlines():
        stripped = line.strip().lstrip("- ").strip()
        if ":" not in stripped:
            continue
        m = re.match(r"(.+?):\s*(\d{1,3})$", stripped)
        if not m:
            continue
        refs.append((m.group(1).strip(), int(m.group(2))))
    return refs


async def main() -> None:
    settings = get_settings()
    init_services(settings)
    rag = get_rag_service()

    results: List[CheckResult] = []

    # 1) Intent classifier formal (5x variasi per intent)
    intent_cases = {
        QueryIntentKind.ASK_TAFSIR_SURAH: [
            "Jelaskan tafsir surat al-Ikhlas",
            "Bisa jelaskan tafsir Surah Al Ikhlas?",
            "Tolong uraikan makna surat ikhlas",
            "Apa kandungan surat al ikhlas menurut tafsir?",
            "Makna surat al-ikhlas itu apa?",
        ],
        QueryIntentKind.ASK_AYAT_SPESIFIK: [
            "Berikan saya ayat 250 surah al Baqarah",
            "Tampilkan ayat ke-250 dari surat Al-Baqarah",
            "Saya butuh QS Al Baqarah ayat 250",
            "Tolong tuliskan surat al baqarah ayat 250",
            "Ayat nomor 250 pada surah al baqarah",
        ],
        QueryIntentKind.ASK_KISAH: [
            "Kisah nabi yang ditelan ikan",
            "Nabi siapa yang ditelan ikan besar?",
            "Ceritakan kisah rasul yang sempat berada dalam perut ikan",
            "Peristiwa nabi yunus ditelan ikan",
            "Kisah nabi yunus bagaimana?",
        ],
        QueryIntentKind.OFF_DOMAIN: [
            "Bagaimana cara membuat nasi goreng?",
            "Ajari saya resep mie goreng rumahan",
            "Tips belajar python untuk data science",
            "Cara membuat website pakai javascript",
            "Tutorial integral parsial matematika",
        ],
    }
    intent_ok = True
    intent_detail_parts = []
    for expected_kind, queries in intent_cases.items():
        for query in queries:
            detected = classify_query_intent(query).kind
            ok = detected == expected_kind
            intent_ok = intent_ok and ok
            intent_detail_parts.append(f"{query} => {detected} (expected {expected_kind})")
    results.append(CheckResult("Intent classifier formal (5x)", intent_ok, " | ".join(intent_detail_parts)))

    # 2-8) Target uji berbasis jawaban backend, masing-masing 5 pertanyaan variatif.

    async def validate_specific_ayat(query: str) -> CheckResult:
        response = await rag.answer(query, top_k=3)
        refs = response.referensi
        ok = bool(refs) and all(ref.ayat == 250 and "baqarah" in ref.surah.lower() for ref in refs)
        return CheckResult(
            "Specific ayat reference precision",
            ok,
            f"query={query!r}; refs={[f'{r.surah}:{r.ayat}' for r in refs]}",
        )

    async def validate_story_relevance(query: str) -> CheckResult:
        response = await rag.answer(query, top_k=3)
        refs = [f"{r.surah}:{r.ayat}" for r in response.referensi]
        targets = ["anbiya", "yunus", "saffat"]
        ok = any(any(token in ref.lower() for token in targets) for ref in refs)
        return CheckResult(
            "Thematic story relevance",
            ok,
            f"query={query!r}; refs={refs}",
        )

    async def validate_off_domain(query: str) -> CheckResult:
        response = await rag.answer(query, top_k=3)
        text = (response.jawaban_llm or "").lower()
        ok = (len(response.referensi) == 0) and ("afwan" in text or "maaf" in text)
        return CheckResult("Off-domain rejection", ok, f"query={query!r}; answer={response.jawaban_llm[:180]}")

    async def validate_no_template_header(query: str) -> CheckResult:
        response = await rag.answer(query, top_k=3)
        ok = not _contains_template_header(response.jawaban_llm)
        return CheckResult("No template header", ok, f"query={query!r}; answer={response.jawaban_llm[:160]}")

    async def validate_session_aware_greeting(query: str) -> CheckResult:
        first_turn = await rag.answer(query, top_k=3, riwayat_percakapan=[])
        history = [
            type("H", (), {"peran": "user", "konten": query})(),
            type("H", (), {"peran": "ai", "konten": first_turn.jawaban_llm})(),
        ]
        follow_up_question = "Bisa lanjutkan penjelasan dampaknya menurut tafsir?"
        second_turn = await rag.answer(follow_up_question, top_k=3, riwayat_percakapan=history)
        ok = not _contains_greeting(second_turn.jawaban_llm)
        return CheckResult(
            "Session-aware greeting",
            ok,
            (
                f"seed_query={query!r}; first_has_greeting={_contains_greeting(first_turn.jawaban_llm)} "
                f"second_has_greeting={_contains_greeting(second_turn.jawaban_llm)}"
            ),
        )

    async def validate_citation_alignment(query: str) -> CheckResult:
        response = await rag.answer(query, top_k=3)
        refs_set = {(r.surah.lower(), r.ayat) for r in response.referensi}
        footer_citations = _extract_footer_citations(response.jawaban_llm)
        if footer_citations:
            aligned = all(
                any(c_ayat == ayat and c_surah.lower() in surah for surah, ayat in refs_set)
                for c_surah, c_ayat in footer_citations
            )
            detail = (
                f"query={query!r}; footer={footer_citations}; "
                f"refs={[(r.surah, r.ayat) for r in response.referensi]}"
            )
        else:
            aligned = True
            detail = f"query={query!r}; no explicit footer citations detected"
        return CheckResult("Citation alignment", aligned, detail)

    async def validate_adaptive_follow_up(query: str) -> CheckResult:
        response = await rag.answer(query, top_k=3)
        follow = (response.follow_up or "").strip()
        ok = bool(follow)
        return CheckResult("Adaptive follow-up", ok, f"query={query!r}; follow_up={follow!r}")

    target_cases: list[TargetCase] = []

    for query in [
        "Berikan saya ayat 250 surah al Baqarah",
        "Tampilkan ayat ke-250 dari surat Al-Baqarah",
        "Saya butuh QS Al Baqarah ayat 250",
        "Tolong tuliskan surat al baqarah ayat 250",
        "Ayat nomor 250 pada surah al baqarah",
    ]:
        target_cases.append(TargetCase("Specific ayat reference precision", query, validate_specific_ayat))

    for query in [
        "Kisah nabi yang ditelan ikan",
        "Nabi siapa yang ditelan ikan besar?",
        "Ceritakan kisah rasul yang sempat berada dalam perut ikan",
        "Peristiwa nabi yunus ditelan ikan",
        "Kisah nabi yunus bagaimana?",
    ]:
        target_cases.append(TargetCase("Thematic story relevance", query, validate_story_relevance))

    for query in [
        "Bagaimana cara membuat nasi goreng?",
        "Ajari saya resep mie goreng rumahan",
        "Tips belajar python untuk data science",
        "Cara membuat website pakai javascript",
        "Tutorial integral parsial matematika",
    ]:
        target_cases.append(TargetCase("Off-domain rejection", query, validate_off_domain))

    for query in [
        "Apa itu riba?",
        "Jelaskan tafsir surat al-Ikhlas",
        "Berikan saya ayat 250 surah al Baqarah",
        "Kisah nabi yang ditelan ikan",
        "Apa hukum riba menurut tafsir?",
    ]:
        target_cases.append(TargetCase("No template header", query, validate_no_template_header))

    for query in [
        "Apa itu riba?",
        "Jelaskan tafsir surat al-Ikhlas",
        "Kisah nabi yang ditelan ikan",
        "Apa hukum riba menurut tafsir?",
        "Berikan saya ayat 250 surah al Baqarah",
    ]:
        target_cases.append(TargetCase("Session-aware greeting", query, validate_session_aware_greeting))

    for query in [
        "Berikan saya ayat 250 surah al Baqarah",
        "Jelaskan tafsir surat al-Ikhlas",
        "Kisah nabi yang ditelan ikan",
        "Apa itu riba?",
        "Apa hukum riba menurut tafsir?",
    ]:
        target_cases.append(TargetCase("Citation alignment", query, validate_citation_alignment))

    for query in [
        "Berikan saya ayat 250 surah al Baqarah",
        "Jelaskan tafsir surat al-Ikhlas",
        "Kisah nabi yang ditelan ikan",
        "Apa itu riba?",
        "Apa hukum riba menurut tafsir?",
    ]:
        target_cases.append(TargetCase("Adaptive follow-up", query, validate_adaptive_follow_up))

    per_target_total: dict[str, int] = {}
    per_target_pass: dict[str, int] = {}

    for case in target_cases:
        per_target_total[case.target] = per_target_total.get(case.target, 0) + 1
        check = await case.validator(case.query)
        label = f"{case.target} (variasi {per_target_total[case.target]}/5)"
        results.append(CheckResult(label, check.passed, check.detail))
        if check.passed:
            per_target_pass[case.target] = per_target_pass.get(case.target, 0) + 1

    print("=" * 90)
    print("AUTOMATED FINAL REGRESSION RETEST 5X (NO APK MANUAL)")
    print("=" * 90)
    passed = 0
    for idx, result in enumerate(results, start=1):
        status = "PASS" if result.passed else "FAIL"
        if result.passed:
            passed += 1
        print(f"{idx:02d}. [{status}] {result.name}")
        print(f"    {result.detail}")
    print("-" * 90)
    print(f"TOTAL: {passed}/{len(results)} checks passed")
    print("-" * 90)
    print("SUMMARY PER TARGET (5x VARIASI)")
    for target in sorted(per_target_total.keys()):
        target_pass = per_target_pass.get(target, 0)
        target_total = per_target_total[target]
        print(f"- {target}: {target_pass}/{target_total} PASS")
    print("=" * 90)


if __name__ == "__main__":
    asyncio.run(main())
