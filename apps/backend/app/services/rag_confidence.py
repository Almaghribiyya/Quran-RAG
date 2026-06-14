"""
Why: File ini mengelola logika mitigasi jawaban berdasarkan tingkat kepercayaan skor (confidence score boundary checking) hasil retrieval database vektor.
Kegunaan & Manfaat: Menyediakan mekanisme fallback dan penyusunan pesan dinamis (mid-confidence dan low-confidence) agar LLM tidak memberikan jawaban yang bersifat halusinasi atau asumsi jika skor kemiripan berada di bawah threshold ideal. File ini menjaga prinsip grounding arsitektur RAG agar interaksi chat dengan pengguna tetap akurat dan terarah melalui opsi klarifikasi kontekstual.

Referensi & Dependensi:
- RAG Guardrails & Confidence Scores: https://docs.context.ai/documentation/guardrails
- Pydantic Reference Schema: `app.models.schemas.ReferensiItem`
- Application Global Messages: `app.messages`
"""

from app.models.schemas import ReferensiItem
from app import messages
from app.services.query_intent import QueryIntent, QueryIntentKind

MID_CONFIDENCE_MESSAGE_PREFIX = messages.MID_CONFIDENCE_MESSAGE_PREFIX


def _clip_text(text: str, max_chars: int) -> str:
    """
    Memotong (truncate) panjang string teks berdasarkan batas maksimum karakter yang ditentukan dan menambahkan akhiran elipsis (...).
    Tujuan: Digunakan secara internal untuk membatasi panjang cuplikan terjemahan atau echo pertanyaan agar tidak merusak tata letak visual UI/UX pada sisi klien.
    """
    if not text:
        return ""
    return text if len(text) <= max_chars else text[:max_chars].rstrip() + "..."


def is_mid_confidence_score(
    score: float,
    threshold: float,
    margin: float,
    min_score: float,
) -> bool:
    """
    Mengevaluasi apakah skor kemiripan data saat ini masuk ke dalam rentang kepercayaan menengah (mid-confidence area).
    Tujuan: Menghitung batas bawah (floor) secara adaptif menggunakan parameter margin dan min_score guna menentukan status falling-back request dengan presisi tinggi.
    """
    if threshold <= 0.0:
        return False
    safe_margin = max(0.0, margin)
    floor = max(0.0, threshold - safe_margin)
    if threshold > min_score:
        floor = max(floor, min_score)
    floor = min(floor, threshold)
    # Memastikan skor berada di dalam jendela semi-valid: [floor, threshold)
    return floor <= score < threshold


def should_offer_mid_confidence_response(intent: QueryIntent) -> bool:
    """
    Memeriksa kelayakan tipe intent query pengguna untuk diberikan respons mitigasi tingkat menengah.
    Tujuan: Membatasi penawaran respons mid-confidence hanya untuk kategori pencarian esensial seperti tema besar, kisah, atau tafsir berskala surah yang rawan bias interpretasi.
    """
    return intent.kind in {
        QueryIntentKind.ASK_TEMA,
        QueryIntentKind.ASK_KISAH,
        QueryIntentKind.ASK_TAFSIR_SURAH,
    }


def build_mid_confidence_message(
    pertanyaan: str,
    referensi: list[ReferensiItem],
    score: float,
    threshold: float,
) -> str:
    """
    Menyusun teks pesan pemantik klarifikasi utama ketika tingkat kepercayaan berada di area mid-confidence.
    Tujuan: Menampilkan potongan ayat terdekat yang relevan sebagai referensi transisi sekaligus mengarahkan pengguna untuk mempersempit konteks topik bahasan mereka.
    """
    if not referensi:
        return messages.MID_CONFIDENCE_NO_REFERENCE_MESSAGE
    lead = referensi[0]
    snippet = _clip_text(lead.terjemahan or "", 170)
    return (
        f"{MID_CONFIDENCE_MESSAGE_PREFIX}\n\n"
        f"Rujukan terdekat saat ini adalah Surah {lead.surah}:{lead.ayat}, "
        f"dengan cuplikan terjemahan: \"{snippet}\".\n\n"
        "Agar jawaban tetap akurat dan tidak bersifat asumsi, mohon perjelas fokus Anda "
        f"(misalnya aspek hukum, hikmah, atau penerapan praktis dari topik \"{_clip_text(pertanyaan, 90)}\")."
    )


def build_mid_confidence_follow_up(referensi: list[ReferensiItem]) -> str:
    """
    Membuat string teks pertanyaan lanjutan (follow-up question) spesifik untuk respons tingkat mid-confidence.
    Tujuan: Menyediakan opsi transisi eksplisit agar pengguna dapat langsung memilih arah pendalaman materi ayat rujukan utama secara instan.
    """
    if not referensi:
        return messages.MID_CONFIDENCE_NO_REFERENCE_FOLLOW_UP
    lead = referensi[0]
    return (
        f"Apakah Anda ingin saya fokus ke tafsir Surah {lead.surah}:{lead.ayat}, "
        "atau Anda ingin saya fokus ke tema yang lebih spesifik?"
    )


def _intent_focus_hint(intent: QueryIntent) -> str:
    """
    Menghasilkan string petunjuk (hint tokens) korektif berdasarkan jenis intent pencarian aktif.
    Tujuan: Memberikan saran kategorisasi spesifik yang relevan sesuai klasifikasi masalah agar pengguna tahu bagaimana memformulasikan ulang pertanyaannya.
    """
    if intent.kind == QueryIntentKind.ASK_KISAH:
        return "alur kisah, tokoh, atau hikmah spesifik"
    if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH:
        return "tafsir ayat tertentu, bukan cakupan surah yang terlalu luas"
    if intent.kind == QueryIntentKind.ASK_QURAN_METADATA:
        return "field metadata spesifik (mis. juz, halaman, atau kategori surah)"
    return "fokus topik yang lebih spesifik (mis. hukum, hikmah, atau penerapan)"


def build_low_confidence_message(
    intent: QueryIntent,
    pertanyaan: str,
    referensi: list[ReferensiItem] | None,
    score: float,
    threshold: float,
) -> str:
    """
    Menyusun teks respons mitigasi akhir ketika tingkat kepercayaan skor retrieval sangat rendah (low-confidence).
    Tujuan: Menghindari disinformasi dengan menyembunyikan referensi yang dinilai terlalu menyimpang jauh dari maksud pengguna, kecuali jika skornya masih mendekati batas toleransi minimal.
    """
    refs = referensi or []
    focus_hint = _intent_focus_hint(intent)

    # Hanya tampilkan referensi jika skor cukup dekat dengan threshold
    # untuk menghindari referensi yang misleading bagi pengguna
    show_reference = refs and score >= max(threshold - 0.08, 0.65)

    if show_reference:
        lead = refs[0]
        snippet = _clip_text(lead.terjemahan or lead.tafsir_wajiz or "", 150)
        return messages.build_low_confidence_with_reference_message(
            surah=lead.surah,
            ayat=lead.ayat,
            snippet=snippet,
            focus_hint=focus_hint,
        )
    return messages.build_low_confidence_without_reference_message(focus_hint)