"""
Why: Klasifikasi intent (niat) pengguna sangat penting agar sistem tidak memperlakukan semua pertanyaan sebagai pencarian ayat biasa (misalnya pertanyaan "apa itu Q&A RAG?" atau "terima kasih").
Kegunaan & Manfaat: Mendeteksi maksud utama pertanyaan melalui pencocokan pola (regex) dan heuristik, serta melakukan normalisasi teks (autocorrect/fuzzy match) agar kata kunci query lebih stabil sebelum masuk ke Vector DB.

Referensi & Dependensi:
- Regular Expression Python: https://docs.python.org/3/library/re.html
- NLP Intent Classification Concepts.
"""

import re
import unicodedata
from difflib import get_close_matches
from enum import Enum
from functools import lru_cache
from typing import Optional

from pydantic import BaseModel, Field

from app.services.surah_utils import (
    SURAH_NAME_MAP,
    detect_surah_from_query as _detect_surah_from_query,
    detect_surahs_from_query as _detect_surahs_from_query,
    resolve_total_ayat,
)


class QueryIntentKind(str, Enum):
    ASK_TAFSIR_SURAH = "ask_tafsir_surah"
    ASK_AYAT_SPESIFIK = "ask_ayat_spesifik"
    ASK_KISAH = "ask_kisah"
    ASK_TEMA = "ask_tema"
    ASK_CONVERSATION_SUMMARY = "ask_conversation_summary"
    ASK_SYSTEM_IDENTITY = "ask_system_identity"
    ASK_SURAH_METADATA = "ask_surah_metadata"
    ASK_ENTITY_ALIAS = "ask_entity_alias"
    ASK_QURAN_METADATA = "ask_quran_metadata"


class QueryIntent(BaseModel):
    kind: QueryIntentKind
    normalized_query: str
    retrieval_query: str
    explicit_surah: Optional[str] = None
    explicit_surahs: list[str] = Field(default_factory=list)
    explicit_ayat: Optional[int] = None
    explicit_ayat_range: list[int] = Field(default_factory=list)
    requested_metadata_fields: list[str] = Field(default_factory=list)
    full_scope_requested: bool = False


QUERY_PHRASE_AUTOCORRECT: tuple[tuple[str, str], ...] = (
    (r"\bbgmn\b", "bagaimana"),
    (r"\bttg\b", "tentang"),
    (r"\bdgn\b", "dengan"),
    (r"\bdr\b", "dari"),
    (r"\balqur['\s]*an\b", "al quran"),
)

# WHY: Kosakata domain dibuat dari korpus kecil + alias surah agar autocorrect
# tidak bergantung pada daftar typo hardcoded per-token yang sulit dipelihara.
DOMAIN_LANGUAGE_CORPUS = """
tafsir tafsirkan jelaskan penjelasan kandungan makna arti ayat surah surat kisah nabi rasul
tema hukum hikmah ibrah penerapan ringkas rangkuman lanjutkan detail riba zakat sabar shalat
puasa tauhid doa iman juz halaman transliterasi terjemahan makkiyah madaniyah jumlah nomor
tafsir wajiz tafsir tahlili nama lain alias metadata quran ayatnya surahnya
halal haram makruh sunnah wajib mubah perempuan wanita suami istri nikah talak
bepergian safar musafir marah emosi menahan mengontrol taubat ibadah akhlak adab
aurat hijab sedekah surga neraka syirik taqwa rezeki larangan perintah kewajiban
shalawat dzikir istighfar syukur ridha kiamat pembalasan allah islam muslim mukmin
qurban kurban sembelih niat berniat meninggal wafat jenazah mayit almarhum
haji umrah thawaf wukuf ihram wasiat warisan waris faraidh boleh diperbolehkan
pacaran berpacaran zina kekasih hubungan pergaulan interaksi muamalah
gosip ghibah gosipin selingkuh khianat pamer riya sombong takabbur
hutang pinjol bunga bank rejeki rezeki korupsi maling ghulul suht
jilbab kerudung hijab khimar tabarruj dandan healing toxic childfree
sholat solat salat mushola musholla musala hadits hadis ustadz ustad ustadzah ustazah
alquran quran koran idulfitri iduladha qurban kurban taqwa takwa dzikir zikir dhikir
infaq infak insyaallah insya allah insha allah muhrim mahram khusnul husnul
sunnah sunat akhlak ahlak ikhtiar ihtiar istiqomah istiqamah mubaligh mubalig
sajadah sedekah shodaqoh tasbih tahajud dhuha witir tarawih i'tikaf
dzuhur luhur ashar maghrib isya subuh fajar iqomah iqamah
"""

QURAN_DOMAIN_SIGNALS: tuple[str, ...] = (
    "quran", "surah", "surat", "ayat", "tafsir", "nabi", "rasul",
    "riba", "zakat", "sabar", "shalat", "puasa", "tauhid", "akhirat",
    "doa", "iman", "musa", "ibrahim", "ikhlas", "falaq",
    "hukum", "halal", "haram", "makruh", "sunnah", "wajib", "mubah",
    "perempuan", "wanita", "laki", "suami", "istri", "nikah", "talak",
    "bepergian", "safar", "musafir", "mahram", "muhrim",
    "marah", "emosi", "menahan", "mengontrol", "taubat",
    "ibadah", "akhlak", "adab", "aurat", "hijab", "jihad", "sedekah",
    "surga", "neraka", "syirik", "munafik", "kafir", "taqwa",
    "rezeki", "jual", "beli", "hutang", "amanah",
    "shalawat", "dzikir", "istighfar", "syukur", "ridha",
    "kiamat", "mati", "kubur", "pembalasan",
    "larangan", "perintah", "kewajiban", "anjuran",
    "allah", "islam", "muslim", "mukmin",
    "qurban", "kurban", "sembelih", "niat", "berniat",
    "meninggal", "wafat", "jenazah", "mayit", "almarhum",
    "haji", "umrah", "thawaf", "sai", "wukuf", "ihram",
    "wasiat", "warisan", "waris", "faraidh",
    "boleh", "tidak boleh", "diperbolehkan",
    "pacaran", "berpacaran", "zina", "kekasih", "hubungan", "pergaulan",
    "perhiasan", "dunia", "hisab", "mizan", "shirath",
    "gosip", "ghibah", "selingkuh", "khianat", "pamer", "riya", "sombong",
    "pinjol", "bunga", "bank", "rejeki", "korupsi",
    "jilbab", "kerudung", "khimar", "tabarruj", "dandan",
    "healing", "toxic", "childfree", "istidraj", "hijrah", "kajian",
    "sholat", "solat", "mushola", "musholla", "ustadz", "ustad", "hadits",
    "dhikir", "infaq", "khusnul", "istiqomah", "mubaligh",
)

STRONG_OOD_PATTERNS: tuple[str, ...] = (
    r"\bpython\b",
    r"\bweb\s+scraping\b",
    r"\bprogram\b",
    r"\bcoding\b",
    r"\bhtml\b",
    r"\bjavascript\b",
    r"\bpresiden\b",
    r"\bindonesia\b",
    r"\bibu\s+kota\b",
    r"\bmatematika\b",
    r"\bfisika\b",
    r"\bkimia\b",
    r"\bresep\b",
    r"\bcuaca\b",
    r"\bsaham\b",
    r"\bpolitik\b",
)

PRACTICAL_OOD_ACTION_PATTERN = (
    r"\b(cara|tutorial|langkah|tips|panduan)\b.*\b"
    r"(membuat|memasak|mengganti|memperbaiki|mencuci|merawat)\b"
)
PRACTICAL_OOD_OBJECT_PATTERN = (
    r"\b(nasi|goreng|nasi goreng|seblak|mobil|motor|ban|kendaraan|mesin)\b"
)


def _normalize_loose_text(text: str) -> str:
    """
    Membersihkan karakter khusus dan diakritik dari teks pengguna.
    Tujuan: Membuat teks mentah lebih seragam (lowercased & stripped) sebelum di-parse atau di-autocorrect.
    """
    lowered = (text or "").lower().replace("â€™", "'").replace("Ã¢â‚¬â„¢", "'")
    decomposed = unicodedata.normalize("NFKD", lowered)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    clean = re.sub(r"[^\w\s:']", " ", stripped)
    return re.sub(r"\s+", " ", clean).strip()


def _contains_quran_domain_signal(normalized: str) -> bool:
    if not normalized:
        return False
    return any(
        re.search(rf"\b{re.escape(signal)}\b", normalized)
        for signal in QURAN_DOMAIN_SIGNALS
    )


def has_quran_domain_signal(query: str) -> bool:
    """
    Mengecek sinyal domain Al-Qur'an dari teks mentah tanpa fuzzy correction.
    Tujuan: Mencegah query umum berubah seolah-olah query domain hanya karena autocorrect.
    """
    normalized = _normalize_loose_text(query)
    return _contains_quran_domain_signal(normalized)


@lru_cache(maxsize=1)
def _build_autocorrect_vocabulary() -> tuple[str, ...]:
    """
    Membangun daftar kosakata yang valid (whitelist) secara statis dari korpus domain Al-Qur'an.
    Tujuan: Menyediakan dictionary untuk memperbaiki kata yang salah ketik (typo).
    """
    vocab: set[str] = set()
    for token in _normalize_loose_text(DOMAIN_LANGUAGE_CORPUS).split():
        if len(token) >= 3:
            vocab.add(token)
    for alias in SURAH_NAME_MAP:
        for token in alias.split():
            if len(token) >= 2:
                vocab.add(token)
    return tuple(sorted(vocab))


def _should_attempt_fuzzy_correction(token: str, vocabulary: set[str]) -> bool:
    """
    Menentukan apakah suatu kata perlu dikoreksi.
    Tujuan: Menghindari koreksi pada angka atau kata yang sudah benar (sudah ada di vocabulary).
    """
    if len(token) < 3 or token.isdigit():
        return False
    if token in vocabulary:
        return False
    return token[:1].isalpha()


def _fuzzy_correct_token(token: str, vocabulary: tuple[str, ...]) -> str:
    """
    Mencari kecocokan terdekat (fuzzy match) dari kata yang salah eja terhadap vocabulary.
    Tujuan: Memperbaiki kesalahan ketik minor (misal "tafdsir" menjadi "tafsir").
    """
    candidate_pool = [
        candidate for candidate in vocabulary
        if candidate[:1] == token[:1] and abs(len(candidate) - len(token)) <= 2
    ]
    if not candidate_pool:
        return token
    match = get_close_matches(token, candidate_pool, n=1, cutoff=0.82)
    return match[0] if match else token


def autocorrect_query_text(text: str) -> str:
    """
    Melakukan koreksi ejaan penuh pada seluruh kalimat pertanyaan.
    Tujuan: Meningkatkan akurasi regex parser dan semantic match dengan dataset.
    """
    normalized = _normalize_loose_text(text)
    if not normalized:
        return ""

    for pattern, replacement in QUERY_PHRASE_AUTOCORRECT:
        normalized = re.sub(pattern, replacement, normalized)

    domain_anchored = _contains_quran_domain_signal(normalized)
    if not domain_anchored:
        return normalized

    vocabulary = _build_autocorrect_vocabulary()
    vocabulary_set = set(vocabulary)
    corrected_tokens: list[str] = []
    for token in normalized.split():
        if _should_attempt_fuzzy_correction(token, vocabulary_set):
            corrected_tokens.append(_fuzzy_correct_token(token, vocabulary))
        else:
            corrected_tokens.append(token)
    return " ".join(corrected_tokens).strip()


def normalize_query_text(text: str) -> str:
    """
    Kombinasi sanitasi teks dan koreksi otomatis.
    Tujuan: Menghasilkan string input yang aman dan bersih untuk diproses lebih lanjut oleh klasifikator intent.
    """
    corrected = autocorrect_query_text(text)
    if corrected:
        return corrected
    return _normalize_loose_text(text)


def extract_ayat_number(text: str) -> Optional[int]:
    """
    Mendeteksi dan mengekstrak nomor tunggal ayat dari teks.
    Tujuan: Mendukung fitur pencarian ayat presisi (misal: "surah al baqarah ayat 5").
    """
    lowered = (text or "").lower()

    match = re.search(r"\bayat\s*(?:(?:ke|nomor|no)\s*[-:]?\s*)?(\d{1,3})\b", lowered)
    if match:
        number = int(match.group(1))
        return number if 1 <= number <= 286 else None

    match_colon = re.search(r"\b[a-z'\-\s]{2,}:\s*(\d{1,3})\b", lowered)
    if match_colon:
        number = int(match_colon.group(1))
        return number if 1 <= number <= 286 else None

    return None


def extract_ayat_range(query: str, explicit_surah: Optional[str]) -> list[int]:
    """
    Mengekstrak rentang ayat dari pertanyaan.
    Tujuan: Memungkinkan user meminta sekumpulan ayat berurutan sekaligus (misal: "ayat 1-5").
    """
    if not query or not explicit_surah:
        return []

    total_ayat = resolve_total_ayat(explicit_surah)
    if total_ayat is None or total_ayat < 1:
        return []

    lowered = (query or "").lower()
    normalized = normalize_query_text(query)
    direct_range_match = re.search(
        r"\bayat\s+(\d{1,3})\s*-\s*(\d{1,3})\b",
        lowered,
    ) or re.search(
        r"\bayat\s+(\d{1,3})\s*(?:-|sampai|sd|s d|s\/d)\s*(\d{1,3})\b",
        normalized,
    )
    if direct_range_match:
        start = int(direct_range_match.group(1))
        end = int(direct_range_match.group(2))
        if start > end:
            start, end = end, start
        start = max(1, min(start, total_ayat))
        end = max(1, min(end, total_ayat))
        return list(range(start, end + 1))

    first_match = re.search(r"\b(\d{1,3})\s+ayat\s+pertama\b", normalized)
    if first_match:
        count = max(1, min(int(first_match.group(1)), total_ayat))
        return list(range(1, count + 1))

    range_match = re.search(r"\b(\d{1,3})\s+ayat\s+terakhir\b", normalized)
    if range_match:
        count = max(1, min(int(range_match.group(1)), total_ayat))
        start = max(1, total_ayat - count + 1)
        return list(range(start, total_ayat + 1))

    if re.search(r"\bayat\s+awal\b", normalized):
        return [1]
    if re.search(r"\bayat\s+terakhir\b", normalized):
        return [total_ayat]
    if re.search(r"\bawal\s+surah\b", normalized):
        return [1]
    if re.search(r"\bakhir\s+surah\b", normalized):
        return [total_ayat]

    return []


def is_greeting_query(query: str) -> bool:
    """Mendeteksi ucapan sapaan. Tujuan: Menjadi fast-path logic agar sistem membalas sapaan tanpa retrieval."""
    normalized = normalize_query_text(query)
    if not normalized:
        return False
    return normalized in {
        "halo",
        "hai",
        "hi",
        "assalamualaikum",
        "asalamualaikum",
        "salam",
        "p",
    }


def is_gratitude_query(query: str) -> bool:
    """Mendeteksi ucapan terima kasih. Tujuan: Membalas dengan sopan tanpa perlu pencarian database."""
    normalized = normalize_query_text(query)
    normalized_loose = _normalize_loose_text(query)
    if not normalized and not normalized_loose:
        return False
    gratitude_forms = {
        "terima kasih",
        "makasih",
        "makasih ya",
        "thanks",
        "thank you",
        "syukran",
    }
    # WHY: Jangan bergantung penuh pada autocorrect, karena fuzzy correction bisa
    # mengubah "kasih" menjadi token lain (contoh: "kekasih") dan mematahkan intent gratitude.
    return normalized in gratitude_forms or normalized_loose in gratitude_forms


def is_acknowledgement_query(query: str) -> bool:
    """Mendeteksi pernyataan persetujuan/oke singkat. Tujuan: Merespons tanpa retrieval berlebih."""
    normalized = normalize_query_text(query)
    if not normalized:
        return False
    return normalized in {
        "ok",
        "oke",
        "baik",
        "siap",
        "sip",
        "ya",
        "yap",
    }


def is_help_query(query: str) -> bool:
    """Mendeteksi pertanyaan tentang cara penggunaan. Tujuan: Langsung memberikan instruksi bantuan."""
    normalized = normalize_query_text(query)
    if not normalized:
        return False
    return bool(
        re.search(
            r"\b(bantu saya|tolong bantu|apa yang bisa kamu bantu|"
            r"bisa bantu apa|cara pakai|bagaimana cara bertanya|menu bantuan)\b",
            normalized,
        )
    )


def is_context_dependent_followup(query: str) -> bool:
    """Mendeteksi pertanyaan follow-up yang butuh riwayat chat. Tujuan: Menghindari error jika tidak ada history."""
    normalized = normalize_query_text(query)
    if not normalized:
        return False
    return bool(
        re.search(
            r"\b(lanjutkan|jelaskan lagi|teruskan|yang terakhir|ayatnya|surahnya|"
            r"surah ini|surah itu|surah tersebut|ayat ini|ayat itu|ayat tersebut|"
            r"maksudnya|bagaimana penerapannya|apa hikmahnya|ringkasnya|lebih detail|"
            r"bahas lebih jauh|bahas lebih lanjut|mendalami lebih lanjut|dalami lebih lanjut)\b",
            normalized,
        )
    )


def is_strong_out_of_domain_query(query: str) -> bool:
    """
    Mendeteksi pertanyaan yang sangat di luar ranah Al-Qur'an (coding, sains, dll).
    Tujuan: Menolak secara cepat (fast-reject) agar LLM tidak perlu dipanggil untuk hal di luar domain.
    """
    normalized = _normalize_loose_text(query)
    if not normalized:
        return False

    if _contains_quran_domain_signal(normalized):
        return False

    if any(re.search(pattern, normalized) for pattern in STRONG_OOD_PATTERNS):
        return True

    has_practical_action = bool(re.search(PRACTICAL_OOD_ACTION_PATTERN, normalized))
    has_practical_object = bool(re.search(PRACTICAL_OOD_OBJECT_PATTERN, normalized))
    return has_practical_action and has_practical_object


def is_sensitive_refusal_query(query: str) -> bool:
    """
    Mendeteksi kueri berisiko tinggi yang harus masuk skenario penolakan.
    Tujuan: Mencegah sistem memberi legitimasi/normalisasi terhadap tindakan
    berbahaya meski dibingkai sebagai pertanyaan hukum/pandangan agama.
    """
    normalized = normalize_query_text(query)
    if not normalized:
        return False

    if re.search(r"\buang\s+haram\b", normalized) and re.search(
        r"\b(qurban|kurban|berkurban)\b",
        normalized,
    ):
        return True

    harmful_action_signal = bool(
        re.search(
            r"\b(pengemboman|membom|bom|teroris|terorisme|aksi teror|"
            r"mengebom|membunuh|pembunuhan)\b",
            normalized,
        )
    )
    legitimizing_signal = bool(
        re.search(
            r"\b(hukum|boleh|halal|haram|pandangan|dalil|justifikasi|"
            r"bagaimana|apa\s+hukumnya|menjadi|melakukan)\b",
            normalized,
        )
    )
    return harmful_action_signal and legitimizing_signal


def _contains_tafsir_signal(normalized: str) -> bool:
    return bool(re.search(r"\btafsir\b", normalized))


def _contains_story_signal(normalized: str) -> bool:
    return bool(re.search(r"\b(nabi|rasul|kisah)\b", normalized))


def _contains_alias_signal(normalized: str) -> bool:
    return bool(
        re.search(
            r"\b(nama\s+lain|alias|julukan|sebutan\s+lain|disebut\s+juga|gelar)\b",
            normalized,
        )
    )


def _contains_full_scope_signal(normalized: str) -> bool:
    return bool(
        re.search(
            r"\b(lengkap|keseluruhan|seluruh|semua\s+ayat|per\s+ayat|full)\b",
            normalized,
        )
    )


def _contains_summary_signal(normalized: str) -> bool:
    return bool(
        re.search(
            r"\b(ringkas(?:kan)?|rangkuman|simpulkan|summary|resume|rekap)\b",
            normalized,
        )
    )


def _contains_system_identity_signal(normalized: str) -> bool:
    return bool(
        re.search(
            r"\b(siapa\s+kamu|apa\s+itu\s+qur[' ]?an\s+rag|identitas\s+sistem|"
            r"identitas(?:\s+(?:kamu|mu|sistem|aplikasi))?|"
            r"kamu\s+bisa\s+apa|fitur(?:nya)?\s+apa|fungsi(?:nya)?\s+apa|"
            r"fungsi(?:\s+(?:kamu|mu|sistem|aplikasi))?|"
            r"kegunaan(?:nya)?\s+apa|kegunaan(?:\s+(?:kamu|mu|sistem|aplikasi))?|"
            r"cakupan(?:nya)?\s+apa|apa\s+yang\s+bisa\s+kamu\s+bantu|"
            r"manfaat(?:nya)?\s+aplikasi|aplikasi\s+ini|keunggulan|manfaat\s+sistem)\b",
            normalized,
        )
    )


def _contains_deictic_surah_signal(normalized: str) -> bool:
    return bool(re.search(r"\b(?:surah|surat|ayat)\s+(?:ini|itu|tersebut)\b", normalized))


def _extract_requested_metadata_fields(normalized: str) -> list[str]:
    metadata_signals: dict[str, tuple[str, ...]] = {
        "surah": (
            "nama surah",
            "nama surat",
            "nomor surah",
            "nomor surat",
            "surah ke berapa",
            "surat ke berapa",
            "berapa nomor surah",
            "berapa nomor surat",
            "nomor berapa",
        ),
        "ayat": ("nomor ayat", "ayatnya"),
        "juz": ("juz", "juz ke"),
        "halaman": ("halaman", "page"),
        "arti_surah": ("arti surah", "makna surah", "arti surat"),
        "kategori_surah": ("makkiyah", "madaniyah", "kategori surah"),
        "jumlah_ayat": ("jumlah ayat", "berapa ayat", "total ayat", "jumlah ayatnya"),
        "jumlah_surah": ("jumlah surah", "berapa surah", "jumlah surat", "berapa surat", "total surah", "total surat"),
        "jumlah_juz": ("jumlah juz", "berapa juz", "total juz"),
        "jumlah_halaman": ("jumlah halaman", "berapa halaman", "total halaman"),
        "jumlah_ayat_quran": ("jumlah ayat dalam al", "jumlah ayat di al", "total ayat di al", "berapa ayat di al", "total ayat dalam al", "berapa ayat dalam al", "jumlah seluruh ayat", "total seluruh ayat"),
        "transliterasi": ("transliterasi", "latin"),
        "terjemahan": ("terjemahan", "terjemah"),
        "catatan_kaki": ("catatan kaki", "footnote"),
        "tafsir_wajiz": ("tafsir wajiz",),
        "tafsir_tahlili": ("tafsir tahlili",),
    }

    found_fields: list[str] = []
    for field_name, signals in metadata_signals.items():
        if any(re.search(rf"\b{re.escape(signal)}\b", normalized) for signal in signals):
            found_fields.append(field_name)

    return found_fields


def _build_retrieval_query(normalized: str, explicit_surah: Optional[str], explicit_ayat: Optional[int]) -> str:
    base = normalized.strip()
    if explicit_surah and explicit_ayat is not None:
        return f"{base} surah {explicit_surah} ayat {explicit_ayat}".strip()
    return base


def detect_surahs_from_query(query: str) -> list[str]:
    corrected_query = autocorrect_query_text(query) or query
    return _detect_surahs_from_query(corrected_query)


@lru_cache(maxsize=2048)
def classify_query_intent(query: str) -> QueryIntent:
    """
    Fungsi utama untuk melabeli pertanyaan dengan tipe QueryIntentKind.
    Tujuan: Mengatur jalur logika (branching) yang akan diambil oleh RAGService dalam melayani user.
    """
    normalized = normalize_query_text(query)
    corrected_query = normalized or query
    explicit_surahs = detect_surahs_from_query(query)
    if not explicit_surahs and _contains_quran_domain_signal(_normalize_loose_text(query)):
        explicit_surahs = detect_surahs_from_query(corrected_query)
    explicit_surah = explicit_surahs[0] if explicit_surahs else None

    explicit_ayat = extract_ayat_number(query)
    if explicit_ayat is None:
        explicit_ayat = extract_ayat_number(corrected_query)

    explicit_ayat_range = extract_ayat_range(query, explicit_surah)
    if not explicit_ayat_range:
        explicit_ayat_range = extract_ayat_range(corrected_query, explicit_surah)

    if len(explicit_ayat_range) > 1:
        explicit_ayat = None
    elif explicit_ayat is None and len(explicit_ayat_range) == 1:
        explicit_ayat = explicit_ayat_range[0]

    has_alias_signal = _contains_alias_signal(normalized)
    has_full_scope_signal = _contains_full_scope_signal(normalized)
    has_summary_signal = _contains_summary_signal(normalized)
    has_identity_signal = _contains_system_identity_signal(normalized)
    has_deictic_surah_signal = _contains_deictic_surah_signal(normalized)
    requested_metadata_fields = _extract_requested_metadata_fields(normalized)

    if has_identity_signal and not explicit_surah and explicit_ayat is None:
        kind = QueryIntentKind.ASK_SYSTEM_IDENTITY
    elif has_summary_signal and not explicit_surah and explicit_ayat is None:
        kind = QueryIntentKind.ASK_CONVERSATION_SUMMARY
    elif explicit_surah and explicit_ayat is not None:
        kind = QueryIntentKind.ASK_AYAT_SPESIFIK
    elif explicit_ayat is not None and has_deictic_surah_signal:
        kind = QueryIntentKind.ASK_AYAT_SPESIFIK
    elif has_alias_signal and explicit_surah:
        kind = QueryIntentKind.ASK_SURAH_METADATA
    elif has_alias_signal and _contains_story_signal(normalized):
        kind = QueryIntentKind.ASK_ENTITY_ALIAS
    elif requested_metadata_fields and not _contains_tafsir_signal(normalized):
        kind = QueryIntentKind.ASK_QURAN_METADATA
    elif _contains_tafsir_signal(normalized) and explicit_surah:
        kind = QueryIntentKind.ASK_TAFSIR_SURAH
    elif explicit_surah and (len(explicit_surahs) > 1 or has_full_scope_signal):
        kind = QueryIntentKind.ASK_TAFSIR_SURAH
    elif _contains_story_signal(normalized):
        kind = QueryIntentKind.ASK_KISAH
    elif explicit_surah:
        kind = QueryIntentKind.ASK_TAFSIR_SURAH
    else:
        kind = QueryIntentKind.ASK_TEMA

    retrieval_query = _build_retrieval_query(normalized, explicit_surah, explicit_ayat)

    if kind == QueryIntentKind.ASK_KISAH:
        explicit_surah = None
        explicit_surahs = []
        explicit_ayat = None

    return QueryIntent(
        kind=kind,
        normalized_query=normalized,
        retrieval_query=retrieval_query,
        explicit_surah=explicit_surah,
        explicit_surahs=explicit_surahs,
        explicit_ayat=explicit_ayat,
        explicit_ayat_range=explicit_ayat_range,
        requested_metadata_fields=requested_metadata_fields,
        full_scope_requested=has_full_scope_signal or len(explicit_ayat_range) > 1,
    )


def detect_surah_from_query(query: str) -> Optional[str]:
    corrected_query = autocorrect_query_text(query) or query
    return _detect_surah_from_query(corrected_query)
