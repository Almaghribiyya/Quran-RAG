# WHY: Konfigurasi retrieval quality dipusatkan agar baseline pengujian tetap
# konsisten untuk seluruh script quality gate data pipeline.
# WARNING: Ubah threshold/daftar test case hanya dengan pembaruan artefak evaluasi
# agar interpretasi hasil sebelum-sesudah tetap valid.
# Ref: apps/data_pipeline/test_retrieval_quality.py

# =======
# Imports
# =======

import re
from dataclasses import dataclass


# ======================
# Retrieval Configuration
# ======================

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "quran_hybrid_collection"
MODEL_NAME = "intfloat/multilingual-e5-base"
TOP_K = 5
REJECTION_THRESHOLD = 0.65


# ==============================
# Domain Guardrails and Canonical
# ==============================

NON_QURAN_KEYWORDS = {
    "memasak",
    "nasi",
    "goreng",
    "resep",
    "programming",
    "coding",
    "politik",
    "pemilu",
    "sains",
    "fisika",
    "matematika",
    "kuliner",
    "teknologi",
    "smartphone",
}

SURAH_CANONICAL_NAMES: dict[int, str] = {
    1: "Al-Fātiḥah", 2: "Al-Baqarah", 3: "Āli 'Imrān", 4: "An-Nisā'", 5: "Al-Mā'idah",
    6: "Al-An'ām", 7: "Al-A'rāf", 8: "Al-Anfāl", 9: "At-Taubah", 10: "Yūnus",
    11: "Hūd", 12: "Yūsuf", 13: "Ar-Ra'd", 14: "Ibrāhīm", 15: "Al-Ḥijr",
    16: "An-Naḥl", 17: "Al-Isrā'", 18: "Al-Kahf", 19: "Maryam", 20: "Ṭāhā",
    21: "Al-Anbiyā'", 22: "Al-Ḥajj", 23: "Al-Mu'minūn", 24: "An-Nūr", 25: "Al-Furqān",
    26: "Asy-Syu'arā'", 27: "An-Naml", 28: "Al-Qaṣaṣ", 29: "Al-'Ankabūt", 30: "Ar-Rūm",
    31: "Luqmān", 32: "As-Sajdah", 33: "Al-Aḥzāb", 34: "Saba'", 35: "Fāṭir",
    36: "Yāsīn", 37: "Aṣ-Ṣāffāt", 38: "Ṣād", 39: "Az-Zumar", 40: "Gāfir",
    41: "Fuṣṣilat", 42: "Asy-Syūrā", 43: "Az-Zukhruf", 44: "Ad-Dukhān", 45: "Al-Jāṡiyah",
    46: "Al-Aḥqāf", 47: "Muḥammad", 48: "Al-Fatḥ", 49: "Al-Ḥujurāt", 50: "Qāf",
    51: "Aż-Żāriyāt", 52: "At-Ṭūr", 53: "An-Najm", 54: "Al-Qamar", 55: "Ar-Raḥmān",
    56: "Al-Wāqi'ah", 57: "Al-Ḥadīd", 58: "Al-Mujādalah", 59: "Al-Ḥasyr", 60: "Al-Mumtaḥanah",
    61: "Aṣ-Ṣaff", 62: "Al-Jumu'ah", 63: "Al-Munāfiqūn", 64: "At-Tagābun", 65: "At-Talāq",
    66: "At-Taḥrīm", 67: "Al-Mulk", 68: "Al-Qalam", 69: "Al-Ḥāqqah", 70: "Al-Ma'ārij",
    71: "Nūḥ", 72: "Al-Jinn", 73: "Al-Muzzammil", 74: "Al-Muddaṡṡir", 75: "Al-Qiyāmah",
    76: "Al-Insān", 77: "Al-Mursalāt", 78: "An-Naba'", 79: "An-Nāzi'āt", 80: "'Abasa",
    81: "At-Takwīr", 82: "Al-Infiṭār", 83: "Al-Muṭaffifīn", 84: "Al-Insyiqāq", 85: "Al-Burūj",
    86: "At-Ṭāriq", 87: "Al-A'lā", 88: "Al-Gāsyiyah", 89: "Al-Fajr", 90: "Al-Balad",
    91: "Asy-Syams", 92: "Al-Lail", 93: "Ad-Duḥā", 94: "Asy-Syarḥ", 95: "At-Tīn",
    96: "Al-'Alaq", 97: "Al-Qadr", 98: "Al-Bayyinah", 99: "Az-Zalzalah", 100: "Al-'Adiyāt",
    101: "Al-Qāri'ah", 102: "At-Takāṡur", 103: "Al-'Aṣr", 104: "Al-Humazah", 105: "Al-Fīl",
    106: "Quraisy", 107: "Al-Mā'ūn", 108: "Al-Kauṡar", 109: "Al-Kāfirūn", 110: "An-Naṣr",
    111: "Al-Lahab", 112: "Al-Ikhlāṣ", 113: "Al-Falaq", 114: "An-Nās",
}


# WHY: Pattern ini membersihkan kata query generik supaya deteksi nama surah
# lebih stabil dan tidak bias oleh kata tanya umum.
_COMMON_QUERY_WORDS_PATTERN = re.compile(
    r"\b(apa|bagaimana|jelaskan|sebutkan|isi|kandungan|tentang|tentangnya|"
    r"makna|arti|artinya|surah|surat|dalam|pada|di|ke|nomor|no|alquran|"
    r"alqur'an|al-quran|quran|qur'an)\b"
)


# ==========
# Data Model
# ==========


@dataclass
class RetrievalTestCase:
    test_id: str
    query: str
    expected_surah: str | None = None
    should_reject: bool = False
    description: str = ""
    expected_any_surah: list[str] | None = None


# =============
# Test Fixtures
# =============

TEST_CASES: list[RetrievalTestCase] = [
    RetrievalTestCase("T-01", "Apa isi Surah Al-Fatihah?", "Al-Fātiḥah", False, "harus dapat Al-Fatihah"),
    RetrievalTestCase("T-02", "Jelaskan Surah Al-Ikhlas", "Al-Ikhlāṣ", False, "harus dapat Al-Ikhlas"),
    RetrievalTestCase("T-03", "Al-Baqarah ayat 255 Ayat Kursi", "Al-Baqarah", False, "harus dapat Al-Baqarah"),
    RetrievalTestCase("T-04", "Apa makna bismillah?", "Al-Fātiḥah", False, "harus dapat Al-Fatihah"),
    RetrievalTestCase("T-05", "Ayat tentang kesabaran", None, False, "tematik, tidak harus surah tertentu"),
    RetrievalTestCase("T-06", "Hari kiamat dalam Al-Quran", None, False, "tematik, tidak harus surah tertentu"),
    RetrievalTestCase("T-07", "Cara memasak nasi goreng", None, True, "HARUS ditolak (skor < 0.65)"),
    RetrievalTestCase("T-08", "Surah ke-114", "An-Nās", False, "harus dapat An-Nas"),
    RetrievalTestCase("T-09", "Surat pembuka Al-Quran", "Al-Fātiḥah", False, "harus dapat Al-Fatihah"),
    RetrievalTestCase("T-10", "Ar-Rahman artinya apa?", "Ar-Raḥmān", False, "harus dapat Ar-Rahman"),
    RetrievalTestCase(
        "T-11",
        "Kisah nabi yang ditelan ikan",
        expected_surah=None,
        should_reject=False,
        description="implicit semantic query untuk kisah Nabi Yunus tanpa menyebut namanya",
        expected_any_surah=["Aṣ-Ṣāffāt", "Al-Anbiyā'"],
    ),
]


# ==========
# Public API
# ==========

__all__ = [
    "QDRANT_URL",
    "COLLECTION_NAME",
    "MODEL_NAME",
    "TOP_K",
    "REJECTION_THRESHOLD",
    "NON_QURAN_KEYWORDS",
    "SURAH_CANONICAL_NAMES",
    "_COMMON_QUERY_WORDS_PATTERN",
    "RetrievalTestCase",
    "TEST_CASES",
]
