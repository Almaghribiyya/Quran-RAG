# WHY: Schema layer menjadi kontrak API tunggal untuk validasi boundary
# dan generasi dokumentasi OpenAPI otomatis.

from pydantic import BaseModel, Field


# Request models

class RiwayatItem(BaseModel):
    """Satu item memori percakapan dari klien."""

    peran: str = Field(
        ...,
        description="Peran pengirim: 'user' atau 'ai'.",
        examples=["user"],
    )
    konten: str = Field(
        ...,
        max_length=2000,
        description="Isi pesan.",
    )


class QueryRequest(BaseModel):
    """Payload endpoint `/api/ask/stream`."""

    pertanyaan: str = Field(
        ...,
        min_length=3,
        max_length=500,
        examples=["Apa itu hari pembalasan?"],
        description="Pertanyaan berbahasa Indonesia tentang Al-Qur'an.",
    )
    top_k: int = Field(
        3,
        ge=1,
        le=5,
        description="Jumlah ayat referensi yang dikembalikan (1-5).",
    )
    riwayat_percakapan: list[RiwayatItem] = Field(
        default_factory=list,
        max_length=10,
        description=(
            "Riwayat percakapan sebelumnya untuk konteks memori. "
            "Maksimal 10 pesan terakhir (5 giliran)."
        ),
    )


# Response models

class ReferensiItem(BaseModel):
    """Satu referensi ayat hasil retrieval vektor."""

    skor_kemiripan: float = Field(
        ...,
        description=(
            "Skor relevansi hybrid (RRF fusion) pada tahap retrieval (0–1, "
            "semakin tinggi semakin relevan)."
        ),
    )
    skor_rrf: float = Field(
        ...,
        description="Skor hasil Reciprocal Rank Fusion (RRF) yang dipakai untuk ranking akhir.",
    )
    skor_dense_cosine: float | None = Field(
        default=None,
        description=(
            "Skor cosine dari dense embedding (E5) untuk referensi yang terpetakan. "
            "Bisa null jika tidak tersedia pada kandidat dense saat retrieval."
        ),
    )
    surah: str = Field(..., description="Nama surah.")
    ayat: int = Field(..., description="Nomor ayat.")
    teks_arab: str = Field(..., description="Teks Arab ayat.")
    terjemahan: str = Field(..., description="Terjemahan bahasa Indonesia.")
    transliterasi: str = Field(
        default="", description="Transliterasi latin dari teks Arab."
    )
    tafsir_wajiz: str = Field(
        default="",
        description="Tafsir Wajiz dari ayat rujukan.",
    )
    tafsir_tahlili_ringkas: str = Field(
        default="",
        description="Ringkasan awal Tafsir Tahlili (1-2 kalimat).",
    )


class QueryResponse(BaseModel):
    """Response sukses berisi jawaban LLM + referensi ayat."""

    status: str = Field("success", description="Status respons: 'success' atau 'error'.")
    pertanyaan: str = Field(..., description="Echo pertanyaan pengguna.")
    jawaban_llm: str = Field(
        ..., description="Jawaban yang dihasilkan oleh LLM berdasarkan konteks ayat."
    )
    referensi: list[ReferensiItem] = Field(
        default_factory=list,
        description="Daftar ayat Al-Qur'an yang menjadi rujukan.",
    )
    follow_up: str = Field(
        default="",
        description="Pertanyaan lanjutan singkat bila relevan untuk percakapan adaptif.",
    )
    skor_tertinggi: float = Field(
        0.0,
        description=(
            "Skor cosine similarity tertinggi dari seluruh hasil retrieval. "
            "Berguna untuk mengukur tingkat relevansi konteks."
        ),
    )


class ErrorResponse(BaseModel):
    """Response standar ketika request gagal."""

    status: str = Field("error")
    message: str = Field(..., description="Pesan error yang ramah pengguna.")


class HealthResponse(BaseModel):
    """Response dari endpoint health check."""

    status: str
    message: str
    version: str
