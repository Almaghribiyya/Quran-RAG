"""
Why: Schema layer menjadi kontrak API tunggal untuk validasi boundary (request/response) dan generasi dokumentasi OpenAPI otomatis.
Kegunaan & Manfaat: Menghindari error tipe data (type checking) saat parsing JSON, serta memastikan bentuk data yang dikirim dan diterima oleh client (frontend/mobile) selalu konsisten.

Referensi & Dependensi:
- Pydantic Models: https://docs.pydantic.dev/latest/concepts/models/
- FastAPI Response Models: https://fastapi.tiangolo.com/tutorial/response-model/
"""

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator


# Request models


class RiwayatItem(BaseModel):
    """Satu item memori percakapan dari klien."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    peran: str = Field(
        ...,
        validation_alias=AliasChoices("peran", "role"),
        description="Peran pengirim: 'user' atau 'ai'.",
        examples=["user"],
    )
    konten: str = Field(
        ...,
        validation_alias=AliasChoices("konten", "content"),
        max_length=2000,
        description="Isi pesan.",
    )

    @field_validator("peran", mode="before")
    @classmethod
    def _normalize_role(cls, value):
        """
        Mencegah error sistem jika format role dari frontend tidak standar (misal "assistant" menjadi "ai").
        Tujuan: Normalisasi data role yang masuk agar sesuai dengan expectation riwayat LLM internal.
        """
        role = str(value or "").strip().lower()
        if role == "assistant":
            return "ai"
        if role not in {"user", "ai"}:
            return "user"
        return role

    @field_validator("konten", mode="before")
    @classmethod
    def _normalize_content(cls, value):
        """
        Membersihkan spasi di awal dan akhir teks pesan riwayat.
        Tujuan: Menghindari token kosong atau spasi berlebih terkirim berulang kali ke context window LLM.
        """
        return str(value or "").strip()


class QueryRequest(BaseModel):
    """Payload endpoint `/api/ask/stream`."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    pertanyaan: str = Field(
        ...,
        validation_alias=AliasChoices("pertanyaan", "question", "query"),
        min_length=1,
        max_length=500,
        examples=["Apa itu hari pembalasan?"],
        description="Pertanyaan berbahasa Indonesia tentang Al-Qur'an.",
    )
    top_k: int = Field(
        3,
        validation_alias=AliasChoices("top_k", "topK"),
        ge=1,
        le=5,
        description="Jumlah ayat referensi yang dikembalikan (1-5).",
    )
    riwayat_percakapan: list[RiwayatItem] = Field(
        default_factory=list,
        validation_alias=AliasChoices("riwayat_percakapan", "chat_history", "history"),
        max_length=24,
        description=(
            "Riwayat percakapan sebelumnya untuk konteks memori. "
            "Maksimal 24 pesan terakhir (12 giliran)."
        ),
    )
    session_total_chars: int = Field(
        0,
        validation_alias=AliasChoices("session_total_chars", "sessionTotalChars"),
        ge=0,
        le=200000,
        description=(
            "Perkiraan total karakter dalam sesi obrolan saat ini dari sisi klien. "
            "Dipakai untuk sinkronisasi guard limit sesi lintas backend/frontend."
        ),
    )
    session_total_tokens: int = Field(
        0,
        validation_alias=AliasChoices("session_total_tokens", "sessionTotalTokens"),
        ge=0,
        le=50000,
        description=(
            "Estimasi total token dalam sesi obrolan saat ini dari sisi klien. "
            "Dipakai untuk guard multi-turn agar sesi panjang tetap stabil."
        ),
    )

    @field_validator("pertanyaan", mode="before")
    @classmethod
    def _normalize_question(cls, value):
        """
        Membersihkan spasi pertanyaan pengguna.
        Tujuan: Normalisasi string dasar sebelum dieksekusi oleh intent classifier dan semantic retrieval.
        """
        question = str(value or "").strip()
        return question


# Response models


class ReferensiItem(BaseModel):
    """Satu referensi ayat hasil retrieval vektor."""

    skor_kemiripan: float = Field(
        ...,
        description=(
            "Skor kemiripan cosine dari retrieval dense (0-1, "
            "semakin tinggi semakin relevan)."
        ),
    )
    surah: str = Field(..., description="Nama surah.")
    nomor_surah: int = Field(0, description="Nomor urut surah dalam Al-Qur'an.")
    ayat: int = Field(..., description="Nomor ayat.")
    juz: int = Field(0, description="Nomor juz ayat.")
    halaman: int = Field(0, description="Nomor halaman mushaf pada data sistem.")
    teks_arab: str = Field(..., description="Teks Arab ayat.")
    terjemahan: str = Field(..., description="Terjemahan bahasa Indonesia.")
    transliterasi: str = Field(
        default="", description="Transliterasi latin dari teks Arab."
    )
    tafsir_wajiz: str = Field(
        default="",
        description="Tafsir Wajiz dari ayat rujukan.",
    )
    tafsir_tahlili: str = Field(
        default="",
        description="Tafsir Tahlili lengkap dari ayat rujukan.",
    )
    kategori_surah: str = Field(
        default="",
        description="Kategori surah (Makkiyyah/Madaniyyah).",
    )
    arti_surah: str = Field(
        default="",
        description="Arti nama surah.",
    )
    catatan_kaki: str = Field(
        default="",
        description="Catatan kaki spesifik untuk ayat (jika ada).",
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
        description=(
            "Pertanyaan lanjutan singkat bila relevan. "
            "Pada versi saat ini field ini biasanya kosong karena ajakan lanjutan "
            "lebih sering dilebur langsung ke jawaban utama."
        ),
    )
    clarification_options: list[str] = Field(
        default_factory=list,
        description=(
            "Daftar opsi klarifikasi terstruktur untuk membantu pengguna "
            "memilih arah lanjutan (mis. hukum, hikmah, atau penerapan)."
        ),
    )
    pesan_moral_grounded: str = Field(
        default="",
        description=(
            "Pesan moral opsional yang diturunkan langsung dari referensi aktif, "
            "bukan dari pengetahuan di luar konteks retrieval."
        ),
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


class VectorInspectRequest(BaseModel):
    """Payload untuk inspeksi representasi vektor retrieval dari Qdrant."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    pertanyaan: str = Field(
        ...,
        validation_alias=AliasChoices("pertanyaan", "question", "query"),
        min_length=1,
        max_length=500,
        description="Pertanyaan yang akan di-embed untuk mencari vektor terdekat.",
    )
    top_k: int = Field(
        1,
        validation_alias=AliasChoices("top_k", "topK"),
        ge=1,
        le=5,
        description="Jumlah kandidat poin yang dipertimbangkan saat inspeksi.",
    )
    include_full_vector: bool = Field(
        False,
        validation_alias=AliasChoices("include_full_vector", "includeFullVector"),
        description=(
            "Jika true, response menyertakan seluruh nilai vektor (mis. 768 dimensi). "
            "Jika false, hanya preview vektor."
        ),
    )
    vector_preview_size: int = Field(
        12,
        validation_alias=AliasChoices("vector_preview_size", "vectorPreviewSize"),
        ge=4,
        le=64,
        description="Jumlah elemen awal vektor yang ditampilkan sebagai preview.",
    )

    @field_validator("pertanyaan", mode="before")
    @classmethod
    def _normalize_vector_query(cls, value):
        return str(value or "").strip()


class VectorInspectResponse(BaseModel):
    """Response endpoint inspeksi vektor Qdrant."""

    status: str = Field("success")
    pertanyaan: str = Field(..., description="Echo query yang diinspeksi.")
    score: float = Field(..., description="Skor similarity kandidat terpilih.")
    point_id: str = Field(..., description="ID point Qdrant yang terambil.")
    vector_dimension: int = Field(..., description="Jumlah dimensi vektor point.")
    vector_preview: list[float] = Field(
        default_factory=list,
        description="Cuplikan awal nilai vektor.",
    )
    vector_full: list[float] = Field(
        default_factory=list,
        description=(
            "Seluruh nilai vektor point jika `include_full_vector=true`; "
            "kosong jika tidak diminta."
        ),
    )
    metadata: dict = Field(
        default_factory=dict,
        description="Metadata ringkas payload point (surah, ayat, juz, halaman).",
    )
