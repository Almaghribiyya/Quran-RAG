# Service ini adalah batas arsitektural antara aplikasi dan vendor LLM.
#
# WHY:
# - Menyatukan semua provider di satu file memudahkan ganti vendor tanpa
#   mengubah pipeline RAG atau router FastAPI.
# - Failure pada provider eksternal bersifat normal (rate limit/quota/network),
#   jadi fallback berlapis diperlukan agar UX tetap graceful.
#
# WARNING:
# - Jangan melemahkan prompt constraints di bawah tanpa evaluasi faithfulness.
#   Pada domain keagamaan, perubahan prompt kecil dapat menaikkan risiko halusinasi.
# - Jangan commit API key ke repository.
#
# Referensi:
# - LangChain chat models: https://python.langchain.com/docs/integrations/chat/
# - Groq API docs: https://console.groq.com/docs

import logging
from collections.abc import AsyncGenerator

from langchain_google_genai import ChatGoogleGenerativeAI
try:
    from langchain_groq import ChatGroq
except Exception:
    ChatGroq = None
from langchain_core.prompts import PromptTemplate

from app.config import Settings

logger = logging.getLogger(__name__)

# ─── template prompt single-turn (tanpa riwayat) ────────────────
QURAN_QA_PROMPT = PromptTemplate(
    input_variables=["konteks", "pertanyaan"],
    template="""Anda adalah asisten virtual Islami bernama "Qur'an RAG".
Tugas Anda: menjawab pertanyaan Al-Qur'an secara akurat, sopan, dan mudah dipahami.

KONTEKS AYAT & TAFSIR (SUMBER RESMI):
{konteks}

PERTANYAAN PENGGUNA:
{pertanyaan}

ATURAN WAJIB:
1) Jawab hanya dari konteks di atas. Jangan pakai pengetahuan di luar konteks.
2) Jangan mengarang ayat/tafsir/sumber apa pun.
3) Jika konteks tidak cukup atau tidak relevan, jawab persis dengan kalimat ini:
   "Mohon maaf, berdasarkan ayat-ayat yang relevan dengan pencarian, saya tidak menemukan jawaban pasti untuk pertanyaan Anda. Saya dirancang untuk hanya menjawab berdasarkan rujukan ayat Al-Qur'an."
4) Saat menjawab, sebutkan rujukan Surah:Ayat secara natural.
5) Jangan tampilkan skor similarity/relevansi internal.
6) Gaya bahasa: baku, ramah, inklusif, cocok untuk pakar dan mahasiswa Muslim Indonesia.

FORMAT JAWABAN:
- Jawaban inti sangat ringkas 1-2 kalimat dalam Bahasa Indonesia.
- Sertakan tepat 1 rujukan Surah:Ayat yang paling relevan.
- Jangan tampilkan kutipan Arab kecuali diminta pengguna.
- Hindari kalimat pengantar/penutup tambahan.

Jawaban:""",
)

# ─── template prompt multi-turn (dengan riwayat percakapan) ─────
QURAN_QA_PROMPT_WITH_HISTORY = PromptTemplate(
    input_variables=["konteks", "pertanyaan", "riwayat"],
    template="""Anda adalah asisten virtual Islami bernama "Qur'an RAG".
Tugas Anda: menjawab pertanyaan Al-Qur'an secara akurat, sopan, dan mudah dipahami.

KONTEKS AYAT & TAFSIR (SUMBER RESMI):
{konteks}

RIWAYAT PERCAKAPAN SEBELUMNYA:
{riwayat}

PERTANYAAN TERBARU PENGGUNA:
{pertanyaan}

ATURAN WAJIB:
1) Gunakan riwayat hanya untuk memahami konteks tanya-jawab, tetapi isi jawaban harus tetap bersumber dari konteks ayat di atas.
2) Jawab hanya dari konteks. Jangan mengarang ayat/tafsir/sumber apa pun.
3) Jika konteks tidak cukup atau tidak relevan, jawab persis dengan kalimat ini:
   "Mohon maaf, berdasarkan ayat-ayat yang relevan dengan pencarian, saya tidak menemukan jawaban pasti untuk pertanyaan Anda. Saya dirancang untuk hanya menjawab berdasarkan rujukan ayat Al-Qur'an."
4) Saat menjawab, sebutkan rujukan Surah:Ayat secara natural.
5) Jangan tampilkan skor similarity/relevansi internal.
6) Gaya bahasa: baku, ramah, inklusif, cocok untuk pakar dan mahasiswa Muslim Indonesia.

FORMAT JAWABAN:
- Jawaban inti sangat ringkas 1-2 kalimat dalam Bahasa Indonesia.
- Sertakan tepat 1 rujukan Surah:Ayat yang paling relevan.
- Jangan tampilkan kutipan Arab kecuali diminta pengguna.
- Hindari kalimat pengantar/penutup tambahan.

Jawaban:""",
)

# pesan kalau semua llm gagal, user tetap dapat ayat referensi
FALLBACK_MESSAGE = (
    "Mohon maaf, mesin penalaran AI kami sedang mengalami gangguan. "
    "Namun, berikut adalah ayat-ayat yang paling relevan dengan "
    "pertanyaan Anda yang berhasil kami temukan:"
)


class LLMService:
    """Adapter LLM async dengan fallback bertingkat.

    Desain ini sengaja vendor-agnostic (Gemini/Groq) supaya evaluasi dan
    eksperimen model tidak memaksa perubahan di layer lain.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._primary_provider = (settings.llm_provider or "gemini").strip().lower()
        self._fallback_provider = (
            (settings.llm_fallback_provider or "").strip().lower()
            or self._primary_provider
        )

        self._primary = self._build_client(
            provider=self._primary_provider,
            model=settings.llm_primary_model,
        )
        logger.info(
            "LLM Primary: provider=%s model=%s",
            self._primary_provider,
            settings.llm_primary_model,
        )

        self._fallback = self._build_client(
            provider=self._fallback_provider,
            model=settings.llm_fallback_model,
        )
        logger.info(
            "LLM Fallback: provider=%s model=%s",
            self._fallback_provider,
            settings.llm_fallback_model,
        )

    def _build_client(self, provider: str, model: str):
        """Bangun client LLM berdasarkan provider di konfigurasi.

        WHY:
        - Validasi dilakukan di startup (fail-fast) agar error konfigurasi
          terlihat lebih awal, bukan saat request pertama user.
        """
        if provider == "gemini":
            return ChatGoogleGenerativeAI(
                model=model,
                google_api_key=self._settings.gemini_api_key,
                temperature=self._settings.llm_temperature,
            )

        if provider == "groq":
            if ChatGroq is None:
                raise RuntimeError(
                    "Provider 'groq' dipilih tetapi paket langchain-groq belum terpasang."
                )
            if not self._settings.groq_api_key:
                raise RuntimeError(
                    "Provider 'groq' dipilih tetapi GROQ_API_KEY belum di-set."
                )
            return ChatGroq(
                model=model,
                api_key=self._settings.groq_api_key,
                temperature=self._settings.llm_temperature,
            )

        raise RuntimeError(f"Provider LLM tidak didukung: {provider}")

    def _format_prompt(self, konteks: str, pertanyaan: str, riwayat: str = "") -> str:
        """Format prompt sesuai mode single-turn atau multi-turn."""
        if riwayat:
            return QURAN_QA_PROMPT_WITH_HISTORY.format(
                konteks=konteks, pertanyaan=pertanyaan, riwayat=riwayat
            )
        return QURAN_QA_PROMPT.format(konteks=konteks, pertanyaan=pertanyaan)

    async def generate(self, konteks: str, pertanyaan: str, riwayat: str = "") -> str:
        """Panggil LLM async dengan fallback chain."""
        prompt_text = self._format_prompt(konteks, pertanyaan, riwayat)

        try:
            response = await self._primary.ainvoke(prompt_text)
            logger.info("LLM Primary berhasil menjawab.")
            return response.content
        except Exception as error:
            logger.warning("LLM Primary gagal: %s. Mencoba fallback...", str(error))

        try:
            response = await self._fallback.ainvoke(prompt_text)
            logger.info("LLM Fallback berhasil menjawab.")
            return response.content
        except Exception as error:
            logger.error("LLM Fallback juga gagal: %s", str(error))

        return FALLBACK_MESSAGE

    async def stream(
        self, konteks: str, pertanyaan: str, riwayat: str = ""
    ) -> AsyncGenerator[str, None]:
        """Stream token LLM satu per satu dengan fallback.

        Jika primary gagal sebelum menghasilkan token apapun,
        otomatis coba fallback. Jika gagal mid-stream, berhenti."""
        prompt_text = self._format_prompt(konteks, pertanyaan, riwayat)
        yielded_any = False

        try:
            async for chunk in self._primary.astream(prompt_text):
                if chunk.content:
                    yielded_any = True
                    yield chunk.content
            return
        except Exception as error:
            if yielded_any:
                logger.error("Primary stream gagal mid-response: %s", error)
                return
            logger.warning("Primary stream gagal: %s. Mencoba fallback...", error)

        try:
            async for chunk in self._fallback.astream(prompt_text):
                if chunk.content:
                    yield chunk.content
        except Exception as error:
            logger.error("Fallback stream juga gagal: %s", error)
            yield FALLBACK_MESSAGE


# TODO(maintainability): Tambahkan structured error code per provider
# agar dashboard observability bisa memisahkan quota, auth, dan network failures.
