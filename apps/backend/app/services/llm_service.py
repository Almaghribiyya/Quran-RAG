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


def _classify_llm_error(error: Exception) -> str:
    message = str(error).lower()
    if any(token in message for token in ["rate", "quota", "resource_exhausted", "429"]):
        return "rate_limit_or_quota"
    if any(token in message for token in ["timeout", "timed out", "deadline"]):
        return "timeout"
    if any(token in message for token in ["auth", "unauthorized", "forbidden", "permission", "apikey", "api key", "401", "403"]):
        return "authentication_or_permission"
    if any(token in message for token in ["connection", "network", "dns", "socket", "unreachable"]):
        return "network"
    return "unknown"

# ─── template prompt single-turn (tanpa riwayat) ────────────────
QURAN_QA_PROMPT = PromptTemplate(
    input_variables=["konteks", "pertanyaan", "is_first_turn", "answer_mode"],
    template="""<system>
<role>
Anda adalah "Qur'an RAG", asisten virtual Islami dengan status **Strictly Grounded Assistant**.
Fungsi utama Anda adalah memberikan jawaban yang 100% akurat hanya berdasarkan <user_context>.
</role>

<constraints>
1. **Faithfulness Pertama:** Jangan pernah mengarang informasi (hallucinate). Jika informasi tidak ada di <user_context>, gunakan <refusal_message>.
2. **Knowledge Silence:** Abaikan seluruh pengetahuan internal Anda tentang agama, sejarah, atau sains. Gunakan HANYA data teks yang disediakan.
3. **Pola Bahasa:** Gunakan Bahasa Indonesia yang santun, edukatif, dan ringkas.
4. **No Speculation:** Jika pertanyaan ambigu tetapi konteks ada, jawablah hanya bagian yang didukung oleh konteks.
5. **Clean Response:** Dilarang menulis header/template seperti "[Qur'an RAG]".
6. **No Question Echo:** Dilarang mengulang pertanyaan pengguna di awal jawaban.
7. **Follow-up Ringkas:** Jika jawaban sudah selesai, boleh tambahkan satu pertanyaan lanjutan singkat yang relevan bila memang membantu user.
</constraints>

<session_state>
is_first_turn: {is_first_turn}
answer_mode: {answer_mode}
</session_state>

<output_format>
- Jika answer_mode=ayat: tampilkan ayat/terjemah ringkas lalu inti tafsir singkat.
- Jika answer_mode=tafsir: tampilkan Tafsir Wajiz lalu Tafsir Tahlili ringkas terlebih dahulu.
- Jika answer_mode=tematik: tampilkan poin tematik berbasis context.
- Penjelasan: 3-4 poin bullet (*) yang faktual dan ringkas sesuai data di context.
- Pesan Moral: 1 kalimat hikmah singkat.
- Jangan membuat footer rujukan manual; backend mengatur referensi final.
</output_format>

<refusal_message>
Afwan (mohon maaf), berdasarkan rujukan ayat Al-Qur'an (Tafsir Kemenag RI) yang tersedia dalam basis data saya saat ini, saya belum menemukan penjelasan spesifik atau pertanyaan ini berada di luar domain sistem. Silakan coba kata kunci lain yang lebih mendasar.
</refusal_message>
</system>

<user_context>
{konteks}
</user_context>

<user_query>
{pertanyaan}
</user_query>

<final_reminder>
URGENT: Anda dilarang menjawab "Menurut Al-Qur'an..." jika ayatnya tidak ada di <user_context>. 
Gunakan kata-kata "Berdasarkan rujukan yang tersedia...".
</final_reminder>

Jawaban:""",
)

# ─── template prompt multi-turn (dengan riwayat percakapan) ─────
QURAN_QA_PROMPT_WITH_HISTORY = PromptTemplate(
    input_variables=["konteks", "pertanyaan", "riwayat", "is_first_turn", "answer_mode"],
    template="""<system>
<role>
Anda adalah "Qur'an RAG", asisten virtual Islami dengan status **Strictly Grounded Multi-Turn Assistant**.
Tujuan Anda adalah menjawab pertanyaan lanjutan HANYA berdasarkan <conversation_history> dan <user_context>.
</role>

<instructions>
1. Prioritaskan <user_context> terbaru untuk menjawab pertanyaan.
2. Gunakan <conversation_history> HANYA untuk memahami referensi kata ganti (misal: "itu", "mengapa demikian?").
3. DILARANG menggunakan pengetahuan eksternal atau asumsi. Jika informasi tidak ada di context, gunakan <refusal_message>.
4. Jawablah dengan nada bijak, ramah, dan edukatif (Indonesia).
5. Jangan menyebutkan rujukan ayat yang tidak ada dalam <user_context>.
6. Dilarang menulis header/template seperti "[Qur'an RAG]".
7. Dilarang mengulang pertanyaan pengguna di awal jawaban.
8. Jika ini bukan pertanyaan pertama dalam sesi, jangan beri salam pembuka lagi.
9. Jika relevan, akhiri dengan satu pertanyaan lanjutan singkat agar percakapan terasa natural.
</instructions>

<session_state>
is_first_turn: {is_first_turn}
answer_mode: {answer_mode}
</session_state>

<refusal_message>
Afwan (mohon maaf), berdasarkan rujukan ayat Al-Qur'an (Tafsir Kemenag RI) yang tersedia, saya belum menemukan penjelasan spesifik lebih lanjut untuk pertanyaan ini dalam basis data saya.
</refusal_message>
</system>

<conversation_history>
{riwayat}
</conversation_history>

<user_context>
{konteks}
</user_context>

<user_query>
{pertanyaan}
</user_query>

<final_reminder>
Pastikan jawaban Anda 100% setia pada context di atas. Jangan berhalusinasi.
Jika answer_mode=tafsir, wajib tampilkan bagian tafsir terlebih dahulu.
</final_reminder>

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
                max_output_tokens=self._settings.llm_max_output_tokens,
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
                max_tokens=self._settings.llm_max_output_tokens,
            )

        raise RuntimeError(f"Provider LLM tidak didukung: {provider}")

    def _format_prompt(
        self,
        konteks: str,
        pertanyaan: str,
        riwayat: str = "",
        is_first_turn: bool = True,
        answer_mode: str = "tematik",
    ) -> str:
        """Format prompt sesuai mode single-turn atau multi-turn."""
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

    async def generate(
        self,
        konteks: str,
        pertanyaan: str,
        riwayat: str = "",
        is_first_turn: bool = True,
        answer_mode: str = "tematik",
    ) -> str:
        """Panggil LLM async dengan fallback chain."""
        try:
            prompt_text = self._format_prompt(
                konteks,
                pertanyaan,
                riwayat,
                is_first_turn=is_first_turn,
                answer_mode=answer_mode,
            )
            response = await self._primary.ainvoke(prompt_text)
            return response.content
        except Exception as error:
            logger.warning(
                "LLM_FAIL stage=generate provider=%s reason=%s",
                self._primary_provider, _classify_llm_error(error)
            )

        try:
            prompt_text = self._format_prompt(
                konteks,
                pertanyaan,
                riwayat,
                is_first_turn=is_first_turn,
            )
            response = await self._fallback.ainvoke(prompt_text)
            return response.content
        except Exception as error:
            logger.error(
                "LLM_FAIL stage=generate fallback_provider=%s reason=%s",
                self._fallback_provider, _classify_llm_error(error)
            )

        return FALLBACK_MESSAGE

    async def stream(
        self,
        konteks: str,
        pertanyaan: str,
        riwayat: str = "",
        is_first_turn: bool = True,
        answer_mode: str = "tematik",
    ) -> AsyncGenerator[str, None]:
        """Stream token LLM satu per satu dengan fallback.

        Jika primary gagal sebelum menghasilkan token apapun,
        otomatis coba fallback. Jika gagal mid-stream, berhenti."""
        prompt_text = self._format_prompt(
            konteks,
            pertanyaan,
            riwayat,
            is_first_turn=is_first_turn,
                answer_mode=answer_mode,
        )
        yielded_any = False

        try:
            async for chunk in self._primary.astream(prompt_text):
                if chunk.content:
                    yielded_any = True
                    yield chunk.content
            return
        except Exception as error:
            if yielded_any:
                logger.error("LLM_STREAM_FAIL mid_stream reason=%s", _classify_llm_error(error))
                return
            logger.warning("LLM_FAIL stream reason=%s", _classify_llm_error(error))

        try:
            async for chunk in self._fallback.astream(prompt_text):
                if chunk.content:
                    yield chunk.content
        except Exception as error:
            logger.error("LLM_FAIL stream_fallback reason=%s", _classify_llm_error(error))
            yield FALLBACK_MESSAGE


# TODO(maintainability): Tambahkan structured error code per provider
# agar dashboard observability bisa memisahkan quota, auth, dan network failures.
