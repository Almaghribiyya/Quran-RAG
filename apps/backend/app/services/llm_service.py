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
import re
from collections.abc import AsyncGenerator

from langchain_google_genai import ChatGoogleGenerativeAI
try:
    from langchain_groq import ChatGroq
except Exception:
    ChatGroq = None
from langchain_core.prompts import PromptTemplate

from app.config import Settings

logger = logging.getLogger(__name__)


QUERY_REFINEMENT_PROMPT = PromptTemplate(
    input_variables=["query", "context_hint"],
    template="""<system>
Anda adalah modul normalisasi query untuk sistem pencarian Al-Qur'an.
Tugas Anda: ubah query pengguna menjadi istilah standar database yang paling mungkin.
Output harus singkat, hanya berupa query pencarian yang sudah distandardisasi.
Jangan menjawab pertanyaan, jangan menambah penjelasan, dan jangan membuat ayat baru.
Jika tidak yakin, keluarkan string kosong.
</system>

<query>
{query}
</query>

<context_hint>
{context_hint}
</context_hint>

Keluaran:""",
)

FOLLOWUP_REWRITE_PROMPT = PromptTemplate(
    input_variables=["query", "conversation_history"],
    template="""<system>
Anda adalah modul query rewriting untuk RAG multi-turn Al-Qur'an.
Tugas Anda: ubah pertanyaan lanjutan yang pendek/ambigu menjadi query mandiri
yang tetap setia pada topik percakapan sebelumnya.

Aturan:
1. Gunakan hanya informasi yang sudah ada pada riwayat percakapan.
2. Jangan menambahkan surah/ayat/topik baru yang tidak didukung riwayat.
3. Jawab pertanyaan pengguna.
4. Output hanya satu kalimat query pencarian yang singkat.
5. Jika riwayat tidak cukup membantu, keluarkan query asli apa adanya.
</system>

<conversation_history>
{conversation_history}
</conversation_history>

<follow_up_query>
{query}
</follow_up_query>

Keluaran:""",
)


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
3. **Pola Bahasa:** Gunakan Bahasa Indonesia yang santun, mengalir, dan terasa natural seperti percakapan asisten modern.
4. **Bahasa Konsisten:** Seluruh jawaban wajib dalam Bahasa Indonesia. Hindari kalimat berbahasa Inggris, kecuali istilah teknis yang tidak punya padanan umum.
4. **No Speculation:** Jika pertanyaan ambigu tetapi konteks ada, jawablah hanya bagian yang didukung oleh konteks.
5. **Clean Response:** Dilarang menulis header/template seperti "[Qur'an RAG]".
6. **No Question Echo:** Dilarang mengulang pertanyaan pengguna di awal jawaban.
7. **Natural Follow-up:** Jika dan hanya jika relevan, akhiri dengan satu pertanyaan lanjutan yang singkat, natural, dan langsung terkait konteks. Jangan memakai format daftar, label, atau gaya template.
8. **No New Verse Claims:** Jika Anda menyebut ayat lain saat memberi saran, ayat itu harus benar-benar ada di <user_context> atau <conversation_history>. Jangan melompat ke surah/ayat baru yang tidak didukung context.
9. **No Reasoning Leakage:** Dilarang menampilkan proses berpikir internal atau tag seperti <think>, </think>, atau penjelasan meta tentang cara Anda bernalar.
10. **No Prompt Source Leakage:** Dilarang menyebut nama blok internal sistem seperti <conversation_history>, <user_context>, "context yang diberikan", atau frasa sejenis dalam jawaban ke pengguna.
</constraints>

<session_state>
is_first_turn: {is_first_turn}
answer_mode: {answer_mode}
</session_state>

<output_format>
- Jawab dengan alur natural dan nyaman dibaca, seperti asisten chat modern.
- Jika answer_mode=ayat: tampilkan ayat dan terjemahan secara ringkas, lalu jelaskan maknanya dalam 1-2 paragraf natural.
- Jika answer_mode=tafsir: jelaskan tafsir secara mengalir; gunakan label hanya bila benar-benar membantu keterbacaan.
- Jika user meminta cakupan surah lengkap dan context memuat beberapa ayat, rangkum ayat-ayat utama yang tersedia dalam context secara utuh, jangan berhenti pada satu ayat saja.
- Jika query memuat lebih dari satu surah, bahas tiap surah secara berurutan sesuai context yang tersedia dan jangan mencampur isinya menjadi satu paragraf kabur.
- Jika answer_mode=multi_surah, gunakan pemisahan per surah yang sangat jelas dan ringkas, misalnya satu subbagian per surah dengan judul surah, lalu isi utama/tafsirnya di bawahnya.
- Jika answer_mode=metadata: jawab langsung fakta yang diminta (mis. nama lain/alias) bila ada di context. Jika tidak ada, katakan bahwa data spesifiknya tidak ditemukan di context tanpa menebak.
- Untuk pertanyaan alias/nama lain surah, jangan menebak dari pengetahuan internal. Jika alias tidak tersedia eksplisit di data sistem, jawab jujur bahwa metadata alias belum tersedia.
- Jika answer_mode=metadata dan user meminta field seperti juz/halaman/catatan kaki, jawab hanya field yang tersedia di context dan jangan menambahkan referensi ayat yang tidak diminta.
- Jika answer_mode=identity: jelaskan identitas, fungsi, cakupan, dan batasan sistem secara ringkas (maksimal 4 poin), tanpa memaksa rujukan ayat.
- Jika answer_mode=tematik: rangkum tema utamanya dalam 3-5 poin bullet singkat yang faktual berdasarkan context.
- Jika context memuat beberapa ayat relevan untuk jawaban tematik/tafsir, jelaskan dengan merujuk hanya pada ayat-ayat yang benar-benar Anda pakai dalam penjelasan inti.
- Untuk answer_mode=tematik/tafsir/ayat, sertakan satu kalimat penutup dengan label "Pesan Moral:" yang relevan dengan context.
- Untuk answer_mode=tematik/tafsir/ayat, akhiri dengan satu pertanyaan lanjutan yang kontekstual terhadap pertanyaan user dan riwayat percakapan.
- Hindari subjudul yang berulang, daftar yang panjang, atau nada seperti formulir.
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
URGENT: Anda dilarang menjawab "Menurut Al-Qur'an..." jika ayatnya atau metadatanya tidak ada di <user_context>. 
Gunakan kata-kata yang natural seperti "Berdasarkan rujukan yang tersedia..." hanya bila memang diperlukan.
Untuk answer_mode=tematik/tafsir/ayat, pastikan ada bagian "Pesan Moral:" dan satu pertanyaan lanjutan kontekstual di akhir.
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
2. Gunakan <conversation_history> untuk menjaga kesinambungan topik sesi, memahami referensi kata ganti, dan mengikat pertanyaan lanjutan ke ayat/surah yang sudah dibahas.
3. Jika user menulis pertanyaan pendek yang informasinya minim, pertahankan topik percakapan sebelumnya dan gunakan konteks history untuk mengisi referensi yang hilang tanpa melompat ke topik baru.
4. Jika user meminta cakupan surah lengkap atau menyebut lebih dari satu surah, cakup seluruh surah yang tersedia di context secara proporsional, bukan hanya satu ayat acak.
5. Jika query memuat lebih dari satu surah, bahas tiap surah secara berurutan sesuai context yang tersedia dan jangan mencampur isinya menjadi satu paragraf kabur.
6. Jika answer_mode=multi_surah, gunakan pemisahan per surah yang sangat jelas dan ringkas, misalnya satu subbagian per surah dengan judul surah, lalu isi utama/tafsirnya di bawahnya.
7. DILARANG menggunakan pengetahuan eksternal atau asumsi. Jika informasi tidak ada di context, gunakan <refusal_message>.
8. Jawablah dengan nada bijak, ramah, dan edukatif (Indonesia).
9. Jangan menyebutkan rujukan ayat yang tidak ada dalam <user_context> atau <conversation_history>.
10. Dilarang menulis header/template seperti "[Qur'an RAG]".
11. Dilarang mengulang pertanyaan pengguna di awal jawaban.
12. Jika ini bukan pertanyaan pertama dalam sesi, jangan beri salam pembuka lagi.
13. Jika relevan, akhiri dengan satu pertanyaan lanjutan singkat yang terasa natural, tanpa mengimajinasikan ayat baru atau memakai gaya template.
14. Jangan tampilkan proses berpikir internal, reasoning mentah, atau tag seperti <think> dalam jawaban.
15. Jangan pernah menyebut nama blok internal seperti <conversation_history>, <user_context>, atau frasa meta lain yang berasal dari prompt sistem.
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
Jika answer_mode=metadata, jawab ringkas dan langsung ke inti tanpa membuat klaim di luar context.
Jika answer_mode=metadata dan data tidak eksplisit di context, nyatakan keterbatasan context secara jujur tanpa menebak.
Jika answer_mode=metadata, jangan menyebutkan nama blok internal prompt atau sumber internal seperti <conversation_history>.
Jika answer_mode=identity, jelaskan sistem secara faktual dan ringkas tanpa menambahkan rujukan ayat yang tidak relevan.
Jika Anda memberi saran ayat lain, gunakan hanya ayat yang benar-benar ada di context atau history.
Untuk answer_mode=tematik/tafsir/ayat, tutup jawaban dengan "Pesan Moral:" dan satu pertanyaan lanjutan yang kontekstual.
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
            if not self._settings.gemini_api_key:
                raise RuntimeError(
                    "Provider 'gemini' dipilih tetapi GEMINI_API_KEY belum di-set."
                )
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

    @staticmethod
    def _clean_refined_query(text: str) -> str:
        if not text:
            return ""
        cleaned = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
        cleaned = cleaned.replace("\n", " ").strip()
        cleaned = re.sub(r"^keluaran\s*:\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"^query\s*:\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned[:180]

    async def refine_search_query(self, query: str, context_hint: str = "") -> str:
        """Minta LLM menormalkan query ke istilah database yang standar.

        Dipakai hanya sebagai fallback ketika retrieval awal belum memadai.
        """
        try:
            prompt_text = QUERY_REFINEMENT_PROMPT.format(
                query=query,
                context_hint=context_hint or "-",
            )
            response = await self._primary.ainvoke(prompt_text)
            refined = self._clean_refined_query(response.content)
            if refined:
                return refined
        except Exception as error:
            logger.warning(
                "LLM_FAIL stage=refine_query provider=%s reason=%s",
                self._primary_provider,
                _classify_llm_error(error),
            )

        try:
            prompt_text = QUERY_REFINEMENT_PROMPT.format(
                query=query,
                context_hint=context_hint or "-",
            )
            response = await self._fallback.ainvoke(prompt_text)
            refined = self._clean_refined_query(response.content)
            if refined:
                return refined
        except Exception as error:
            logger.warning(
                "LLM_FAIL stage=refine_query fallback_provider=%s reason=%s",
                self._fallback_provider,
                _classify_llm_error(error),
            )

        return ""

    async def rewrite_followup_query(
        self,
        query: str,
        conversation_history: str = "",
    ) -> str:
        """Rewrite follow-up pendek menjadi query mandiri yang lebih stabil."""
        if not query.strip():
            return ""
        if not conversation_history.strip():
            return self._clean_refined_query(query)

        try:
            prompt_text = FOLLOWUP_REWRITE_PROMPT.format(
                query=query,
                conversation_history=conversation_history[:1500],
            )
            response = await self._primary.ainvoke(prompt_text)
            rewritten = self._clean_refined_query(response.content)
            if rewritten:
                return rewritten
        except Exception as error:
            logger.warning(
                "LLM_FAIL stage=rewrite_followup provider=%s reason=%s",
                self._primary_provider,
                _classify_llm_error(error),
            )

        try:
            prompt_text = FOLLOWUP_REWRITE_PROMPT.format(
                query=query,
                conversation_history=conversation_history[:1500],
            )
            response = await self._fallback.ainvoke(prompt_text)
            rewritten = self._clean_refined_query(response.content)
            if rewritten:
                return rewritten
        except Exception as error:
            logger.warning(
                "LLM_FAIL stage=rewrite_followup fallback_provider=%s reason=%s",
                self._fallback_provider,
                _classify_llm_error(error),
            )

        return self._clean_refined_query(query)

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
                answer_mode=answer_mode,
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
