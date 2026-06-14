"""
Why: File ini mengadaptasi dan melokalisasi metrik evaluasi framework RAGAS agar kompatibel dengan karakteristik dataset Al-Qur'an berbahasa Indonesia.
Kegunaan & Manfaat: Menyediakan instansiasi tiga metrik inti (Faithfulness, Answer Relevancy, Context Precision) dengan prompt terjemahan lokal yang diperketat (JSON guardrails) untuk mencegah kegagalan parsing serta memfasilitasi abstraksi wrapper LLM lintas provider (OpenAI, Groq, Gemini).

Referensi & Dependensi:
- RAGAS Custom Prompt Localization: https://docs.ragas.io/en/latest/
- LangChain LLM Interoperability Wrappers
"""

import logging
import os
import warnings
from copy import deepcopy
from pathlib import Path
from functools import lru_cache

# Meredam peringatan depresiasi import dari modul internal RAGAS demi menjaga kebersihan log evaluasi
with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r"Importing .* from 'ragas\.metrics' is deprecated.*",
        category=DeprecationWarning,
    )
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_precision,
    )
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

try:
    from langchain_groq import ChatGroq
except Exception:
    ChatGroq = None

try:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Importing .* from 'ragas\.metrics' is deprecated.*",
            category=DeprecationWarning,
        )
        from ragas.metrics import FaithfulnesswithHHEM
except Exception:
    FaithfulnesswithHHEM = None

from eval_core.constants import eval_settings

logger = logging.getLogger(__name__)
HF_CACHE_DIR = Path(__file__).resolve().parents[1] / ".hf_cache"

# Kontrak data konstan penanda metrik aktif untuk skenario pengujian high-stakes QA
ACTIVE_RAGAS_METRICS = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
)

# Instruksi pengaman (guardrail) untuk memaksa model evaluator patuh pada skema JSON murni
_OUTPUT_PARSER_GUARDRAIL = (
    " Return only valid JSON that matches the expected schema. "
    "Do not add markdown fences, headings, explanations, or trailing text."
)
_INDONESIAN_LANGUAGE_TAG = "indonesian"


# KELOMPOK SUBSISTEM VALIDASI KONTRAK & UTALITAS PROMPT

def _resolve_metric_name(metric) -> str:
    """
    Mengekstrak pengenal tekstual nama metrik secara defensif dari berbagai versi pustaka RAGAS.
    Tujuan: Menghindari kegagalan atribut runtime jika struktur kelas metrik RAGAS mengalami perubahan struktural.
    """
    value = getattr(metric, "name", "")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return metric.__class__.__name__.strip().lower()


def ensure_active_metrics_contract(metrics) -> None:
    """
    Memvalidasi jumlah dan tipe susunan metrik yang terdaftar di dalam pipeline pengujian.
    Tujuan: Menjamin integritas hasil evaluasi agar tepat memuat 3 metrik inti tanpa ada metrik ilegal yang menyusup.
    """
    observed = tuple(_resolve_metric_name(metric) for metric in metrics)
    if observed == ACTIVE_RAGAS_METRICS:
        return

    observed_set = set(observed)
    expected_set = set(ACTIVE_RAGAS_METRICS)
    if observed_set == expected_set and len(observed) == len(ACTIVE_RAGAS_METRICS):
        return

    raise RuntimeError(
        "Kontrak metrik evaluasi tidak valid. "
        f"Expected={ACTIVE_RAGAS_METRICS}; Observed={observed}"
    )


def _append_prompt_guardrail(prompt, extra_instruction: str) -> None:
    """Menginjeksi teks instruksi tambahan ke bagian akhir konfigurasi prompt target secara idempoten."""
    instruction = str(getattr(prompt, "instruction", "") or "").strip()
    suffix = (extra_instruction or "").strip()
    if not instruction or not suffix or suffix in instruction:
        return
    prompt.instruction = f"{instruction} {suffix}".strip()


def _clone_examples(examples):
    """Membuat salinan mendalam (deep copy) daftar data contoh few-shot prompt."""
    return deepcopy(list(examples))


# KELOMPOK LOKALISASI PROMPT METRIK (BAHASA INDONESIA ORIENTED)

def _localize_faithfulness_statement_prompt(prompt) -> None:
    """
    Melokalisasi instruksi dan contoh few-shot dari generator klaim atomik metrik Faithfulness.
    Tujuan: Mengarahkan model agar menguraikan jawaban teks Al-Qur'an menjadi unit klaim mandiri berbasis Bahasa Indonesia formal.
    """
    input_type = prompt.examples[0][0].__class__
    output_type = prompt.examples[0][1].__class__
    prompt.language = _INDONESIAN_LANGUAGE_TAG
    prompt.instruction = (
        "Diberikan pertanyaan dan jawaban, uraikan jawaban menjadi klaim-klaim "
        "atomik yang sepenuhnya dapat dipahami. Hindari kata ganti yang ambigu. "
        "Gunakan Bahasa Indonesia yang ringkas dan kembalikan JSON yang valid."
    )
    prompt.examples = [
        (
            input_type(
                question="Apa hukum riba menurut Al-Qur'an?",
                answer=(
                    "Riba diharamkan dalam Al-Qur'an. Ayat ini menegaskan bahwa "
                    "Allah menghalalkan jual beli dan mengharamkan riba."
                ),
            ),
            output_type(
                statements=[
                    "Riba diharamkan dalam Al-Qur'an.",
                    "Allah menghalalkan jual beli.",
                    "Allah mengharamkan riba.",
                ]
            ),
        )
    ]


def _localize_faithfulness_nli_prompt(prompt) -> None:
    """
    Melokalisasi instruksi inferensi logika alami (NLI) pada layer pengecekan fakta metrik Faithfulness.
    Tujuan: Menyelaraskan proses pembuktian premis kebenaran klaim terhadap teks konteks rujukan (mushaf/tafsir).
    """
    input_type = prompt.examples[0][0].__class__
    example_output = prompt.examples[0][1]
    output_type = example_output.__class__
    answer_type = example_output.statements[0].__class__
    prompt.language = _INDONESIAN_LANGUAGE_TAG
    prompt.instruction = (
        "Tugas Anda adalah menilai apakah setiap pernyataan benar-benar dapat "
        "disimpulkan langsung dari konteks yang diberikan. Berikan `verdict` 1 "
        "jika didukung konteks dan 0 jika tidak didukung. Gunakan alasan singkat "
        "dalam Bahasa Indonesia dan kembalikan JSON yang valid."
    )
    prompt.examples = [
        (
            input_type(
                context=(
                    "Surah Al-Baqarah ayat 275 menjelaskan bahwa Allah telah "
                    "menghalalkan jual beli dan mengharamkan riba."
                ),
                statements=[
                    "Allah mengharamkan riba.",
                    "Allah menghalalkan jual beli.",
                    "Riba dibolehkan jika dilakukan sedikit.",
                ],
            ),
            output_type(
                statements=[
                    answer_type(
                        statement="Allah mengharamkan riba.",
                        reason="Pernyataan ini disebutkan secara eksplisit di dalam konteks.",
                        verdict=1,
                    ),
                    answer_type(
                        statement="Allah menghalalkan jual beli.",
                        reason="Konteks menyatakan secara jelas bahwa jual beli dihalalkan.",
                        verdict=1,
                    ),
                    answer_type(
                        statement="Riba dibolehkan jika dilakukan sedikit.",
                        reason="Konteks tidak memuat pengecualian semacam itu, jadi klaim ini tidak didukung.",
                        verdict=0,
                    ),
                ]
            ),
        )
    ]


def _localize_answer_relevancy_prompt(prompt) -> None:
    """
    Melokalisasi prompt pembuat pertanyaan balik (reverse question generator) untuk uji Answer Relevancy.
    Tujuan: Menilai ketajaman fokus jawaban model; jawaban yang samar atau mengelak dipaksa memicu flag `noncommittal=1`.
    """
    input_type = prompt.examples[0][0].__class__
    output_type = prompt.examples[0][1].__class__
    prompt.language = _INDONESIAN_LANGUAGE_TAG
    prompt.instruction = (
        "Berdasarkan jawaban yang diberikan, buat satu pertanyaan yang paling "
        "mungkin menghasilkan jawaban tersebut. Tandai `noncommittal=1` bila "
        "jawaban mengelak, samar, atau tidak tegas, dan `0` bila jawaban tegas. "
        "Gunakan Bahasa Indonesia dan keluarkan JSON yang valid."
    )
    prompt.examples = [
        (
            input_type(
                response="Surah Al-Ikhlas menegaskan keesaan Allah dan menolak penyekutuan terhadap-Nya."
            ),
            output_type(
                question="Apa kandungan utama Surah Al-Ikhlas?",
                noncommittal=0,
            ),
        ),
        (
            input_type(
                response="Saya belum menemukan rujukan yang cukup untuk menjelaskan pertanyaan itu secara spesifik."
            ),
            output_type(
                question="Apa penjelasan spesifik untuk pertanyaan tersebut?",
                noncommittal=1,
            ),
        ),
    ]


def _localize_context_precision_prompt(prompt) -> None:
    """
    Melokalisasi instrumen penilai tingkat relevansi urutan data hasil retrieval (Context Precision).
    Tujuan: Menguji kegunaan substantif dari bongkahan teks chunk Al-Qur'an/tafsir yang terambil oleh mesin dense search.
    """
    input_type = prompt.examples[0][0].__class__
    output_type = prompt.examples[0][1].__class__
    prompt.language = _INDONESIAN_LANGUAGE_TAG
    prompt.instruction = (
        "Diberikan pertanyaan, jawaban, dan satu konteks, nilai apakah konteks "
        "tersebut benar-benar berguna dalam menghasilkan jawaban. Berikan "
        "`verdict` 1 jika berguna dan 0 jika tidak. Gunakan alasan singkat dalam "
        "Bahasa Indonesia dan kembalikan JSON yang valid."
    )
    prompt.examples = [
        (
            input_type(
                question="Apa hukum riba menurut Al-Qur'an?",
                context=(
                    "Surah Al-Baqarah ayat 275 menyatakan bahwa Allah menghalalkan "
                    "jual beli dan mengharamkan riba."
                ),
                answer="Menurut rujukan yang tersedia, riba diharamkan dan jual beli dihalalkan.",
            ),
            output_type(
                reason="Konteks memuat langsung informasi yang dipakai untuk menyusun jawaban.",
                verdict=1,
            ),
        ),
        (
            input_type(
                question="Apa hukum riba menurut Al-Qur'an?",
                context="Surah Al-Ikhlas menegaskan keesaan Allah.",
                answer="Menurut rujukan yang tersedia, riba diharamkan dan jual beli dihalalkan.",
            ),
            output_type(
                reason="Konteks tidak membahas riba sehingga tidak berguna untuk menjawab pertanyaan ini.",
                verdict=0,
            ),
        ),
    ]


# KELOMPOK FUNGSI ORKESTRASI & PENGERASAN STRUKTUR (HARDENING INITIALIZERS)

def localize_metric_prompts_to_indonesian(metrics) -> None:
    """Mengarahkan seluruh sub-komponen prompt metrik aktif menuju layer pelokalan Bahasa Indonesia."""
    for metric in metrics:
        metric_name = _resolve_metric_name(metric)
        if metric_name == "faithfulness":
            _localize_faithfulness_statement_prompt(metric.statement_generator_prompt)
            _localize_faithfulness_nli_prompt(metric.nli_statements_prompt)
        elif metric_name == "answer_relevancy":
            _localize_answer_relevancy_prompt(metric.question_generation)
        elif metric_name == "context_precision":
            _localize_context_precision_prompt(metric.context_precision_prompt)


def build_faithfulness_metric(llm):
    """
    Menginstansiasi komponen pengukur loyalitas data fakta (Faithfulness).
    Tujuan: Melakukan fallback penggunaan kelas `FaithfulnesswithHHEM` berbasis model lokal (NLI scorer) jika diaktifkan di berkas konfigurasi .env.
    """
    use_hhem = bool(eval_settings.eval_faithfulness_use_hhem)
    if use_hhem and FaithfulnesswithHHEM is not None:
        metric = FaithfulnesswithHHEM(
            llm=llm,
            device=str(eval_settings.eval_hhem_device or "cpu"),
            batch_size=max(1, int(eval_settings.eval_hhem_batch_size)),
            max_retries=max(1, int(eval_settings.ragas_max_retries)),
        )
        metric.name = "faithfulness"
        return metric
    faithfulness.llm = llm
    return faithfulness


def harden_metric_prompts(metrics=None) -> None:
    """
    Menginjeksi aturan restriksi format keluaran JSON-only ke seluruh prompt metrik.
    Tujuan: Memitigasi kecenderungan model tertentu (seperti keluarga Gemini/Llama) yang terkadang menyertakan backticks markdown (```json) yang memicu eror parser internal RAGAS.
    """
    metrics = list(metrics or [])
    if not metrics:
        metrics = [
            metric for metric in (faithfulness, answer_relevancy, context_precision)
            if metric is not None
        ]
    for metric in metrics:
        metric_name = _resolve_metric_name(metric)
        if metric_name == "faithfulness":
            _append_prompt_guardrail(
                metric.statement_generator_prompt,
                (
                    _OUTPUT_PARSER_GUARDRAIL
                    + " Return a single JSON object with key `statements` whose value is "
                    "an array of plain strings."
                ),
            )
            _append_prompt_guardrail(
                metric.nli_statements_prompt,
                (
                    _OUTPUT_PARSER_GUARDRAIL
                    + " Return a single JSON object with key `statements`; every item must "
                    "contain `statement`, `reason`, and integer `verdict`."
                ),
            )
        elif metric_name == "answer_relevancy":
            _append_prompt_guardrail(
                metric.question_generation,
                (
                    _OUTPUT_PARSER_GUARDRAIL
                    + " Return a single JSON object with keys `question` and integer "
                    "`noncommittal`."
                ),
            )
        elif metric_name == "context_precision":
            _append_prompt_guardrail(
                metric.context_precision_prompt,
                (
                    _OUTPUT_PARSER_GUARDRAIL
                    + " Return a single JSON object with keys `reason` and integer "
                    "`verdict`."
                ),
            )


# KELOMPOK INSTANSIASI CLIENT MODEL (LLM & EMBEDDINGS LAYER)

@lru_cache(maxsize=1)
def get_evaluator_llm():
    """
    Membangun koneksi tunggal (Singleton via cached loop) ke API provider LLM Evaluator pilihan.
    Tujuan: Menyediakan gerbang interaksi inferensi otomatis ke OpenAI, Groq, atau Gemini dengan parameter suhu 0.0 demi konsistensi deterministik nilai evaluasi.
    """
    provider = (eval_settings.llm_provider or "openai").strip().lower()

    if provider == "openai":
        openai_key = (
            (eval_settings.openai_api_key or "").strip()
        )
        if not openai_key:
            raise RuntimeError(
                "OPENAI_API_KEY belum tersedia di .env."
            )
        llm = ChatOpenAI(
            model=eval_settings.llm_primary_model,
            api_key=openai_key,
            temperature=0.0,
            max_tokens=int(eval_settings.eval_llm_max_tokens),
            max_retries=int(eval_settings.eval_llm_client_max_retries),
        )
        return LangchainLLMWrapper(llm)

    if provider == "groq":
        if ChatGroq is None:
            raise RuntimeError(
                "langchain-groq belum terpasang. Install dependency evaluasi terlebih dahulu."
            )
        groq_key = (
            (eval_settings.groq_api_key or "").strip()
        )
        if not groq_key:
            raise RuntimeError(
                "GROQ_API_KEY belum tersedia di .env."
            )
        llm = ChatGroq(
            model=eval_settings.llm_primary_model,
            api_key=groq_key,
            temperature=0.0,
            max_tokens=int(eval_settings.eval_llm_max_tokens),
            max_retries=int(eval_settings.eval_llm_client_max_retries),
        )
        return LangchainLLMWrapper(llm)

    if provider == "gemini":
        gemini_key = (
            (eval_settings.gemini_api_key or "").strip()
        )
        if not gemini_key:
            raise RuntimeError(
                "GEMINI_API_KEY belum tersedia di .env."
            )
        llm = ChatGoogleGenerativeAI(
            model=eval_settings.llm_primary_model,
            google_api_key=gemini_key,
            temperature=0.0,
            max_output_tokens=int(eval_settings.eval_llm_max_tokens),
            max_retries=int(eval_settings.eval_llm_client_max_retries),
        )
        return LangchainLLMWrapper(llm)

    raise RuntimeError(
        f"Provider evaluator tidak didukung: {provider}. Gunakan 'openai', 'groq', atau 'gemini'."
    )


def _configure_hf_cache_runtime() -> None:
    """
    Menata variabel lingkungan subsistem HuggingFace Hub secara dinamis sebelum melakukan pengunduhan weights.
    Tujuan: Menghilangkan dependensi proxy internal jaringan universitas/kantor, membatasi isolasi penyimpanan direktori lokal cache, serta mengaktifkan modus offline jika snapshot model sudah lengkap terunduh.
    """
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if bool(eval_settings.eval_clear_proxy_for_model_downloads):
        for key in (
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
        ):
            os.environ[key] = ""
        os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1,::1")
        
    os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_CACHE_DIR))
    
    if eval_settings.eval_hf_offline_if_cached:
        snapshot_dir = HF_CACHE_DIR / "models--intfloat--multilingual-e5-base" / "snapshots"
        if snapshot_dir.exists():
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


@lru_cache(maxsize=1)
def get_evaluator_embeddings():
    """
    Memuat arsitektur model representasi vektor E5 Multilingual lokal ke dalam CPU.
    Tujuan: Menyediakan kalkulasi kedekatan jarak kosinus (Cosine Distance) kalimat jawaban terhadap pertanyaan pada penghitungan relevansi.
    """
    _configure_hf_cache_runtime()
    embeddings = HuggingFaceEmbeddings(
        model_name=eval_settings.eval_embedding_model,
        cache_folder=str(HF_CACHE_DIR),
        model_kwargs={'device': 'cpu'},
    )
    return LangchainEmbeddingsWrapper(embeddings)


@lru_cache(maxsize=1)
def init_metrics():
    """
    Pipeline orkestrator yang merakit, melokalisasi, memperketat, dan memvalidasi seluruh metrik operasional RAGAS.
    Tujuan: Berfungsi sebagai gerbang inisialisasi eksternal (bootstrapping layer) bagi runner utama untuk memperoleh daftar objek metrik yang siap pakai.
    """
    llm = get_evaluator_llm()
    embeddings = get_evaluator_embeddings()

    # 1. Konstruksi metrik pembuktian basis kebenaran fakta konteks (Faithfulness)
    active_faithfulness = build_faithfulness_metric(llm)

    # 2. Konstruksi metrik kedekatan semantik jawaban model (Answer Relevancy)
    active_answer_relevancy = deepcopy(answer_relevancy)
    active_answer_relevancy.llm = llm
    active_answer_relevancy.embeddings = embeddings
    # Groq tidak menyokong parameter sampling bercabang (n > 1) sehingga diatur ke modus strict 1
    active_answer_relevancy.strictness = 1

    # 3. Konstruksi metrik evaluasi keakuratan pemosisian urutan dokumen rujukan (Context Precision)
    active_context_precision = deepcopy(context_precision)
    active_context_precision.llm = llm
    if hasattr(active_context_precision, "strictness"):
        active_context_precision.strictness = 1

    metrics = [
        active_faithfulness,
        active_answer_relevancy,
        active_context_precision,
    ]
    
    # Menjalankan rantai penguatan instruksi bahasa lokal dan asersi kesesuaian kontrak skema sebelum dilempar ke pool eksekutor
    localize_metric_prompts_to_indonesian(metrics)
    harden_metric_prompts(metrics)
    ensure_active_metrics_contract(metrics)
    return metrics