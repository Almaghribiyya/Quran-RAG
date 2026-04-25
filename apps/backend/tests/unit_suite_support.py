import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import Settings
from app.services.rag_service import RAGService


class DummyEmbedding:
    async def retrieve(self, *args, **kwargs):
        return []


class DummyLLM:
    async def rewrite_followup_query(self, *args, **kwargs):
        return ""

    async def refine_search_query(self, *args, **kwargs):
        return ""

    async def generate(self, *args, **kwargs):
        return "dummy"

    async def rewrite_answer_style(self, *args, **kwargs):
        return kwargs.get("core_answer", "dummy")

    async def stream(self, *args, **kwargs):
        if False:
            yield ""


class Chunk:
    def __init__(self, score: float) -> None:
        self.score = score
        self.nama_surah = "Al-Baqarah"
        self.surah = "Al-Baqarah"
        self.ayat = 275
        self.teks_arab = "..."
        self.terjemahan = "Allah menghalalkan jual beli dan mengharamkan riba."
        self.transliterasi = ""
        self.tafsir_wajiz = "Larangan riba ditegaskan."
        self.tafsir_tahlili = "Penjelasan panjang larangan riba."


def build_service() -> RAGService:
    settings = Settings()
    return RAGService(DummyEmbedding(), DummyLLM(), settings)
