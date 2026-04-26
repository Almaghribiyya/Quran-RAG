import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]
EVAL_DIR = ROOT_DIR / "apps" / "evaluation"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from eval_core.live_eval_utils import build_contexts_from_references


def test_build_contexts_from_references_includes_juz_and_halaman_when_available():
    contexts = build_contexts_from_references(
        [
            {
                "surah": "Al-Baqarah",
                "ayat": 275,
                "juz": 3,
                "halaman": 47,
                "terjemahan": "Allah menghalalkan jual beli dan mengharamkan riba.",
                "tafsir_wajiz": "Larangan riba ditegaskan.",
                "tafsir_tahlili": "Penjelasan rinci tentang riba.",
            }
        ],
        terjemahan_chars=120,
        tafsir_wajiz_chars=120,
        tafsir_tahlili_chars=120,
    )

    assert len(contexts) == 1
    assert "Juz 3" in contexts[0]
    assert "Halaman 47" in contexts[0]
