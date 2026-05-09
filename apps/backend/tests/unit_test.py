import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from unit_suite_rag_core import *  # noqa: F401,F403
from unit_suite_rag_generation import *  # noqa: F401,F403
from unit_suite_rag_references import *  # noqa: F401,F403
from unit_suite_schema_and_auth import *  # noqa: F401,F403
