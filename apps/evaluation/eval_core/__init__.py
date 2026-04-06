"""Public entrypoints untuk paket eval_core.

Aturan komentar file ini:
- Tetap minimal; hanya expose API paket yang stabil.
- Hindari logika bisnis di `__init__`.
"""

from .pipeline import main

__all__ = ["main"]
