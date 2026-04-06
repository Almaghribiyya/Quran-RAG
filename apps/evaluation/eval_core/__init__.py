# WHY: File ini menjaga surface API paket tetap kecil dan stabil.
# WARNING: Jangan tambahkan logika bisnis di __init__ agar import side-effect aman.
# Ref: apps/evaluation/eval_core/pipeline.py

# =========================
# Public Package Interface
# =========================

from .pipeline import main

__all__ = ["main"]
