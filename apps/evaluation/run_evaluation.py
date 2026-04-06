#!/usr/bin/env python3

# WHY: File ini hanya menjadi launcher tipis agar command evaluasi tetap stabil
# meski implementasi internal dipecah pada modul eval_core.
# WARNING: Hindari menaruh logika evaluasi di file ini; simpan di eval_core.
# Ref: apps/evaluation/eval_core/pipeline.py

# =======
# Imports
# =======

from eval_core.pipeline import main


# ==========
# Entrypoint
# ==========
if __name__ == "__main__":
    main()
