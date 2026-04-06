#!/usr/bin/env python3
"""
Entrypoint evaluasi sistem Tanya Jawab Al-Qur'an (RAG).

Logika utama dipisah ke modul `apps/evaluation/eval_core/*`
agar file tetap modular dan mudah dirawat.
"""

from eval_core.pipeline import main


if __name__ == "__main__":
    main()
