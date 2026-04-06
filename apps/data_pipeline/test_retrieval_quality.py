# WHY: Script ini menjadi quality gate retrieval pasca-ingestion untuk memastikan
# query surah spesifik, tematik, dan non-domain tetap sesuai ekspektasi.
# WARNING: Jangan ubah urutan evaluasi PASS/FAIL atau kriteria skor tanpa
# sinkronisasi target acceptance di dokumen utama.
# Ref: apps/data_pipeline/retrieval_quality_config.py

# =======
# Imports
# =======

import time

from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient, models

from retrieval_quality_config import (
    COLLECTION_NAME,
    MODEL_NAME,
    QDRANT_URL,
    REJECTION_THRESHOLD,
    TEST_CASES,
    TOP_K,
    NON_QURAN_KEYWORDS,
)
from retrieval_quality_utils import (
    detect_surah_from_query,
    is_expected_surah_found,
    is_out_of_domain_query,
    print_top_results,
)


# ==========
# Entrypoint
# ==========


def main() -> None:
    # WHY: Header run dibutuhkan untuk audit cepat parameter saat script dijalankan.
    print("=" * 72)
    print("RETRIEVAL QUALITY TEST — QURAN RAG")
    print(f"Qdrant: {QDRANT_URL} | Collection: {COLLECTION_NAME} | Top-K: {TOP_K}")
    print("=" * 72)

    client = QdrantClient(url=QDRANT_URL, timeout=60)

    if not client.collection_exists(COLLECTION_NAME):
        print(f"✗ Collection '{COLLECTION_NAME}' tidak ditemukan.")
        return

    collection_info = client.get_collection(COLLECTION_NAME)
    points_count = collection_info.points_count or 0
    if points_count == 0:
        print(f"✗ Collection '{COLLECTION_NAME}' kosong.")
        return

    print(f"✓ Collection ditemukan dengan {points_count} vektor.\n")

    embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    passed = 0
    started = time.time()

    for test_case in TEST_CASES:
        # WHY: Deteksi surah dipakai untuk mengaktifkan metadata filter ketika
        # query bersifat named-entity (surah tertentu).
        detected_surah = detect_surah_from_query(test_case.query)
        query_filter = None
        if detected_surah:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="metadata.nama_surah",
                        match=models.MatchValue(value=detected_surah),
                    )
                ]
            )

        query_vector = embeddings.embed_query(f"query: {test_case.query}")
        raw_results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=query_filter,
            limit=TOP_K,
            with_payload=True,
        )

        parsed_results = []
        for row in raw_results.points:
            metadata = (row.payload or {}).get("metadata", {})
            parsed_results.append(
                {
                    "score": float(row.score),
                    "surah": metadata.get("nama_surah", ""),
                    "ayat": metadata.get("ayat", ""),
                }
            )

        top_score = parsed_results[0]["score"] if parsed_results else 0.0
        top_surah = parsed_results[0]["surah"] if parsed_results else "-"

        print(f"[{test_case.test_id}] {test_case.query}")
        if detected_surah:
            print(f"  ℹ Filter surah aktif: {detected_surah}")
        else:
            print("  ℹ Filter surah: tidak aktif (query tematik)")

        if test_case.should_reject:
            # WHY: Rejection lulus jika salah satu guardrail terpenuhi:
            # heuristik non-domain atau skor retrieval di bawah threshold.
            out_of_domain = is_out_of_domain_query(test_case.query)
            if top_score < REJECTION_THRESHOLD or out_of_domain:
                reason = (
                    f"heuristik non-domain ({sorted(set(test_case.query.lower().split()) & NON_QURAN_KEYWORDS)})"
                    if out_of_domain
                    else f"top score {top_score:.4f} < {REJECTION_THRESHOLD:.2f}"
                )
                print(f"  ✓ PASS — ditolak benar ({reason})")
                passed += 1
            else:
                print(
                    f"  ✗ FAIL — seharusnya ditolak tapi top score "
                    f"{top_score:.4f} (top surah: {top_surah})"
                )
                print_top_results(parsed_results)
            print()
            continue

        if not parsed_results:
            print("  ✗ FAIL — tidak ada hasil retrieval")
            print()
            continue

        if test_case.expected_any_surah:
            # WHY: Untuk query implisit, cukup salah satu kandidat surah relevan muncul.
            found_any = any(
                is_expected_surah_found(parsed_results, candidate)
                for candidate in test_case.expected_any_surah
            )
            if found_any:
                print(
                    "  ✓ PASS — salah satu expected surah muncul di top-"
                    f"{TOP_K}: {', '.join(test_case.expected_any_surah)}"
                )
                passed += 1
            else:
                print(
                    "  ✗ FAIL — tidak ada expected surah di top-"
                    f"{TOP_K}: {', '.join(test_case.expected_any_surah)}"
                )
                print_top_results(parsed_results)
        elif test_case.expected_surah:
            found = is_expected_surah_found(parsed_results, test_case.expected_surah)
            if found:
                print(
                    f"  ✓ PASS — expected surah '{test_case.expected_surah}' "
                    f"muncul di top-{TOP_K}"
                )
                passed += 1
            else:
                print(
                    f"  ✗ FAIL — expected surah '{test_case.expected_surah}' "
                    f"tidak muncul di top-{TOP_K}"
                )
                print_top_results(parsed_results)
        else:
            if top_score >= REJECTION_THRESHOLD:
                print(f"  ✓ PASS — query tematik ter-retrieve (top score {top_score:.4f})")
                passed += 1
            else:
                print(f"  ✗ FAIL — query tematik terlalu rendah (top score {top_score:.4f})")
                print_top_results(parsed_results)

        print()

    duration = time.time() - started
    total = len(TEST_CASES)
    print("=" * 72)
    print(f"RINGKASAN: {passed}/{total} test lulus")
    print(f"Durasi: {duration:.1f} detik")
    print("=" * 72)


if __name__ == "__main__":
    main()
