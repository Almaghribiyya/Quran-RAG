"""
Why: File ini merupakan pipeline utama untuk melakukan tokenisasi (chunking) dan vector indexing terhadap dataset Quran. Pipeline dirancang untuk dapat di-resume (idempotent), sehingga kegagalan saat proses upsert tidak mengharuskan mengulang dari awal.
Kegunaan & Manfaat: Menyediakan data terstruktur dalam bentuk vektor (embeddings) untuk pencarian semantik (Semantic Search) di Qdrant, yang menjadi pondasi utama fitur Retrieval-Augmented Generation (RAG) di sistem.

Referensi & Dependensi:
- Qdrant Vector Database: https://qdrant.tech/documentation/
- Langchain HuggingFace Embeddings: https://python.langchain.com/docs/integrations/text_embedding/huggingfacehub/
- HuggingFace Models: https://huggingface.co/docs/transformers/index
- Konsep HNSW Indexing: https://qdrant.tech/articles/hnsw/
- Strategi Dense Vector Search: https://qdrant.tech/documentation/concepts/search/
"""

import json
import os
import sys
import time
import argparse

from qdrant_client import QdrantClient, models
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    HnswConfigDiff,
    OptimizersConfigDiff,
)
from langchain_huggingface import HuggingFaceEmbeddings

from document_builder import build_documents
from config import settings

# Konstanta runtime lokal diambil dari config terpusat.
DATASET_PATH = settings.DATASET_PATH
PROGRESS_PATH = settings.PROGRESS_PATH
QDRANT_URL = settings.QDRANT_URL
COLLECTION_NAME = settings.COLLECTION_NAME
BATCH_SIZE = settings.BATCH_SIZE
EMBEDDING_DIM = settings.EMBEDDING_DIM
MODEL_NAME = settings.EMBEDDING_MODEL


# WHY: Progress file menjaga idempotensi parsial saat batch upload terhenti.

def load_progress() -> int:
    """
    Membaca checkpoint progres indexing (jumlah dokumen yang berhasil di-upsert).
    Tujuan: Mencegah re-indexing dari nol jika terhenti di tengah batch, memberikan kemampuan resume.
    """
    if os.path.exists(PROGRESS_PATH):
        with open(PROGRESS_PATH, "r") as f:
            return json.load(f).get("uploaded_count", 0)
    return 0


def save_progress(count: int):
    """
    Menyimpan checkpoint jumlah dokumen ke file JSON setelah satu batch selesai penuh.
    Tujuan: Menyimpan state progres secara persisten ke disk agar fail-safe.
    """
    with open(PROGRESS_PATH, "w") as f:
        json.dump({"uploaded_count": count}, f)


def clear_progress():
    """
    Menghapus file checkpoint progress setelah seluruh dokumen selesai diproses.
    Tujuan: Memastikan proses berikutnya berjalan bersih dari awal tanpa membaca state kadaluwarsa.
    """
    if os.path.exists(PROGRESS_PATH):
        os.remove(PROGRESS_PATH)


# WHY: Collection dibuat eksplisit untuk memastikan config HNSW konsisten.

def _create_collection(client: QdrantClient):
    """
    Membuat collection dense-only di Qdrant beserta konfigurasi algoritma HNSW.
    Tujuan: Menyiapkan wadah penyimpanan vektor (storage) beserta optimasi indeks similarity-nya di Vector DB.
    """
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        hnsw_config=HnswConfigDiff(
            m=32, ef_construct=200, full_scan_threshold=10000,
        ),
        optimizers_config=OptimizersConfigDiff(indexing_threshold=20000),
    )


def _upload_batches(client, dense_embeddings, documents, uploaded_count):
    """
    Mengubah teks dokumen menjadi dense embeddings lalu melakukan upsert ke Qdrant secara batch.
    Tujuan: Memproses dan mengunggah data secara bertahap untuk mencegah Out-Of-Memory (OOM) dan time-out jaringan.
    """
    total_docs = len(documents)
    remaining = documents[uploaded_count:]
    total_batches = (len(remaining) + BATCH_SIZE - 1) // BATCH_SIZE

    print(f"\n5. Memulai vektorisasi & upload ({total_batches} batch "
          f"@ {BATCH_SIZE} dokumen)...\n")

    for batch_idx in range(total_batches):
        start = batch_idx * BATCH_SIZE
        end = min(start + BATCH_SIZE, len(remaining))
        batch = remaining[start:end]
        g_start, g_end = uploaded_count + start, uploaded_count + end

        first_m, last_m = batch[0]["metadata"], batch[-1]["metadata"]
        print(f"  Batch {batch_idx+1}/{total_batches} "
              f"[{g_start+1}–{g_end}/{total_docs}] "
              f"(Surah {first_m['nama_surah']}:{first_m['ayat']}"
              f" – {last_m['nama_surah']}:{last_m['ayat']})")

        try:
            texts = [d["page_content"] for d in batch]
            t0 = time.time()
            # Dense vectors (semantic)
            dense_vectors = dense_embeddings.embed_documents(texts)
            dt = time.time() - t0

            points = []
            for i, d in enumerate(batch):
                points.append(
                    PointStruct(
                        id=d["point_id"],
                        vector=dense_vectors[i],
                        payload={
                            "page_content": d["page_content"],
                            "metadata": d["metadata"]
                        },
                    )
                )

            client.upsert(collection_name=COLLECTION_NAME, points=points)
            save_progress(g_end)
            print(f"    ✓ {dt:.1f}s | {g_end}/{total_docs} "
                  f"({g_end*100//total_docs}%)")

        except KeyboardInterrupt:
            # WHY: Exit code 0 menandakan interupsi user yang disengaja.
            print(f"\n\nDihentikan pada batch {batch_idx+1}. "
                  f"Progress: {g_start}/{total_docs}.")
            sys.exit(0)

        except Exception as e:
            # WARNING: Error batch bisa berasal dari OOM, jaringan, atau timeout.
            # Progress terakhir tetap aman karena disimpan per batch sukses.
            print(f"\n    ✗ ERROR batch {batch_idx+1}: {e}")
            print(f"    Progress: {g_start}/{total_docs}. Jalankan ulang.")
            sys.exit(1)


# Pipeline utama: load dataset -> build docs -> embed -> upsert Qdrant.

def main(force_recreate: bool = False):
    """
    Fungsi utama pipeline: memuat dataset, memanggil document builder, inisiasi model embedding,
    dan melakukan upload bertahap (batch) ke Qdrant.
    Tujuan: Mengorkestrasi seluruh proses penyiapan data pengetahuan hingga siap disearching oleh RAG.
    """
    if not os.path.exists(DATASET_PATH):
        print(f"Error: {DATASET_PATH} tidak ditemukan. "
              "Jalankan ingestion.py terlebih dahulu.")
        sys.exit(1)

    print("=" * 60)
    print("CHUNKING PIPELINE v2 — Dense Search Only")
    print("=" * 60)

    print("\n1. Membaca dataset hybrid MSI Kemenag...")
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    print(f"   Total ayat mentah: {len(dataset)}")

    print("\n2. Data cleansing & build documents (tanpa chunking tafsir)...")
    documents = build_documents(dataset)
    if not documents:
        print("Error: 0 dokumen valid setelah cleansing.")
        sys.exit(1)

    uploaded = load_progress()
    total = len(documents)

    if uploaded >= total:
        print("\nSemua sudah di-upload. Selesai.")
        clear_progress()
        return

    if uploaded > 0:
        print(f"\n   Resume dari {uploaded}/{total}. Sisa: {total-uploaded}.")

    print("\n3. Inisialisasi model embedding (Dense only)...")
    dense_embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    print(f"   Dense : {MODEL_NAME}")

    print("\n4. Menghubungkan ke Qdrant...")
    client = QdrantClient(url=QDRANT_URL, timeout=120)

    # WHY: Recreate wajib saat strategi embedding/index berubah agar
    # koleksi lama tidak mencampur distribusi vektor berbeda.
    if force_recreate:
        print("   --force-recreate aktif: reset collection + progress...")
        if client.collection_exists(COLLECTION_NAME):
            client.delete_collection(COLLECTION_NAME)
        uploaded = 0
        save_progress(0)
        _create_collection(client)
        print("   Collection dibuat ulang dengan HNSW dense-only config.")
    elif uploaded == 0:
        print("   Belum ada progress: membuat collection baru...")
        if client.collection_exists(COLLECTION_NAME):
            client.delete_collection(COLLECTION_NAME)
        _create_collection(client)
        print("   Collection dibuat dengan HNSW dense-only config.")
    elif not client.collection_exists(COLLECTION_NAME):
        # WARNING: Progress file ada tetapi collection hilang (inconsistent state).
        # Solusi aman: reset progres dan mulai indexing dari awal.
        print("   Collection hilang. Mulai ulang dari awal...")
        uploaded = 0
        save_progress(0)
        _create_collection(client)

    _upload_batches(client, dense_embeddings, documents, uploaded)
    clear_progress()

    info = client.get_collection(COLLECTION_NAME)
    print(f"\n{'='*60}")
    print(f"SELESAI! Total vektor: {info.points_count}")
    print("  Dense Search Active: Cosine Similarity")
    print(f"  HNSW: m=32, ef_construct=200")
    print(f"  Strategi index: 1 dokumen per ayat (tanpa chunking tafsir)")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Bangun ulang index Qdrant dari dataset Quran hybrid "
            "dengan strategi Dense Search (Cosine Similarity)."
        )
    )
    parser.add_argument(
        "--force-recreate",
        action="store_true",
        help="Hapus collection Qdrant yang ada dan mulai indexing dari nol.",
    )
    args = parser.parse_args()
    main(force_recreate=args.force_recreate)
