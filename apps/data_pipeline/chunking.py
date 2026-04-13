# WHY: Pipeline ini fokus pada indexing yang dapat di-resume, sehingga
# kegagalan di tengah proses tidak mengulang seluruh embedding dari nol.
# Ref: docs/commenting-guidelines.md (jelaskan alasan operasional, bukan WHAT).

import json
import os
import sys
import time
import argparse

from qdrant_client import QdrantClient, models
from qdrant_client.models import (
    Distance,
    VectorParams,
    SparseVectorParams,
    PointStruct,
    HnswConfigDiff,
    OptimizersConfigDiff,
)
from langchain_huggingface import HuggingFaceEmbeddings
from fastembed import SparseTextEmbedding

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
SPARSE_MODEL_NAME = settings.SPARSE_MODEL


# WHY: Progress file menjaga idempotensi parsial saat batch upload terhenti.

def load_progress() -> int:
    """Baca checkpoint jumlah dokumen yang sudah sukses di-upsert."""
    if os.path.exists(PROGRESS_PATH):
        with open(PROGRESS_PATH, "r") as f:
            return json.load(f).get("uploaded_count", 0)
    return 0


def save_progress(count: int):
    """Simpan checkpoint setelah satu batch selesai penuh."""
    with open(PROGRESS_PATH, "w") as f:
        json.dump({"uploaded_count": count}, f)


def clear_progress():
    """Hapus checkpoint ketika indexing selesai agar run berikutnya bersih."""
    if os.path.exists(PROGRESS_PATH):
        os.remove(PROGRESS_PATH)


# WHY: Collection dibuat eksplisit untuk memastikan config HNSW konsisten.

def _create_collection(client: QdrantClient):
    """Buat collection dengan konfigurasi HNSW & Sparse Vectors."""
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        sparse_vectors_config={
            "sparse_keywords": SparseVectorParams()
        },
        hnsw_config=HnswConfigDiff(
            m=32, ef_construct=200, full_scan_threshold=10000,
        ),
        optimizers_config=OptimizersConfigDiff(indexing_threshold=20000),
    )


def _upload_batches(client, dense_embeddings, sparse_embeddings, documents, uploaded_count):
    """Embed lalu upsert dokumen ke Qdrant secara bertahap per batch."""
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
            # Sparse vectors (keywords via SPLADE)
            sparse_vectors_iter = sparse_embeddings.embed(texts)
            sparse_vectors = list(sparse_vectors_iter)
            dt = time.time() - t0

            points = []
            for i, d in enumerate(batch):
                # Format sparse vector untuk Qdrant
                sparse_vector_data = sparse_vectors[i]
                
                points.append(
                    PointStruct(
                        id=d["point_id"],
                        vector={
                            "": dense_vectors[i],
                            "sparse_keywords": models.SparseVector(
                                indices=sparse_vector_data.indices.tolist(),
                                values=sparse_vector_data.values.tolist()
                            )
                        },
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
    if not os.path.exists(DATASET_PATH):
        print(f"Error: {DATASET_PATH} tidak ditemukan. "
              "Jalankan ingestion.py terlebih dahulu.")
        sys.exit(1)

    print("=" * 60)
    print("CHUNKING PIPELINE v2 — Hybrid Search (Dense + Sparse)")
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

    print("\n3. Inisialisasi model embedding (Dense + Sparse)...")
    dense_embeddings = HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    sparse_embeddings = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)
    print(f"   Dense : {MODEL_NAME}")
    print(f"   Sparse: {SPARSE_MODEL_NAME}")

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
        print("   Collection dibuat ulang dengan HNSW & Sparse config.")
    elif uploaded == 0:
        print("   Belum ada progress: membuat collection baru...")
        if client.collection_exists(COLLECTION_NAME):
            client.delete_collection(COLLECTION_NAME)
        _create_collection(client)
        print("   Collection dibuat dengan HNSW & Sparse config.")
    elif not client.collection_exists(COLLECTION_NAME):
        # WARNING: Progress file ada tetapi collection hilang (inconsistent state).
        # Solusi aman: reset progres dan mulai indexing dari awal.
        print("   Collection hilang. Mulai ulang dari awal...")
        uploaded = 0
        save_progress(0)
        _create_collection(client)

    _upload_batches(client, dense_embeddings, sparse_embeddings, documents, uploaded)
    clear_progress()

    info = client.get_collection(COLLECTION_NAME)
    print(f"\n{'='*60}")
    print(f"SELESAI! Total vektor: {info.points_count}")
    print(f"  Hybrid Search Active: Dense + Sparse (SPLADE)")
    print(f"  HNSW: m=32, ef_construct=200")
    print(f"  Strategi index: 1 dokumen per ayat (tanpa chunking tafsir)")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Bangun ulang index Qdrant dari dataset Quran hybrid "
            "dengan strategi Hybrid Search (Dense + Sparse)."
        )
    )
    parser.add_argument(
        "--force-recreate",
        action="store_true",
        help="Hapus collection Qdrant yang ada dan mulai indexing dari nol.",
    )
    args = parser.parse_args()
    main(force_recreate=args.force_recreate)
