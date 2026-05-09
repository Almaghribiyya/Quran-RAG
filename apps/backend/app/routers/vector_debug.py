"""
Why: Endpoint ini disediakan sebagai utilitas observasi teknis untuk melihat representasi
vektor retrieval dari Qdrant secara aman.
Kegunaan & Manfaat: Membantu verifikasi dimensi embedding (mis. 768) serta inspeksi kandidat
point retrieval pada riset, debugging, dan pembuktian artefak akademik.
"""

from fastapi import APIRouter, Depends, HTTPException

from app.dependencies import get_embedding_service
from app.middleware.firebase_auth import verify_firebase_token
from app.models.schemas import VectorInspectRequest, VectorInspectResponse
from app.services.embedding_service import EmbeddingService

router = APIRouter(prefix="/api/vector", tags=["Vector Inspection"])


@router.post(
    "/inspect",
    response_model=VectorInspectResponse,
    summary="Inspeksi representasi vektor Qdrant",
    description=(
        "Mengembalikan kandidat point retrieval terdekat beserta informasi dimensi vektor. "
        "Gunakan `include_full_vector=true` bila perlu melihat seluruh nilai vektor."
    ),
)
async def inspect_vector(
    payload: VectorInspectRequest,
    _user: dict = Depends(verify_firebase_token),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
):
    """
    Endpoint inspeksi vektor retrieval.
    Tujuan: Menyediakan bukti terstruktur dimensi vektor dan metadata point tanpa mengubah pipeline jawaban utama.
    """
    inspected = await embedding_service.inspect_vector_sample(
        query=payload.pertanyaan,
        top_k=payload.top_k,
        vector_preview_size=payload.vector_preview_size,
        include_full_vector=payload.include_full_vector,
    )
    if inspected is None:
        raise HTTPException(
            status_code=404,
            detail="Tidak ada kandidat point dari Qdrant untuk query tersebut.",
        )

    return VectorInspectResponse(
        pertanyaan=payload.pertanyaan,
        score=inspected["score"],
        point_id=inspected["point_id"],
        vector_dimension=inspected["vector_dimension"],
        vector_preview=inspected["vector_preview"],
        vector_full=inspected["vector_full"],
        metadata=inspected["metadata"],
    )
