# URL Referensi Proyek

Catatan: beberapa URL di bawah adalah default lokal, sementara URL ngrok bersifat contoh dan bisa berubah saat tunnel dibuat ulang.

## Backend

| URL | Kegunaan |
|---|---|
| http://localhost:8000 | Base URL backend lokal default |
| http://localhost:8000/health | Health/readiness check backend |
| http://localhost:8000/docs | Swagger UI FastAPI |
| http://localhost:8000/redoc | ReDoc FastAPI |
| http://localhost:8000/api/ask/stream | Endpoint tanya jawab streaming (SSE) |
| http://localhost:8000/api/vector/inspect | Endpoint inspeksi vektor / debugging |


## Qdrant / ngrok

| URL | Kegunaan |
|---|---|
| http://localhost:6333 | Qdrant REST API lokal |
| http://localhost:6333/dashboard | Dashboard UI Qdrant bawaan |
| http://localhost:6334 | Qdrant gRPC lokal |
| http://qdrant:6333 | Qdrant internal address di Docker network |
| http://127.0.0.1:4040/api/tunnels | API lokal ngrok untuk mengambil public URL aktif |
| http://localhost:6333/collections/quran_hybrid_collection/index | Contoh endpoint Qdrant untuk pembuatan index payload |
