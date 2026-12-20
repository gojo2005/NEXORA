"""Profile a fresh loopback Uvicorn worker. All external providers are replaced."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import sleep

import httpx
import psutil


def worker():
    import uvicorn
    from langchain_core.messages import AIMessageChunk
    from unittest.mock import Mock
    from app.main import app
    from app.agents import supervisor, synthesizer
    from app.agents.models import ResearchPlan, ResearchTask
    from app.rag import vector_store, reranker
    from app.services import vision

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    from cloud_fakes import CloudIndex
    index = CloudIndex()
    vector_store.get_pinecone = lambda: index
    vector_store.initialize_collection = lambda: index
    reranker.get_pinecone = lambda: index
    model = Mock()
    model.with_structured_output.return_value.invoke.side_effect = lambda messages: ResearchPlan(
        objective="Inspect the report", reasoning="Use the report",
        tasks=[ResearchTask(agent="document", query="Energy storage", objective="Verify capacity"),
               ResearchTask(agent="multimodal", query="Figure 1 on page 1", objective="Read chart")],
    )

    def answer(messages):
        sleep(0.35)  # Keep two client requests in flight together.
        return AIMessageChunk(content="Capacity is 50 MWh [S1].")

    model.invoke.side_effect = answer
    model.stream.side_effect = lambda messages: iter([answer(messages)])
    supervisor.get_text_llm = synthesizer.get_text_llm = lambda: model
    vision_model = Mock()
    vision_model.invoke.return_value = AIMessageChunk(content="Figure 1. Energy storage capacity 50 MWh.")
    vision.get_vision_llm = lambda: vision_model
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ["PROFILE_PORT"]), access_log=False)


def sample_pdf():
    import pymupdf
    from PIL import Image
    from io import BytesIO
    from random import Random
    rng = Random(42)
    with pymupdf.open() as doc:
        for n in range(30):
            page = doc.new_page()
            if n == 0:
                data = BytesIO()
                Image.frombytes("RGB", (1750, 1850), rng.randbytes(1750 * 1850 * 3)).save(data, "PNG")
                page.insert_image((10, 10, 580, 820), stream=data.getvalue())
            else:
                page.insert_textbox((45, 35, 550, 430),
                                    "Energy storage capacity is 50 MWh. Technical findings. " * 32)
                page.draw_rect((55, 500, 280, 630))
                page.draw_line((55, 630), (280, 500 + n))
                page.draw_line((55, 500), (280, 630))
        return doc.tobytes(deflate=True)


def profile():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    peaks = {}
    done = Event()
    stage = "startup"
    with TemporaryDirectory(dir=".") as tmp:
        env = dict(os.environ, PROFILE_PORT=str(port), APP_ENV="testing", MAX_DEEP_PER_HOUR="3",
                   GROQ_API_KEY="", GOOGLE_API_KEY="", OPENROUTER_API_KEY="", REDIS_ENABLED="false",
                   PINECONE_API_KEY=secrets.token_urlsafe(), RERANK_PROVIDER="pinecone", VISION_MIN_INTERVAL="0", LOG_LEVEL="WARNING",
                   LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false")
        for name in ["DATABASE_PATH", "CHECKPOINT_DB_PATH", "DOCUMENTS_DIR", "IMAGES_DIR", "TABLES_DIR", "REPORTS_DIR"]:
            env[name] = str(Path(tmp).resolve() / name)
        proc = subprocess.Popen([sys.executable, "-m", "evaluation.profile_memory", "--worker"], env=env)
        process = psutil.Process(proc.pid)

        def sample():
            while not done.is_set():
                rss = process.memory_info().rss / 2**20
                peaks[stage] = max(peaks.get(stage, 0), round(rss, 2))
                done.wait(0.01)

        thread = Thread(target=sample, daemon=True)
        thread.start()
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=120, trust_env=False) as client:
                for _ in range(300):
                    if proc.poll() is not None:
                        raise RuntimeError("Worker exited.")
                    try:
                        client.get("/health").raise_for_status()
                        break
                    except httpx.ConnectError:
                        sleep(0.1)
                else:
                    raise RuntimeError("Startup timed out.")
                client.post("/sessions").raise_for_status()
                stage = "ingestion"
                uid = client.post("/workspaces", json={"name": "Profile"}).raise_for_status().json()["id"]
                pdf = sample_pdf()
                upload = client.post("/documents/upload", data={"workspace_id": uid, "enable_vision": "true"},
                                     files={"file": ("sample.pdf", pdf, "application/pdf")}).raise_for_status()
                info = upload.json()["document"]["ingestion_result"]
                assert info["total_pages"] == 30 and info["status"] == "partial"
                assert info["indexed_modalities"]["ocr"] and info["indexed_modalities"]["image"]
                print("PDF bytes", len(pdf), "chunks", info["total_chunks"], info["indexed_modalities"])
                stage = "research"
                payload = {"workspace_id": uid, "mode": "deep", "query": "Explain energy storage in Figure 1.",
                           "force_refresh": True}

                def research():
                    result = client.post("/research", json=payload).raise_for_status().json()
                    assert result["citations"] and result["metrics"]["completed_tasks"] == 2, result
                    return result["research_id"]

                rid = research()
                stage = "concurrent"
                with ThreadPoolExecutor(max_workers=2) as pool:
                    pending = pool.submit(research)
                    sse = client.post("/research/stream", json=payload).raise_for_status()
                    assert "research_completed" in sse.text
                    assert pending.result() != rid
                stage = "exports"
                for suffix in ("pdf", "markdown"):
                    assert client.get(f"/reports/{rid}/{suffix}").raise_for_status().content
                print("Backend peak RSS MiB", peaks, "overall", process.memory_info()._asdict().get("peak_wset", 0)/2**20)
        finally:
            done.set()
            thread.join()
            proc.terminate()
            proc.wait(timeout=15)


if __name__ == "__main__":
    worker() if "--worker" in sys.argv else profile()
