"""Measure NEXORA with hosted indexing and simulated research providers."""

import asyncio
import json
import logging
import platform
from collections import defaultdict
from contextlib import contextmanager
from time import perf_counter, sleep
from unittest.mock import Mock, patch
from uuid import uuid4

from evaluation.common import ROOT, isolated, save, summary, timed


QUERY = "How does Orion produce grid-ready power from sunlight?"
REPEATS = 10


@contextmanager
def providers():
    from langchain_core.messages import AIMessageChunk
    from app.agents import academic_agent, supervisor, synthesizer, web_agent
    from app.agents.models import ResearchPlan, ResearchTask

    model = Mock()
    model.with_structured_output.return_value.invoke.return_value = ResearchPlan(
        objective=QUERY, reasoning="Compare sources.",
        tasks=[ResearchTask(agent=name, query=QUERY, objective="Collect evidence")
               for name in ("web", "academic")]
    )
    tokens = ["Photovoltaic cells produce electricity [S1]. ", "Inverters convert it to AC [S2]."]
    model.invoke.return_value = AIMessageChunk(content="".join(tokens))
    model.stream.side_effect = lambda messages: (AIMessageChunk(content=t) for t in tokens)

    def tool(title, content, delay):
        def search(*args, **kwargs):
            sleep(delay)
            return [{"title": title, "url": "https://example.org/" + title, "content": content}]
        return Mock(invoke=search)

    with (
        # Simulated route timings have no public HTTP session or visitor quota.
        patch("app.api.research.enforce_research", return_value=None),
        patch.object(supervisor, "get_text_llm", return_value=model),
        patch.object(synthesizer, "get_text_llm", return_value=model),
        patch.object(web_agent, "search_web", tool("Solar", "Photovoltaic cells produce electricity.", .02)),
        patch.object(web_agent, "search_wikipedia", tool("Grid", "The grid uses AC.", .02)),
        patch.object(academic_agent, "search_arxiv", tool("Conversion", "Inverters convert DC to AC.", .04))
    ):
        yield


def ingestion(root):
    import pymupdf
    from app.ingestion.pipeline import ingest_pdf
    from app.rag.vector_store import delete_workspace_vectors

    path = root / "sample.pdf"
    dataset = json.loads((ROOT / "golden_dataset.json").read_text(encoding="utf-8"))
    with pymupdf.open() as pdf:
        for texts in dataset["documents"].values():
            page = pdf.new_page()
            assert page.insert_textbox((45, 50, 550, 790), "\n\n".join(texts)) >= 0
        pdf.save(path)
    times = []
    for _ in range(REPEATS + 1):
        workspace = str(uuid4())
        result, ms = timed(ingest_pdf, path, str(uuid4()), workspace, path.name,
                           enable_ocr=False, enable_vision=False)
        assert result["status"] == "completed" and result["total_chunks"]
        times.append(ms)
        delete_workspace_vectors(workspace)
    return times, result["total_chunks"]


async def benchmark(root):
    from app.api.research import research, stream_research
    from app.graph.workflow import build_research_graph
    from app.schemas import ResearchRequest
    from app.services.cache import ResearchCacheService
    from app.services.research import create_initial_state
    from app.services.report import ReportService

    samples = defaultdict(list)
    samples["pdf_ingestion"], chunks = ingestion(root)
    graph = build_research_graph()
    request = ResearchRequest(query=QUERY)
    cache = ResearchCacheService()
    reports = ReportService()
    with providers():
        for iteration in range(REPEATS + 1):
            # Alternate order to reduce bias from scheduling and warmup.
            for concurrency in ((1, 2) if iteration % 2 else (2, 1)):
                state, ms = timed(graph.invoke, create_initial_state(QUERY),
                                  config={"max_concurrency": concurrency})
                assert state["status"] == "completed" and len(state["agent_results"]) == 2
                samples["sequential" if concurrency == 1 else "parallel"].append(ms)

            cache.clear_cache()
            start = perf_counter()
            result = await research(request)
            samples["cache_miss"].append((perf_counter() - start) * 1000)
            assert not result.cache_hit and result.status == "completed"
            start = perf_counter()
            hit = await research(request)
            samples["cache_hit"].append((perf_counter() - start) * 1000)
            assert hit.cache_hit and hit.cached_from_research_id == result.research_id
            assert result.answer == hit.answer

            cache.clear_cache()
            start = perf_counter()
            response = await stream_research(request)
            first = terminal = None
            async for frame in response.body_iterator:
                elapsed = (perf_counter() - start) * 1000
                if frame.startswith(":"):
                    continue
                if "event: answer_chunk\n" in frame and first is None:
                    first = elapsed
                if "event: research_completed\n" in frame:
                    terminal = elapsed
            assert first is not None and terminal is not None and first <= terminal
            samples["first_chunk"].append(first)
            samples["stream_total"].append(terminal)

            for name, operation in [
                ("report", reports.get_report), ("markdown", reports.export_markdown),
                ("pdf_export", reports.export_pdf)
            ]:
                report, ms = timed(operation, result.research_id)
                assert report
                samples[name].append(ms)

    warm = {key: summary(values[1:]) for key, values in samples.items()}
    savings = {}
    for baseline, variant in [("sequential", "parallel"), ("cache_miss", "cache_hit")]:
        savings[variant] = 100 * (1 - warm[variant]["median_ms"] / warm[baseline]["median_ms"])
    save("performance", {
        "platform": platform.platform(), "python": platform.python_version(),
        "providers": "Mock tools: web 20+20 ms, academic 40 ms. Instant mock LLM.",
        "pdf_pages": 6, "pdf_chunks": chunks, "index": "Pinecone",
        "first_ms": {name: values[0] for name, values in samples.items()},
        "warm": warm, "median_latency_reduction_pct": savings,
        "samples_ms": {name: values[1:] for name, values in samples.items()}
    })
    print(warm, savings)


if __name__ == "__main__":
    logging.disable(logging.INFO)
    with isolated() as root:
        asyncio.run(benchmark(root))
