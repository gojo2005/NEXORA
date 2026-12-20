"""Provider-boundary regressions for precise academic and web retrieval."""

import json
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessageChunk

from app.agents import academic_agent, supervisor, synthesizer, web_agent
from app.agents.models import ResearchPlan, ResearchTask
from app.tools import arxiv as papers
from frontend.sse_client import parse_events

TITLE = "Attention Is All You Need"
QUESTION = (
    "Summarize the research paper Attention Is All You Need by Vaswani et al. "
    "(2017) using academic sources only."
)
LONG_QUERY = (
    "Provide a detailed summary of Vaswani et al. (2017) 'Attention Is All You Need', "
    "including its main contributions, methodology, key results, and citations of "
    "follow‑up academic work that discusses its impact."
)
ABSTRACT = "The Transformer uses attention in place of recurrence."
URL = "https://arxiv.org/abs/1706.03762v7"


def paper(title=TITLE, abstract=ABSTRACT, url=URL):
    return SimpleNamespace(
        title=title, summary=abstract, entry_id=url, pdf_url=url.replace("abs", "pdf"),
        authors=[SimpleNamespace(name="Ashish Vaswani")], published=datetime(2017, 6, 12)
    )


@pytest.fixture
def provider(monkeypatch):
    client = Mock()
    monkeypatch.setattr(papers, "_client", lambda: client)
    return client.results


@pytest.fixture
def model(monkeypatch):
    llm = Mock()
    llm.with_structured_output.return_value.invoke.side_effect = lambda messages: ResearchPlan(
        objective="Summarize using peer‑reviewed sources only.",
        reasoning="Select peer-reviewed articles.",
        tasks=[
            ResearchTask(agent="web", query="Transformer", objective="Search online"),
            ResearchTask(agent="academic", query=LONG_QUERY, objective="Only peer-reviewed work")
        ]
    )
    monkeypatch.setattr(supervisor, "get_text_llm", lambda: llm)
    monkeypatch.setattr(synthesizer, "get_text_llm", lambda: llm)
    llm.stream.side_effect = lambda messages: iter([AIMessageChunk(content="Attention [S1].")])
    return llm


def stream(client):
    response = client.post("/research/stream", json={"query": QUESTION, "mode": "quick"})
    return list(parse_events(response.iter_lines()))


def test_named_paper_reaches_synthesis_and_cache(client, provider, model):
    provider.return_value = [paper("Expected Performance of the ATLAS Experiment"), paper()]
    first = stream(client)[-1]["data"]["response"]
    assert first["status"] == "completed"
    assert first["agents_used"] == ["academic"]
    assert first["plan"]["objective"] == QUESTION
    assert "peer" not in str(first["plan"])
    assert provider.call_args.args[0].query == f'ti:"{TITLE}" AND au:Vaswani'
    assert first["metrics"]["total_evidence"] == first["metrics"]["evidence_used"] == 1
    messages = model.stream.call_args.args[0]
    assert 'evidence_scope is "abstract"' in messages[0].content
    prompt = messages[-1].content
    assert "ATLAS" not in prompt
    block = json.loads(prompt.split("Collected research evidence:\n")[1].split("\n\n")[0])
    assert block["title"] == TITLE and block["content"] == ABSTRACT and block["url"] == URL
    assert block["evidence_scope"] == "abstract" and not block["peer_review_verified"]
    assert block["authors"] == ["Ashish Vaswani"]
    assert block["citation_id"] == first["citations"][0]["citation_id"] == "S1"
    assert first["citations"][0]["url"] == URL and first["citations"][0]["evidence_id"]
    repeat = stream(client)
    assert [e["event_type"] for e in repeat] == ["research_started", "cache_hit", "research_completed"]
    assert repeat[-1]["data"]["response"]["cached_from_research_id"] == first["research_id"]
    provider.assert_called_once()
    model.with_structured_output.assert_called_once()
    model.stream.assert_called_once()


def test_keyword_fallback_retains_target(provider):
    provider.side_effect = [[paper(TITLE + " Revisited"), paper(abstract="")], [paper()]]
    result = academic_agent.run_academic_agent(
        ResearchTask(agent="academic", query=LONG_QUERY, objective="Summarize")
    )
    assert result.status == "completed" and [e.title for e in result.evidence] == [TITLE]
    assert provider.call_args_list[0].args[0].query == f'ti:"{TITLE}"'
    assert provider.call_args_list[1].args[0].query.startswith("ti:Attention AND ")
    assert provider.call_count == 2


@pytest.mark.parametrize("query,identifier", [
    ("Explain arXiv:1706.03762", "1706.03762"),
    ("https://arxiv.org/pdf/1706.03762v7.pdf", "1706.03762v7"),
    ("1706.03762v7", "1706.03762v7"),
])
def test_id_lookup(provider, query, identifier):
    provider.return_value = [paper(url="https://arxiv.org/abs/1411.4413"), paper()]
    result = academic_agent.run_academic_agent(
        ResearchTask(agent="academic", query=query, objective="Look up the paper")
    )
    search = provider.call_args.args[0]
    assert search.id_list == [identifier] and not search.query
    assert [e.url for e in result.evidence] == [URL]


def test_wrong_papers_never_reach_synthesis_or_cache(client, provider, model):
    provider.return_value = [
        paper("IceCube neutrino observations"), paper(abstract="N/A"),
        paper(abstract="No abstract available.")
    ]
    for _ in range(2):
        events = stream(client)
        assert events[-1]["event_type"] == "research_failed"
        assert not any(e["event_type"] == "cache_hit" for e in events)
        assert events[-1]["data"]["response"]["metrics"]["total_evidence"] == 0
    assert provider.call_count == 4
    model.stream.assert_not_called()
    assert client.get("/research/cache/stats").json()["total_writes"] == 0


def test_academic_only_planner_fallback(model):
    model.with_structured_output.return_value.invoke.side_effect = RuntimeError()
    plan = supervisor.create_research_plan(QUESTION, mode="deep")
    assert [task.agent for task in plan.tasks] == ["academic"]
    assert plan.tasks[0].query == f'"{TITLE}" by Vaswani'


def test_web_instructions_and_irrelevant_hits(monkeypatch):
    web, wiki = Mock(), Mock()
    monkeypatch.setattr(web_agent, "search_web", web)
    monkeypatch.setattr(web_agent, "search_wikipedia", wiki)
    web.invoke.return_value = wiki.invoke.return_value = [
        {"title": "Particle physics", "content": "Measurements at the LHC.", "url": "https://example.org"}
    ]
    task = ResearchTask(
        agent="web", objective="Explain how the encoder and decoder work.",
        query="Provide a concise summary of the Transformer architecture including "
              "encoder and decoder stacks multi-head attention and positional encoding"
    )
    assert web_agent.run_web_agent(task).status == "failed"
    for tool, limit in ((web, 10), (wiki, 6)):
        terms = tool.invoke.call_args.args[0]["query"]
        assert terms.startswith("Transformer architecture") and len(terms.split()) <= limit
        assert "summary" not in terms


def test_general_topic_requires_relevant_evidence(provider):
    provider.return_value = [paper("Particle physics", "Measurements at the LHC.")]
    result = academic_agent.run_academic_agent(
        ResearchTask(agent="academic", query="Find papers on neural translation", objective="Review")
    )
    assert result.status == "failed" and not result.evidence
    assert provider.call_args.args[0].query == "neural translation"


def test_explicit_peer_review_request_is_preserved(model):
    plan = supervisor.create_research_plan("Find peer-reviewed articles about Transformers")
    assert "peer" in plan.objective
    assert "peer-reviewed" in plan.tasks[-1].objective
