"""
This file tests the multi-agent architecture of NEXORA.
It verifies research planning, worker execution, evidence
aggregation, citation validation and failure handling.
"""

from unittest.mock import Mock
from types import SimpleNamespace

from app.agents.models import (
    ResearchTask,
    ResearchPlan,
    ResearchEvidence,
    AgentResult
)

from app.agents.supervisor import create_research_plan
from app.agents.web_agent import run_web_agent
from app.agents.academic_agent import run_academic_agent
from app.agents.document_agent import run_document_agent
from app.agents.multimodal_agent import run_multimodal_agent

from app.agents.synthesizer import (
    aggregate_evidence,
    build_evidence_context,
    extract_citations,
    synthesize_research
)


# ==========================================
# Test 1: Supervisor Agent
# ==========================================

def test_supervisor_agent(monkeypatch):

    mock_plan = ResearchPlan(
        objective="Research Transformer architecture",
        reasoning="Use web and academic evidence.",
        tasks=[
            ResearchTask(
                agent="web",
                query="Transformer architecture",
                objective="Collect web evidence"
            ),
            ResearchTask(
                agent="academic",
                query="Transformer research papers",
                objective="Collect academic evidence"
            ),
            ResearchTask(
                agent="document",
                query="Transformer documents",
                objective="Collect document evidence"
            )
        ]
    )

    mock_llm = Mock()

    mock_llm.with_structured_output.return_value \
        .invoke.return_value = mock_plan

    monkeypatch.setattr(
        "app.agents.supervisor.get_text_llm",
        lambda: mock_llm
    )

    plan = create_research_plan(
        query="Explain Transformer architecture",
        mode="quick",
        documents_available=False
    )

    assert isinstance(plan, ResearchPlan)

    assert len(plan.tasks) == 2

    assert all(
        task.agent != "document"
        for task in plan.tasks
    )

    print("\nSupervisor Agent: PASSED")


# ==========================================
# Test 2: Supervisor Fallback
# ==========================================

def test_supervisor_fallback(monkeypatch):

    mock_llm = Mock()

    mock_llm.with_structured_output.return_value \
        .invoke.side_effect = RuntimeError(
            "Simulated LLM failure"
        )

    monkeypatch.setattr(
        "app.agents.supervisor.get_text_llm",
        lambda: mock_llm
    )

    plan = create_research_plan(
        query="Explain Retrieval-Augmented Generation",
        mode="deep"
    )

    assert isinstance(plan, ResearchPlan)

    assert len(plan.tasks) == 2

    assert plan.tasks[0].agent == "web"

    assert "Fallback" in plan.reasoning

    print("\nSupervisor fallback: PASSED")


# ==========================================
# Test 3: Web Research Agent
# ==========================================

def test_web_agent(monkeypatch):

    mock_web = Mock()

    mock_web.invoke.return_value = [
        {
            "title": "Transformer Architecture",
            "content": "Transformers use self-attention.",
            "url": "https://example.com/transformers"
        },
        {
            "title": "Duplicate Source",
            "content": "Transformers use self-attention.",
            "url": "https://example.com/transformers"
        }
    ]

    mock_wikipedia = Mock()

    mock_wikipedia.invoke.side_effect = RuntimeError(
        "Simulated Wikipedia failure"
    )

    monkeypatch.setattr(
        "app.agents.web_agent.search_web",
        mock_web
    )

    monkeypatch.setattr(
        "app.agents.web_agent.search_wikipedia",
        mock_wikipedia
    )

    task = ResearchTask(
        agent="web",
        query="Transformer architecture",
        objective="Collect web evidence"
    )

    result = run_web_agent(task)

    assert isinstance(result, AgentResult)

    assert result.agent == "web"

    assert result.status == "partial"

    assert len(result.evidence) == 1

    assert len(result.errors) >= 1

    print("\nWeb Research Agent: PASSED")


# ==========================================
# Test 4: Academic Research Agent
# ==========================================

def test_academic_agent(monkeypatch):

    mock_arxiv = Mock()

    mock_arxiv.invoke.return_value = [
        {
            "title": "Attention Is All You Need",
            "abstract": (
                "The Transformer architecture "
                "is based on attention mechanisms."
            ),
            "url": "https://arxiv.org/abs/1706.03762",
            "authors": ["Vaswani et al."],
            "published": "2017"
        }
    ]

    monkeypatch.setattr(
        "app.agents.academic_agent.search_arxiv",
        mock_arxiv
    )

    task = ResearchTask(
        agent="academic",
        query="Transformer research papers",
        objective="Collect academic evidence"
    )

    result = run_academic_agent(task)

    assert result.status == "completed"

    assert len(result.evidence) == 1

    assert result.evidence[0].source_type == "arxiv"

    assert (
        result.evidence[0].metadata["evidence_scope"]
        == "abstract"
    )

    print("\nAcademic Research Agent: PASSED")


# ==========================================
# Test 5: Document Research Agent
# ==========================================

def test_document_agent(monkeypatch):

    mock_retriever = Mock()

    mock_retriever.return_value = [
        {
            "chunk_id": "chunk-001",
            "document_id": "document-001",
            "filename": "transformer.pdf",
            "page": 5,
            "modality": "table",
            "text": "RoBERTa achieved 93.5% accuracy.",
            "dense_score": 0.91,
            "sparse_score": 8.2,
            "rrf_score": 0.032,
            "rerank_score": 0.95
        }
    ]

    monkeypatch.setattr(
        "app.agents.document_agent.retrieve_hybrid",
        mock_retriever
    )

    task = ResearchTask(
        agent="document",
        query="What is the accuracy of RoBERTa?",
        objective="Retrieve model performance"
    )

    result = run_document_agent(
        task=task,
        workspace_id="workspace-test"
    )

    assert result.status == "completed"

    assert len(result.evidence) == 1

    evidence = result.evidence[0]

    assert evidence.source_type == "table"

    assert evidence.page == 5

    assert "93.5%" in evidence.content

    mock_retriever.assert_called_once()

    assert (
        mock_retriever.call_args.kwargs["workspace_id"]
        == "workspace-test"
    )

    print("\nDocument Research Agent: PASSED")


# ==========================================
# Test 6: Multimodal Research Agent
# ==========================================

def test_multimodal_agent(monkeypatch, tmp_path):

    from PIL import Image

    image_path = tmp_path / "test_chart.png"

    Image.new(
        "RGB",
        (200, 200),
        color="white"
    ).save(image_path)

    mock_vision = Mock()

    mock_vision.return_value = (
        "The chart shows increasing accuracy "
        "followed by a gradual decline."
    )

    monkeypatch.setattr(
        "app.agents.multimodal_agent.describe_image",
        mock_vision
    )

    task = ResearchTask(
        agent="multimodal",
        query="Explain the performance chart",
        objective="Analyze visual information"
    )

    visual_sources = [
        {
            "image_path": str(image_path),
            "document_id": "document-001",
            "filename": "transformer.pdf",
            "page": 5,
            "modality": "chart"
        }
    ]

    result = run_multimodal_agent(
        task=task,
        visual_sources=visual_sources
    )

    assert result.status == "completed"

    assert len(result.evidence) == 1

    assert result.evidence[0].source_type == "chart"

    assert result.evidence[0].page == 5

    mock_vision.assert_called_once()

    print("\nMultimodal Research Agent: PASSED")


# ==========================================
# Shared Evidence for Synthesis Tests
# ==========================================

def create_sample_results():

    web_evidence = ResearchEvidence(
        source_type="web",
        title="Transformer Architecture",
        content="Transformers use self-attention.",
        url="https://example.com/transformers"
    )

    academic_evidence = ResearchEvidence(
        source_type="arxiv",
        title="Attention Is All You Need",
        content=(
            "The Transformer architecture "
            "is based on attention mechanisms."
        ),
        url="https://arxiv.org/abs/1706.03762"
    )

    return [
        AgentResult(
            task_id="task-001",
            agent="web",
            query="Transformer architecture",
            status="completed",
            evidence=[
                web_evidence,
                web_evidence
            ]
        ),
        AgentResult(
            task_id="task-002",
            agent="academic",
            query="Transformer papers",
            status="completed",
            evidence=[academic_evidence]
        )
    ]


# ==========================================
# Test 7: Evidence Aggregation
# ==========================================

def test_evidence_aggregation():

    results = create_sample_results()

    evidence = aggregate_evidence(results)

    assert len(evidence) == 2

    print("\nEvidence aggregation: PASSED")


# ==========================================
# Test 8: Context and Citation Mapping
# ==========================================

def test_citation_mapping():

    results = create_sample_results()

    evidence = aggregate_evidence(results)

    context, citation_map = build_evidence_context(
        evidence=evidence,
        mode="quick"
    )

    assert len(context) <= 16000

    assert len(citation_map) == 2

    assert "S1" in citation_map

    assert "S2" in citation_map

    answer = (
        "Transformers use attention [S1]. "
        "Academic evidence supports this [S2]. "
        "An invalid reference [S99]."
    )

    citations, invalid_ids = extract_citations(
        answer,
        citation_map
    )

    assert len(citations) == 2

    assert invalid_ids == ["S99"]

    print("\nCitation mapping: PASSED")


# ==========================================
# Test 9: Synthesizer Agent
# ==========================================

def test_synthesizer_agent(monkeypatch):

    mock_llm = Mock()

    mock_llm.invoke.return_value = SimpleNamespace(
        content=(
            "Transformers use self-attention [S1]. "
            "The original Transformer paper describes "
            "an attention-based architecture [S2]."
        )
    )

    monkeypatch.setattr(
        "app.agents.synthesizer.get_text_llm",
        lambda: mock_llm
    )

    result = synthesize_research(
        query="Explain Transformer architecture",
        agent_results=create_sample_results(),
        mode="quick"
    )

    assert result.status == "completed"

    assert result.total_evidence == 2

    assert len(result.citations) == 2

    assert "[S1]" in result.answer

    print("\nSynthesizer Agent: PASSED")


# ==========================================
# Test 10: Synthesis Failure Handling
# ==========================================

def test_synthesis_fallback(monkeypatch):

    mock_llm = Mock()

    mock_llm.invoke.side_effect = RuntimeError(
        "Simulated Groq API failure"
    )

    monkeypatch.setattr(
        "app.agents.synthesizer.get_text_llm",
        lambda: mock_llm
    )

    result = synthesize_research(
        query="Explain Transformers",
        agent_results=create_sample_results(),
        mode="quick"
    )

    assert result.status == "partial"

    assert len(result.citations) == 2

    assert len(result.limitations) >= 1

    assert "unavailable" in result.answer

    print("\nSynthesis fallback: PASSED")


# ==========================================
# Test 11: No Evidence Handling
# ==========================================

def test_no_evidence():

    result = synthesize_research(
        query="Explain Transformers",
        agent_results=[],
        mode="quick"
    )

    assert result.status == "failed"

    assert len(result.citations) == 0

    assert result.total_evidence == 0

    print("\nNo evidence handling: PASSED")