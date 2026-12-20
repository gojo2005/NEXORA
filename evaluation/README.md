# NEXORA evaluation

Run from the project root with Python 3.11. Generated outputs in `results/` are local and ignored by Git. See the [project README](../README.md) for the scope of previously verified results.

## Offline validation

Run `python -m pytest -q` and `python -m evaluation.profile_memory`. The profiler launches a temporary single-worker Uvicorn process on loopback. It uses real SQLite, LangGraph, the PDF parser, streaming and exports with deterministic substitutes for remote services. It excludes the client, PDF fixture generator and Streamlit.

## Bounded live check

Run **python -m evaluation.pinecone_smoke** only when intentionally testing the configured Pinecone project. It uses three synthetic passages, one query, two searches and one BGE rerank. The test requests deletion of its temporary namespace contents and verifies the records disappear. A failed or interrupted network call may require manual cleanup.

## Optional hosted measurements

The following commands consume provider quotas. Run only after checking account limits. The scripts use isolated namespaces within the configured index. The retrieval script uses random point IDs and a fresh database namespace. It attempts to remove its points on exit. A provider failure or interrupted process may leave inaccessible records. A reranking fallback aborts the ranking benchmark. The timing module also uses live Pinecone for indexing. Existing result files are replaced by these commands.

```powershell
Set-Location D:\NEXORA
.\venv\python.exe -m evaluation.benchmark_retrieval
.\venv\python.exe -m evaluation.answer_evaluation
.\venv\python.exe -m evaluation.benchmarks
```

## Dataset and metrics

[golden_dataset.json](golden_dataset.json) contains authored scenarios. Passage IDs concatenate a document key and its one-based passage number. Two adjacent passages form a parent. Keep IDs, binary judgments and control cases aligned when editing.

Precision divides unique relevant hits by K, including empty slots. Recall divides by all labeled passages. Reciprocal rank uses the first hit within K or zero. Binary nDCG discounts each hit by 1/log2(rank + 1) and divides by the ideal score. Results are unweighted query means. Parent results retain their first matched child ID. Context recall independently checks for each full labeled passage in the returned text.

## Answer evaluation

Pass one atomic claim per list entry, an evidence map keyed by S1, S2 and so on, and reference passage texts to `evaluate`. The offline controls pair six deliberately varied answers with the saved reranked top three for each question. Validity counts resolved [S#] occurrences, coverage counts claims with at least one resolved marker. No markers yields null validity and citation support. Extractive proxies check reference coverage, full claim matches anywhere in evidence and matches to the particular cited passage. Unmatched claims need review. Paraphrases can fail these checks.

Semantic scoring requires an explicit `--live-judge` flag on the answer module. It sends the selected questions, claims and evidence to the configured Groq model. The optional `--budget` accepts 1 through 5 requests, default 2. Retries are disabled and failures count. Output goes to `answers_live.json`. Each dimension scores 0 for none, 1 for partial and 2 for complete relevance, faithfulness or citation correctness. Unsupported claims are identified by one-based index. Treat judge outputs as estimates.

## Timing

The timer uses wall-clock milliseconds. Warm p95 is the nearest-rank percentile. The first observation of each path is kept separately. Shared imports and database setup precede the timer. Individual first calls can share already initialized components. The benchmark runs inside Python, includes cloud indexing latency and excludes browser rendering and server startup. Simulated research handler calls use a temporary storage scope with the HTTP session and public quota checks excluded from the timing.
