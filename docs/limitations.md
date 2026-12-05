# Limitations

## Status of evidence (as of 2026-12-03)

* All complete pipeline runs so far use the **synthetic demo fixture**. Every demo number, including those in
  `results/*/demo_*`, is a smoke test of the software. None of it is a finding about real models.
* The real catalog has 27 seeded releases with **no verified specifications**, so in research mode every model
  is "unverified" until the data team fills in prices, context windows, capabilities and privacy terms.
* No human annotations, scenario gold or human ratings exist yet. Experiments 2 and 3 cannot run in research
  mode, and they say so.

## Methodological

* **Alignment ≠ truth.** NLI and LLM judges estimate textual agreement; a passage can agree with a false
  claim or contradict a true one.
* **Embedding similarity** measures relatedness. By construction it cannot detect contradiction (it never
  predicts that class).
* **NLI domain shift.** MNLI/FEVER/ANLI-trained checkpoints struggle with numeric tolerance (e.g. 86.5% vs 88%)
  and with comparative claims. They tend toward "neutral" (insufficient).
* **Expert–Public agreement** at claim level is `1 − |CE − CP|`, a coarse summary. The passage-level NLI
  comparison is more direct but sparse.
* **Source-quality and ranking weights** are design choices. They have not been validated.
* **Candidate pairs come from retrieval.** Evidence that no retriever surfaces is never annotated. Recall is
  relative to the judged pool.
* **Small samples.** About 200 annotated pairs and 60 scenarios give wide confidence intervals. Test the
  differences, and do not over-read them.
* **Rule-based requirement extraction** covers common phrasings only. Unusual wording falls back to defaults,
  which are always recorded as assumptions or unknowns.
* **Cost estimates** use first-party list prices and named workload scenarios. They exclude caching, batch
  discounts, rate limits and hardware cost for local models.
* **Privacy** is assessed from catalog fields (ZDR availability, training defaults). That is not legal advice
  and not a guarantee.

## Data

* Evidence is English, from a few platforms, and query-driven, so it carries selection and popularity biases.
* Model versions change quickly. Evidence about a predecessor is down-weighted but may still leak in through
  imperfect version matching.
* Abstracts omit conditions. Public posts are anecdotes.

## Engineering

* Collectors use simple heuristics. Provider pages that render with JavaScript need manual ingestion.
* Semantic Scholar's unauthenticated tier rate-limits heavily (429s were seen in the smoke test). Set
  `SEMANTIC_SCHOLAR_API_KEY` for real collection.
* The LLM-based paths (requirements, claim extraction, judge, synthesis, Baseline A) are implemented and
  unit-tested with parsers and validators. They have **not** been run against a real LLM in this environment.
