# Campaign allocation solution

This folder contains the runnable solution, scored traces, and evaluation reports. Keep the supplied `dataset/` directory at the repository root; it is deliberately not included in `code.zip`.

## Setup and run

From the repository root:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r code/requirements.txt
cp code/.env.example .env
# Add GEMINI_API_KEY in the root .env using the file panel or another secret-safe method.
python3 code/main.py
```

`GEMINI_MODEL` defaults to `gemini-3.5-flash-lite`. `python3 code/main.py` writes `output.csv` at the repository root. It first fills all rows with the validated fallback, then atomically replaces each completed routed row. Model calls stop at the 20-minute wall-clock deadline or when a daily API limit is confirmed; remaining rows retain fallback plans. The runner records sanitized per-case traces under `traces/`.

To compare the 37 sample cases against their worked answers, run:

```bash
python3 code/evaluation/evaluate.py
```

The evaluator is the only code that reads `dataset/sample_output.csv`. It compares allocation totals without order, unallocated budget, primary and secondary metric statuses, secondary-limit decisions, and whether requested creative recommendations and comparisons are present.

## Architecture

- **Dossier:** read-only fact tools assemble cutoff-filtered requests, briefs, eligible scopes, performance, secondary metrics, limits, completed comparisons, and source IDs. Creative tools are available for visual inspection and video segment reports.
- **Agent:** routed cases use Gemini function calling for creative recommendations, comparisons, evidence references, and rationale. Creative text is treated as untrusted data.
- **Field ownership:** the 37-case sample evaluation measured the engine at 28/37 exact allocation matches, 34/37 metric-status matches, and 37/37 `meets_limit` matches. The agent supplied creative recommendations and comparisons in 4/7 cases where they were expected, compared with 0/7 for fallback. Therefore, the validated engine owns `allocations_json`, `unallocated_budget_usd`, and `decision_metrics_json`. The agent owns `creative_recommendations_json`, `comparisons_json`, `evidence_refs_json`, and rationale. It may explain an allocation disagreement in rationale without changing numeric fields.
- **Gate:** validates budget arithmetic, eligible scope and placement caps, current ad limits, evidence IDs, exact secondary operators, confirmed metrics, test structure, and requested comparison coverage. Failed vision inspection does not itself reject a plan; cited sources must have been returned by the dossier or tools.
- **Fallback:** a deterministic five-filter plan funds only eligible placements with confirmed outcomes and costs, a confirmed secondary pass, a resolvable current limit, and positive capacity. It fills to the tightest cap and leaves unsupported funds unallocated.
- **Smart routing:** routes requests needing creative recommendations, tests or comparisons, review of unclear limits, or a fallback correction to the agent. Other cases use the engine directly.

## Reports, cost, and reproducibility

`evaluation/evaluation.md` has one verdict for each scored case, with mode, evidence, reasoning, and allocation decision. `evaluation/usage_report.md` summarizes counted API calls and trace token usage. The sample evaluator compares results to the worked answers; it does not generate scored output.

Gemini responses can vary, and API availability, rate limits, and cached responses affect the exact agent results. The 20-minute run is bounded; any routed case not completed before the deadline uses its prevalidated fallback. Vision and agent responses are cached outside the archive. A free-tier estimated bill is reported as $0.00; paid-tier cost is not estimated because no verified paid rate for the selected model is bundled with this solution.
