"""Generate per-case verdicts and token/cost usage from staged scored traces."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


CODE_DIR = Path(__file__).resolve().parents[1]
ROOT = CODE_DIR.parent
TRACES_DIR = CODE_DIR / "traces"
OUTPUT_PATH = ROOT / "output.csv"
EVALUATION_PATH = CODE_DIR / "evaluation" / "evaluation.md"
USAGE_PATH = CODE_DIR / "evaluation" / "usage_report.md"
MODEL = "gemini-3.5-flash-lite"


def _read_output() -> tuple[list[str], dict[str, dict[str, str]]]:
    with OUTPUT_PATH.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), {row["case_id"]: row for row in reader}


def _load_trace(case_id: str) -> dict[str, Any]:
    path = TRACES_DIR / f"{case_id}.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _verdict(case_id: str, row: dict[str, str], trace: dict[str, Any]) -> str:
    plan = trace.get("plan") or {}
    mode = "fallback" if trace.get("fallback", True) else "agent"
    evidence = plan.get("evidence_refs_json") or []
    evidence_lines = [
        f"  - `{item.get('source_id', 'unknown')}`: {item.get('detail', '')}"
        for item in evidence if isinstance(item, dict)
    ]
    if not evidence_lines:
        evidence_lines = ["  - No evidence references were recorded in the trace."]
    allocations = plan.get("allocations_json")
    if allocations is None:
        allocations = json.loads(row["allocations_json"])
    decisions = "; ".join(
        f"{item.get('ad_variant_id')} / {((item.get('scope') or {}).get('scope_id'))}: ${float(item.get('allocation_usd', 0)):.2f}"
        for item in allocations if isinstance(item, dict)
    ) or "No placement funded."
    unallocated = plan.get("unallocated_budget_usd", row["unallocated_budget_usd"])
    rationale = str(plan.get("rationale") or row.get("rationale") or "No rationale recorded.")
    return (
        f"### {case_id}\n\n"
        f"- **Mode:** {mode}\n"
        f"- **Evidence:**\n" + "\n".join(evidence_lines) + "\n"
        f"- **Reasoning:** {rationale}\n"
        f"- **Decision:** {decisions}; ${float(unallocated):.2f} unallocated.\n"
    )


def generate() -> dict[str, Any]:
    header, rows = _read_output()
    case_ids = list(rows)
    traces = {case_id: _load_trace(case_id) for case_id in case_ids}
    EVALUATION_PATH.write_text(
        "# Scored case verdicts\n\n"
        f"One verdict per output case. Numeric plan fields are from the validated engine; agent/fallback mode is taken from each trace. Cases: {len(case_ids)}.\n\n"
        + "\n".join(_verdict(case_id, rows[case_id], traces[case_id]) for case_id in case_ids),
        encoding="utf-8",
        newline="\n",
    )

    totals = {key: 0 for key in ("input_tokens", "output_tokens", "thought_tokens", "total_tokens", "calls", "responses", "api_attempts", "busy_503")}
    traced_cases = 0
    for trace in traces.values():
        if not trace:
            continue
        traced_cases += 1
        tokens = trace.get("token_counts") or {}
        for key in ("input_tokens", "output_tokens", "thought_tokens", "total_tokens"):
            totals[key] += int(tokens.get(key, 0) or 0)
        totals["calls"] += int(trace.get("request_count", 0) or 0)
        totals["responses"] += int(tokens.get("model_responses", 0) or 0)
        totals["api_attempts"] += int(trace.get("api_attempts", 0) or 0)
        totals["busy_503"] += sum(1 for error in trace.get("api_errors", []) if str(error.get("status")) == "503")

    calls = totals["calls"]
    average = {key: (totals[key] / calls if calls else 0.0) for key in ("input_tokens", "output_tokens", "total_tokens")}
    content = f"""# Model usage report

- **Model:** {MODEL}
- **Scored cases:** {len(case_ids)} ({traced_cases} with traces)
- **Quota-counted API calls:** {calls}
- **Model responses with usage metadata:** {totals['responses']}
- **API attempts recorded by the agent:** {totals['api_attempts']}
- **Google 503 busy responses excluded from quota calls:** {totals['busy_503']}
- **Input tokens:** {totals['input_tokens']:,}
- **Output tokens:** {totals['output_tokens']:,}
- **Thought tokens:** {totals['thought_tokens']:,}
- **Total tokens reported by Gemini:** {totals['total_tokens']:,}

## Average tokens per quota-counted API call

- Input: {average['input_tokens']:.2f}
- Output: {average['output_tokens']:.2f}
- Total: {average['total_tokens']:.2f}

## Estimated cost

- **Estimated free-tier bill:** $0.00, assuming the run stayed within the account's no-charge allowance. Calls rejected by a daily limit are not billed as successful model usage.
- **Paid-tier estimate:** unavailable; this report does not assert an unverified paid price for {MODEL}.

Token totals are summed from case traces. Google 503 busy attempts are retained in trace error records but removed from quota-counted calls. Fallback cases contribute zero model tokens and calls.
"""
    USAGE_PATH.write_text(content, encoding="utf-8", newline="\n")
    return {"cases": len(case_ids), **totals, "header": header}


if __name__ == "__main__":
    print(json.dumps(generate(), indent=2))
