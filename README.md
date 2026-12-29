# Campaign Budget Agent

An AI agent that splits a marketing budget across ads and placements, built in 24 hours for **HackerRank Orchestrate (December 2026)**. Finished in the top 42% of 4,459 entrants.

The core design choice: **code does the maths, the model writes the judgment, and a gate checks every plan before it is saved.**

## Results

On the 37 worked sample cases (`evaluation/evaluate.py`):

| Field | Engine (no model) | Owner in the final pipeline |
| --- | --- | --- |
| Exact allocations | 28 / 37 | Engine |
| Metric statuses | 34 / 37 | Engine |
| Secondary limit decisions (`meets_limit`) | 37 / 37 | Engine |
| Creative recommendations and comparisons, when expected | 0 / 7 | **Agent: 4 / 7** |

These numbers set the field ownership. The deterministic engine was already reliable on the numbers, so it owns every numeric field. The model adds what the engine cannot do: creative recommendations, comparisons, evidence references and the written rationale. It may explain a disagreement with the numbers in the rationale, but it cannot change them.

## How it works

```
request ──> dossier (read-only fact tools, filtered to the case cutoff date)
              │
              ├──> engine: deterministic five-filter plan (always built first)
              │
              └──> router: does this case need judgment?
                      │ yes
                      v
                   agent (Gemini function calling + creative tools)
                      │
                      v
                   gate ── pass ──> saved plan
                      │
                     fail ──> engine plan is kept
```

- **Dossier:** read-only tools assemble the request, brief, eligible placements, performance, secondary metrics, ad limits and completed A/B tests, each with a source ID. Nothing reported after the case cutoff is visible.
- **Engine (fallback):** funds only placements with confirmed outcomes and costs, a confirmed secondary-metric pass, a resolvable current ad limit and positive capacity. It fills to the tightest cap and leaves unsupported budget unallocated.
- **Router:** sends a case to the agent only when it asks for creative recommendations, a test or comparison, review of an unclear limit, or when the engine plan fails the gate. Everything else uses the engine directly.
- **Agent:** uses function calling for creative recommendations, comparisons, evidence references and rationale. Ad creative text is treated as untrusted data.
- **Gate:** checks budget arithmetic, eligible placements and spend caps, current ad limits, evidence IDs, exact secondary-metric operators, confirmed metrics, test structure and comparison coverage. Every cited source must have come from the dossier or a tool.

## The scored run

| | |
| --- | --- |
| Scored cases | 500 |
| Cases routed to the agent | 158 |
| Routed cases completed inside the 20-minute limit | 26 |
| Model requests | 76 |
| Tokens | 372,912 in, 49,778 out |

The free Gemini tier allowed about four requests a minute, so most routed cases hit the 20-minute deadline and kept their validated engine plan. Every row was valid from the first second of the run: the runner writes all engine plans first, then replaces rows one at a time as the agent finishes them. Per-case traces are in `traces/`, and the token report is in `evaluation/usage_report.md`.

## Running it

The competition dataset is not included in this repo. The code expects the original competition layout, with this repo checked out as `code/`:

```
workspace/
├── code/        <- this repo
├── dataset/     <- competition data (not included)
└── .env
```

```bash
cd workspace
python3 -m venv .venv
. .venv/bin/activate
pip install -r code/requirements.txt
cp code/.env.example .env          # then add your GEMINI_API_KEY
python3 code/main.py               # writes output.csv and traces/
python3 code/evaluation/evaluate.py  # compares the 37 sample cases
```

`GEMINI_MODEL` defaults to `gemini-3.5-flash-lite`.

## Repo map

| Path | What it is |
| --- | --- |
| `main.py` | Runner: engine seed, smart routing, 20-minute deadline |
| `agent.py` | Agent loop, engine plan and gate |
| `ad_limit_gate.py` | Current ad-limit resolution |
| `tools/` | Read-only dossier and creative inspection tools |
| `gemini_runtime.py` | Request pacing, retries, quota detection, key redaction |
| `smart_routing.json` | Audited routing decisions for the scored cases |
| `evaluation/` | Sample evaluator, per-case verdicts, usage report |
| `tests/` | Unit tests for the agent, tools and runtime |
| `traces/` | Sanitized per-case traces from the scored run |

## Next

Porting the agent layer to Claude tool use, keeping the engine and gate unchanged, then rerunning the 37-case evaluation to compare the two models on creative recommendations and comparisons.
