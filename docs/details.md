# Details

The short version is in the [README](../README.md).

An LLM agent that plans routes for a point drone from a start to a goal inside a bounded 3D space with
axis-aligned box obstacles. The LLM reads the natural-language request, chooses tools and retries with
different strategies. Deterministic Python generates, measures, validates and ranks every route.

## Features

- Natural-language constraint changes (case/obstacle set, altitude, distance, clearance, start/goal, preference) applied through a tool. Constraints the request doesn't change are kept.
- Persistent sessions (`--session session.json`). "Case B" resolves to `case_b.json` in the folder of `--scene`.
- LLM-driven tool loop: `get_scene_information`, `update_constraints`, `analyze_infeasibility`, `generate_routes`, `rank_valid_routes`, `finish`.
- Exact geometry. Segment-to-box clearance is minimised analytically, with no sampling. Every point of every segment is checked.
- Five planning strategies: `direct`, `shortest`, `lateral`, `vertical`, `clearance` (max-bottleneck search).
- Distinctness uses the assignment definition (≥ 1.5 m, both directions, 0.02 m sampling).
- Ranking follows the assignment's tie-break rules. Status is decided by code (`ok / partial / infeasible / not_found / error`), and `infeasible` requires a proof.
- Attempts are capped at 12, and a failed LLM or tool call is retried at most 3 times. Every result is checked against the supplied JSON Schema before it is written.
- A JSONL event log records each request, LLM decision, tool call, candidate, rejection, replan, ranking and final result.

## Architecture

```
run.py                 CLI, .env loading, writes result (exit 0 whenever a result file is written)
agent/
  llm_agent.py         tool-calling loop, retries, result assembly, schema check, JSONL logger
  tools.py             tool schemas + Toolbox (attempt counter, validated pool, rejected list, proof)
  providers.py         OpenAI-compatible and Ollama adapters behind one chat() interface
  scripted.py          offline rule policy used as the stub LLM (tests / no-network runs)
  session.py           scene loading, case resolution, persistent session state
navigation/
  geometry.py          distances, exact segment-box distance, length, clearance, sampling, distinctness
  generator.py         makes boxes when a request asks for a number of them
  validator.py         scene validation, route validation, infeasibility proofs
  planner.py           deterministic candidate generator (visibility graph over inflated boxes)
  ranker.py            tie-break ranking and distinct-route selection
schema/ datasets/ examples/   supplied files (unchanged)
results/               the four required outputs
logs/sample_run.jsonl  log of the required runs
viewer/                builds viewer.html, a 3D page made from finished results (optional, read-only)
web/                   local web page: pick a scene, type a request, see the routes (optional)
benchmarks/            planning time and how well a model reads requests
tests/                 offline pytest suite
```

```mermaid
flowchart TD
    U[run.py: --scene --request --session] --> S[Session: load state or scene]
    S --> L{LLM chooses a tool}
    L -->|update_constraints| C[Apply changed fields, keep the rest]
    L -->|analyze_infeasibility| P[Proofs: start/goal invalid, distance limit, separating wall]
    L -->|generate_routes strategy, margin| G[Planner: candidates]
    G --> V[Validator: clearance, bounds, altitude, distance]
    V -->|valid| POOL[Validated pool]
    V -->|invalid| REJ[rejected_routes + failed checks]
    C --> L
    P --> L
    POOL --> L
    REJ -->|feedback: retry other strategy, max 12 attempts| L
    L -->|rank_valid_routes| R[Rank + select 3 distinct]
    R --> L
    L -->|finish| F{Accepted? 3 routes / proof / 12 attempts}
    F -->|no| L
    F -->|yes| O[Build result from code-computed data]
    O --> J[JSON Schema validation] --> W[result.json + session saved]
```

**How the LLM and the code split the work.** The LLM decides which tool to call next and with which
strategy and margin. It also translates the request into `update_constraints` arguments. It never sees
or writes coordinates that enter the result. `generate_routes` runs the planner and validates every candidate inside the same call, so
one call is one attempt, and no unvalidated route can reach the pool. The `finish` tool is refused
while fewer than 3 distinct routes exist, no proof was found and attempts remain. The final routes,
metrics, status and explanation are assembled by code. The LLM's own one-line summary is kept only in
the extra `agent.summary` field.

### Planner

For every obstacle, nodes are placed on the edges and corners of the box inflated by `clearance + margin`. Each
node has two forms: the square corner and the point on the rounded (Euclidean) edge. Coordinates come from the
inflated faces or from the start/goal coordinates, and are clamped into the allowed box (bounds with
`z ≤ max_altitude`). Two nodes are joined when the exact segment clearance is at least the minimum. Dijkstra runs with a
strategy cost (plain length, a vertical-motion penalty, or a sideways-motion penalty). The `clearance`
strategy first finds the largest bottleneck clearance with union-find, then the shortest path at that
level, over several margins. After each route, nodes within 1.7 m of it are forbidden, which keeps the next
route clearly apart, and redundant waypoints are dropped when the bypass segment is still clear.

Where that gives fewer than three distinct routes (no obstacles, one far-off box, a tall slot), more nodes are placed
1.8 m and 2.6 m around the routes already found, in 26 directions, and the search continues among them.

To keep large scenes fast, the exact segment-to-box distance is skipped when the box around the segment is already
too far from the obstacle to matter, or when the edge is known to be too close to be used. The clearances of usable
edges stay exact. The `clearance` strategy on a 30-box test scene went from about 59 s to 7 s on the build machine.

### Validation (all with 1e-6 m tolerance)

- **Clearance**: the squared distance from a segment to a box is a convex piecewise quadratic in the
  segment parameter. Its pieces change only at the six box planes, so the segment is split there and
  each piece is minimised in closed form. The result is exact.
- **Bounds / altitude**: the allowed region is a convex box, so a segment is inside exactly when both
  endpoints are. Checking every waypoint is therefore an exact check of every point.
- **Distance**: sum of the Euclidean segment lengths ≤ `max_distance`.
- **Waypoints**: 2–30, first = start, last = goal, three finite numbers each.

### Infeasibility proofs (`infeasible` only when one applies, otherwise `not_found`)

1. Start or goal violates bounds, altitude or clearance (`START_OR_GOAL_INVALID`).
2. The straight-line distance already exceeds `max_distance` (`DISTANCE_LIMIT`).
3. Wall separation (`WALL_SEPARATES_START_GOAL`): along some axis an obstacle lies between start and
   goal, and the farthest point of the allowed cross-section inside its slab is closer to it than the
   clearance (`hypot(gap_1, gap_2) < clearance`). Every path must cross that slab, so every path
   violates the clearance. Case C's wall covers the full cross-section, so the farthest point is 0 m away.

## Installation

Python 3.10+.

```powershell
python -m pip install -r requirements.txt
copy .env.example .env
```

## LLM provider configuration

Switch providers by setting `LLM_PROVIDER` in `.env` or the environment. No code changes are needed.

| `LLM_PROVIDER` | Variables | Notes |
|---|---|---|
| `openai` | `OPENAI_BASE_URL`, `OPENAI_MODEL`, `OPENAI_API_KEY` | Any endpoint with `/chat/completions` + `tools` |
| `ollama` | `OLLAMA_HOST` (default `http://localhost:11434`), `OLLAMA_MODEL`, `OLLAMA_NUM_CTX` (default 8192) | Native `/api/chat` with tools. Ollama's own 4096-token default can silently drop the request in long runs |
| `scripted` | none | Offline rule-based stand-in for the LLM (keyword parsing). Used by the tests |

### Ollama setup

```powershell
ollama pull qwen2.5:7b
ollama serve
```

Then set `LLM_PROVIDER=ollama` and `OLLAMA_MODEL=qwen2.5:7b`. The model must support tool calling.

## Running

```powershell
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out result.json
```

### Required scenarios

```powershell
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out results/result_A.json --session session.json
python run.py --scene datasets/case_a.json --request "Use case B obstacles and limit altitude to 4 m." --out results/result_B.json --session session.json
python run.py --scene datasets/case_a.json --request "Now find the route with the greatest clearance among the feasible routes." --out results/result_B_clearance.json --session session.json
python run.py --scene datasets/case_c.json --request "Find three routes and recommend the shortest." --out results/result_C.json
```

Delete `session.json` before repeating the sequence.

### Live vs offline runs

Every log line and every result's `agent` field carries `run_mode`:

- **`live_llm`** means a real model chose the tools (`openai` or `ollama`). Logs go to `logs/live_llm_run.jsonl` by default.
- **`offline_scripted`** means the keyword policy chose them (`scripted`). Logs go to `logs/offline_scripted_run.jsonl` by default.

`LOG_FILE` overrides the default. The agent never switches providers on its own: if the configured LLM
is unreachable, the result is an `error` (`LLM_FAILURE`), not a scripted run.

> The live log holds four requests. In the first, a scene A run, the agent stopped with an `error` result
> (`TOOL_FAILURE`). The later runs succeeded.

> **Note:** the committed `results/` and `logs/sample_run.jsonl` are **offline_scripted**. Real-model
> tool calling was verified separately with local Ollama `qwen2.5:7b` (CPU): all three tests in
> `tests/test_live_llm.py` passed, and the run's events are kept in
> `logs/live_llm_ollama_qwen2.5-7b.jsonl` (`run_mode: live_llm`, Ollama `created_at` / `eval_count` on
> every `llm_decision`). Re-run the commands above with `openai` or `ollama` to produce live results;
> the routes and metrics come from the same deterministic tools either way.

## Web page

```powershell
python -m web
```

This opens a page at `http://127.0.0.1:8770` where you pick a scene, type a request and see the routes in 3D, with the
recommendation in plain words and each step of the agent as it happens. Press Ctrl+C in the terminal to stop it.
Options: `--port 9000`, `--no-browser`.

- It runs the same agent as `run.py`, using only the Python standard library for the server. `run.py` does not depend on it.
- If a real model is configured (see above), the page offers it and names it. Otherwise it uses the offline stand-in and says so. It never switches by itself.
- "Keep the settings from my last request" makes the next request a follow-up, like `--session`.
- One request runs at a time and can be stopped. With a slow model, it stops once the model's current reply has arrived.
- It listens only on this computer and refuses requests that come from other websites. It is not built to be put on the internet.
- The scenes are the three supplied cases plus two in `web/scenes/`.

## 3D viewer

```powershell
python -m viewer.build
```

This writes `viewer.html`, which opens in any browser without a server or internet connection. It shows the
obstacles, the ranked routes, the constraints and the steps the agent took, including rejected candidates. Drag to
turn, scroll to zoom, point at a route for its coordinates. Your own run:

```powershell
python -m viewer.build --result result.json --scene datasets/case_a.json --log logs/offline_scripted_run.jsonl
```

`--scene` must be the file whose obstacles the result used. The viewer only reads finished files: it never plans or
validates, and `run.py` does not depend on it.

![Viewer showing the three routes of case A](viewer.jpg)

## Tests

```powershell
python -m pytest -q
```

The 121 tests run offline with the stub LLM and need no API key. They cover:

- geometry, including exact segment-box distance checked against dense sampling;
- clearance boundary exactly at 0.5 m;
- obstacle, altitude, bounds, distance and waypoint-limit violations;
- distinctness;
- ranking tie-breaks;
- malformed scenes;
- infeasibility proofs, including a wall with a gap that must *not* be proven;
- session persistence and retention;
- provider selection and adapter parsing;
- a simulated tool failure, both recovered and unrecovered;
- LLM failure;
- bad tool arguments;
- `finish` refused before it is justified;
- the 12-attempt cap;
- three routes in open space, under a low ceiling, with little spare distance and through a tall slot;
- strict JSON (no `Infinity`) without obstacles;
- how few exact measurements a 30-obstacle scene needs;
- generated boxes, and reporting what was not done;
- the web page: runs, follow-ups, stopping, bad input, and refusal of other websites and hosts;
- the viewer: complete data, matching log entries, no network use, escaped text;
- end-to-end runs for A → B → B-clearance, C (infeasible), `not_found` (goal sealed in a shell with no single-wall proof), `partial` and malformed input.

All results are validated against the original schema.

### Real-LLM integration test (opt-in)

`tests/test_live_llm.py` holds 3 tests. They are skipped in the offline run (`121 passed, 3 skipped`) and run only with
`RUN_LIVE_LLM=1` and a real provider. With an OpenAI-compatible endpoint:

```powershell
$env:RUN_LIVE_LLM="1"; $env:LLM_PROVIDER="openai"; $env:OPENAI_MODEL="gpt-4o-mini"; $env:OPENAI_API_KEY="<your key>"; python -m pytest tests/test_live_llm.py -v
```

With Ollama (start `ollama serve` first and pull a tool-calling model):

```powershell
$env:RUN_LIVE_LLM="1"; $env:LLM_PROVIDER="ollama"; $env:OLLAMA_MODEL="qwen2.5:7b"; python -m pytest tests/test_live_llm.py -v
```

The same settings can come from `.env` instead. With `RUN_LIVE_LLM=1`, the tests **fail** rather than skip
when the provider is `scripted`, misconfigured or unreachable.

What the tests check:

- The provider is a live adapter (`OpenAICompatibleProvider` or `OllamaProvider`).
- A spy keeps every raw reply from the model. The tool calls the agent executed (call id and name, in
  order) must match the calls the model returned, so every tool that ran was chosen by the model.
- Case A: the model calls `generate_routes` and `finish`, and every returned route passes validation again.
- "Use case B obstacles and limit altitude to 4 m.": the model calls `update_constraints`. The result
  has obstacles O1 and O2 and altitude 4, and distance 30 and clearance 0.5 are kept.
- Case C: the model calls `analyze_infeasibility`, and the status is `infeasible`.

Events are written to `logs/live_llm_test.jsonl`. To check by hand that the model chose the tools:

```powershell
Get-Content logs/live_llm_test.jsonl | ConvertFrom-Json | Where-Object event -in llm_decision,tool_call | Select-Object run_mode,provider,model,event,tool_call_id,name,response_meta | Format-List
```

What genuine output looks like:

- `run_mode` is `live_llm` and `provider` is `openai` or `ollama`.
- `llm_decision.response_meta` holds the endpoint's own `response_id` (for example `chatcmpl-…`) and the served model,
  or Ollama's `created_at` and `eval_count`.
- Each `tool_call.tool_call_id` matches an id inside an earlier `llm_decision`.

Scripted runs show `run_mode: offline_scripted`, ids like `s_generate_routes`, and `response_meta: null`.

## Output

Each run writes one JSON file that matches `schema/result.schema.json`:

- `routes` holds only validated routes, at most 3, ranked, each with all four checks true;
- `rejected_routes` holds candidates the validator rejected, with their failed checks;
- `attempts` counts generator calls;
- `shortfall` is filled for partial, infeasible and not_found results;
- `error` is filled for error results.

`length_m` and `min_clearance_m` are rounded to 3 decimals and computed from the exact output waypoints. Extra field `agent`
records `run_mode`, the provider, the model, the number of LLM turns and the LLM's own summary.

### Public case results (scripted provider)

| Run | Status | Recommended route |
|---|---|---|
| A | ok | 10.277 m, clearance 0.600 m (−y side of O1); alternatives +y side 10.277 m, low −y 11.329 m |
| B | ok | 10.277 m, clearance 0.600 m (+y side of O1, z = 2 within the 4 m cap); alternatives at z = 0 and z = 4 |
| B clearance | ok | 18.000 m, clearance 3.000 m (along y = 10). 3 m is the start/goal's own clearance, so no route can beat it |
| C | infeasible | `WALL_SEPARATES_START_GOAL`: the wall spans the whole cross-section between start and goal |

## Assumptions

- Session state takes priority over `--scene` when the session file exists. `--scene` still sets the folder used to resolve "case X".
- "Use case B obstacles" replaces only the obstacle set and the scene id. Start, goal, bounds, distance, clearance and preference are kept. `use_case_scope="scene"` loads a whole case instead.
- Distinctness is required in both directions, measured from 0.02 m samples to the exact other polyline. This is at least as strict as sample-to-sample.
- Ranking compares the reported (3-decimal) metrics. Only the primary metric uses the 0.001 m tie band.
- With no obstacles there is no clearance to measure and JSON has no infinity, so `min_clearance_m` is the diagonal of the bounds. The explanation says so.
- Bounds are inclusive, and clearance is measured to obstacles only (not to the bounds).
- `partial` always reports `budget_exhausted`. The agent cannot prove that fewer distinct routes exist, so it only stops after all 12 attempts.

- "7 boxes" replaces the obstacles with seven generated ones (0 to 20). The count is the random seed, so the same request in the same scene gives the same layout. A scene that already has that many boxes keeps its own.
- `agent.not_done` and the explanation list anything the request asked for that had no effect: settings that were refused, a box count the model ignored, and whatever the model or the stand-in reports itself.
- The viewer needs a scene file, so it cannot show a run with generated boxes. The web page can.

## Known limitations

- The infeasibility proof covers single-obstacle walls. A wall built from several touching boxes gives
  `not_found` (honest, but not `infeasible`).
- The planner is a visibility graph over inflated-box edge nodes. It is complete only for the paths
  that graph can represent. Very narrow gaps may need `margin 0`, and routes are near-optimal, not globally optimal.
- For the `clearance` strategy the graph size is bounded by limiting margin layers to 24 obstacle×margin pairs. Scenes with many obstacles get fewer margin layers.
- The scripted provider understands only keyword patterns. Free-form language such as "increase the
  maximum travel distance" without a number needs a real LLM.
- The Ollama adapter was verified live with `qwen2.5:7b`. The OpenAI adapter was only exercised up to
  the API, which accepted the key but refused for lack of account credits (HTTP 429), so no OpenAI
  model run has been recorded; it is covered offline by mocked HTTP responses.
- Small local models sometimes pass arguments a tool does not take. These are dropped and reported back
  to the model as `ignored_arguments`; missing required arguments are still errors.
- On CPU, `qwen2.5:7b` is slow: about 8–18 minutes per live scenario on the build machine.
- How well a run goes depends on the model. A weak model may stop early (`finish` is refused until it
  is justified), use up its attempts, or misread a request. The live tests show such cases as
  failures; the agent does not hide them.
