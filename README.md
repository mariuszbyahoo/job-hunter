# Job Hunter

Semi-automated local macOS assistant that **autonomously discovers**, evaluates, and prepares applications for both **Software Engineer roles** and **freelance coding gigs / contract development tasks**.

## Key Features

- **Autonomous Web Discovery (Zero-Login APIs + Skill-Driven Web Search):**
  - Fetches live listings across **Remotive API**, **Arbeitnow API**, **We Work Remotely RSS feeds** (plus optional custom RSS feeds), and **skill-driven Web Search** (free DuckDuckGo via `ddgs`, or Tavily Search when `TAVILY_API_KEY` is set).
  - Generates targeted search queries directly from your resume + `candidate.json` stack and freelance services covering both SWE roles and freelance coding gigs.
  - Fault-isolated per provider: if one API, RSS feed, or search query fails or times out, a warning is logged and discovery continues cleanly with the remaining providers.
  - Persistent SQLite deduplication (`.cache/seen_opportunities.db`) ensures previously evaluated URLs/IDs are never re-evaluated unless `--ignore-seen` is passed, with `--max-results` capping LLM cost per run.
- **Direct PDF Resume Extraction (`cv.txt` Optional):** Automatically extracts text from your PDF resume (via `pypdf`) and merges it with structured preferences/constraints from `candidate.json`. `cv.txt` is completely optional and never required.
- **Content-Based Evaluation (Never Title-Only):** Every opportunity is evaluated against its **full description**, requirements, and compensation/budget using Gemini (`gemini-3.5-flash-lite` Structured Outputs) against your merged resume + `candidate.json`.
- **Dynamic Multimodal Form Filling (No Hardcoded Selectors):** Uses Playwright Chromium (`headless=False` + persistent `./pw_chrome_profile`) to scan interactive controls across the main document and all accessible `<iframe>` elements, tags them with temporary `data-ai-field-id` attributes (`f_0`, `f_1`, ...), and sends a viewport screenshot + control metadata + candidate/opportunity context to Gemini.
- **Strict Safety & Truthfulness Guardrails:**
  - **Never clicks final submit/apply/send buttons** (`Submit`, `Apply`, `Send`, `Wyślij`, `Zgłoś`, `Aplikuj`, etc.) — enforced in prompts, DOM inspection, and code-level guardrails (`src/browser/safety.py`).
  - **Never fabricates facts:** Gemini is instructed not to invent experience, skills, rates, or timelines missing from your resume or `candidate.json`, pausing for human review instead.
- **macOS Notification & Human Handoff:** Sends a native macOS notification (`osascript` with `sound name "Glass"`), prints a full review summary in the terminal, and pauses at `input()` so you can inspect every field and click Submit manually.

## Project Layout

```text
job-hunter/
├── job-hunter.py                 # Clean CLI entry point
├── requirements.txt              # Python dependencies (google-genai, playwright, pydantic, pypdf, ddgs)
├── .env.example                  # Environment variable template
├── .gitignore                    # Ignores .env, .venv/, .cache/, pw_chrome_profile/, candidate.json, *.pdf, cv.txt
├── candidate.sample.json         # Template for your local candidate.json (copy & customize)
├── data/
│   └── opportunities.sample.json # Sample SWE roles & freelance coding gig for offline testing
├── src/
│   ├── config.py                 # Configuration, constants, .env loading & validation
│   ├── candidate_loader.py       # PDF resume auto-discovery, pypdf extraction & profile merging
│   ├── models.py                 # Domain dataclasses (Opportunity, CandidateProfile, CandidateContext)
│   ├── schemas.py                # Pydantic Structured Output schemas for Gemini
│   ├── sources.py                # Manual/file/feed OpportunitySource implementations
│   ├── evaluator.py              # Content-based Gemini evaluator (never title-only)
│   ├── notifier.py               # macOS osascript notifier
│   ├── runner.py                 # End-to-end orchestration & human-in-the-loop handoff
│   ├── discovery/
│   │   ├── base.py               # OpportunityProvider protocol, DiscoveryConfig, URL normalization
│   │   ├── query_builder.py      # Generates SWE + freelance gig search queries from candidate skills
│   │   ├── api_providers.py      # Remotive API, Arbeitnow API, We Work Remotely RSS providers
│   │   ├── search_provider.py    # WebSearchProvider (DuckDuckGo via ddgs or optional Tavily API)
│   │   ├── store.py              # SQLite SeenOpportunityStore (.cache/seen_opportunities.db)
│   │   └── orchestrator.py       # OpportunityDiscovery (fault isolation, round-robin, dedupe, capping)
│   └── browser/
│       ├── dom_inspector.py      # Main-document + iframe control discovery & tagging
│       ├── form_planner.py       # Multimodal Gemini step planner (screenshot + controls)
│       ├── form_executor.py      # Playwright action executor (frame-targeted)
│       └── safety.py             # Submission guardrail blocking final submit/apply/send clicks
└── tests/                        # Offline unit tests (unittest)
```

## macOS Setup

Requires **Python 3.11+**.

```bash
cd job-hunter

# 1. Create and activate a Python 3.11+ virtual environment
python3.12 -m venv .venv
source .venv/bin/activate

# 2. Install Python dependencies (includes pypdf and ddgs for web search)
pip install --upgrade pip
pip install -r requirements.txt

# 3. Install Playwright Chromium browser
playwright install chromium

# 4. Configure environment variables & candidate profile
cp .env.example .env
cp candidate.sample.json candidate.json
# Edit .env (set GEMINI_API_KEY) and candidate.json (set your real details), and place your PDF resume in the project root
```

## Running Autonomous Discovery

Autonomous web discovery is enabled via `--discover` (and is also the default when no local `--opportunities`, `--feed`, or `--description-file` flag is passed).

### 1. Autonomous Dry-Run (Evaluate Until 10 Qualified Matches, No Browser)

```bash
python job-hunter.py --discover --target-matches 10 --max-evaluations 50 --evaluate-only
```

*(Or simply `python job-hunter.py --evaluate-only`, which defaults to autonomous discovery, stops once 10 `should_apply=True` matches are collected, and enforces a 50-evaluation safety cap.)*

### 2. Autonomous Discovery with Specific Providers

```bash
# Public remote SWE APIs + RSS only
python job-hunter.py --discover --providers remotive,arbeitnow,weworkremotely --max-results 12 --evaluate-only

# Skill-driven freelance & SWE web search only (DuckDuckGo or Tavily)
python job-hunter.py --discover --providers web_search --max-results 8 --evaluate-only
```

### 3. Autonomous Live Semi-Automated Form Filling

Discovers new listings, evaluates full descriptions against your PDF + `candidate.json`, opens Chromium only for matches scoring `>= 70`, fills fields + attaches your PDF resume, notifies you on macOS, and stops before Submit:

```bash
python job-hunter.py --discover --max-results 10 --min-score 70
```

### 4. Re-Evaluate Previously Seen Listings

```bash
python job-hunter.py --discover --max-results 5 --ignore-seen --evaluate-only
```

### 5. Optional `discovery` Section in `candidate.json`

You can configure default providers, custom RSS feeds, custom search queries, or `max_results` inside `candidate.json`:

```json
"discovery": {
  "enabled_providers": ["remotive", "arbeitnow", "weworkremotely", "web_search"],
  "extra_rss_feeds": ["https://example.com/custom-gigs.rss"],
  "custom_queries": ["freelance .NET Stripe integration contract remote"],
  "max_results": 12
}
```

## Manual / File Modes (Backward Compatible)

```bash
# Offline sample JSON dry run
python job-hunter.py --opportunities data/opportunities.sample.json --evaluate-only

# Single description file + apply URL
python job-hunter.py \
  --description-file ./opportunity.txt \
  --apply-url "https://example.com/apply" \
  --title "Senior Backend Engineer" \
  --organization "Client Co"

# Custom RSS / Atom feed
python job-hunter.py --feed "https://example.com/jobs.rss" --evaluate-only
```

## Adding a Custom Discovery Provider

Implement the `OpportunityProvider` protocol in `src/discovery/base.py` without touching the evaluator or browser pipeline:

```python
from src.models import CandidateContext, Opportunity

class MyGigBoardProvider:
    @property
    def provider_name(self) -> str:
        return "my_gig_board"

    def discover(self, candidate_context: CandidateContext, *, limit: int = 15) -> list[Opportunity]:
        # Fetch raw listings and return normalized Opportunity items with full descriptions.
        return []
```

## Local Development RAG (MCP Server)

`job-hunter` includes a local **Development RAG** MCP server (`tools/dev_rag_mcp.py`) powered by embedded **ChromaDB** (`PersistentClient` in `.cache/dev_rag_chroma/`) and **FastMCP** over `stdio` (zero external API keys or Gemini quota required). It indexes `src/`, `tests/`, `docs/SYSTEM_REFERENCE.md`, `AGENTS.md`, and `logs/*.log` incrementally via SHA-256 hashes while strictly excluding `.env`, `pw_chrome_profile/`, `candidate.json`, `*.pdf`, and `*.db`.

Exposed MCP tools:
- `search_project(query, source_types=None, top_k=6)` — symbol-aware hybrid semantic search over code, tests, docs, and logs.
- `summarize_log_issues(limit_files=5)` — deterministic parser summarizing dead/404/410 domains, Cloudflare hits, HTTP 429/503 counts, top pre-filter reasons, and run totals.
- `reindex_project()` — incremental SHA-256 re-index returning added/updated/deleted/unchanged chunk stats.

Register the MCP server in Antigravity:

```json
{
  "mcpServers": {
    "job-hunter-dev-rag": {
      "command": "/Users/mariuszbudzisz/dev/job-hunter/.venv/bin/python",
      "args": [
        "/Users/mariuszbudzisz/dev/job-hunter/tools/dev_rag_mcp.py"
      ]
    }
  }
}
```

Build or refresh the local vector index directly from the terminal:

```bash
python tools/dev_rag_mcp.py --reindex-only
```

## Running Unit Tests

All unit tests run completely offline using mocks and temporary directories:

```bash
python -m unittest discover -s tests -v
```
