# ✈️ TripMate AI — Multi-Agent Travel Planner

An AI travel planner that turns a natural-language trip request into a complete, weather-conscious, budget-conscious travel plan using a 6-agent LangGraph workflow — covering flights, hotels, day-by-day itinerary, weather considerations, and budget optimization.

---

## 🌟 Key Features

A 6-agent pipeline coordinates the full planning process:

```
Flight Agent → Hotel Agent → Itinerary Agent → Weather Agent → Budget Agent → Final Response Agent
```

**Standout agents:**

- **🌦️ Weather Agent** — Fetches a 7-day forecast for the destination using the free [Open-Meteo API](https://open-meteo.com/) (no API key required) and flags itinerary items that may be weather-sensitive (e.g., outdoor museums, beach days).
- **💰 Budget Agent** — Reviews the full plan (flights, hotel, itinerary) against the user's stated budget and suggests specific, concrete cost-saving swaps rather than a generic cost table.

Both agents' outputs are explicitly woven into the final formatted response as their own dedicated sections — **"Weather Considerations"** and **"Estimated Budget & Cost-Saving Analysis"** — with the final agent's prompt specifically instructed to surface and use this data rather than fall back on generic output.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────┐
│         FastAPI Web Interface (app.py)       │
└──────────────────┬────────────────────────────┘
                    │
┌──────────────────▼────────────────────────────┐
│     LangGraph Travel Workflow (backend.py)     │
└──────────────────┬────────────────────────────┘
                    │
┌─────────┼─────────┬──────────┬──────────┬───────────┐
▼         ▼         ▼          ▼          ▼           ▼
Flight    Hotel   Itinerary   Weather    Budget     Final
Agent     Agent     Agent      Agent      Agent    Response
```

- **Flight Agent** — AviationStack API
- **Hotel Agent** — Tavily search
- **Itinerary Agent** — Groq LLM (`openai/gpt-oss-120b`)
- **Weather Agent** — Open-Meteo API
- **Budget Agent** — Groq LLM, budget-focused analysis
- **Final Response Agent** — Groq LLM, formats everything into a structured report
- **Persistence** — PostgreSQL (via [Neon](https://neon.tech), pooled connection), so conversations are checkpointed by thread ID

---

## 🛠️ Tech Stack

- Python 3.10+
- FastAPI + Jinja2 frontend
- LangGraph + LangChain
- Groq LLMs (`openai/gpt-oss-120b`)
- PostgreSQL (Neon, serverless)
- Tavily API (hotel search)
- AviationStack API (flight search)
- Open-Meteo API (weather — free, no key)

---

## 📸 Demo

**Landing page:**

![Homepage](screenshots/homepage.png)

**Generated travel plan (Weather + Budget sections included):**

![Generated Plan](screenshots/generated-plan.png)

**[View a full sample itinerary (PDF)](screenshots/sample-itinerary.pdf)** — includes Trip Summary, Flight Info, Hotel Suggestions, Day-by-Day Itinerary, Weather Considerations, Budget Analysis, and Final Recommendations.

---

## ⚠️ Challenges & Fixes (Real Debugging Log)

Several real issues came up while building and running this project:

1. **`xxhash` DLL blocked by a Windows Application Control policy** — `langgraph`'s dependency on `xxhash` failed to import on a locked-down machine. Fixed by forcing a binary-only install (`pip install --only-binary :all: xxhash`) instead of building from source.
2. **Neon database "scale to zero" causing dropped connections** — the app's single persistent PostgreSQL connection failed with `SSL connection has been closed unexpectedly` after the database went idle. Fixed by switching to Neon's **pooled connection string**.
3. **Groq deprecated `llama-3.3-70b-versatile`** — the model originally used no longer exists. Migrated to Groq's recommended replacement, `openai/gpt-oss-120b`.
4. **Token-per-minute rate limit exceeded** — with 6 agents accumulating context across the pipeline, the final agent's prompt occasionally exceeded the free-tier TPM limit.
5. **New agent data silently ignored by the final agent** — after adding the Weather and Budget agents, their output wasn't appearing in the final report even though it was correctly passed into the prompt. The root cause: the final agent's *output format instructions* still only listed the original sections, so the LLM ignored the extra data. Fixed by explicitly adding "Weather Considerations" and "Estimated Budget & Cost-Saving Analysis" to the required section list.

---

## 📋 Prerequisites

- Python 3.10+
- A PostgreSQL database (Neon free tier recommended)
- API keys for:
  - Groq
  - Tavily
  - AviationStack

## 🔑 Environment Variables

Create a `.env` file:

```
DATABASE_URL=your_neon_pooled_connection_string
GROQ_API_KEY=your_groq_api_key
AVIATIONSTACK_API_KEY=your_aviationstack_api_key
TAVILY_API_KEY=your_tavily_api_key
DEFAULT_ORIGIN_IATA=DAC
```

## 🚀 Installation & Running

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS/Linux

pip install -r requirements.txt
python app.py
```

Visit `http://127.0.0.1:8000/`
