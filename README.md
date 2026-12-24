# KPDC Supply Desk: a team of AI agents

A substation loses a transformer. A **supervisor** agent hands the work to three **worker** agents (inventory, procurement, logistics),
a **critic** written in code re-reads the records, and an **executor** written in code reserves stock or places an order, only after a person approves.

KPDC is fictional. All stock, quotes, routes and prices are synthetic. Nothing is really reserved or ordered.

## Run it on a laptop

```
python -m venv .venv            then activate it (Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example to .env and put your Groq key in it
python check_setup.py
python step1_one_agent.py       ... to step5_compare.py   (Day 1)
python -m uvicorn app:app --reload        then open http://127.0.0.1:8000   (Day 2)
```

## Run it as a container

```
docker build -t kpdc-agents .
docker run -p 8080:8080 kpdc-agents                                   # the scripted stand-in (not an LLM)
docker run -p 8080:8080 -e GROQ_API_KEY=... -e ACCESS_CODE=... kpdc-agents    # a real model, behind an access code
```

## Files

| File | What it is |
|---|---|
| `team.py` | the whole design: who may use which tool, the prompts, the supervisor, the workers, the critic, the executor |
| `step1` to `step5` | Day 1, one idea each |
| `app.py`, `static/index.html` | Day 2: the API and the page |
| `Dockerfile`, `.dockerignore` | Day 2: the container image |
| `grid_data.py`, `tools.py`, `planner.py`, `loop.py`, `workers.py`, `supervisor.py`, `evalkit.py` | the synthetic data, the tool layer and the scoring, unchanged from the classroom package |
| `test_team.py` | tests (`pip install pytest httpx`, then `python -m pytest -q`) |

## Which model runs

| Setting | Result |
|---|---|
| `GROQ_API_KEY` set | every agent runs on a real model through Groq (`GROQ_MODEL`) |
| `AGENT_PROVIDER=anthropic` and `ANTHROPIC_API_KEY` | every agent runs on a real model through Anthropic (`ANTHROPIC_MODEL`); install `langchain-anthropic` first |
| `AGENT_PROVIDER=ollama` | laptop fallback: a Llama model through Ollama |
| no key (the web app only) | a scripted stand-in, which is NOT an LLM. The badge on the page says so. |

A key is a password. It never goes into code, GitHub, a container image, a chat or a screenshot. `.env` is listed in `.gitignore` and `.dockerignore`.

## Limits

Synthetic data. Plans and actions are kept in memory and are lost on a restart. No user accounts. One access code for everybody.
