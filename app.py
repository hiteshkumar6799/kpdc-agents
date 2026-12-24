"""KPDC Supply Desk on the web: the team of agents of team.py behind a small API, with one web page in front of it.
KPDC is FICTIONAL and all data is SYNTHETIC. Nothing is really reserved or ordered.

On your laptop:   python -m uvicorn app:app --reload          then open http://127.0.0.1:8000
In a container:   docker build -t kpdc-agents .   then   docker run -p 8080:8080 kpdc-agents          (see Dockerfile)

WHICH MODEL (environment variables: a .env file on your laptop, the service's settings on AWS):
  GROQ_API_KEY set     every agent of the team runs on a REAL model through Groq
  ANTHROPIC_API_KEY    the same through Anthropic (set AGENT_PROVIDER=anthropic; needs langchain-anthropic, see requirements.txt)
  no key               the scripted stand-in (NOT an LLM), so the page always works. The badge on the page says which one is running.
ACCESS_CODE set        the page asks for this code before it runs the team (use it with a real key: every run spends your quota)."""
import hashlib, os, pathlib, threading, time, uuid
from collections import OrderedDict, deque
from typing import Optional
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
import grid_data, team, tools
from planner import make_request

HERE = pathlib.Path(__file__).resolve().parent
CITIES, RATINGS = list(grid_data.CITIES), grid_data.RATINGS

# --- 1. Which model? A real one if there is a key, the stand-in if not ----------------------------------------------------------
team.load_env()
NOTE = ""
wanted = os.environ.get("AGENT_PROVIDER", "").lower() or ("groq" if team.groq_key() else "anthropic" if team.anthropic_key() else "standin")
if (wanted == "groq" and not team.groq_key()) or (wanted == "anthropic" and not team.anthropic_key()): wanted = "standin"
try:
    PROVIDER = team.connect(wanted, quiet=True)
except SystemExit as e:                                             # a wrong key or model name: say so on the page, do not crash
    NOTE = f"The real model could not be used, so the stand-in is running. Reason: {str(e).splitlines()[0][:220]}"
    PROVIDER = team.connect("standin", quiet=True)
REAL = PROVIDER != "standin"
MODEL = f"{PROVIDER.capitalize()}: {team.model_name(PROVIDER)}" if REAL else "scripted stand-in (not a real LLM)"
ACCESS_CODE = os.environ.get("ACCESS_CODE", "").strip()
MAX_PER_MINUTE = int(os.environ.get("MAX_PLANS_PER_MINUTE", 4))    # a team costs about three times the model calls of one agent
recent, lock = deque(), threading.Lock()
PLANS = OrderedDict()                                              # plan_id -> what the Approve button needs. In memory: lost on restart.
app = FastAPI(title="KPDC Supply Desk (fictional)")


class Fault(BaseModel):
    substation: str
    mva: int
    days: int = Field(ge=1, le=120)
    budget: float = Field(ge=1, le=1000)


class Approval(BaseModel):
    plan_id: str
    approve: bool


def guard(code):
    if ACCESS_CODE and code != ACCESS_CODE: raise HTTPException(401, "Wrong or missing access code.")
    if REAL:
        with lock:
            now = time.time()
            while recent and now - recent[0] > 60: recent.popleft()
            if len(recent) >= MAX_PER_MINUTE: raise HTTPException(429, f"Too many requests: at most {MAX_PER_MINUTE} plans a minute. Wait a little and try again.")
            recent.append(now)


# --- 2. The page and the facts it needs --------------------------------------------------------------------------------------------
@app.get("/")
def page(): return FileResponse(HERE / "static" / "index.html")
@app.get("/health")
@app.get("/ping")
def health(): return {"ok": True}
@app.get("/favicon.ico", include_in_schema=False)
def favicon(): return Response(status_code=204)
@app.get("/api/info")
def info(): return {"model": MODEL, "real_model": REAL, "note": NOTE, "cities": CITIES, "ratings": RATINGS, "needs_access_code": bool(ACCESS_CODE)}


# --- 3. Plan: run the TEAM, then let the critic re-read the records ---------------------------------------------------------------
@app.post("/api/plan")
def plan(f: Fault, x_access_code: Optional[str] = Header(default=None)):
    if f.substation not in CITIES: raise HTTPException(422, f"Choose a substation from: {', '.join(CITIES)}")
    if f.mva not in RATINGS: raise HTTPException(422, f"Choose a rating from: {RATINGS}")
    guard(x_access_code)
    request = make_request(f.substation, f.mva, f.days, f.budget)
    result = team.run_team(request)                                # the supervisor delegates to the workers
    p = result["plan"]
    problems = team.critic(p, request)                             # code with its own access to the data
    bookable = p.possible and not problems
    plan_id = uuid.uuid4().hex[:12]
    if bookable:
        PLANS[plan_id] = {"plan": p, "request": request, "world": result["world"], "clicks": 0, "key": hashlib.sha1((plan_id + request).encode()).hexdigest()[:10]}
        while len(PLANS) > 200: PLANS.popitem(last=False)
    def short(v): return v if not isinstance(v, (list, dict)) or len(str(v)) < 400 else (f"{len(v)} rows, first: {v[0]}" if isinstance(v, list) and v else str(v)[:400])
    agents = [{**{k: a[k] for k in ("name", "model_calls", "tool_calls", "tool_errors", "error")}, "biggest_message": max(a["chars"] or [0]),
               "tools": "delegate, cost_table" if a["name"] == "supervisor" else ", ".join(team.TOOLS_OF[a["name"]]),
               "steps": [{"tool": s["tool"], "args": s["args"] if s["tool"] != "cost_table" else {"rows": len(s["args"].get("rows", []))}, "ok": s["ok"], "result": short(s["result"])} for s in a["steps"]]} for a in result["agents"]]
    return {"plan_id": plan_id, "request": request, "fault": f.model_dump(), "model": MODEL, "plan": p.model_dump(), "critic": problems, "bookable": bookable,
            "agents": agents, "model_calls": result["model_calls"], "tool_calls": result["tool_calls"], "chars": result["chars"]}


# --- 4. Approve: only the executor acts, and only after a person says yes ---------------------------------------------------------
@app.post("/api/approve")
def approve(a: Approval, x_access_code: Optional[str] = Header(default=None)):
    if ACCESS_CODE and x_access_code != ACCESS_CODE: raise HTTPException(401, "Wrong or missing access code.")
    p = PLANS.get(a.plan_id)
    if p is None: raise HTTPException(404, "This plan is not on record (it did not pass the critic, or the app restarted). Plan again.")
    out = team.execute(p["plan"], p["request"], p["world"], approved=a.approve, key=p["key"])
    on_record = len(p["world"].actions)
    if not out["ok"]: return {"done": False, "message": out["error"], "actions_on_record": on_record}
    p["clicks"] += 1; r = out["result"]
    return {"done": True, "reference": r.get("reservation_id") or r.get("order_id"), "kind": "reservation" if "reservation_id" in r else "purchase order", "value_lakh": r["value_lakh"],
            "duplicate_request": bool(r.get("duplicate_request")), "approved_clicks": p["clicks"], "actions_on_record": on_record}
