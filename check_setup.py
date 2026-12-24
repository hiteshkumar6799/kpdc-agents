"""SETUP CHECK. Run this BEFORE the first class. It tells you, line by line, what is ready and what to fix.
Run: python check_setup.py"""
import importlib.util, json, os, pathlib, shutil, sys, urllib.request
HERE = pathlib.Path(__file__).resolve().parent
results = []
def line(ok, name, fix=""):
    results.append(ok); print(("PASS  " if ok else "FAIL  ") + name + ("" if ok or not fix else f"\n      FIX: {fix}")); return ok

line(sys.version_info >= (3, 10), f"Python {sys.version_info.major}.{sys.version_info.minor} (3.10 or newer is needed)", "Install Python 3.10 or newer and make a new virtual environment.")
missing = [m for m in ("langchain", "langgraph", "langchain_groq", "fastapi", "uvicorn") if importlib.util.find_spec(m) is None]
if not line(not missing, "the packages are installed", f"pip install -r requirements.txt   (missing: {', '.join(missing)})"): sys.exit("NOT READY: install the packages, then run this check again.")
line(shutil.which("git") is not None, "Git is installed (needed on Day 2)", "Install Git from git-scm.com.")
line((HERE / ".env").exists(), "the .env file exists", "Copy .env.example to .env (same folder).")
import warnings; warnings.filterwarnings("ignore")
import team
team.load_env()
provider = os.environ.get("AGENT_PROVIDER", "").lower()
line(provider in ("groq", "anthropic", "ollama", "standin", "selftest"), f"AGENT_PROVIDER is '{provider}'", "In .env set AGENT_PROVIDER=groq")
if provider == "anthropic": line(bool(team.anthropic_key()), "an Anthropic key is in .env", "Create a key at console.anthropic.com and put it after ANTHROPIC_API_KEY= in .env")
if provider == "groq": line(bool(team.groq_key()), "a Groq key is in .env", "Create a key at console.groq.com and put it after GROQ_API_KEY= in .env")
answers = False
if all(results):
    try: team.connect(quiet=True); answers = True
    except SystemExit as e: reason = str(e).splitlines()[0][:170]
    line(answers, "the model answers" + (f" ({team.model_name(team._state['provider'])})" if answers else ""), "" if answers else reason)
if answers:
    import tools
    try:
        reply = team.model_for("single").bind_tools(team.lc_tools(tools.Registry(tools.World(), team.TOOLS_OF["single"]), team.TOOLS_OF["single"])).invoke(
            "Substation Hosur lost a 16 MVA transformer. Restore within 30 days, budget Rs 120 lakh. A larger rating may be used.")
        can_call = bool(getattr(reply, "tool_calls", None))
    except Exception as e: can_call = False
    line(can_call, "the model can ask for a tool" + (f" (it asked for {reply.tool_calls[0]['name']})" if can_call else ""), "This model does not support tool calling. In .env set GROQ_MODEL to one that does.")
print()
try:
    with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2) as r: names = [m["name"] for m in json.load(r).get("models", [])]
    print("OPTIONAL fallback (Ollama): running; models pulled:", ", ".join(names) or "none")
except Exception: print("OPTIONAL fallback (Ollama): not running on this laptop. That is fine if Groq passed above.")
print("OPTIONAL Docker on this laptop:", "found" if shutil.which("docker") else "not found. That is fine: on Day 2 the image is built in AWS CloudShell.")
print()
print("READY for Day 1" if all(results) and answers else "NOT READY: fix the FAIL lines above, then run this check again.")
