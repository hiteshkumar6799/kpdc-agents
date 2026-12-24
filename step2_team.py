"""STEP 2. The same request with a TEAM: a supervisor that delegates to three workers. A worker is just another agent, reached through a tool.
Run: python step2_team.py"""
import warnings; warnings.filterwarnings("ignore")
import team
from planner import make_request

team.connect()
REQUEST = make_request("Hosur", 16, 30, 120)

# --- 2a. Run the team ---
print("== Step 2a. The supervisor and its workers")
print("REQUEST:", REQUEST)
result = team.run_team(REQUEST)                        # open team.py and read run_team: the supervisor's only tools are delegate and a calculator
supervisor, workers = result["agents"][0], result["agents"][1:]
for i, s in enumerate(supervisor["steps"], 1):
    what = f"delegate to {s['args']['worker']}" if s["tool"] == "delegate" else s["tool"]
    print(f"  supervisor step {i}: {what} -> {'ok' if s['ok'] else 'ERROR'}")
print("PLAN:", team.plan_line(result))

# --- 2b. Who saw how much, and who may touch what ---
print("== Step 2b. Who saw how much, and who may touch what")
print(f"{'agent':12s} {'model calls':>11s} {'tool calls':>10s} {'biggest message':>16s}   tools")
for a in result["agents"]:
    allowed = "delegate, cost_table" if a["name"] == "supervisor" else ", ".join(team.TOOLS_OF[a["name"]])
    print(f"{a['name']:12s} {a['model_calls']:>11d} {a['tool_calls']:>10d} {max(a['chars'] or [0]):>16,d}   {allowed}")
print("nobody above holds reserve_stock or place_order: those belong to the executor, which is code behind a person's approval (Step 3)")

# --- 2c. The bill, next to the single agent ---
print("== Step 2c. The bill, next to one agent")
single = team.run_single(REQUEST)
print(f"one agent : {team.plan_line(single)} | model calls {single['model_calls']:2d} | characters sent {single['chars']:,}")
print(f"the team  : {team.plan_line(result)} | model calls {result['model_calls']:2d} | characters sent {result['chars']:,}")
print(f"the team used {result['model_calls'] / max(1, single['model_calls']):.1f} times the model calls and {result['chars'] / max(1, single['chars']):.1f} times the characters")
