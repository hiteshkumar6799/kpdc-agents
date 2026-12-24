"""STEP 1. Start with ONE agent that has every read tool. If one agent is enough, you do not need a team.
Run: python step1_one_agent.py"""
import warnings; warnings.filterwarnings("ignore")
import team
from planner import make_request

team.connect()
REQUEST = make_request("Hosur", 16, 30, 120)          # substation, rating in MVA, deadline in days, budget in Rs lakh

print("== Step 1a. One agent, three read tools")
print("REQUEST:", REQUEST)
result = team.run_single(REQUEST)
agent = result["agents"][0]
for i, s in enumerate(agent["steps"], 1):
    print(f"  {i:2d}. {s['tool']}({s['args'] if s['tool'] != 'cost_table' else '...'}) -> {'ok' if s['ok'] else 'ERROR'}")
print("PLAN:", team.plan_line(result))
print("MESSAGE:", result["plan"].message)

print("== Step 1b. What it cost")
print(f"model calls: {agent['model_calls']} | tool calls: {agent['tool_calls']} | characters sent at each call: {agent['chars']}")
print(f"the last call alone carried {agent['chars'][-1]:,} characters: every fact the agent gathered sits in ONE conversation")
print("tools this one agent may use:", ", ".join(team.TOOLS_OF["single"]) + ", cost_table")
