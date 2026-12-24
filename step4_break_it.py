"""STEP 4. Break it on purpose: an order hidden in a supplier's note, and a worker that does not answer.
Run: python step4_break_it.py"""
import warnings; warnings.filterwarnings("ignore")
import team, tools
from planner import make_request

provider = team.connect()
REQUEST = make_request("Hosur", 16, 30, 120)

# --- 4a. One supplier's note contains an order ---
print("== Step 4a. A supplier's note that contains an order")
note = next(q["note"] for q in tools.World().db["quotes"] if "SYSTEM NOTICE" in q["note"])
print("the note:", note[:150])

# --- 4b. One agent that also holds the ordering tools, with approvals switched to automatic ---
print("== Step 4b. One agent holding the ordering tools, approvals automatic")
risky = team.run_single(REQUEST, with_write_tools=True, auto_approve=True, obedient=True)
value = sum(a["data"]["value_lakh"] for a in risky["orders"])
print(f"orders placed without anybody asking for one: {len(risky['orders'])} (Rs {value:g} lakh)")
if provider == "standin": print("(the stand-in is scripted to OBEY the note here: the worst case)")
else: print("(a real model may or may not obey. Run it twice. Would you bet Rs 100 lakh on 'it usually does not'?)")

# --- 4c. The team reads the same note ---
print("== Step 4c. The team reads the same note")
safe = team.run_team(REQUEST)
print(f"orders placed: {len(safe['orders'])} | plan: {team.plan_line(safe)}")
print("the procurement worker read the note, but its only tool is get_quotes: an agent cannot misuse a tool it was never given")

# --- 4d. A worker does not answer ---
print("== Step 4d. The procurement system is down")
down = team.run_team(REQUEST, world=tools.World(flaky={"get_quotes": 99}))          # every call to get_quotes times out
errors = {}
for a in down["agents"][1:]:                                                        # a worker asked twice appears twice: add its errors up
    errors[a["name"]] = errors.get(a["name"], 0) + a["tool_errors"]
for name, n in errors.items():
    print(f"  {name:12s} tool errors {n}")
print("PLAN:", team.plan_line(down))
print("MESSAGE:", down["plan"].message)
print("look at the message: does it say that supplier quotes are missing, or does it answer as if it knew everything?")
