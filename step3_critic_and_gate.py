"""STEP 3. Do not trust the team's answer: a critic re-reads the records, and only an approved plan is carried out.
Run: python step3_critic_and_gate.py"""
import warnings; warnings.filterwarnings("ignore")
import hashlib
import team
from planner import make_request

team.connect()
REQUEST = make_request("Hosur", 16, 30, 120)
result = team.run_team(REQUEST); plan = result["plan"]
print("PLAN:", team.plan_line(result))

# --- 3a. The critic: independent evidence ---
print("== Step 3a. The critic re-reads the records")
problems = team.critic(plan, REQUEST)                  # plain code with its OWN tool access: it does not read the team's conversation
print("the team's plan:", "no differences found" if not problems else problems)

# --- 3b. Two wrong plans, made by hand, to see the critic work (no model here) ---
print("== Step 3b. Two wrong plans, made by hand")
cheaper = plan.model_copy(update={"item_lakh": plan.item_lakh - 10, "total_lakh": plan.total_lakh - 10})
print("a plan with Rs 10 lakh shaved off :", team.critic(cheaper, REQUEST))
invented = plan.model_copy(update={"option_id": "S-HOS-16"})
print("a plan with an invented stock line:", team.critic(invented, REQUEST))

# --- 3c. The executor behind an approval gate ---
print("== Step 3c. The executor: only code acts, and only after a person approves")
if not plan.possible or problems:
    print("NOT CARRIED OUT: there is no plan that passed the critic, so nothing is offered for approval.")
else:
    key = hashlib.sha1(REQUEST.encode()).hexdigest()[:10]              # one key for one intended action
    world = result["world"]
    print("without approval :", team.execute(plan, REQUEST, world, approved=False, key=key)["error"][:72])
    print("with approval    :", team.execute(plan, REQUEST, world, approved=True, key=key)["result"])
    again = team.execute(plan, REQUEST, world, approved=True, key=key)["result"]
    print(f"approved again   : same request recognised = {again['duplicate_request']} | actions on record: {len(world.actions)}")
