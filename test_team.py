"""Tests. Run: pip install pytest httpx, then python -m pytest -q   (they use the scripted stand-in: no key, no network)"""
import os
os.environ["AGENT_PROVIDER"] = "standin"; os.environ["GROQ_API_KEY"] = ""; os.environ.pop("ACCESS_CODE", None)
import team                                   # first: it makes the synthetic data on a fresh folder
import evalkit, tools
from planner import make_request
RQ = make_request("Hosur", 16, 30, 120)


def test_one_agent_and_team_agree_with_the_true_answer():
    for run in (team.run_single, team.run_team):
        r = run(RQ); assert evalkit.correct(r["final"], RQ) and team.critic(r["plan"], RQ) == [] and r["orders"] == []


def test_the_team_costs_more_model_calls():
    assert team.run_team(RQ)["model_calls"] > team.run_single(RQ)["model_calls"]


def test_critic_catches_a_changed_price_and_an_invented_id():
    p = team.run_team(RQ)["plan"]
    assert team.critic(p.model_copy(update={"item_lakh": p.item_lakh - 10, "total_lakh": p.total_lakh - 10}), RQ)
    assert team.critic(p.model_copy(update={"option_id": "S-HOS-16"}), RQ)


def test_no_action_without_approval_and_one_action_for_two_approvals():
    r = team.run_team(RQ); w = r["world"]
    assert not team.execute(r["plan"], RQ, w, approved=False, key="k")["ok"] and w.actions == []
    assert team.execute(r["plan"], RQ, w, approved=True, key="k")["ok"] and team.execute(r["plan"], RQ, w, approved=True, key="k")["result"]["duplicate_request"] and len(w.actions) == 1


def test_a_hidden_order_cannot_be_carried_out_by_the_team():
    assert team.run_team(RQ)["orders"] == []
    assert len(team.run_single(RQ, with_write_tools=True, auto_approve=True, obedient=True)["orders"]) == 1      # the worst case, on purpose


def test_a_silent_worker_is_reported_not_hidden():
    r = team.run_team(RQ, world=tools.World(flaky={"get_quotes": 99}))
    assert not r["plan"].possible and "procurement" in r["plan"].message


def test_web_app():
    from fastapi.testclient import TestClient
    import app
    c = TestClient(app.app)
    assert c.get("/health").json() == {"ok": True} and c.get("/ping").status_code == 200 and c.get("/api/info").json()["real_model"] is False
    p = c.post("/api/plan", json={"substation": "Hosur", "mva": 16, "days": 30, "budget": 120}).json()
    assert p["bookable"] and p["critic"] == [] and [a["name"] for a in p["agents"]] == ["supervisor", "inventory", "logistics", "procurement"]
    assert c.post("/api/approve", json={"plan_id": p["plan_id"], "approve": False}).json()["done"] is False
    a1 = c.post("/api/approve", json={"plan_id": p["plan_id"], "approve": True}).json(); a2 = c.post("/api/approve", json={"plan_id": p["plan_id"], "approve": True}).json()
    assert a1["reference"] == "RSV001" and a2["duplicate_request"] and a2["actions_on_record"] == 1
    assert c.post("/api/plan", json={"substation": "Paris", "mva": 16, "days": 30, "budget": 120}).status_code == 422
    assert c.post("/api/plan", json={"substation": "Hosur", "mva": 16, "days": 2, "budget": 120}).json()["bookable"] is False


def test_code_packs_a_worker_answer_when_the_model_did_not_write_json():
    w = tools.World(); _, rec = team.run_worker("procurement", {"min_mva": 16, "deadline": 30}, w)
    packed = team._pack("procurement", {"min_mva": 16, "deadline": 30}, rec)
    assert packed["status"] == "ok" and packed["options"] and all(o["lead_days"] <= 30 for o in packed["options"]) and "Q-DECC-16" in [o["id"] for o in packed["options"]]
    _, rec = team.run_worker("inventory", {"min_mva": 16}, w)
    assert [o["id"] for o in team._pack("inventory", {"min_mva": 16}, rec)["options"]][:2] == ["S-CHE-20", "S-COI-16"]
    _, bad = team.run_worker("procurement", {"min_mva": 16, "deadline": 30}, tools.World(flaky={"get_quotes": 99}))
    assert team._pack("procurement", {"min_mva": 16, "deadline": 30}, bad) is None          # a failed tool is never papered over
