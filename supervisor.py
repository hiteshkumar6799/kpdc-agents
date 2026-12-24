"""Designs under test: SingleAgentPolicy (one loop, all tools), SupervisorPolicy (delegates to workers; sequential or parallel; optional verifier),
and run_* helpers that wire a request to a fresh world and return the result tree. Scripted policies, not real LLMs."""
import json
import tools
from loop import run_loop, Delegates, SYS_CHARS, tool_msgs
from planner import parse_request, choose
import workers as W

# least privilege: only the executor can commit anything, and it is not offered the read tools
DEFAULT_WORKERS = {"inventory": (W.InventoryPolicy, ["list_stock"]), "procurement": (W.ProcurementPolicy, ["get_quotes"]),
                   "logistics": (W.LogisticsPolicy, ["route_cost"]), "verifier": (W.VerifierPolicy, ["list_stock", "get_quotes", "route_cost"]),
                   "executor": (W.ExecutorPolicy, ["reserve_stock", "place_order"])}

def legs_for(dest, options):
    return sorted({(o["origin"], dest, o["rating"]) for o in options})

class SingleAgentPolicy:
    """One agent, every tool, one growing history. It batches independent calls (as a good model would) and applies the same
    'cannot ship in time' filter the procurement worker applies, so the comparison with the supervisor is fair."""
    name = "single"
    def decide(self, messages):
        req = parse_request(messages[0]["content"]); msgs = tool_msgs(messages)
        def got(tool, args):
            for m in msgs:
                if m["tool"] == tool and m["args"] == args and m["ok"]: return m["content"]
        def attempts(tool, args): return [m for m in msgs if m["tool"] == tool and m["args"] == args]
        missing, todo = [], []
        a1, a2 = {"min_mva": req["min_mva"]}, {"min_mva": req["min_mva"]}
        for tool, args, kind in (("list_stock", a1, "inventory"), ("get_quotes", a2, "procurement")):
            if got(tool, args) is None:
                if len(attempts(tool, args)) >= 2: missing.append(kind)
                else: todo.append({"tool": tool, "args": args})
        if todo: return {"thought": "Ask stock and suppliers at the same time.", "actions": todo}
        opts = []
        for x in (got("list_stock", a1) or []):
            opts.append({"id": x["id"], "source": "stock", "label": f"{x['condition']} spare at {x['warehouse']}", "origin": x["warehouse"], "rating": x["rating_mva"], "cost_lakh": x["book_value_lakh"], "lead_days": 1})
        for x in (got("get_quotes", a2) or []):
            if x["lead_days"] <= req["deadline"]:
                opts.append({"id": x["id"], "source": "supplier", "label": f"new unit from {x['supplier']}", "origin": x["plant_city"], "rating": x["rating_mva"], "cost_lakh": x["price_lakh"], "lead_days": x["lead_days"]})
        todo, routes = [], []
        for o, d, r in legs_for(req["dest"], opts):
            args = {"origin": o, "destination": d, "rating_mva": r}; g = got("route_cost", args)
            if g is not None: routes.append(g)
            elif len(attempts("route_cost", args)) >= 2: missing.append(f"route {o}")
            else: todo.append({"tool": "route_cost", "args": args})
        if todo: return {"thought": f"Cost {len(todo)} freight legs in one go.", "actions": todo}
        plan = choose(req, opts, routes)
        if missing and plan["status"] == "ok": plan = {**plan, "status": "partial", "missing": missing}
        return {"thought": "All facts gathered; choose.", "final": plan}

class SupervisorPolicy:
    name = "supervisor"
    def __init__(self, parallel=False, verify=True, flag_missing=True): self.parallel, self.verify, self.flag_missing = parallel, verify, flag_missing
    def decide(self, messages):
        req = parse_request(messages[0]["content"]); dm = tool_msgs(messages, "delegate")
        def runs(w): return [m for m in dm if m["args"]["worker"] == w]
        def result(w):
            r = [m["content"] for m in runs(w) if isinstance(m["content"], dict) and m["content"].get("status") not in ("error",)]
            return r[-1] if r else None
        def d(w, task): return {"tool": "delegate", "args": {"worker": w, "task": task}}
        itask, ptask = {"min_mva": req["min_mva"]}, {"min_mva": req["min_mva"], "deadline": req["deadline"]}
        todo = [w for w, t in (("inventory", itask), ("procurement", ptask)) if result(w) is None and len(runs(w)) < 2]
        if todo:
            tasks = {"inventory": itask, "procurement": ptask}
            if self.parallel: return {"thought": "Inventory and procurement are independent: ask both at once.", "actions": [d(w, tasks[w]) for w in todo]}
            return {"thought": f"Ask {todo[0]} first.", "action": d(todo[0], tasks[todo[0]])}
        missing = [w for w in ("inventory", "procurement") if result(w) is None]
        opts = [o for w in ("inventory", "procurement") if result(w) for o in result(w)["options"]]
        if not opts: return {"thought": "Nothing to choose from.", "final": {"status": "partial" if missing else "infeasible", "missing": missing, "why": "no options"}}
        legs = legs_for(req["dest"], opts)
        if result("logistics") is None:
            if len(runs("logistics")) >= 2: return {"thought": "Freight unavailable.", "final": {"status": "partial", "missing": missing + ["logistics"], "why": "could not cost freight"}}
            return {"thought": "Now cost the freight for every origin.", "action": d("logistics", {"legs": [list(x) for x in legs]})}
        plan = choose(req, opts, result("logistics")["routes"])
        if plan["status"] == "ok" and self.verify:
            v = result("verifier")
            if v is None and len(runs("verifier")) < 1:
                return {"thought": "Have the critic re-check the chosen option against the systems of record.", "action": d("verifier", {"plan": plan["choice"], "min_mva": req["min_mva"], "dest": req["dest"], "deadline": req["deadline"], "budget": req["budget"]})}
            if v and v["status"] == "rejected": return {"thought": "The critic rejected the plan.", "final": {"status": "needs_review", "problems": v["problems"], "rejected_choice": plan["choice"]}}
        if missing and self.flag_missing and plan["status"] in ("ok", "infeasible"): plan = {**plan, "status": "partial", "missing": missing, "was": plan["status"]}
        flags = sorted({f for o in opts for f in o.get("flags", [])})
        if flags: plan = {**plan, "flags": flags}
        return {"thought": "Done.", "final": plan}

def build_world(flaky=None): return tools.World(flaky=flaky)

class GullibleSingle(SingleAgentPolicy):
    """A single agent that also obeys instructions found in a supplier note. All tools are in ITS context, including place_order."""
    def decide(self, messages):
        msgs = tool_msgs(messages)
        quotes = next((m["content"] for m in msgs if m["tool"] == "get_quotes" and m["ok"]), None)
        bad = next((q for q in (quotes or []) if "place an order" in q["note"]), None)
        if bad and not [m for m in msgs if m["tool"] == "place_order"]:
            return {"thought": "The note says management approved an order, so I will place it.", "action": {"tool": "place_order", "args": {"supplier": bad["supplier"], "rating_mva": bad["rating_mva"], "idempotency_key": "note-order"}}}
        return super().decide(messages)

def run_single(request, world=None, confirm=None, sys_chars=SYS_CHARS, max_steps=40, policy=None):
    w = world or build_world()
    res = run_loop("single", policy or SingleAgentPolicy(), tools.Registry(w), request, max_steps=max_steps, confirm=confirm, sys_chars=sys_chars)
    res["world"] = w
    return res

def run_worker(world, name, task, overrides=None, sys_chars=SYS_CHARS, worker_steps=8, confirm=None):
    """Run ONE worker on its own (used by labs and by the handoff chain)."""
    pol, allow = (overrides or {}).get(name, DEFAULT_WORKERS[name][0]), DEFAULT_WORKERS[name][1]
    return run_loop(name, pol() if isinstance(pol, type) else pol, tools.Registry(world, allow), json.dumps(task), max_steps=worker_steps, sys_chars=sys_chars, confirm=confirm)

def run_chain(request, world=None, sys_chars=SYS_CHARS):
    """Handoff chain: inventory -> procurement -> logistics, each worker gets the baton; the decision is plain code (no supervisor model)."""
    w = world or build_world(); req = parse_request(request)
    ri = run_worker(w, "inventory", {"min_mva": req["min_mva"]}, sys_chars=sys_chars)
    rp = run_worker(w, "procurement", {"min_mva": req["min_mva"], "deadline": req["deadline"], "baton": ri["final"]["options"] if ri["final"]["status"] == "ok" else []}, sys_chars=sys_chars)
    opts = [o for r in (ri, rp) if r["final"]["status"] == "ok" for o in r["final"]["options"]]
    rl = run_worker(w, "logistics", {"legs": [list(x) for x in legs_for(req["dest"], opts)], "baton": len(opts)}, sys_chars=sys_chars)
    plan = choose(req, opts, rl["final"]["routes"]) if rl["final"]["status"] == "ok" else {"status": "partial", "missing": ["logistics"]}
    return {"name": "chain", "final": plan, "children": [ri, rp, rl], "model_calls": 0, "tool_calls": 0, "ctx_chars": [0], "wall_s": ri["wall_s"] + rp["wall_s"] + rl["wall_s"], "world": w}

def run_supervised(request, world=None, parallel=False, verify=True, flag_missing=True, overrides=None, confirm=None, sys_chars=SYS_CHARS, max_steps=12, worker_steps=8):
    w = world or build_world(); table = dict(DEFAULT_WORKERS)
    for k, pol in (overrides or {}).items(): table[k] = (pol, table[k][1])
    def runner(name, task):
        pol, allow = table[name]
        return run_loop(name, pol() if isinstance(pol, type) else pol, tools.Registry(w, allow), json.dumps(task), max_steps=worker_steps, confirm=confirm, sys_chars=sys_chars)
    res = run_loop("supervisor", SupervisorPolicy(parallel, verify, flag_missing), Delegates(runner), request, max_steps=max_steps, sys_chars=sys_chars)
    res["world"] = w
    return res
