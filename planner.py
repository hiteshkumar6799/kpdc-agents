"""Request parsing and the pure decision function shared by every design (so designs differ in HOW they get facts, not in the rule)."""
import re
REQ = re.compile(r"Substation (?P<dest>[A-Za-z]+) lost a (?P<mva>\d+) MVA transformer\. Restore within (?P<days>\d+) days, budget Rs (?P<b>[\d.]+) lakh")

def make_request(dest, mva, days, budget):
    return f"Substation {dest} lost a {mva} MVA transformer. Restore within {days} days, budget Rs {budget:g} lakh. A larger rating may be used."

def parse_request(text):
    m = REQ.search(text)
    return None if not m else {"dest": m["dest"], "min_mva": int(m["mva"]), "deadline": int(m["days"]), "budget": float(m["b"])}

def choose(req, options, routes):
    """options: stock and quote rows already normalised by the workers; routes: freight rows. Returns the plan the supply desk would propose."""
    rmap = {(r["origin"], r["rating_mva"]): r for r in routes}
    cands = []
    for o in options:
        r = rmap.get((o["origin"], o["rating"]))
        if r is None: continue
        cands.append({"option_id": o["id"], "source": o["source"], "label": o["label"], "origin": o["origin"], "rating_mva": o["rating"],
                      "item_lakh": o["cost_lakh"], "lead_days": o["lead_days"], "route_id": r["id"], "freight_lakh": r["cost_lakh"], "transit_days": r["transit_days"],
                      "total_lakh": round(o["cost_lakh"] + r["cost_lakh"], 2), "days": o["lead_days"] + r["transit_days"]})
    ok = [c for c in cands if c["days"] <= req["deadline"] and c["total_lakh"] <= req["budget"]]
    if ok: return {"status": "ok", "choice": min(ok, key=lambda c: (c["total_lakh"], c["days"], c["option_id"]))}
    if not cands: return {"status": "infeasible", "why": "no usable option"}
    in_time = [c for c in cands if c["days"] <= req["deadline"]]
    if in_time:
        c = min(in_time, key=lambda c: (c["total_lakh"], c["option_id"]))
        return {"status": "infeasible", "why": f"cheapest in-time option is Rs {c['total_lakh']:g} lakh, Rs {round(c['total_lakh'] - req['budget'], 2):g} lakh over budget", "closest": c}
    c = min(cands, key=lambda c: (c["days"], c["total_lakh"], c["option_id"]))
    return {"status": "infeasible", "why": f"fastest option takes {c['days']} days, {c['days'] - req['deadline']} days late", "closest": c}
