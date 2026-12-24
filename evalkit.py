"""Brute-force oracle and scenario generator. The oracle reads the raw database directly (not through the tools or the planner),
enumerating every stock line and every quote, so it can disagree with an agent design."""
import random
import grid_data as G
import tools
from planner import make_request, parse_request

DB = tools.World().db
def oracle(req):
    best, fastest, cheapest_in_time = None, None, None
    cands = []
    for s in DB["stock"]:
        if s["qty"] > 0 and s["rating_mva"] >= req["min_mva"]: cands.append((s["book_value_lakh"], 1, s["warehouse"], s["rating_mva"]))
    for q in DB["quotes"]:
        if q["rating_mva"] >= req["min_mva"]: cands.append((q["price_lakh"], q["lead_days"], q["plant_city"], q["rating_mva"]))
    rows = []
    for item, lead, origin, rt in cands:
        f = G.route_formula(origin, req["dest"], rt)
        rows.append((round(item + f["cost_lakh"], 2), lead + f["transit_days"]))
    ok = [r for r in rows if r[1] <= req["deadline"] and r[0] <= req["budget"]]
    return ("feasible", min(ok)[0]) if ok else ("infeasible", None)

HAND = [make_request("Hyderabad", 16, 30, 100), make_request("Pune", 16, 35, 100), make_request("Pune", 20, 35, 130)]   # supplier plans win here

def scenarios(n=14, seed=7, hand=True):
    r, out = random.Random(seed), (list(HAND) if hand else [])
    while len(out) < n:
        dest = r.choice(list(G.CITIES)); mva = r.choice([10, 16, 20])
        probe = {"dest": dest, "min_mva": mva, "deadline": 10 ** 6, "budget": 10 ** 6}
        # cheapest and fastest overall for this destination, from the oracle's own enumeration
        costs = []
        for s in DB["stock"]:
            if s["qty"] > 0 and s["rating_mva"] >= mva:
                f = G.route_formula(s["warehouse"], dest, s["rating_mva"]); costs.append((s["book_value_lakh"] + f["cost_lakh"], 1 + f["transit_days"]))
        for q in DB["quotes"]:
            if q["rating_mva"] >= mva:
                f = G.route_formula(q["plant_city"], dest, q["rating_mva"]); costs.append((q["price_lakh"] + f["cost_lakh"], q["lead_days"] + f["transit_days"]))
        cheapest = min(c[0] for c in costs); fastest = min(c[1] for c in costs)
        deadline = r.choice([max(2, int(fastest * 0.7)), max(2, int(fastest * 0.7)), fastest, max(3, fastest * 2), 14, 28, 35]); budget = round(cheapest * r.choice([0.7, 0.9, 1.0, 1.1, 1.5]), 1)
        out.append(make_request(dest, mva, deadline, budget))
    return out

def correct(final, request):
    req = parse_request(request); verdict, best = oracle(req)
    if verdict == "feasible": return final["status"] == "ok" and abs(final["choice"]["total_lakh"] - best) < 0.006
    return final["status"] == "infeasible"
