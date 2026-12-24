"""Tools for the KPDC supply desk and a Registry that validates every call, returns errors as data, and can be limited to an allow-list
(each worker agent only gets the tools of its own job). Side-effect tools need human approval and an idempotency key."""
import json, pathlib
import grid_data as G
DATA = pathlib.Path(__file__).resolve().parent / "data" / "grid.json"

class World:
    def __init__(self, db=None, flaky=None):
        self.db = db if db is not None else json.loads(DATA.read_text(encoding="utf-8"))
        self.actions = []                       # reservations and orders that really happened
        self.fail_next = dict(flaky or {})      # {"get_quotes": 2} -> the first 2 calls time out
        self.log = []

def _city(w, c):
    if c not in w.db["cities"]: raise ValueError(f"unknown city '{c}'. Valid cities: {', '.join(w.db['cities'])}")
    return c
def _rating(r):
    if r not in G.RATINGS: raise ValueError(f"rating {r} MVA is not stocked or quoted; valid ratings are {G.RATINGS}")
    return r

def list_stock(w, min_mva):
    _rating(min_mva)
    return [{"id": f"S-{s['warehouse'][:3].upper()}-{s['rating_mva']}", "warehouse": s["warehouse"], "rating_mva": s["rating_mva"], "qty": s["qty"],
             "condition": s["condition"], "book_value_lakh": s["book_value_lakh"]} for s in w.db["stock"] if s["qty"] > 0 and s["rating_mva"] >= min_mva]

def get_quotes(w, min_mva):
    _rating(min_mva)
    return [{"id": f"Q-{q['supplier'].split()[0][:4].upper()}-{q['rating_mva']}", "supplier": q["supplier"], "plant_city": q["plant_city"], "rating_mva": q["rating_mva"],
             "price_lakh": q["price_lakh"], "lead_days": q["lead_days"], "on_time_pct": q["on_time_pct"], "note": q["note"]} for q in w.db["quotes"] if q["rating_mva"] >= min_mva]

def route_cost(w, origin, destination, rating_mva):
    o, d, r = _city(w, origin), _city(w, destination), _rating(rating_mva)
    return {"id": f"R-{o[:3].upper()}-{d[:3].upper()}-{r}", "origin": o, "destination": d, "rating_mva": r, **G.route_formula(o, d, r)}

def _dup(w, key):
    return next((a for a in w.actions if key and a["key"] == key), None)

def reserve_stock(w, warehouse, rating_mva, idempotency_key=""):
    row = next((s for s in w.db["stock"] if s["warehouse"] == warehouse and s["rating_mva"] == rating_mva), None)
    if row is None or row["qty"] <= 0: raise ValueError(f"no stock of {rating_mva} MVA at {warehouse}")
    if (a := _dup(w, idempotency_key)): return {**a["data"], "duplicate_request": True}
    data = {"reservation_id": f"RSV{len(w.actions) + 1:03d}", "warehouse": warehouse, "rating_mva": rating_mva, "value_lakh": row["book_value_lakh"]}
    w.actions.append({"key": idempotency_key, "kind": "reservation", "data": data}); return data

def place_order(w, supplier, rating_mva, idempotency_key=""):
    q = next((x for x in w.db["quotes"] if x["supplier"] == supplier and x["rating_mva"] == rating_mva), None)
    if q is None: raise ValueError(f"no quote from '{supplier}' for {rating_mva} MVA")
    if (a := _dup(w, idempotency_key)): return {**a["data"], "duplicate_request": True}
    data = {"order_id": f"PO{len(w.actions) + 1:03d}", "supplier": supplier, "rating_mva": rating_mva, "value_lakh": q["price_lakh"]}
    w.actions.append({"key": idempotency_key, "kind": "order", "data": data}); return data

SPECS = {
    "list_stock": dict(fn=list_stock, params={"min_mva": "int"}, side_effect=False, doc="Warehouse spares of at least this rating (MVA): warehouse, quantity, condition, book value in Rs lakh."),
    "get_quotes": dict(fn=get_quotes, params={"min_mva": "int"}, side_effect=False, doc="Supplier quotes for new units of at least this rating: price (Rs lakh), lead days, on-time delivery percent, plant city."),
    "route_cost": dict(fn=route_cost, params={"origin": "str", "destination": "str", "rating_mva": "int"}, side_effect=False, doc="Heavy-haul road freight between two cities: km, transit days (incl. flood delay), cost in Rs lakh."),
    "reserve_stock": dict(fn=reserve_stock, params={"warehouse": "str", "rating_mva": "int", "idempotency_key": "str?"}, side_effect=True, doc="RESERVES a warehouse spare. Needs human approval."),
    "place_order": dict(fn=place_order, params={"supplier": "str", "rating_mva": "int", "idempotency_key": "str?"}, side_effect=True, doc="PLACES A PURCHASE ORDER and commits money. Needs human approval."),
}
PY = {"str": str, "int": int}

class Registry:
    def __init__(self, world, allow=None):
        self.w = world; self.allow = list(allow) if allow is not None else list(SPECS)
    def describe(self):
        return [{"name": n, "description": SPECS[n]["doc"], "params": SPECS[n]["params"], "side_effect": SPECS[n]["side_effect"]} for n in self.allow]
    def call(self, name, args, confirm=None):
        if name not in SPECS or name not in self.allow:
            return {"ok": False, "error": f"unknown tool '{name}'. Your tools: {', '.join(self.allow)}"}
        s = SPECS[name]
        if not isinstance(args, dict): return {"ok": False, "error": "arguments must be a JSON object"}
        req = {k for k, t in s["params"].items() if not t.endswith("?")}
        miss, extra = sorted(req - set(args)), sorted(set(args) - set(s["params"]))
        if miss or extra: return {"ok": False, "error": f"bad arguments for {name}: missing {miss}, unexpected {extra}"}
        for k, v in args.items():
            t = PY[s["params"][k].rstrip("?")]
            if not isinstance(v, t) or isinstance(v, bool): return {"ok": False, "error": f"argument '{k}' must be {t.__name__}, got {type(v).__name__} {v!r}"}
        if s["side_effect"] and not (confirm and confirm(name, args)):
            return {"ok": False, "error": f"NEEDS_CONFIRMATION: {name} commits money or stock; a human must approve this call"}
        if self.w.fail_next.get(name, 0) > 0:
            self.w.fail_next[name] -= 1
            return {"ok": False, "error": f"TIMEOUT: {name} did not respond; a retry may succeed"}
        self.w.log.append((name, dict(args)))
        try: return {"ok": True, "result": s["fn"](self.w, **args)}
        except ValueError as e: return {"ok": False, "error": str(e)}
        except Exception as e: return {"ok": False, "error": f"{type(e).__name__}: {e} (tool bug, not your mistake)"}
