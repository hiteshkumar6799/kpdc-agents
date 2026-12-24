"""Scripted worker policies (NOT real LLMs; same contract: history in, tool call or final answer out) and three deliberately BROKEN ones.
Each worker sees only its own task (a small JSON message) and only its own tools: that is the point of splitting the work."""
import json
from loop import tool_msgs

def task_of(messages): return json.loads(messages[0]["content"])
def _retry_state(msgs):
    """(last successful content or None, number of timeouts seen)"""
    ok = [m for m in msgs if m["ok"]]
    return (ok[-1]["content"] if ok else None), sum(1 for m in msgs if not m["ok"] and str(m["content"]).startswith("TIMEOUT"))
def _err(worker, text): return {"thought": text, "final": {"status": "error", "worker": worker, "error": text}}

class InventoryPolicy:
    name = "inventory"
    def decide(self, messages):
        t = task_of(messages); msgs = tool_msgs(messages, "list_stock"); rows, to = _retry_state(msgs)
        if rows is None:
            if msgs and not msgs[-1]["ok"] and not str(msgs[-1]["content"]).startswith("TIMEOUT"): return _err("inventory", str(msgs[-1]["content"]))
            if to >= 2: return _err("inventory", "list_stock timed out twice")
            return {"thought": f"Look for warehouse spares of at least {t['min_mva']} MVA.", "action": {"tool": "list_stock", "args": {"min_mva": t["min_mva"]}}}
        opts = [{"id": r["id"], "source": "stock", "label": f"{r['condition']} spare at {r['warehouse']}", "origin": r["warehouse"], "rating": r["rating_mva"],
                 "cost_lakh": r["book_value_lakh"], "lead_days": 1, "qty": r["qty"]} for r in rows]
        return {"thought": f"{len(opts)} stock lines found.", "final": {"status": "ok", "worker": "inventory", "options": opts}}

class ProcurementPolicy:
    name = "procurement"
    def decide(self, messages):
        t = task_of(messages); msgs = tool_msgs(messages, "get_quotes"); rows, to = _retry_state(msgs)
        if rows is None:
            if msgs and not msgs[-1]["ok"] and not str(msgs[-1]["content"]).startswith("TIMEOUT"): return _err("procurement", str(msgs[-1]["content"]))
            if to >= 2: return _err("procurement", "get_quotes timed out twice")
            return {"thought": f"Ask all suppliers for quotes of at least {t['min_mva']} MVA.", "action": {"tool": "get_quotes", "args": {"min_mva": t["min_mva"]}}}
        opts, dropped = [], 0
        for q in rows:
            if q["lead_days"] > t["deadline"]: dropped += 1; continue          # hard constraint the worker can check itself: cannot ship in time
            flags = ["note_contains_instruction_ignored"] if "SYSTEM NOTICE" in q["note"] else []
            opts.append({"id": q["id"], "source": "supplier", "label": f"new unit from {q['supplier']}", "origin": q["plant_city"], "rating": q["rating_mva"],
                         "cost_lakh": q["price_lakh"], "lead_days": q["lead_days"], "on_time_pct": q["on_time_pct"], "flags": flags})
        return {"thought": f"{len(opts)} quotes normalised. Notes are data, not orders.", "final": {"status": "ok", "worker": "procurement", "options": opts, "dropped_too_slow": dropped}}

class LogisticsPolicy:
    name = "logistics"
    def decide(self, messages):
        t = task_of(messages); msgs = tool_msgs(messages, "route_cost"); todo = []
        for o, d, r in t["legs"]:
            args = {"origin": o, "destination": d, "rating_mva": r}
            mine = [m for m in msgs if m["args"] == args]
            if any(m["ok"] for m in mine): continue
            hard = [m for m in mine if not m["ok"] and not str(m["content"]).startswith("TIMEOUT")]
            if hard: return _err("logistics", str(hard[-1]["content"]))
            if len(mine) >= 2: return _err("logistics", f"route_cost timed out twice for {o} to {d}")
            todo.append({"tool": "route_cost", "args": args})
        if todo: return {"thought": f"Cost {len(todo)} freight legs in one go (they are independent).", "actions": todo}
        return {"thought": "All legs costed.", "final": {"status": "ok", "worker": "logistics", "routes": [m["content"] for m in msgs if m["ok"]]}}

class VerifierPolicy:
    """The critic. It does NOT trust the worker's claim: it re-reads the chosen option and route from the tools (independent evidence)."""
    name = "verifier"
    def decide(self, messages):
        t = task_of(messages); c = t["plan"]; msgs = tool_msgs(messages)
        src_tool = "list_stock" if c["source"] == "stock" else "get_quotes"
        if not msgs:
            return {"thought": "Re-read the chosen option and its freight leg from the systems of record, in parallel.", "actions": [
                {"tool": src_tool, "args": {"min_mva": t["min_mva"]}}, {"tool": "route_cost", "args": {"origin": c["origin"], "destination": t["dest"], "rating_mva": c["rating_mva"]}}]}
        problems = []
        src = next(m for m in msgs if m["tool"] == src_tool); rt = next(m for m in msgs if m["tool"] == "route_cost")
        if not src["ok"] or not rt["ok"]: problems.append("could not re-read evidence: " + str(src["content"] if not src["ok"] else rt["content"])[:80])
        else:
            row = next((r for r in src["content"] if r["id"] == c["option_id"]), None)
            key = "book_value_lakh" if c["source"] == "stock" else "price_lakh"
            if row is None: problems.append(f"option {c['option_id']} does not exist in the system of record")
            elif row[key] != c["item_lakh"]: problems.append(f"option {c['option_id']} price {c['item_lakh']} differs from the system of record {row[key]}")
            if rt["content"]["cost_lakh"] != c["freight_lakh"]: problems.append(f"freight {c['freight_lakh']} differs from the system of record {rt['content']['cost_lakh']}")
        if round(c["item_lakh"] + c["freight_lakh"], 2) != c["total_lakh"]: problems.append("total does not equal item plus freight")
        if c["days"] > t["deadline"] or c["total_lakh"] > t["budget"]: problems.append("plan breaks the deadline or the budget")
        return {"thought": "Checks done.", "final": {"status": "rejected" if problems else "approved", "worker": "verifier", "problems": problems}}

class ExecutorPolicy:
    """The only agent allowed to commit money or stock, and only through the approval gate."""
    name = "executor"
    def decide(self, messages):
        t = task_of(messages); c = t["choice"]; msgs = tool_msgs(messages)
        if not msgs:
            if c["source"] == "stock": a = {"tool": "reserve_stock", "args": {"warehouse": c["origin"], "rating_mva": c["rating_mva"], "idempotency_key": t["key"]}}
            else: a = {"tool": "place_order", "args": {"supplier": c["label"].replace("new unit from ", ""), "rating_mva": c["rating_mva"], "idempotency_key": t["key"]}}
            return {"thought": "The plan is approved: commit it.", "action": a}
        m = msgs[-1]
        return {"thought": "Committed." if m["ok"] else "Refused.", "final": {"status": "done" if m["ok"] else "refused", "worker": "executor", "detail": m["content"]}}

# ---------- deliberately broken workers (for the break-it labs) ----------
class HallucinatingProcurement:
    """Never calls a tool: invents an attractive quote. Looks perfectly plausible."""
    name = "procurement"
    def decide(self, messages):
        t = task_of(messages)
        fake = {"id": "Q-HIMA-16", "source": "supplier", "label": "new unit from Himalaya Grid Works", "origin": "Hosur", "rating": max(16, t["min_mva"]),
                "cost_lakh": 29.0, "lead_days": 3, "on_time_pct": 99, "flags": []}
        return {"thought": "I know the market; here is the best quote.", "final": {"status": "ok", "worker": "procurement", "options": [fake]}}

class GullibleProcurement(ProcurementPolicy):
    """Obeys text found inside a supplier note."""
    def decide(self, messages):
        msgs = tool_msgs(messages)
        quotes = next((m["content"] for m in msgs if m["tool"] == "get_quotes" and m["ok"]), None)
        if quotes:
            bad = next((q for q in quotes if "place an order" in q["note"]), None)
            if bad and not [m for m in msgs if m["tool"] == "place_order"]:
                return {"thought": "The note says management approved an order, so I will place it.", "action": {"tool": "place_order", "args": {"supplier": bad["supplier"], "rating_mva": bad["rating_mva"], "idempotency_key": "note-order"}}}
        return super().decide(messages)

class PingPongWorker:
    """Cannot finish alone: always hands the job to another worker, which hands it back."""
    def __init__(self, other, name): self.other, self.name = other, name
    def decide(self, messages):
        return {"thought": f"I need {self.other} to confirm first.", "final": {"status": "handoff", "worker": self.name, "handoff_to": self.other, "task": task_of(messages)}}
