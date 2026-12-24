"""The generic agent loop used by EVERY agent in this package (single agent, supervisor and workers).
A decision is {"thought", "action"} or {"thought", "actions": [...]} (parallel tool calls) or {"thought", "final"}.
Delegating to a worker is just another tool call: the tool is called 'delegate' and its result is the worker's final answer.
Costs are measured, not guessed: model calls, characters sent to the model (system prompt + history), and a SIMULATED wall clock
(a model call costs MODEL_S seconds, a tool call TOOL_S; parallel actions in one step cost the slowest one, not the sum)."""
import json
from concurrent.futures import ThreadPoolExecutor

MODEL_S, TOOL_S = 3.0, 1.0
SYS_CHARS = 600            # assumed size of each agent's system prompt (an assumption we vary in Lab 05)

class Delegates:
    """A 'registry' whose only tool is delegate(worker, task). The runner starts a worker loop and returns its result."""
    def __init__(self, runner):
        self.runner, self.children = runner, []
    def call(self, name, args, confirm=None):
        if name != "delegate": return {"ok": False, "error": f"unknown tool '{name}'. Your only tool is delegate"}
        res = self.runner(args["worker"], args["task"])
        self.children.append(res)
        return {"ok": True, "result": res["final"], "wall_s": res["wall_s"]}

def run_loop(name, policy, registry, user_content, max_steps=8, confirm=None, sys_chars=SYS_CHARS):
    messages = [{"role": "user", "content": user_content}]
    ctx, trace, final, stop, wall, tool_calls, tool_errors = [], [], None, "max_steps", 0.0, 0, 0
    for step in range(1, max_steps + 1):
        ctx.append(sys_chars + len(json.dumps(messages)))
        d = policy.decide(messages)
        if "final" in d:
            final, stop = d["final"], "final"; wall += MODEL_S; trace.append({"step": step, "thought": d["thought"], "action": "FINAL"}); break
        acts = d["actions"] if "actions" in d else [d["action"]]
        if len(acts) > 1:
            with ThreadPoolExecutor(max_workers=len(acts)) as ex: outs = list(ex.map(lambda a: registry.call(a["tool"], a["args"], confirm=confirm), acts))
        else:
            outs = [registry.call(acts[0]["tool"], acts[0]["args"], confirm=confirm)]
        wall += MODEL_S + max(o.get("wall_s", TOOL_S) for o in outs)
        messages.append({"role": "assistant", "content": d["thought"], "actions": acts})
        for a, o in zip(acts, outs):
            tool_calls += 1; tool_errors += 0 if o["ok"] else 1
            trace.append({"step": step, "thought": d["thought"], "action": a["tool"] + str({k: v for k, v in a["args"].items() if k != "task"}), "ok": o["ok"]})
            messages.append({"role": "tool", "tool": a["tool"], "args": a["args"], "ok": o["ok"], "content": o["result"] if o["ok"] else o["error"]})
    children = list(getattr(registry, "children", []))
    return {"name": name, "final": final, "stop": stop, "trace": trace, "model_calls": len(ctx), "tool_calls": tool_calls, "tool_errors": tool_errors,
            "ctx_chars": ctx, "wall_s": wall, "children": children, "messages": messages}

def flatten(res):
    """All agent runs in a result tree, parent first."""
    out = [res]
    for c in sorted(res["children"], key=lambda r: r["name"]): out += flatten(c)
    return out

def totals(res):
    runs = flatten(res)
    return {"agents": len(runs), "model_calls": sum(r["model_calls"] for r in runs), "tool_calls": sum(r["tool_calls"] for r in runs),
            "chars": sum(sum(r["ctx_chars"]) for r in runs), "max_ctx": max(max(r["ctx_chars"]) for r in runs), "wall_s": res["wall_s"]}

def tool_msgs(messages, tool=None):
    return [m for m in messages if m["role"] == "tool" and (tool is None or m["tool"] == tool)]
