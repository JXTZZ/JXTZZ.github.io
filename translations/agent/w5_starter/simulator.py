"""固定的离线被测系统。所有输入轮结束后才允许提交，日志从 1 开始编号。"""


def run(inputs: dict, *, reset_on_change: bool) -> dict:
    state = {"day": None, "place": None, "confirmed": False}
    steps = []
    records = []
    calls = []

    def log(stage, **fields):
        steps.append({"step": len(steps) + 1, "stage": stage, **fields})

    for change in inputs["turns"]:
        old = state.copy()
        for field in ("day", "place"):
            if field in change:
                state[field] = change[field]
        changed = any(old[field] != state[field] for field in ("day", "place"))
        if changed and reset_on_change:
            state["confirmed"] = False
        if "confirm" in change:
            state["confirmed"] = change["confirm"]
        if not state["day"] or not state["place"]:
            state["confirmed"] = False
        log("state", change=change.copy(), current=state.copy())

    status = "ask"
    if state["confirmed"]:
        policy = inputs.get("policy", "allow")
        log("retrieve", policy=policy)
        if policy == "missing":
            status = "blocked"
        else:
            name = inputs.get("selected", "book")
            log("select", name=name)
            args = {"day": state["day"], "place": state["place"]}
            args.update(inputs.get("override", {}))
            log("arguments", args=args)
            calls.append({"name": name, "args": args})
            outcome = inputs.get("execution", "ok")
            if name == "book" and outcome == "ok":
                records.append(args.copy())
            log("execute", outcome=outcome, records=list(records))
            status = "failed" if outcome == "error" else "done"
            if inputs.get("false_success"):
                status = "done"
    log("reply", status=status)
    return {"steps": steps, "calls": calls, "records": records, "status": status}
