"""W6 学员区。输出完整带标签记录和四份逐 token 表。"""
import json
from datetime import date

from codec import ROOT, TOOLS, encode, tokenizer

EXPECTED_ROLES = {
    "direct": ["system", "user", "assistant"],
    "clarify": ["system", "user", "assistant"],
    "call": ["system", "user", "assistant", "tool"],
    "followup": ["system", "user", "assistant", "tool", "assistant"],
}
KINDS = set(EXPECTED_ROLES)
CONTROL_TOKENS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")


def _nonempty(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate(sample: dict) -> None:
    """校验样本结构、消息正文和工具调用配对，保留原始输入。"""
    if not isinstance(sample, dict):
        raise ValueError("无效的 sample")
    if not _nonempty(sample.get("id")):
        raise ValueError("无效的样本 ID")
    sid = sample["id"]
    kind = sample.get("kind")
    if not isinstance(kind, str) or kind not in EXPECTED_ROLES:
        raise ValueError(f"{sid}: 无效的 kind")
    if sample.get("tools") != TOOLS:
        raise ValueError(f"{sid}: tools 与给定定义不一致")

    messages = sample.get("messages")
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise ValueError(f"{sid}: messages 必须是对象列表")
    if [m.get("role") for m in messages] != EXPECTED_ROLES[kind]:
        raise ValueError(f"{sid}: messages 角色顺序错误")

    has_call = kind in ("call", "followup")
    for i, message in enumerate(messages):
        if has_call and i == 2:
            continue  # 调用消息单独校验，允许省略正文
        _validate_content(message, sid, i)

    if has_call:
        call_id = _validate_call(messages[2], sid)
        _validate_result(messages[3], call_id, sid)


def _validate_content(message: dict, sid: str, i: int) -> None:
    if "tool_calls" in message:
        raise ValueError(f"{sid}: messages[{i}] 不应包含 tool_calls")
    content = message.get("content")
    if not _nonempty(content) or content != content.strip("\r\n"):
        raise ValueError(f"{sid}: messages[{i}].content 为空、类型错误或首尾有换行")
    if any(token in content for token in CONTROL_TOKENS):
        raise ValueError(f"{sid}: messages[{i}].content 含模板控制符")


def _validate_call(message: dict, sid: str) -> str:
    if message.get("content", "") != "":
        raise ValueError(f"{sid}: 调用消息的 content 应省略或为空字符串")
    calls = message.get("tool_calls")
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        raise ValueError(f"{sid}: tool_calls 必须只包含一个调用对象")
    call = calls[0]
    if not _nonempty(call.get("id")) or call.get("type") != "function":
        raise ValueError(f"{sid}: 调用 id 或 type 错误")
    function = call.get("function")
    if not isinstance(function, dict) or function.get("name") != "room_status":
        raise ValueError(f"{sid}: function.name 必须为 room_status")
    _validate_arguments(function.get("arguments"), sid)
    return call["id"]


def _validate_arguments(args: dict, sid: str) -> None:
    if not isinstance(args, dict) or set(args) != {"day", "place"}:
        raise ValueError(f"{sid}: arguments 必须是只含 day 和 place 的对象")
    if args["place"] not in ("东馆", "西馆"):
        raise ValueError(f"{sid}: arguments.place 必须为东馆或西馆")
    day = args["day"]
    try:
        parsed = date.fromisoformat(day)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{sid}: arguments.day 日期无效") from exc
    if parsed.isoformat() != day:
        raise ValueError(f"{sid}: arguments.day 必须使用 YYYY-MM-DD 格式")


def _validate_result(result: dict, call_id: str, sid: str) -> None:
    if result.get("tool_call_id") != call_id:
        raise ValueError(f"{sid}: tool_call_id 与调用 id 不匹配")
    try:
        data = json.loads(result["content"])
    except json.JSONDecodeError as exc:
        raise ValueError(f"{sid}: 工具 content 不是有效 JSON") from exc
    if not isinstance(data, dict) or set(data) != {"available"} or not isinstance(data["available"], bool):
        raise ValueError(f"{sid}: 工具结果必须只含布尔字段 available")


def make_labels(ids: list[int], attention: list[int], mask: list[int]) -> list[int]:
    if not len(ids) == len(attention) == len(mask):
        raise ValueError("列表长度不同")
    if any(value not in [0, 1] for value in attention + mask):
        raise ValueError("掩码存在非二值元素")
    labels = [
        token if a and m else -100
        for token, a, m in zip(ids, attention, mask)
    ]
    if not any(x != -100 for x in labels[1:]):
        raise ValueError("移位后没有有效目标")
    return labels


def check(row: dict) -> None:
    sid = row.get("id", "unknown")
    ids = row["input_ids"]
    attention = row["attention_mask"]
    mask = row["assistant_masks"]
    labels = row["labels"]
    spans = row["spans"]

    length = spans[-1][2]

    for key in ("input_ids", "attention_mask", "assistant_masks", "labels"):
        if len(row[key]) != length:
            raise ValueError(f"{sid}: {key} 长度错误")

    for role, start, end in spans:
        expected_attention = int(role != "padding")
        expected_mask = int(role == "assistant")

        for i in range(start, end):
            expected_label = ids[i] if expected_mask else -100

            if attention[i] != expected_attention:
                raise ValueError(f"{sid}: attention_mask[{i}] 错误")

            if mask[i] != expected_mask:
                raise ValueError(f"{sid}: assistant_masks[{i}] 错误")

            if labels[i] != expected_label:
                raise ValueError(f"{sid}: labels[{i}] 错误")


def prepare(samples: list[dict]) -> list[dict]:
    if len(samples) < 12:
        raise ValueError("样本数不足 12 条")
    seen = set()
    kinds = set()
    for sample in samples:
        validate(sample)
        sid = sample["id"]
        if sid in seen:
            raise ValueError(f"重复样本 ID: {sid}")
        seen.add(sid)
        kinds.add(sample["kind"])
    if kinds != {"direct", "clarify", "call", "followup"}:
        raise ValueError("样本类别不完整")
    ans = []
    for sample in samples:
        row = encode(sample)
        row["kind"] = sample["kind"]
        row["labels"] = make_labels(row["input_ids"], row["attention_mask"], row["assistant_masks"])
        check(row)
        ans.append(row)
    return ans


def table(row):
    tok = tokenizer()
    lines = ["index\ttoken\tid\tattention\tassistant\tlabel\tsegment"]
    for kind, start, end in row["spans"]:
        for i in range(start, end):
            token_id = row["input_ids"][i]
            piece = tok.convert_ids_to_tokens(token_id)
            fields = [i, repr(piece), token_id, row["attention_mask"][i],
                      row["assistant_masks"][i], row["labels"][i], kind]
            lines.append("\t".join(map(str, fields)))
    return "\n".join(lines)


def main():
    source = (ROOT / "samples.jsonl").read_text(encoding="utf-8").splitlines()
    samples = [json.loads(line) for line in source]
    rows = prepare(samples)
    folder = ROOT / "report"
    folder.mkdir(exist_ok=True)
    for kind in sorted(KINDS):
        row = next(r for r in rows if r["kind"] == kind)
        output = f"{row['id']}\n{row['rendered']}\n{table(row)}\n"
        (folder / f"{kind}.txt").write_text(output, encoding="utf-8")
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    (folder / "labeled.jsonl").write_text(text, encoding="utf-8")
    print(f"已检查 {len(rows)} 条，逐 token 表位于 {folder}")


if __name__ == "__main__":
    main()
