"""给定的格式适配器。只加载 tokenizer，保留原 ChatML 消息边界。"""
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen1.5-0.5B-Chat"
REVISION = "4d14e384a4b037942bb3f3016665157c8bcb70ea"
TOOLS = json.loads((ROOT / "tools.json").read_text(encoding="utf-8"))
TEMPLATE = (ROOT / "training.jinja").read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def tokenizer():
    from transformers import AutoTokenizer
    local = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen1.5-0.5B-Chat/snapshots" / REVISION
    if local.is_dir():
        return AutoTokenizer.from_pretrained(local, local_files_only=True)
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def adapt(sample):
    """工具定义附在 system 中。将结构化调用和结果投影为可见文本。"""
    messages = []
    for msg in sample["messages"]:
        role = msg["role"]
        text = msg.get("content", "")
        if role == "system":
            text += "\n工具 " + compact(sample["tools"])
        elif "tool_calls" in msg:
            text = compact({"tool_calls": msg["tool_calls"]})
        elif role == "tool":
            text = compact({"tool_call_id": msg["tool_call_id"], "result": json.loads(text)})
        messages.append({"role": role, "content": text})
    return messages


def encode(sample, pad=3):
    """返回模型输入和按原始消息边界独立计算的区间，右侧显式补 pad 个位置。"""
    tok = tokenizer()
    messages = adapt(sample)
    options = dict(add_generation_prompt=False, tokenize=False)
    native = tok.apply_chat_template(messages, **options)
    rendered = tok.apply_chat_template(messages, chat_template=TEMPLATE, **options)
    if native != rendered:
        raise ValueError("训练模板改变了原模板渲染文本")
    batch = tok.apply_chat_template(messages, chat_template=TEMPLATE, tokenize=True,
                                    add_generation_prompt=False, return_dict=True,
                                    return_assistant_tokens_mask=True)
    ids = list(batch["input_ids"])
    if ids != tok.encode(native, add_special_tokens=False):
        raise ValueError("两条编码路径不一致")
    spans = []
    rebuilt = []
    for index, msg in enumerate(messages):
        pieces = [
            ("header", "<|im_start|>" + msg["role"] + "\n"),
            (msg["role"], msg["content"] + "<|im_end|>"),
            ("separator", "\n"),
        ]
        for kind, text in pieces:
            start = len(rebuilt)
            if kind == "assistant":
                prefix = tok.apply_chat_template(
                    messages[:index], tokenize=True, add_generation_prompt=True, return_dict=False
                )
                if list(prefix) != ids[:start]:
                    raise ValueError(f"{sample['id']} 第 {index + 1} 条消息的生成前缀与训练输入不一致")
            rebuilt.extend(tok.encode(text, add_special_tokens=False))
            spans.append([kind, start, len(rebuilt)])
    if rebuilt != ids:
        raise ValueError("分段编码改变了 token 边界，需检查正文首尾或改用 offset 对齐")
    spans.append(["padding", len(ids), len(ids) + pad])
    return dict(id=sample["id"], rendered=rendered, spans=spans,
                input_ids=ids + [tok.pad_token_id] * pad,
                attention_mask=[1] * len(ids) + [0] * pad,
                assistant_masks=list(batch["assistant_masks"]) + [0] * pad)


if __name__ == "__main__":
    sample = json.loads((ROOT / "seed.jsonl").read_text(encoding="utf-8").splitlines()[0])
    data = encode(sample)
    print(data["rendered"])
    print("原模板含 generation 标记：", "{% generation" in tokenizer().chat_template)
    for kind, start, end in data["spans"]:
        print(kind, start, end, sum(data["assistant_masks"][start:end]))
