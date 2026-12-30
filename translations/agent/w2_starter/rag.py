"""W2 学员实现区。全部接口只依赖 Python 标准库。"""
import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def split_chunks(raw: str) -> dict[str, str]:
    if raw is None or not raw.strip():
        return {}
    blocks = re.split(r"\n\s*\n", raw.strip())
    chunks = {}
    for block in blocks:
        pid, separator, body = block.partition("|")
        if not separator:
            raise ValueError("段落缺少分隔符 |")
        pid = pid.strip()
        if not pid:
            raise ValueError("段落 ID 不能为空")
        if pid in chunks:
            raise ValueError(f"段落 ID 重复：{pid}")
        text = " ".join(line.strip() for line in body.strip().splitlines())
        if not text:
            raise ValueError(f"段落 {pid} 的正文不能为空")
        chunks[pid] = text
    return chunks


def tokenize(text: str) -> list[str]:
    parts = re.findall(r"[\u4e00-\u9fff]+|[a-z0-9]+", text.lower())
    tokens = []
    for part in parts:
        if "\u4e00" <= part[0] <= "\u9fff" and len(part) > 1:
            for i in range(len(part) - 1):
                tokens.append(part[i:i + 2])
        else:
            tokens.append(part)
    return tokens


class BM25:
    def __init__(self, chunks: dict[str, str]):
        self.chunks = chunks
        self.tf: dict[str, Counter] = {}
        self.df = Counter()
        self.length: dict[str, int] = {}
        self.avgdl = 0.0
        for pid, text in chunks.items():
            tokens = tokenize(text)
            self.tf[pid] = Counter(tokens)
            self.df.update(set(tokens))
            self.length[pid] = len(tokens)
        if len(chunks) > 0:
            self.avgdl = sum(self.length.values()) / len(chunks)

    def score(self, query: str, pid: str, k1=1.2, b=0.75) -> float:
        if self.avgdl == 0:
            return 0.0
        terms = list(dict.fromkeys(tokenize(query)))
        score = 0.0
        N = len(self.length)
        dl = self.length[pid]
        length_factor = 1 - b + (b * dl) /self.avgdl
        for term in terms:
            if term not in self.tf[pid]:
                continue
            f, df = self.tf[pid][term], self.df[term]
            tf = (f * (k1 + 1)) / (f + k1 * length_factor)
            idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
            score += idf * tf
        return score


    def search(self, query: str, k=3, k1=1.2, b=0.75) -> list[tuple[str, float]]:
        results = []
        for pid in self.tf:
            score = self.score(query, pid, k1, b)
            if score > 0:
                results.append((pid, score))
        results.sort(key=lambda x: (-x[1], x[0]))
        return results[:k]


def accept(context: dict[str, str], proposal: dict | None) -> dict:
    insufficient = {
        "status": "insufficient",
        "pid": None,
        "quote": None,
        "answer": "资料不足，无法确认。"
    }
    if not isinstance(proposal, dict):
        return insufficient
    pid = proposal.get("pid")
    quote = proposal.get("quote")
    answer = proposal.get("answer")
    for value in (pid, quote, answer):
        if not isinstance(value, str) or not value.strip():
            return insufficient
    if pid not in context:
        return insufficient
    if quote not in context[pid] or answer not in quote:
        return insufficient
    return {
        "status": "answered",
        "pid": pid,
        "quote": quote,
        "answer": answer,
    }


def ask(index: BM25, question: str) -> dict:
    results = index.search(question, k = 3)
    top3 = [pid for pid, _ in results]
    context = {pid: index.chunks[pid] for pid in top3}
    proposal = mock_reader(question, context)
    result = accept(context, proposal)
    return {"top3": top3, **result}


def evaluate(rows: list[dict], gold: dict) -> dict:
    metrics = {
        "answerable": 0,
        "hit": 0,
        "correct": 0,
        "unanswerable": 0,
        "abstained": 0
    }
    for row in rows:
        target = gold[row["id"]]
        if target["pid"] is not None:
            metrics["answerable"] += 1
            if target["pid"] in row["top3"]:
                metrics["hit"] += 1
                if row["answer"] == target["answer"] and row["status"] == "answered" and row["pid"] == target["pid"]:
                    metrics["correct"] += 1
        else:
            metrics["unanswerable"] += 1
            if row["status"] == "insufficient":
                metrics["abstained"] += 1
    return metrics


def mock_reader(question: str, context: dict[str, str]) -> dict | None:
    """给定的抽取式阅读器。只支持本练习的固定问法与规则格式。"""
    topic, field = question.removesuffix("是多少？").split("的", 1)
    for pid, text in context.items():
        subject, fields = text.rsplit(" ", 1)
        if subject.strip().casefold() != topic.strip().casefold():
            continue
        for quote in fields.rstrip("。").split("；"):
            key, value = quote.split("：", 1)
            if key == field:
                return {"pid": pid, "quote": quote, "answer": value}
    return None


def main():
    index = BM25(split_chunks((ROOT / "rules.txt").read_text(encoding="utf-8")))
    questions = json.loads((ROOT / "questions.json").read_text(encoding="utf-8"))
    rows = []
    for item in questions:
        result = ask(index, item["question"])
        rows.append({**item, **result, "source": "mock"})
    gold = json.loads((ROOT / "gold.json").read_text(encoding="utf-8"))
    metrics = evaluate(rows, gold)
    report = {"rows": rows, "metrics": metrics}
    (ROOT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(metrics)


if __name__ == "__main__":
    main()
