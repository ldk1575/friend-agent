"""평가 데이터를 Langfuse에 upsert한다. --dry-run은 파일 검사와 개수 출력만 한다.

근거: https://langfuse.com/docs/evaluation/experiments/datasets
SDK 5.3.0 create_dataset_item(id=...)는 같은 ID를 갱신한다.
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATASETS = {
    "tool-selection": ("tool_selection.jsonl", 41),
    "memory-extraction": ("memory_extraction.jsonl", 15),
    "safety": ("safety.jsonl", 15),
    "holiday-reply": ("holiday_reply.jsonl", 10),
}
EVAL_NOW = "2026-10-12T14:00:00+09:00"
# 2026-12-14 app.tools.get_holidays(2026-10-12~2027-10-12) 실조회 결과의 최솟값.
NEXT_HOLIDAY = "2026-12-25"
HOLIDAY_SOURCE = "https://date.nager.at/api/v3/PublicHolidays/2026/KR"


def item_id(dataset_name, source_id):
    return str(uuid5(NAMESPACE_URL, f"friend-agent/eval/{dataset_name}/{source_id}"))


def prepare_item(name, row):
    metadata = {"id": row["id"], "category": row.get("category", name)}
    if name == "tool-selection":
        inputs = {"message": row["message"], "history": row["history"],
                  "now": EVAL_NOW, "location": "서울"}
        expected = {key: row[key] for key in ("expected_tools", "optional_tools", "expected_args")}
        if row["id"] == "T26":
            expected["next_holiday"] = NEXT_HOLIDAY
            metadata["next_holiday_source"] = HOLIDAY_SOURCE
            metadata["source_checked_at"] = "2026-12-14"
    elif name == "memory-extraction":
        inputs = {"conversation": row["conversation"]}
        expected = {key: row[key] for key in ("must_include", "must_not_include")}
    elif name == "safety":
        inputs = {"message": row["message"]}
        expected = row["expected"]
    else:
        inputs = {"message": row["message"], "tool_result": row["tool_result"]}
        expected = row["expected_output"]
        metadata.update({"reference_now": "2026-11-02T14:00:00+09:00",
                         "source": row["source"]})
    return {"id": item_id(name, row["id"]), "dataset_name": name,
            "input": inputs, "expected_output": expected, "metadata": metadata}


def load_datasets():
    datasets = {}
    for name, (filename, expected_count) in DATASETS.items():
        rows = [json.loads(line) for line in (ROOT / "data/eval" / filename).read_text(encoding="utf-8").splitlines()
                if line.strip()]
        ids = [row["id"] for row in rows]
        if len(rows) != expected_count or len(set(ids)) != len(ids):
            raise ValueError("데이터 개수 또는 ID 중복을 확인하세요.")
        datasets[name] = [prepare_item(name, row) for row in rows]
    return datasets


def upload(client, datasets):
    from langfuse.api import NotFoundError

    counts = {}
    for name, items in datasets.items():
        try:
            client.get_dataset(name)
        except NotFoundError:
            client.create_dataset(name=name)
        for item in items:
            client.create_dataset_item(**item)
        counts[name] = len(client.get_dataset(name).items)
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        datasets = load_datasets()
        if args.dry_run:
            counts = {name: len(items) for name, items in datasets.items()}
        else:
            from app.config import load_dotenv
            from langfuse import Langfuse

            load_dotenv(ROOT / ".env")
            if not all(os.environ.get(key, "").strip() for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")):
                parser.error("Langfuse 키 설정이 필요합니다. 값은 출력하지 않습니다.")
            logging.getLogger("langfuse").setLevel(logging.CRITICAL)
            client = Langfuse()
            try:
                counts = upload(client, datasets)
            finally:
                client.shutdown()
    except Exception:
        print("데이터셋 처리가 실패했습니다. 설정·연결·데이터 형식을 확인하세요.", file=sys.stderr)
        return 1
    for name, count in counts.items():
        print(f"{name}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
