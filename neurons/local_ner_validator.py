from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional


def find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "conversationgenome").is_dir():
            return parent
    return Path.cwd()


PROJECT_ROOT = find_project_root()
sys.path.insert(0, str(PROJECT_ROOT))

from conversationgenome.task.task_factory import parse_task


DEFAULT_OUT_DIR = PROJECT_ROOT / "conversationgenome" / "miner" / "test"

NER_PROMPT_CHAIN = [
    {
        "step": 0,
        "id": "ner_001",
        "crc": 1321322,
        "title": "Extract named entities from documents",
        "name": "extract_named_entities",
        "description": "Identifies and extracts named entities from provided documents.",
        "type": "inference",
        "input_path": "ner",
        "prompt_template": (
            "Extract all named entities from the provided document. Include the following entity types: "
            "PERSON, ORGANIZATION, LOCATION, and any other relevant entities. Return as comma-delimited "
            "list of entities with their types. Only return the entities without additional commentary."
        ),
        "output_variable": "extracted_entities",
        "output_type": "List[str]",
    }
]


def make_json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [make_json_safe(v) for v in obj]
    if hasattr(obj, "model_dump"):
        return make_json_safe(obj.model_dump())
    if hasattr(obj, "dict"):
        return make_json_safe(obj.dict())
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(make_json_safe(data), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def extract_text(item: dict) -> str:
    lines = item.get("lines", [])
    parts = []

    for row in lines:
        if isinstance(row, (list, tuple)) and len(row) >= 2:
            text = str(row[1]).strip()
        else:
            text = str(row).strip()

        if text:
            parts.append(text)

    return "\n".join(parts).strip()


def split_windows(text: str, window_size: int, overlap: int) -> List[List[List[Any]]]:
    words = text.split()

    if not words:
        return []

    if window_size <= 0 or window_size >= len(words):
        return [[[0, text]]]

    step = max(1, window_size - overlap)
    windows = []

    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + window_size]).strip()
        if chunk:
            windows.append([[0, chunk]])
        if start + window_size >= len(words):
            break

    return windows


def infer_entities_from_debug(item: dict) -> List[str]:
    tags = item.get("expected_entities_debug", [])
    if isinstance(tags, list):
        return [str(t).strip() for t in tags if str(t).strip()]
    return []


def regex_entity_fallback(text: str) -> List[str]:
    entities = []

    patterns = [
        r"\bCouncilmember\s+[A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+){0,3}\b",
        r"\bCouncil President\s+[A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+){0,3}\b",
        r"\b[A-Z][a-z]+(?:\s+[A-Z][A-Za-z'\-]+){1,3}\b",
        r"\b(?:Council Bill|Resolution|Clerk File|Appointment|Ordinance)\s+\d{2,}-?\d*\b",
        r"\b\d{3,5}\s+[A-Z][A-Za-z0-9\s]+(?:Avenue|Street|Road|Way|Boulevard|Drive|Hall)\b",
        r"\bSeattle, WA\s+\d{5}\b",
        r"\$[0-9,.]+\s*(?:million)?\b",
    ]

    for pattern in patterns:
        for match in re.finditer(pattern, text):
            entity = match.group(0).strip()
            if entity:
                entities.append(entity)

    keywords = [
        "Seattle Department of Transportation",
        "Office of Housing",
        "Seattle Public Utilities",
        "Seattle City Light",
        "King County Metro",
        "Sound Transit",
        "Port of Seattle",
        "Seattle Public Schools",
        "Seattle Fire Department",
        "Seattle Police Department",
        "City Hall",
        "Council Chamber",
    ]

    for keyword in keywords:
        if keyword in text:
            entities.append(keyword)

    seen = set()
    out = []

    for e in entities:
        key = e.lower()
        if key not in seen:
            seen.add(key)
            out.append(e)

    return out


def build_task_payload(
    item: dict,
    doc_id: str,
    window: List[List[Any]],
    window_idx: int,
) -> dict:
    return {
        "mode": "testnet",
        "api_version": 2.1,
        "guid": "HIDDEN",
        "bundle_guid": "HIDDEN",
        "type": "named_entities_extraction",
        "scoring_mechanism": "ground_truth_tag_similarity_scoring",
        "input": {
            "guid": "HIDDEN",
            "input_type": "document",
            "data": {
                "window_idx": -1,
                "window": window,
                "participants": None,
            },
        },
        "prompt_chain": NER_PROMPT_CHAIN,
        "example_output": {
            "tags": ["guitar", "barn", "farm", "nashville"],
            "type": "List[str]",
        },
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", required=True)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--tasks-per-doc", type=int, default=1)
    parser.add_argument("--window-size", type=int, default=999)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--prefix", default="final_named")
    parser.add_argument("--random", action="store_true")

    args = parser.parse_args()

    json_path = Path(args.json)
    out_dir = Path(args.out_dir)

    raw = load_json(json_path)
    keys = list(raw.keys())

    if args.random:
        import random
        random.shuffle(keys)
    else:
        keys = sorted(keys, key=lambda x: int(x) if str(x).isdigit() else str(x))

    generated = []
    used_docs = 0

    for key in keys:
        item = raw[key]
        text = extract_text(item)

        if not text:
            continue

        windows = split_windows(text, args.window_size, args.overlap)

        if not windows:
            continue

        ground_truth_tags = infer_entities_from_debug(item)
        if not ground_truth_tags:
            ground_truth_tags = regex_entity_fallback(text)

        if not ground_truth_tags:
            continue

        used_docs += 1

        for idx, window in enumerate(windows[: args.tasks_per_doc]):
            task_id = f"{key}_{idx}_named_entities_extraction"
            task = build_task_payload(item, key, window, idx)

            task_payload = {
                "schema_version": "local-cgp-v1",
                "timestamp": datetime.utcnow().isoformat(),
                "task_id": task_id,
                "document_id": key,
                "task_type": "named_entities_extraction",
                "task": task,
                "masked_task": task,
                "note": "Safe masked NER task for miner_local.py.",
            }

            gt_payload = {
                "schema_version": "local-cgp-v1",
                "timestamp": datetime.utcnow().isoformat(),
                "task_id": task_id,
                "document_id": key,
                "task_type": "named_entities_extraction",
                "ground_truth": {
                    "tags": ground_truth_tags,
                    "vectors": {},
                },
                "full_document_debug": text,
                "note": "PRIVATE VALIDATOR ANSWER KEY. Do not send to miner.",
            }

            pair_payload = {
                "schema_version": "local-cgp-v1",
                "task_id": task_id,
                "document_id": key,
                "masked_task": task,
                "ground_truth": gt_payload["ground_truth"],
            }

            suffix = "" if used_docs == 1 and idx == 0 else f"_{task_id}"

            task_path = out_dir / f"{args.prefix}_task{suffix}.json"
            gt_path = out_dir / f"{args.prefix}_ground_truth{suffix}.json"
            pair_path = out_dir / f"{args.prefix}_pair{suffix}.json"

            save_json(task_path, task_payload)
            save_json(gt_path, gt_payload)
            save_json(pair_path, pair_payload)

            if used_docs == 1 and idx == 0:
                save_json(out_dir / "final_named_task.json", task_payload)
                save_json(out_dir / "final_named_ground_truth.json", gt_payload)
                save_json(out_dir / "final_named_pair.json", pair_payload)

            generated.append(
                {
                    "task_id": task_id,
                    "task_path": str(task_path),
                    "ground_truth_path": str(gt_path),
                    "pair_path": str(pair_path),
                    "ground_truth_count": len(ground_truth_tags),
                }
            )

        if used_docs >= args.limit:
            break

    if not generated:
        raise RuntimeError(f"No usable NER documents found in {json_path}")

    save_json(
        out_dir / f"{args.prefix}_manifest.json",
        {
            "timestamp": datetime.utcnow().isoformat(),
            "source": str(json_path),
            "generated_count": len(generated),
            "items": generated,
        },
    )

    print(f"Generated {len(generated)} NER task(s)")
    print(f"Default task: {out_dir / 'final_named_task.json'}")
    print(f"Default ground truth: {out_dir / 'final_named_ground_truth.json'}")


if __name__ == "__main__":
    asyncio.run(main())