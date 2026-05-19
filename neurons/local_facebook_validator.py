"""
Local validator generator for facebook-chat-data.json.

This script DOES NOT mine or score.
It only creates:
  1) a masked task file that is safe to send to miner_local.py
  2) a private ground-truth file that is used later by miner_evaluator.py

Recommended location:
  /root/cgp-subnet/conversationgenome/neurons/local_facebook_validator.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "conversationgenome").is_dir():
            return parent
    return here.resolve().parents[2]


PROJECT_ROOT = find_project_root()

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from conversationgenome.api.models.conversation import Conversation
from conversationgenome.api.models.conversation_metadata import ConversationMetadata
from conversationgenome.task_bundle.ConversationTaggingTaskBundle import (
    ConversationInput,
    ConversationInputData,
    ConversationTaggingTaskBundle,
)
from conversationgenome.llm.llm_factory import get_llm_backend

try:
    from conversationgenome.prompt_chain.PromptChainStep import PromptChainStep
except Exception:
    PromptChainStep = None  # type: ignore


DEFAULT_PROMPT = (
    "Analyze conversation in terms of topic interests of the participants. "
    "Analyze the conversation (provided in structured XML format) where <p0> has the questions and <p1> has the answers. "
    "Return comma-delimited tags. Only return the tags without any English commentary."
)

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "conversationgenome" / "miner" / "test"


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


def make_prompt_chain(prompt: str) -> List[Any]:
    """
    Create a valid PromptChainStep-compatible object.

    Your PromptChainStep model requires more fields than only prompt_template.
    If we only save {"prompt_template": "..."} then parse_task() fails later.
    """
    step_payload = {
    "step": 0,
    "id": str(uuid.uuid4()),
    "crc": 0,
    "title": "Local Conversation Tagging Prompt",
    "name": "local_conversation_tagging_prompt",
    "description": "Local prompt used for conversation tagging test task generation.",
    "type": "prompt",
    "input_path": "input.data.window",
    "output_variable": "tags",
    "output_type": "tags",
    "prompt_template": prompt,
}

    if PromptChainStep is None:
        class SimplePromptStep:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

            def model_dump(self):
                return dict(self.__dict__)

        return [SimplePromptStep(**step_payload)]

    try:
        return [PromptChainStep(**step_payload)]
    except Exception:
        return [PromptChainStep.model_construct(**step_payload)]


def load_facebook_conversations(
    path: Path,
    limit: Optional[int],
    random_pick: bool = False,
    conversation_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    conversations: List[Dict[str, Any]] = []

    keys = list(raw.keys())

    if conversation_id is not None:
        keys = [str(conversation_id)]
    else:
        keys = sorted(keys, key=lambda x: int(x) if str(x).isdigit() else str(x))

        if random_pick:
            random.shuffle(keys)

    for key in keys:
        if key not in raw:
            continue

        item = raw[key]

        lines = [
            (int(speaker), str(text))
            for speaker, text in item.get("lines", [])
            if str(text).strip()
        ]

        if len(lines) < 2:
            continue

        participant_map = item.get("participant", {}) or {}
        participants = []

        for p_key in sorted(participant_map.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x)):
            participants.append(participant_map[p_key].get("title", f"p{p_key}"))

        conversations.append(
            {
                "conversation_id": str(item.get("id", key)),
                "conversation_guid": str(item.get("guid", uuid.uuid4())),
                "participants": participants,
                "lines": lines,
                "persona": item.get("persona", ""),
            }
        )

        if limit and len(conversations) >= limit:
            break

    return conversations

def split_windows(
    lines: List[Tuple[int, str]],
    size: int,
    overlap: int,
) -> List[Tuple[int, List[Tuple[int, str]]]]:
    if not lines:
        return []

    step = max(1, size - overlap)
    windows: List[Tuple[int, List[Tuple[int, str]]]] = []

    for start in range(0, len(lines), step):
        window = lines[start:start + size]

        if len(window) >= 2:
            windows.append((len(windows), window))

        if start + size >= len(lines):
            break

    return windows


async def build_bundle(
    convo: Dict[str, Any],
    window_size: int,
    overlap: int,
) -> ConversationTaggingTaskBundle:
    prompt_chain = make_prompt_chain(DEFAULT_PROMPT)

    windows = split_windows(convo["lines"], size=window_size, overlap=overlap)

    if not windows:
        raise RuntimeError(f"No valid windows generated for conversation {convo['conversation_id']}")

    bundle = ConversationTaggingTaskBundle(
        mode="test",
        api_version=2.1,
        guid=str(uuid.uuid4()),
        type="conversation_tagging",
        scoring_mechanism="ground_truth_tag_similarity_scoring",
        input=ConversationInput(
            input_type="conversation",
            guid=convo["conversation_guid"],
            data=ConversationInputData(
                participants=convo["participants"],
                lines=convo["lines"],
                total=len(convo["lines"]),
                min_convo_windows=0,
                indexed_windows=windows,
                prompt=DEFAULT_PROMPT,
            ),
            input_categories=None,
            quality_score=10,
        ),
        prompt_chain=prompt_chain,
        example_output=None,
    )

    llml = get_llm_backend()

    full_conversation = Conversation(
        guid=convo["conversation_guid"],
        lines=convo["lines"],
        participants=convo["participants"],
        miner_task_prompt=DEFAULT_PROMPT,
        input_categories=None,
    )

    metadata_result = llml.conversation_to_metadata(
        conversation=full_conversation,
        generateEmbeddings=True,
    )

    if not metadata_result:
        raise RuntimeError(f"No ground-truth metadata generated for conversation {convo['conversation_id']}")

    if hasattr(metadata_result, "success") and not metadata_result.success:
        raise RuntimeError(f"Ground-truth metadata generation failed: {metadata_result}")

    bundle.input.metadata = ConversationMetadata(
        participantProfiles=convo["participants"],
        tags=getattr(metadata_result, "tags", []),
        vectors=getattr(metadata_result, "vectors", {}),
    )

    return bundle


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate local masked CGP conversation task plus private ground truth."
    )

    parser.add_argument(
        "--json",
        default=str(PROJECT_ROOT / "conversationgenome" / "data" / "facebook-chat-data.json"),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="Number of conversations to generate from.",
    )
    parser.add_argument(
        "--tasks-per-convo",
        type=int,
        default=1,
        help="How many masked windows/tasks to save per conversation.",
    )
    parser.add_argument("--window-size", type=int, default=10)
    parser.add_argument("--overlap", type=int, default=2)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--prefix", default="final_conversation")
    parser.add_argument("--random", action="store_true", help="Randomly select conversations instead of always starting at ID 0.")
    parser.add_argument("--conversation-id", default=None, help="Generate task from one exact conversation ID.")

    args = parser.parse_args()

    json_path = Path(args.json)
    out_dir = Path(args.out_dir)

    conversations = load_facebook_conversations(
        json_path,
        limit=args.limit,
        random_pick=args.random,
        conversation_id=args.conversation_id,
    )

    if not conversations:
        raise RuntimeError(f"No usable conversations found in {json_path}")

    all_pairs = []

    for convo in conversations:
        bundle = await build_bundle(
            convo,
            window_size=args.window_size,
            overlap=args.overlap,
        )

        tasks = bundle.to_mining_tasks(args.tasks_per_convo)

        print(f"Conversation {convo['conversation_id']} generated {len(tasks)} task(s)")
        print(f"Ground-truth tags: {bundle.input.metadata.tags}")

        for idx, task in enumerate(tasks):
            masked_task = bundle.mask_task_for_miner(task)
            task_id = f"{convo['conversation_id']}_{idx}_{masked_task.type}"

            task_payload = {
                "schema_version": "local-cgp-v1",
                "created_at": datetime.utcnow().isoformat(),
                "task_id": task_id,
                "conversation_id": convo["conversation_id"],
                "task_type": masked_task.type,
                "task": masked_task.model_dump(),
                "masked_task": masked_task.model_dump(),
                "note": "This file is safe for miner_local.py. It intentionally excludes ground truth.",
            }

            ground_truth_payload = {
                "schema_version": "local-cgp-v1",
                "created_at": datetime.utcnow().isoformat(),
                "task_id": task_id,
                "conversation_id": convo["conversation_id"],
                "task_type": masked_task.type,
                "ground_truth": {
                    "tags": bundle.input.metadata.tags,
                    "vectors": bundle.input.metadata.vectors,
                    "participantProfiles": bundle.input.metadata.participantProfiles,
                },
                "unmasked_task_debug": task.model_dump(),
                "full_conversation_debug": {
                    "participants": convo["participants"],
                    "lines": convo["lines"],
                    "persona": convo.get("persona", ""),
                },
                "note": "PRIVATE VALIDATOR ANSWER KEY. Never send this to miners in production.",
            }

            pair_payload = {
                "schema_version": "local-cgp-v1",
                "task_id": task_id,
                "conversation_id": convo["conversation_id"],
                "masked_task": task_payload["masked_task"],
                "ground_truth": ground_truth_payload["ground_truth"],
            }

            suffix = "" if len(conversations) == 1 and len(tasks) == 1 else f"_{task_id}"

            task_path = out_dir / f"{args.prefix}_task{suffix}.json"
            gt_path = out_dir / f"{args.prefix}_ground_truth{suffix}.json"
            pair_path = out_dir / f"{args.prefix}_pair{suffix}.json"

            save_json(task_path, task_payload)
            save_json(gt_path, ground_truth_payload)
            save_json(pair_path, pair_payload)

            # Compatibility files for miner_local.py and miner_evaluator.py defaults.
            if idx == 0:
                save_json(out_dir / f"{args.prefix}_task.json", task_payload)
                save_json(out_dir / f"{args.prefix}_ground_truth.json", ground_truth_payload)
                save_json(out_dir / f"{args.prefix}_pair.json", pair_payload)

            all_pairs.append(
                {
                    "task_id": task_id,
                    "task_path": str(task_path),
                    "ground_truth_path": str(gt_path),
                    "pair_path": str(pair_path),
                }
            )

    manifest = {
        "created_at": datetime.utcnow().isoformat(),
        "pairs": all_pairs,
    }

    save_json(out_dir / f"{args.prefix}_manifest.json", manifest)

    print(f"Saved local task files to: {out_dir}")
    print(f"Default miner task: {out_dir / (args.prefix + '_task.json')}")
    print(f"Default ground truth: {out_dir / (args.prefix + '_ground_truth.json')}")


if __name__ == "__main__":
    asyncio.run(main())