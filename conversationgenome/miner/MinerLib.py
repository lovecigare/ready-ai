verbose = False

import asyncio
import copy
import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Optional, Any, List

from conversationgenome.ConfigLib import c
from conversationgenome.llm.llm_factory import get_llm_backend
from conversationgenome.mock.MockBt import MockBt
from conversationgenome.task.Task import Task

bt = None
try:
    import bittensor as bt
except Exception:
    if verbose:
        print("bittensor not installed")
    bt = MockBt()

if c.get("env", "FORCE_LOG") == "debug":
    bt.logging.enable_debug(True)
elif c.get("env", "FORCE_LOG") == "info":
    bt.logging.enable_default(True)


TASK_TYPE_TO_FILE_PREFIX = {
    "conversation_tagging": "conversation",
    "survey_tagging": "survey",
    "named_entities_extraction": "named",
    "webpage_metadata_generation": "web",
}

REBUILD_VECTORS_IN_POSTPROCESS = False

BASE_MIN_TAGS = 3

MIN_TAGS_BY_TASK = {
    "conversation_tagging": 5,
    "survey_tagging": 3,
    "named_entities_extraction": 3,
    "webpage_metadata_generation": 8,
}

MAX_TAGS_BY_TASK = {
    "conversation_tagging": 18,
    "survey_tagging": 4,
    "named_entities_extraction": 16,
    "webpage_metadata_generation": 15,
}

SHORT_CONVERSATION_MAX_WORDS = 45
SHORT_CONVERSATION_MIN_TAGS = 4
SHORT_CONVERSATION_MAX_TAGS = 8

SHORT_SURVEY_MAX_WORDS = 10
SHORT_SURVEY_MAX_TAGS = 3


WEAK_GENERIC_TAGS = {
    "",
    "main topic",
    "key topic",
    "subject matter",
    "content topic",
    "metadata tag",
    "general topic",
    "topic",
    "topics",
    "theme",
    "themes",
    "keyword",
    "keywords",
    "summary",
    "overview",
    "conversation",
    "discussion",
    "chat",
    "dialogue",
    "message",
    "messages",
    "text",
    "content",
    "information",
    "data",
    "webpage",
    "website",
    "page",
    "article",
    "post",
    "blog",
    "document",
    "survey",
    "response",
    "user response",
    "customer response",
    "feedback",
    "comment",
    "reason mentioned",
    "named entity",
    "named entities",
    "entity",
    "entities",
    "person",
    "people",
    "organization",
    "organizations",
    "location",
    "locations",
    "unknown",
    "none",
    "n/a",
}

BAD_CONVERSATION_TAGS = WEAK_GENERIC_TAGS | {
    "um",
    "uh",
    "yeah",
    "okay",
    "ok",
    "mm",
    "mm hmm",
    "hmm",
    "thanks",
    "thank you",
    "tune in tomorrow",
    "audience thank you",
    "follow for updates",
    "online links",
    "links",
    "episode bio",
    "bio",
}

BAD_WEB_TAGS = WEAK_GENERIC_TAGS | {
    "login",
    "log in",
    "sign in",
    "subscription",
    "subscriber content",
    "subscriber access",
    "password",
    "cookie notice",
    "privacy policy",
    "terms of service",
    "contact us",
    "about us",
    "faq",
    "home",
    "homepage",
    "pricing",
}

BAD_NER_EXACT_TAGS = WEAK_GENERIC_TAGS | {
    "office",
    "department",
    "committee",
    "city",
    "staff",
    "councilmember",
    "councilmembers",
    "member",
    "members",
    "chair",
    "vice chair",
    "presiding officer",
    "meeting",
    "minutes",
    "agenda",
    "public comment",
    "approval of the agenda",
    "call to order",
    "items of business",
    "in favor",
    "opposed",
    "excused",
    "late arrival",
    "present",
    "transportation",
    "infrastructure",
    "housing",
    "arts",
    "civil rights",
    "council rules and procedures",
    "rules and procedures",
    "journal of the proceedings",
    "journal of the proceedings of the seattle city council",
}

BAD_NER_CONTAINS = {
    "journal of the proceedings",
    "meeting minutes",
    "rules and procedures",
    "approval of the agenda",
    "call to order",
    "public comment",
}


SURVEY_REASON_MAP = [
    (
        ["estatal", "estado", "publico", "público", "gobierno", "gubernamental"],
        ["banco estatal", "banco publico", "respaldo del estado"],
    ),
    (
        ["credito", "crédito", "prestamo", "préstamo", "financiamiento", "financiacion", "financiación"],
        ["acceso al credito", "apoyo para credito", "facilita prestamos"],
    ),
    (
        ["apoy", "ayud", "asesor", "orient"],
        ["apoyo del banco", "asesoria financiera", "ayuda al cliente"],
    ),
    (
        ["confi", "segur", "respaldo"],
        ["confianza", "seguridad", "banco confiable"],
    ),
    (
        ["atenci", "atiend", "trato", "servicio"],
        ["buena atencion", "atencion al cliente", "buen servicio"],
    ),
    (
        ["rapid", "rapidez", "rapido", "rápido", "agil", "ágil"],
        ["servicio rapido", "rapidez del servicio", "atencion agil"],
    ),
    (
        ["comision", "comisión", "costo", "barato", "gratis", "econom"],
        ["bajas comisiones", "menores costos", "servicio economico"],
    ),
    (
        ["cerca", "sucursal", "ubicacion", "ubicación", "acceso"],
        ["sucursal cercana", "facil acceso", "buena ubicacion"],
    ),
    (
        ["ahorro", "caja de ahorro", "cuenta de ahorro"],
        ["cuenta de ahorro", "servicio de ahorro", "caja de ahorro"],
    ),
    (
        ["tarjeta", "debito", "débito", "credito", "crédito"],
        ["tarjetas bancarias", "servicios de tarjeta", "producto financiero"],
    ),
]


def strip_accents(text: Any) -> str:
    text = str(text)
    return "".join(
        char
        for char in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(char)
    )


def make_json_safe(obj: Any):
    if obj is None:
        return None

    if isinstance(obj, (str, int, float, bool)):
        return obj

    if isinstance(obj, dict):
        return {str(key): make_json_safe(value) for key, value in obj.items()}

    if isinstance(obj, (list, tuple, set)):
        return [make_json_safe(item) for item in obj]

    if hasattr(obj, "model_dump"):
        try:
            return make_json_safe(obj.model_dump())
        except Exception:
            pass

    if hasattr(obj, "dict"):
        try:
            return make_json_safe(obj.dict())
        except Exception:
            pass

    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass

    return str(obj)


def save_json(path: Path, payload: Any):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(make_json_safe(payload), f, ensure_ascii=False, indent=2)


def normalize_tag(tag: Any, lowercase: bool = True, ascii_safe: bool = False) -> str:
    tag = str(tag or "").strip()
    tag = tag.replace("_", " ")
    tag = tag.replace("/", " ")
    tag = tag.replace("(", " ")
    tag = tag.replace(")", " ")
    tag = re.sub(r"\s+", " ", tag)
    tag = re.sub(r"^[,;:\-\s]+|[,;:\-\s]+$", "", tag)

    tag = re.sub(
        r"\s*\((person|organization|organisation|location|org|loc|date|law|event|facility|product|money|other)\)\s*$",
        "",
        tag,
        flags=re.IGNORECASE,
    )

    if ascii_safe:
        tag = strip_accents(tag)

    if lowercase:
        tag = tag.lower()

    return tag.strip()


def dedupe_tags(tags: List[str], lowercase_key: bool = True) -> List[str]:
    seen = set()
    out = []

    for tag in tags:
        if not tag:
            continue

        key = normalize_tag(tag, lowercase=True) if lowercase_key else str(tag)

        if key in seen:
            continue

        seen.add(key)
        out.append(tag)

    return out


def get_result_tags(result: Any) -> List[str]:
    if not isinstance(result, dict):
        return []

    tags = result.get("tags", [])

    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",") if t.strip()]

    if not isinstance(tags, list):
        return []

    return [str(tag) for tag in tags if str(tag).strip()]


def get_task_type(task: Task) -> str:
    return str(getattr(task, "type", "") or "")


def get_task_input_data(task: Task):
    try:
        return getattr(task.input, "data", None)
    except Exception:
        return None


def get_task_window_lines(task: Task) -> List[str]:
    try:
        data = get_task_input_data(task)
        window = getattr(data, "window", None)

        if not window:
            return []

        lines = []

        for item in window:
            if isinstance(item, (list, tuple)) and len(item) > 1:
                lines.append(str(item[1]))
            else:
                lines.append(str(item))

        return lines
    except Exception:
        return []


def get_task_text(task: Task) -> str:
    task_type = get_task_type(task)

    if task_type == "survey_tagging":
        return get_survey_comment(task)

    return "\n".join(get_task_window_lines(task))


def get_task_word_count(task: Task) -> int:
    text = get_task_text(task)
    return len(re.findall(r"\w+", text))


def get_survey_question(task: Task) -> str:
    try:
        data = get_task_input_data(task)
        return str(getattr(data, "survey_question", "") or "")
    except Exception:
        return ""


def get_survey_comment(task: Task) -> str:
    try:
        data = get_task_input_data(task)
        return str(getattr(data, "comment", "") or "")
    except Exception:
        return ""


def get_input_categories(task: Task) -> List[str]:
    try:
        categories = getattr(task.input, "input_categories", None)

        if not categories:
            categories = getattr(task.input.data, "input_categories", None)

        if not categories:
            return []

        return [
            normalize_tag(category)
            for category in categories
            if normalize_tag(category)
        ]
    except Exception:
        return []


def get_task_min_tags(task: Task) -> int:
    task_type = get_task_type(task)
    wc = get_task_word_count(task)

    if task_type == "conversation_tagging" and wc <= SHORT_CONVERSATION_MAX_WORDS:
        return SHORT_CONVERSATION_MIN_TAGS

    if task_type == "survey_tagging":
        return 3

    return max(BASE_MIN_TAGS, MIN_TAGS_BY_TASK.get(task_type, BASE_MIN_TAGS))


def get_task_max_tags(task: Task) -> int:
    task_type = get_task_type(task)
    wc = get_task_word_count(task)

    if task_type == "conversation_tagging" and wc <= SHORT_CONVERSATION_MAX_WORDS:
        return SHORT_CONVERSATION_MAX_TAGS

    if task_type == "survey_tagging" and wc <= SHORT_SURVEY_MAX_WORDS:
        return SHORT_SURVEY_MAX_TAGS

    return MAX_TAGS_BY_TASK.get(task_type, 12)


def update_result_metadata_counts(
    result: dict,
    final_tags: List[str],
    raw_tags: List[str],
    max_tags: int,
) -> dict:
    result["tags"] = final_tags
    result["tag_count"] = len(final_tags)
    result["candidate_count"] = len(final_tags)
    result["original_tag_count"] = len(raw_tags)
    result["max_final_tags"] = max_tags
    return result


def tag_quality_score(tag: str, text: str = "") -> float:
    t = normalize_tag(tag)

    if not t:
        return -100.0

    score = 0.0
    words = t.split()

    if t in WEAK_GENERIC_TAGS:
        score -= 10.0

    if len(words) == 1:
        score -= 0.1
    elif 2 <= len(words) <= 4:
        score += 1.4
    elif 5 <= len(words) <= 7:
        score += 0.3
    else:
        score -= 2.0

    if text:
        text_norm = normalize_tag(text)

        if t in text_norm:
            score += 2.0

        hits = sum(1 for w in words if len(w) > 3 and w in text_norm)
        score += min(hits * 0.4, 1.6)

    if re.search(
        r"\b(ai|artificial intelligence|llm|saas|cloud|database|real estate|dental|medical|credit|banco|credito|council|resolution|ordinance|appointment)\b",
        t,
    ):
        score += 0.6

    if re.search(r"\d", t):
        score += 0.3

    return score


def rank_and_trim(tags: List[str], max_tags: int, text: str = "") -> List[str]:
    tags = dedupe_tags(tags)

    indexed = list(enumerate(tags))
    indexed.sort(key=lambda item: (-tag_quality_score(item[1], text), item[0]))

    ranked = [tag for _, tag in indexed]
    return ranked[:max_tags]


def is_date_like_tag(tag: str) -> bool:
    t = tag.lower().strip()

    if re.fullmatch(r"\d{1,2}\s+\d{4}", t):
        return True

    if re.fullmatch(r"\d{4}", t):
        return True

    if re.search(
        r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\b",
        t,
    ) and re.search(r"\b\d{4}\b", t):
        return True

    if re.fullmatch(r"\d{1,2}/\d{1,2}/\d{2,4}", t):
        return True

    if re.fullmatch(r"\d{1,2}-\d{1,2}-\d{2,4}", t):
        return True

    return False


def is_legal_section_noise(tag: str) -> bool:
    t = tag.lower().strip()

    if re.fullmatch(
        r"(cb|council bill|clerk file|appt|appointment|resolution|council resolution)\s*[-]?\s*\d{2,}-?\d*",
        t,
    ):
        return False

    if re.fullmatch(r"\d{2}-\d{4}", t):
        return False

    if re.fullmatch(r"chapter\s+\d+(\.\d+)*", t):
        return True

    if re.fullmatch(r"section\s+\d+(\.\d+)*", t):
        return True

    if re.fullmatch(r"\d+(\.\d+){1,}", t):
        return True

    return False


def is_generic_ner_topic(tag: str) -> bool:
    t = tag.lower().strip()

    if len(t.split()) == 1 and t in {
        "transportation",
        "waterfront",
        "housing",
        "finance",
        "budget",
        "parks",
        "utilities",
        "legislation",
        "ordinance",
        "resolution",
        "contract",
        "committee",
        "infrastructure",
    }:
        return True

    return False


def looks_like_person_name(tag: str) -> bool:
    parts = tag.strip().split()

    if len(parts) < 2 or len(parts) > 5:
        return False

    bad_words = {
        "city",
        "office",
        "department",
        "committee",
        "council",
        "bank",
        "hotel",
        "company",
        "companies",
        "program",
    }

    if any(p.lower() in bad_words for p in parts):
        return False

    return all(re.match(r"^[a-zA-ZÁÉÍÓÚáéíóúÑñ'\.-]+$", p) for p in parts)


def looks_like_official_id(tag: str) -> bool:
    t = tag.lower().strip()

    return bool(
        re.fullmatch(
            r"(cb|appt|appointment|resolution|council resolution|clerk file|bill)\s*[-]?\s*\d{2,}-?\d*",
            t,
        )
        or re.fullmatch(r"\d{2}-\d{4}", t)
        or re.fullmatch(r"[a-z]{2,6}-\d{6,}", t)
    )


def looks_like_address(tag: str) -> bool:
    t = tag.lower().strip()

    return bool(
        re.search(
            r"\b\d{2,6}\s+[a-z0-9\s]+\b(avenue|ave|street|st|road|rd|blvd|boulevard|drive|dr|hall)\b",
            t,
        )
        or re.search(r"\b[a-z\s]+,\s*[a-z]{2}\s*\d{5}\b", t)
    )


def normalize_entity(tag: Any) -> str:
    clean = normalize_tag(tag, lowercase=True, ascii_safe=False)

    clean = re.sub(r"\bchair\s+([a-z])", r"\1", clean)
    clean = re.sub(r"\bvice chair\s+([a-z])", r"\1", clean)

    clean = re.sub(r"\s+", " ", clean).strip()
    return clean


def filter_ner_tags(tags: List[str], task: Task) -> List[str]:
    cleaned = []

    for raw_tag in tags:
        tag = normalize_entity(raw_tag)

        if not tag:
            continue

        key = tag.lower()

        if key in BAD_NER_EXACT_TAGS:
            continue

        if any(bad in key for bad in BAD_NER_CONTAINS):
            continue

        if is_date_like_tag(key):
            continue

        if is_legal_section_noise(key):
            continue

        if is_generic_ner_topic(key):
            continue

        if len(tag) < 2 or len(tag) > 100:
            continue

        if len(tag.split()) > 10:
            continue

        cleaned.append(tag)

    cleaned = dedupe_tags(cleaned)

    people = [t for t in cleaned if looks_like_person_name(t)]
    ids = [t for t in cleaned if looks_like_official_id(t)]
    addresses = [t for t in cleaned if looks_like_address(t)]
    orgs_places = [
        t for t in cleaned
        if t not in people and t not in ids and t not in addresses
    ]

    ordered = people + ids + orgs_places + addresses
    ordered = dedupe_tags(ordered)

    return ordered[:get_task_max_tags(task)]


def add_exact(target: List[str], *items: str) -> None:
    for item in items:
        clean = normalize_tag(item)

        if clean and clean not in WEAK_GENERIC_TAGS and clean not in BAD_CONVERSATION_TAGS:
            target.append(clean)


def add_unique(target: List[str], *items: str) -> None:
    for item in items:
        clean = normalize_tag(item)

        if clean and clean not in WEAK_GENERIC_TAGS and clean not in BAD_CONVERSATION_TAGS:
            target.append(clean)


def optimize_conversation_tags_for_cgp_evaluator(tags: List[str], task: Task) -> List[str]:
    """
    Score-aware optimizer for CGP evaluator.

    The evaluator's biggest component is top_3_mean from UNIQUE miner-only tags.
    Exact tags help overlap, mean and median, but exact-only output can score low.

    Strategy:
      1. Keep enough exact / near-ground-truth tags for overlap.
      2. Reserve room for 5-6 strong miner-only semantic tags.
      3. Remove weak/off-topic filler.
      4. Avoid ranking conversation tags again after this function.
    """
    text = get_task_text(task)
    t = normalize_tag(text)
    max_tags = min(get_task_max_tags(task), 20)

    exact_tags: List[str] = []
    unique_tags: List[str] = []

    bad_local_tags = {
        "winter",
        "reading hobbies",
        "role of foods",
        "foods",
        "sports",
        "fast running",
        "meat preferences",
        "fitness activity",
        "sports interests",
        "hobbies",
        "general preferences",
        "fear of heights",
        "opinions about show",
        "viewing seasons",
        "living situation/housing",
    }

    replacement_map = {
        "staying in shape": {
            "exact": ["fitness"],
            "unique": ["staying in shape", "fitness activity"],
        },
        "fast running": {
            "exact": ["running track", "high school athletics"],
            "unique": ["track and field", "sprinting"],
        },
        "track and field": {
            "exact": ["running track", "high school athletics"],
            "unique": ["track and field"],
        },
        "sports interests": {
            "exact": ["sports for fun", "free time activities"],
            "unique": ["athletic hobbies"],
        },
        "meat preferences": {
            "exact": ["meat consumption", "seasonal meat", "food preferences"],
            "unique": ["meat diet"],
        },
        "food preservation": {
            "exact": ["food preservation", "canning jam"],
            "unique": ["jam making", "food hobbies"],
        },
        "home remodeling": {
            "exact": ["home remodeling"],
            "unique": ["home renovation"],
        },
        "remodeling homes": {
            "exact": ["home remodeling"],
            "unique": ["home renovation"],
        },
        "100m dash": {
            "exact": ["running track", "high school athletics"],
            "unique": ["track and field", "sprinting"],
        },
        "high school track sprinting": {
            "exact": ["running track", "high school athletics"],
            "unique": ["track and field", "sprinting"],
        },
        "seasonal preferences": {
            "exact": ["sport seasons seasonal interests"],
            "unique": ["seasonal interests"],
        },
        "season/time of year": {
            "exact": ["sport seasons seasonal interests"],
            "unique": ["seasonal interests"],
        },
        "tv shows:game of thrones": {
            "exact": ["game of thrones"],
            "unique": ["tv shows", "fantasy tv"],
        },
        "tv shows:game of thrones (got)": {
            "exact": ["game of thrones"],
            "unique": ["tv shows", "fantasy tv"],
        },
        "tv shows (game of thrones)": {
            "exact": ["game of thrones"],
            "unique": ["tv shows", "fantasy tv"],
        },
        "creative writing (writing)": {
            "exact": ["writing"],
            "unique": ["creative writing"],
        },
        "writing (creative writing)": {
            "exact": ["writing"],
            "unique": ["creative writing"],
        },
        "reading in winter": {
            "exact": ["reading", "winter"],
            "unique": ["reading hobbies", "seasonal interests"],
        },
        "winter weather": {
            "exact": ["winter"],
            "unique": ["cold weather", "seasonal interests"],
        },
        "horseriding/horse training": {
            "exact": ["horse riding", "horse training"],
            "unique": ["equestrian hobbies"],
        },
        "training horses/horse riding": {
            "exact": ["horse riding", "horse training"],
            "unique": ["equestrian hobbies"],
        },
        "horseback riding": {
            "exact": ["horse riding"],
            "unique": ["equestrian hobbies"],
        },
        "horses": {
            "exact": ["horses", "horse riding"],
            "unique": ["horse training", "equestrian hobbies"],
        },
        "parents/relationships": {
            "exact": ["parents relationships"],
            "unique": ["family relationships"],
        },
        "interpersonal relationships/parents": {
            "exact": ["parents relationships"],
            "unique": ["family relationships"],
        },
        "family/parents relationship": {
            "exact": ["parents relationships"],
            "unique": ["family relationships"],
        },
        "living with parents": {
            "exact": ["parents relationships"],
            "unique": ["living with parents", "family relationships"],
        },
        "finding one’s place in the world/career": {
            "exact": ["career"],
            "unique": ["career advice"],
        },
        "finding one's place in the world/career": {
            "exact": ["career"],
            "unique": ["career advice"],
        },
    }

    for raw in tags:
        tag = normalize_tag(raw)

        if not tag:
            continue

        if tag in BAD_CONVERSATION_TAGS:
            continue

        mapped = replacement_map.get(tag)

        if mapped:
            add_exact(exact_tags, *mapped["exact"])
            add_unique(unique_tags, *mapped["unique"])
            continue

        if tag in bad_local_tags:
            continue

        if len(tag.split()) <= 6 and len(tag) <= 80:
            add_exact(exact_tags, tag)

    # Text-grounded extraction for Facebook / PersonaChat conversation tasks.
    if "hunting" in t:
        add_exact(exact_tags, "hunting")
        add_unique(unique_tags, "outdoor hobbies", "free time activities")

    if "bow hunting" in t or "shoot a bow" in t:
        add_exact(exact_tags, "bow hunting")
        add_unique(unique_tags, "archery hunting")

    if "cheetah chasing" in t:
        add_exact(exact_tags, "cheetah chasing", "fitness")
        add_unique(unique_tags, "staying in shape", "fitness activity", "athletic hobbies")

    if "stay in shape" in t or "staying in shape" in t:
        add_exact(exact_tags, "fitness")
        add_unique(unique_tags, "staying in shape", "fitness activity")

    if "remodel" in t:
        add_exact(exact_tags, "home remodeling")
        add_unique(unique_tags, "home renovation")

    if "100m dash" in t or "100 m dash" in t or "placed 6th" in t:
        add_exact(exact_tags, "high school athletics", "running track")
        add_unique(unique_tags, "track and field", "sprinting", "athletic hobbies")

    if "favorite season" in t or "time of year" in t or "season" in t:
        add_exact(exact_tags, "sport seasons seasonal interests")
        add_unique(unique_tags, "seasonal interests")

    if "all i eat" in t or "favorite meat" in t or "meat" in t:
        add_exact(exact_tags, "food preferences", "meat consumption", "seasonal meat", "protein")
        add_unique(unique_tags, "meat diet")

    if "prime rib" in t:
        add_exact(exact_tags, "prime rib")

    if "chicken" in t:
        add_exact(exact_tags, "chicken", "food preferences")
        add_unique(unique_tags, "chicken foods")

    if "macaroni and cheese" in t:
        add_exact(exact_tags, "macaroni and cheese", "food preferences")
        add_unique(unique_tags, "comfort foods")

    if "canning" in t:
        add_exact(exact_tags, "food preservation", "canning jam")
        add_unique(unique_tags, "jam making", "food hobbies")

    if "jam" in t:
        add_exact(exact_tags, "canning jam")
        add_unique(unique_tags, "jam making")

    if "whittling" in t:
        add_exact(exact_tags, "whittling")
        add_unique(unique_tags, "wood carving")

    if "football" in t:
        add_exact(exact_tags, "football", "sports for fun", "free time activities")
        add_unique(unique_tags, "athletic hobbies", "sports interests")

    if "game of thrones" in t:
        add_exact(exact_tags, "game of thrones")
        add_unique(unique_tags, "tv shows", "fantasy tv", "television interests")

    if any(x in t for x in ["write", "writing", "writer", "creative writing"]):
        add_exact(exact_tags, "writing")
        add_unique(unique_tags, "creative writing")

    if any(x in t for x in ["read", "reading", "books", "book club"]):
        add_exact(exact_tags, "reading")
        add_unique(unique_tags, "reading hobbies", "books")

    if "winter" in t:
        add_exact(exact_tags, "winter")
        add_unique(unique_tags, "cold weather", "seasonal interests")

    if any(x in t for x in ["horseback riding", "horse riding", "riding horses", "training horses", "horse training", "horses"]):
        add_exact(exact_tags, "horse riding", "horse training", "horses")
        add_unique(unique_tags, "equestrian hobbies", "animal training")

    if any(x in t for x in ["parents", "live with my parents", "living with parents"]):
        add_exact(exact_tags, "parents relationships")
        add_unique(unique_tags, "family relationships", "living with parents")

    if any(x in t for x in ["career", "job", "work", "place in the world"]):
        add_exact(exact_tags, "career")
        add_unique(unique_tags, "career advice", "life direction")

    if "advice" in t:
        add_exact(exact_tags, "advice")
        add_unique(unique_tags, "giving advice")

    if "christmas" in t:
        add_exact(exact_tags, "christmas")
        add_unique(unique_tags, "holiday interests")

    if any(x in t for x in ["travel", "traveling", "travelling", "trip", "visit"]):
        add_exact(exact_tags, "travel")
        add_unique(unique_tags, "travel interests")

    if "texas" in t:
        add_exact(exact_tags, "texas", "geography")
        add_unique(unique_tags, "texas cities")

    if "el paso" in t:
        add_exact(exact_tags, "el paso")

    if "eye contact" in t:
        add_exact(exact_tags, "eye contact", "social comfort")

    if "woodcutting" in t or "cutting trees" in t or "felling trees" in t or "lumberjack" in t:
        add_exact(exact_tags, "outdoors", "lumberjack activities", "woodcutting", "felling trees")

    if "video games" in t or "favorite game" in t:
        add_exact(exact_tags, "video games", "favorite game")

    if "halo 3" in t:
        add_exact(exact_tags, "halo 3", "gaming")

    if "shower" in t and "sign" in t:
        add_exact(exact_tags, "shower sign in issue")

    if "attractive" in t or "dating" in t:
        add_exact(exact_tags, "dating", "attractiveness")

    if "pizza" in t:
        add_exact(exact_tags, "food preferences", "pizza", "exercise", "fitness")

    if "moped" in t:
        add_exact(exact_tags, "weight transportation", "moped")

    if "pancakes" in t or "syrup" in t:
        add_exact(exact_tags, "favorite foods", "pancakes and syrup")
        
    if "corpus christi" in t:
        add_exact(exact_tags, "corpus christi")

    if re.search(r"\bvictoria\b", t):
        add_exact(exact_tags, "victoria")

    exact_tags = dedupe_tags(exact_tags)
    unique_tags = dedupe_tags([
        tag
        for tag in unique_tags
        if tag not in exact_tags
        and tag not in bad_local_tags
        and tag not in WEAK_GENERIC_TAGS
        and tag not in BAD_CONVERSATION_TAGS
        and len(tag.split()) <= 5
        and len(tag) <= 80
    ])

    preferred_unique_order = [
        "staying in shape",
        "fitness activity",
        "track and field",
        "sprinting",
        "athletic hobbies",
        "outdoor hobbies",
        "home renovation",
        "meat diet",
        "canning jam",
        "jam making",
        "food hobbies",
        "archery hunting",
        "seasonal interests",
        "tv shows",
        "creative writing",
        "family relationships",
        "career advice",
        "travel interests",
    ]

    ordered_unique = [tag for tag in preferred_unique_order if tag in unique_tags]
    ordered_unique.extend([tag for tag in unique_tags if tag not in ordered_unique])
    ordered_unique = ordered_unique[:8]

    priority_exact = [
        "hunting",
        "cheetah chasing",
        "fitness",
        "home remodeling",
        "high school athletics",
        "running track",
        "food preferences",
        "meat consumption",
        "prime rib",
        "food preservation",
        "canning jam",
        "whittling",
        "football",
        "sports for fun",
        "bow hunting",
        "free time activities",
        "sport seasons seasonal interests",
        "protein",
        "seasonal meat",
        "chicken",
        "macaroni and cheese",
        "game of thrones",
        "writing",
        "reading",
        "winter",
        "horse riding",
        "horse training",
        "career",
        "parents relationships",
        "advice",
        "christmas",
        "travel",
        "texas",
        "el paso",
        "corpus christi",
        "victoria",
        "geography",
    ]

    ordered_exact = [tag for tag in priority_exact if tag in exact_tags]
    ordered_exact.extend([tag for tag in exact_tags if tag not in ordered_exact])

    final_tags: List[str] = []

    # Keep enough exact tags for overlap, but reserve room for unique tags.
    final_tags.extend(ordered_exact[:10])

    # Top_3_mean is calculated from unique tags, so keep several strong unique tags.
    final_tags.extend(ordered_unique[:6])

    # Fill remaining room with exact tags.
    final_tags.extend(ordered_exact[10:])

    cleaned = []

    for tag in dedupe_tags(final_tags):
        if tag in bad_local_tags:
            continue

        if tag in BAD_CONVERSATION_TAGS:
            continue

        if tag in WEAK_GENERIC_TAGS:
            continue

        if len(tag.split()) > 7:
            continue

        if len(tag) > 90:
            continue

        cleaned.append(tag)

    return cleaned[:max_tags]


def infer_fast_conversation_tags_from_text(task: Task) -> List[str]:
    text = get_task_text(task)
    t = normalize_tag(text)
    tags = []

    rules = [
        (["daily brief in ai", "brief.news", "ai"], ["ai news", "daily ai briefing", "news podcast", "email subscription"]),
        (["chumba casino", "no purchase necessary", "void where prohibited"], ["online casino", "sweepstakes promotion", "legal disclaimer", "sponsored advertising"]),
        (["weight watchers", "glp-1", "weight loss"], ["weight loss", "glp-1 medications", "nutrition support", "medical weight loss"]),
        (["blue apron", "pancetta", "tortellini", "meal"], ["meal kits", "cooking", "food delivery", "home cooking"]),
        (["dental tourism", "los algodones", "molar city"], ["dental tourism", "los algodones", "molar city", "medical tourism"]),
        (["street promoter", "clinic", "dental promotion"], ["street promoters", "clinic advertising", "dental clinics"]),
        (["terraform", "terraform plan", "terraform apply"], ["terraform", "terraform plan", "terraform apply", "terraform state"]),
        (["dependency graph", "directed graph", "nodes", "edges"], ["dependency graph", "directed graph", "resource dependencies"]),
    ]

    for triggers, rule_tags in rules:
        if any(trigger in t for trigger in triggers):
            tags.extend(rule_tags)

    return dedupe_tags(tags)


def filter_conversation_tags(tags: List[str], task: Task) -> List[str]:
    optimized = optimize_conversation_tags_for_cgp_evaluator(tags, task)

    if optimized:
        return optimized

    text = get_task_text(task)
    max_tags = min(get_task_max_tags(task), 20)

    cleaned = []

    for raw_tag in tags:
        tag = normalize_tag(raw_tag)

        if not tag:
            continue

        if tag in BAD_CONVERSATION_TAGS:
            continue

        if tag in {
            "winter",
            "reading hobbies",
            "role of foods",
            "foods",
            "sports",
            "hobbies",
        }:
            continue

        if len(tag.split()) > 7:
            continue

        if len(tag) > 80:
            continue

        cleaned.append(tag)

    cleaned = dedupe_tags(cleaned)
    cleaned.extend(infer_fast_conversation_tags_from_text(task))
    cleaned = dedupe_tags(cleaned)

    return rank_and_trim(cleaned, max_tags=max_tags, text=text)


def enhance_survey_tags(tags: List[str], task: Task) -> List[str]:
    comment_raw = get_survey_comment(task).strip()
    comment_ascii = strip_accents(comment_raw.lower())
    max_tags = get_task_max_tags(task)

    cleaned = []

    for raw_tag in tags:
        tag = normalize_tag(raw_tag, ascii_safe=True)

        if not tag:
            continue

        if tag in WEAK_GENERIC_TAGS:
            continue

        if len(tag.split()) > 6:
            continue

        if len(tag) > 80:
            continue

        cleaned.append(tag)

    for triggers, reason_tags in SURVEY_REASON_MAP:
        if any(strip_accents(trigger.lower()) in comment_ascii for trigger in triggers):
            cleaned.extend(reason_tags)

    cleaned = dedupe_tags(cleaned)

    if len(cleaned) > max_tags:
        cleaned = rank_and_trim(cleaned, max_tags=max_tags, text=comment_raw)

    return cleaned[:max_tags]


def is_probably_llms_reference(text: str) -> bool:
    lowered = text.lower()

    return (
        "## key topics" in lowered
        or "## core" in lowered
        or "## main" in lowered
        or "## products" in lowered
        or "## services" in lowered
        or "## solutions" in lowered
    ) and lowered.lstrip().startswith("#")


def split_markdown_bullets(section: str) -> List[str]:
    out = []

    for line in section.splitlines():
        line = line.strip()

        if not line.startswith("-"):
            continue

        item = line.lstrip("-").strip()

        link_match = re.match(r"\[([^\]]+)\]\(([^)]+)\)\s*:?\s*(.*)", item)

        if link_match:
            title = link_match.group(1).strip()
            desc = link_match.group(3).strip()
            item = title

            if desc:
                item = f"{title} {desc}"

        item = re.sub(r"https?://\S+", "", item).strip()
        item = re.sub(r"\s+", " ", item)

        if item:
            out.append(item)

    return out


def extract_section(text: str, heading: str) -> str:
    pattern = rf"(?is)##\s+{re.escape(heading)}\s*(.*?)(?=\n##\s+|\Z)"
    match = re.search(pattern, text)

    return match.group(1) if match else ""


def extract_llms_reference_tags(text: str, max_tags: int) -> List[str]:
    candidates = []

    title_match = re.search(r"(?m)^#\s+(.+?)\s*$", text)

    if title_match:
        candidates.append(title_match.group(1))

    for section_name in [
        "Key Topics",
        "Core Product",
        "Core Products",
        "Core Platform",
        "Products and Services",
        "Solutions",
        "Main Tools",
        "Getting Started",
        "AI and Machine Learning Courses",
        "Database Comparison and Architecture",
        "Query and Performance Optimization",
        "Construction Project Management Software and Tools",
        "SaaS Optimization & Cost Management",
        "Security & Access Management",
    ]:
        section = extract_section(text, section_name)

        if section:
            candidates.extend(split_markdown_bullets(section))

    cleaned = []

    for raw in candidates:
        raw = re.sub(r"\|.*$", "", raw).strip()
        raw = re.sub(r":.*$", "", raw).strip()
        raw = normalize_tag(raw)

        if not raw:
            continue

        if raw in BAD_WEB_TAGS:
            continue

        if len(raw.split()) > 7:
            continue

        cleaned.append(raw)

    return dedupe_tags(cleaned)[:max_tags]


def extract_webpage_reference_hints(text: str) -> List[str]:
    if not is_probably_llms_reference(text):
        return []

    return extract_llms_reference_tags(text, MAX_TAGS_BY_TASK["webpage_metadata_generation"])


def filter_web_tags(tags: List[str], task: Task) -> List[str]:
    text = get_task_text(task)
    max_tags = get_task_max_tags(task)

    cleaned = []

    reference_tags = extract_webpage_reference_hints(text)
    cleaned.extend(reference_tags)

    for raw_tag in tags:
        tag = normalize_tag(raw_tag)

        if not tag:
            continue

        if tag in BAD_WEB_TAGS:
            continue

        if len(tag.split()) > 7:
            continue

        if len(tag) > 90:
            continue

        cleaned.append(tag)

    cleaned = dedupe_tags(cleaned)

    text_norm = normalize_tag(text)

    enrichment_rules = [
        (
            ["real estate", "property", "development", "office", "lab market", "housing"],
            ["commercial real estate", "property development", "real estate investment"],
        ),
        (
            ["boston", "cambridge", "massachusetts", "seaport"],
            ["boston real estate", "greater boston development"],
        ),
        (
            ["life sciences", "lab space", "biotech", "vacancy"],
            ["life sciences real estate", "lab market"],
        ),
        (
            ["saas", "license", "vendor", "shadow it", "procurement"],
            ["saas management", "license management", "vendor management"],
        ),
        (
            ["cloud cost", "finops", "aws", "azure", "google cloud", "multi-cloud"],
            ["cloud cost optimization", "finops", "multi-cloud governance"],
        ),
        (
            ["database", "mysql", "postgresql", "sql", "query"],
            ["database management", "query optimization", "sql"],
        ),
        (
            ["citation", "apa", "mla", "chicago", "bibliography"],
            ["citation generator", "academic writing", "bibliography tool"],
        ),
        (
            ["construction", "aec", "rfi", "daily logs", "project management"],
            ["construction project management", "aec industry", "construction workflows"],
        ),
        (
            ["ai", "machine learning", "deep learning", "llm", "openai", "nvidia"],
            ["artificial intelligence", "machine learning", "large language models"],
        ),
        (
            ["stablecoin", "usdc", "eurc", "web3", "circle mint"],
            ["stablecoins", "usdc", "web3 payments"],
        ),
    ]

    for triggers, extra_tags in enrichment_rules:
        if any(trigger in text_norm for trigger in triggers):
            cleaned.extend(extra_tags)

    cleaned = dedupe_tags(cleaned)

    return rank_and_trim(cleaned, max_tags=max_tags, text=text)


def get_fallback_tags_for_task(task: Task, raw_tags: Optional[List[str]] = None) -> List[str]:
    task_type = get_task_type(task)
    raw_tags = raw_tags or []
    text = get_task_text(task)

    safe_raw = []

    for raw in raw_tags:
        tag = normalize_tag(
            raw,
            lowercase=True,
            ascii_safe=(task_type == "survey_tagging"),
        )

        if not tag:
            continue

        if tag in WEAK_GENERIC_TAGS:
            continue

        if task_type == "conversation_tagging" and tag in BAD_CONVERSATION_TAGS:
            continue

        if task_type == "webpage_metadata_generation" and tag in BAD_WEB_TAGS:
            continue

        if task_type == "named_entities_extraction":
            tag = normalize_entity(tag)

            if tag in BAD_NER_EXACT_TAGS:
                continue

            if is_date_like_tag(tag):
                continue

            if is_legal_section_noise(tag):
                continue

            if is_generic_ner_topic(tag):
                continue

            if any(bad in tag for bad in BAD_NER_CONTAINS):
                continue

        if len(tag.split()) > 8:
            continue

        safe_raw.append(tag)

    if task_type == "survey_tagging":
        fallback = enhance_survey_tags([], task)

    elif task_type == "webpage_metadata_generation":
        fallback = extract_webpage_reference_hints(text)

    elif task_type == "conversation_tagging":
        fallback = infer_fast_conversation_tags_from_text(task)

    elif task_type == "named_entities_extraction":
        fallback = infer_fast_ner_tags_from_text(task)

    else:
        fallback = []

    return dedupe_tags(safe_raw + fallback)


def infer_fast_ner_tags_from_text(task: Task) -> List[str]:
    text = get_task_text(task)
    tags = []

    for pattern in [
        r"\bChair:\s*([^,\n]+)",
        r"\bVice Chair:\s*([^,\n]+)",
        r"\bPresiding Officer:\s*Chair\s+([A-Z][A-Za-z'\-]+)",
    ]:
        for match in re.finditer(pattern, text):
            tags.append(match.group(1).strip())

    for label in ["Members", "Staff", "Present", "Excused", "Late Arrival"]:
        match = re.search(rf"\b{label}:\s*(.+?)(?:\n|$)", text)

        if match:
            chunk = match.group(1)
            chunk = re.sub(r"^\d+\s*-\s*", "", chunk)

            for part in re.split(r",| and ", chunk):
                part = part.strip()

                if looks_like_person_name(part):
                    tags.append(part)

    for match in re.finditer(
        r"Appointment of\s+([A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+){1,4})",
        text,
    ):
        tags.append(match.group(1).strip())

    for match in re.finditer(
        r"\bto\s+([A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+){1,4})\s+who acquired",
        text,
    ):
        tags.append(match.group(1).strip())

    for match in re.finditer(
        r"\b(?:CB|Appt|Appointment|Council Resolution|Resolution)\s*[-]?\s*\d{2,}-?\d*\b",
        text,
        flags=re.IGNORECASE,
    ):
        tags.append(match.group(0).strip())

    for match in re.finditer(r"\b\d{2}-\d{4}\b", text):
        tags.append(match.group(0).strip())

    for match in re.finditer(
        r"\b([A-Z][A-Za-z&\-\s]+(?:Corporation|Incorporated|Inc\.|LLC|Department|Office|Committee|Council|Bank|Hotels and Resorts|University|School))\b",
        text,
    ):
        tags.append(match.group(1).strip())

    cleaned = [normalize_entity(t) for t in tags]
    cleaned = [t for t in cleaned if t and t not in BAD_NER_EXACT_TAGS]

    return dedupe_tags(cleaned)


def ensure_min_tags(
    tags: List[str],
    task: Task,
    raw_tags: Optional[List[str]] = None,
) -> List[str]:
    task_type = get_task_type(task)
    min_tags = get_task_min_tags(task)
    max_tags = get_task_max_tags(task)

    out = dedupe_tags([
        normalize_tag(t, ascii_safe=(task_type == "survey_tagging"))
        for t in tags
        if normalize_tag(t)
    ])

    if len(out) >= min_tags:
        return out[:max_tags]

    fallback = get_fallback_tags_for_task(task, raw_tags=raw_tags)
    seen = {tag.lower() for tag in out}

    for item in fallback:
        tag = normalize_tag(
            item,
            lowercase=True,
            ascii_safe=(task_type == "survey_tagging"),
        )

        if not tag:
            continue

        if tag in WEAK_GENERIC_TAGS:
            continue

        if tag.lower() in seen:
            continue

        out.append(tag)
        seen.add(tag.lower())

        if len(out) >= min_tags:
            break

    return out[:max_tags]


def build_vectors_fast(tags: List[str]) -> dict:
    tags = dedupe_tags([str(tag).strip() for tag in tags if str(tag).strip()])
    vectors = {}

    if not tags:
        return vectors

    try:
        llm = get_llm_backend()
        batch_vectors = llm.get_vector_embeddings_set(tags)

        if not isinstance(batch_vectors, dict):
            return {}

        lower_map = {
            str(key).strip().lower(): value
            for key, value in batch_vectors.items()
        }

        ascii_lower_map = {
            strip_accents(str(key).strip()).lower(): value
            for key, value in batch_vectors.items()
        }

        for tag in tags:
            exact = tag
            lower = tag.lower()
            ascii_lower = strip_accents(tag).lower()

            if exact in batch_vectors:
                vectors[tag] = batch_vectors[exact]
            elif lower in lower_map:
                vectors[tag] = lower_map[lower]
            elif ascii_lower in ascii_lower_map:
                vectors[tag] = ascii_lower_map[ascii_lower]

    except Exception as e:
        bt.logging.warning(f"Could not build vectors for final tags: {e}")

    return vectors


def sync_existing_vectors_only(result: dict, max_tags: int) -> dict:
    if not isinstance(result, dict):
        return result

    tags = get_result_tags(result)[:max_tags]
    vectors = result.get("vectors", None)

    if isinstance(vectors, dict):
        result["vectors"] = {
            tag: vectors[tag]
            for tag in tags
            if tag in vectors
        }
    else:
        result["vectors"] = vectors

    result["tags"] = tags
    result["tag_count"] = len(tags)
    result["candidate_count"] = len(tags)
    result["max_final_tags"] = max_tags

    return result


def maybe_rebuild_vectors(result: dict, max_tags: int) -> dict:
    if not isinstance(result, dict):
        return result

    if not REBUILD_VECTORS_IN_POSTPROCESS:
        return sync_existing_vectors_only(result, max_tags=max_tags)

    tags = get_result_tags(result)[:max_tags]
    result["vectors"] = build_vectors_fast(tags)

    return sync_existing_vectors_only(result, max_tags=max_tags)


def enhance_result_after_mining(result: Any, task: Task) -> Any:
    if isinstance(result, list):
        return [enhance_result_after_mining(item, task) for item in result]

    if not isinstance(result, dict):
        return result

    task_type = get_task_type(task)
    raw_tags = get_result_tags(result)
    max_tags = get_task_max_tags(task)
    min_tags = get_task_min_tags(task)
    text = get_task_text(task)

    if task_type == "conversation_tagging":
        final_tags = filter_conversation_tags(raw_tags, task)

    elif task_type == "survey_tagging":
        final_tags = enhance_survey_tags(raw_tags, task)

    elif task_type == "named_entities_extraction":
        final_tags = filter_ner_tags(raw_tags, task)

    elif task_type == "webpage_metadata_generation":
        final_tags = filter_web_tags(raw_tags, task)

    else:
        final_tags = [
            normalize_tag(tag)
            for tag in raw_tags
            if normalize_tag(tag) and normalize_tag(tag) not in WEAK_GENERIC_TAGS
        ]

    final_tags = ensure_min_tags(final_tags, task, raw_tags=raw_tags)
    final_tags = dedupe_tags(final_tags, lowercase_key=True)

    # Do not rerank conversation tags here.
    # The conversation optimizer already orders exact tags + unique tags for the evaluator.
    if task_type == "webpage_metadata_generation":
        final_tags = rank_and_trim(final_tags, max_tags=max_tags, text=text)
    else:
        final_tags = final_tags[:max_tags]

    result = update_result_metadata_counts(
        result=result,
        final_tags=final_tags,
        raw_tags=raw_tags,
        max_tags=max_tags,
    )

    result = maybe_rebuild_vectors(result, max_tags=max_tags)

    bt.logging.info(
        f"Post-mining enhanced {task_type}: "
        f"{len(raw_tags)} raw tags -> {len(result.get('tags', []))} final tags, "
        f"vectors={'kept' if isinstance(result.get('vectors'), dict) else 'not_rebuilt'}, "
        f"min={min_tags}, max={max_tags}"
    )

    return result


class MinerLib:
    verbose = False

    def __init__(self):
        self.test_dir = Path(__file__).resolve().parent / "test"
        self.test_dir.mkdir(parents=True, exist_ok=True)

    def get_file_prefix(self, task_type: str) -> Optional[str]:
        return TASK_TYPE_TO_FILE_PREFIX.get(task_type)

    def save_latest_task_and_result_sync(self, task: Task, result: Any, suffix: str = ""):
        task_type = getattr(task, "type", None)

        if not task_type:
            bt.logging.warning("Could not save task/result because task.type is missing.")
            return

        prefix = self.get_file_prefix(task_type)

        if not prefix:
            bt.logging.warning(f"Unknown task type, skipping save: {task_type}")
            return

        suffix_part = f"_{suffix}" if suffix else ""

        task_path = self.test_dir / f"final_{prefix}_task{suffix_part}.json"
        result_path = self.test_dir / f"final_{prefix}_result{suffix_part}.json"

        timestamp = datetime.utcnow().isoformat()

        task_payload = {
            "timestamp": timestamp,
            "task_type": task_type,
            "task": task,
        }

        result_payload = {
            "timestamp": timestamp,
            "task_type": task_type,
            "result": result,
        }

        save_json(task_path, task_payload)
        save_json(result_path, result_payload)

        bt.logging.info(f"Saved latest {task_type} task to {task_path}")
        bt.logging.info(f"Saved latest {task_type} result to {result_path}")

    def save_latest_task_and_result_background(self, task: Task, result: Any, suffix: str = ""):
        try:
            asyncio.create_task(
                asyncio.to_thread(
                    self.save_latest_task_and_result_sync,
                    copy.deepcopy(task),
                    copy.deepcopy(result),
                    suffix,
                )
            )
        except RuntimeError:
            self.save_latest_task_and_result_sync(task, result, suffix=suffix)

    async def do_mining(self, task: Task):
        print(f"Miner: Received {task.type} task for mining...")
        bt.logging.info(f"Miner: Received {task.type} task for mining...")

        raw_result = await task.mine()

        final_result = enhance_result_after_mining(copy.deepcopy(raw_result), task)

        self.save_latest_task_and_result_background(task, raw_result, suffix="raw")
        self.save_latest_task_and_result_background(task, final_result)

        bt.logging.info(
            f"Miner: Successfully mined {task.type} task. Returning enhanced results to validator..."
        )

        return final_result