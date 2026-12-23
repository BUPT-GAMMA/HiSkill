import re
from typing import Dict, List, Optional, Tuple

from .atomic_schema import AtomicOp


def _normalize_webshop_goal_text(text: str) -> str:
    cleaned = text or ""
    cleaned = re.sub(r"\b(men|women|girls|boys)'s\b", r"\1", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bmens\b", "men", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bwomens\b", "women", cleaned, flags=re.IGNORECASE)
    return cleaned


def normalize_token(text: str) -> str:
    text = _normalize_webshop_goal_text(text).lower().strip()
    text = re.sub(r"[^a-z0-9\s_]", " ", text)
    text = re.sub(r"\b(the|a|an|some)\b", " ", text)
    text = re.sub(r"\b\d+\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def normalize_webshop_attribute_value(key: str, value: str) -> str:
    key_norm = normalize_token(key)
    raw = value.lower().strip()
    if key_norm == "size":
        raw = re.sub(r"[^a-z0-9\s\-x\.]", " ", raw)
        raw = raw.replace("-", " ")
        raw = re.sub(r"\s+", " ", raw).strip()
        return raw
    if key_norm == "color":
        raw = re.sub(r"[^a-z0-9\s\-\.]", " ", raw)
        raw = re.sub(r"\s+", " ", raw).strip()
        return raw
    return normalize_token(value)


def infer_alfworld_task_type(goal: str) -> str:
    text = (goal or "").lower().replace("_", " ").replace("-", " ")
    normalized = normalize_token(text)
    if ("look at" in normalized and ("under" in normalized or "light" in normalized)) or (
        "examine" in normalized and "desklamp" in normalized
    ) or ("look" in normalized and "light" in normalized):
        return "Look"
    if re.search(r"\bclean(?:ed|ing)?\b", normalized):
        return "Clean"
    if re.search(r"\b(?:heat|heated|hot)\b", normalized):
        return "Heat"
    if re.search(r"\bcool(?:ed|ing)?\b", normalized):
        return "Cool"
    if re.search(r"\btwo\b", normalized):
        return "Pick2"
    return "Pick"


def infer_webshop_task_type(goal: str) -> str:
    lowered = goal.lower()
    apparel_keywords = [
        'shirt', 'dress', 't-shirt', 'polo', 'pants', 'jeans', 'jacket', 'coat',
        'sweater', 'blouse', 'skirt', 'shorts', 'underwear', 'swimsuit', 'hoodie',
        'vest', 'cardigan', 'suit', 'blazer', 'tee', 'top', 'leggings',
        'sweatshirt', 'sport coat', 'tuxedo', 'lounge', 'sleepwear', 'pajama',
        'jumpsuit', 'romper', 'overalls', 'overall',
    ]
    footwear_keywords = [
        'shoe', 'boot', 'sandal', 'sneaker', 'slipper', 'loafer', 'heel', 'flat',
        'oxford', 'pump', 'moccasin', 'flip-flop', 'footwear',
    ]
    home_keywords = [
        'pillow', 'curtain', 'rug', 'mat', 'blanket', 'bedding', 'towel', 'lamp',
        'decor', 'furniture', 'cushion', 'sheet', 'tablecloth', 'vase',
        'throw blanket', 'throw blankets', 'window covering', 'window coverings',
    ]
    electronics_keywords = [
        'phone', 'laptop', 'tablet', 'computer', 'headphone', 'earphone', 'speaker',
        'charger', 'cable', 'mouse', 'keyboard', 'monitor', 'camera', 'electronic',
        'device', 'gadget',
    ]
    accessories_keywords = [
        'bag', 'wallet', 'belt', 'hat', 'cap', 'scarf', 'glove', 'jewelry',
        'necklace', 'bracelet', 'ring', 'earring', 'sunglasses', 'glasses',
        'purse', 'backpack', 'handbag', 'tie', 'bow', 'watch',
    ]
    beauty_health_keywords = [
        'makeup', 'cosmetic', 'skincare', 'lotion', 'cream', 'shampoo', 'conditioner',
        'perfume', 'cologne', 'soap', 'body wash', 'lipstick', 'mascara', 'foundation',
        'serum', 'moisturizer', 'hair cutting', 'hair styling', 'hairdressing', 'barber',
    ]
    for keyword in apparel_keywords:
        if keyword in lowered:
            return 'apparel'
    for keyword in footwear_keywords:
        if keyword in lowered:
            return 'footwear'
    for keyword in home_keywords:
        if keyword in lowered:
            return 'home_decor'
    for keyword in electronics_keywords:
        if keyword in lowered:
            return 'electronics'
    for keyword in accessories_keywords:
        if keyword in lowered:
            return 'accessories'
    for keyword in beauty_health_keywords:
        if keyword in lowered:
            return 'beauty_health'
    return 'other'


def infer_scienceworld_task_type(task_name_or_goal: str) -> str:
    lowered = normalize_token(task_name_or_goal)
    if "task 3" in lowered or any(token in lowered for token in ["find animal", "find plant", "find living thing", "find non living thing"]):
        return "find_and_move"
    if "task 10" in lowered or any(token in lowered for token in ["thermometer", "melting point", "temperature"]):
        return "measurement"
    if "task 1" in lowered or any(token in lowered for token in ["boil", "freeze", "melt", "state of matter"]):
        return "state_change"
    if "task 2" in lowered or any(token in lowered for token in ["conductivity", "power component", "circuit", "electrical"]):
        return "circuit"
    if "task 4" in lowered or any(token in lowered for token in ["grow plant", "grow fruit", "planting", "soil", "seed"]):
        return "growth"
    if "task 5" in lowered or any(token in lowered for token in ["chemistry", "mix paint", "mix", "pour"]):
        return "chemistry"
    if "task 6" in lowered or "lifespan" in lowered:
        return "classification"
    return "scienceworld_general"


def infer_scienceworld_task_subtype(task_name_or_goal: str) -> str:
    lowered = normalize_token(task_name_or_goal)
    if not lowered:
        return ""
    if "crosspollinated to produce fruit" in lowered:
        return "growth_cross_pollination"
    if "plant from seed" in lowered:
        return "growth_seed_to_reproduction"
    if "use chemistry to create" in lowered and "paint" in lowered and "part way done" in lowered:
        return "chemistry_paint_tertiary"
    if "use chemistry to create" in lowered and "paint" in lowered:
        return "chemistry_paint_secondary"
    if lowered.startswith("your task is to freeze "):
        return "state_change_freeze"
    if lowered.startswith("your task is to melt "):
        return "state_change_melt"
    if lowered.startswith("your task is to boil "):
        return "state_change_boil"
    if "renewable vs nonrenewable energy" in lowered or ("renewable" in lowered and "electric motor" in lowered):
        return "circuit_renewable_power"
    if "electrically conductive" in lowered:
        return "circuit_conductivity_classification"
    if "measure" in lowered and "melting point" in lowered and "box" in lowered:
        return "measurement_threshold_sort"
    if "measure" in lowered and "thermometer" in lowered:
        return "measurement_direct_read"
    if "find" in lowered and "move" in lowered:
        return "find_and_move"
    return infer_scienceworld_task_type(task_name_or_goal)


def _extract_webshop_product_phrase(goal: str) -> str:
    normalized = normalize_token(_normalize_webshop_goal_text(goal))
    text = re.sub(r"^find me\s+", "", normalized)
    text = re.sub(r"price lower than\s*[0-9]+(?:\.[0-9]+)?\s*dollars?", "", text)
    head = re.split(r"\bwith\b|\bfor\b", text, maxsplit=1)[0]
    head = re.sub(r"\s+", " ", head).strip(" ,")
    if not head:
        return ""
    segments = [segment.strip() for segment in re.split(r"\s*,\s*", head) if segment.strip()]
    candidate = segments[-1] if segments else head
    tokens = [
        token for token in candidate.split()
        if token not in {"men", "women", "girls", "boys", "s", "find", "me"}
    ]
    if not tokens:
        tokens = [token for token in head.split() if token not in {"s"}]
    if not tokens:
        return ""
    return " ".join(tokens[-4:])


def _canonicalize_webshop_constraint_key(key: str) -> str:
    normalized = normalize_token(key)
    tokens = normalized.split()
    if "color" in tokens:
        return "color"
    if "size" in tokens:
        return "size"
    if len(tokens) >= 2 and tokens[-1] in {"fit", "style", "material", "sleeve", "inseam", "waist", "width"}:
        return " ".join(tokens[-2:])
    if tokens:
        return " ".join(tokens[-2:])
    return normalized


def _webshop_constraint_spans(text: str) -> List[Tuple[int, int, str, str]]:
    """Extract key:value constraints without consuming the product phrase before the key."""
    spans: List[Tuple[int, int, str, str]] = []
    pattern = re.compile(
        r"([a-zA-Z][a-zA-Z0-9\s/&\-\(\)]{0,50}?)\s*:\s*([^,]+)",
        flags=re.IGNORECASE,
    )
    connector_pattern = re.compile(r"\b(?:with|and|for)\s+", flags=re.IGNORECASE)
    for match in pattern.finditer(text):
        raw_key = match.group(1)
        raw_value = match.group(2)
        key_start_offset = 0
        for connector in connector_pattern.finditer(raw_key):
            key_start_offset = connector.end()
        key_text = raw_key[key_start_offset:].strip(" ,")
        key = _canonicalize_webshop_constraint_key(key_text)
        value = normalize_webshop_attribute_value(key, raw_value)
        if not key or not value or len(key.split()) > 4:
            continue
        start = match.start(1) + key_start_offset
        while start > 0 and text[start - 1] == " ":
            start -= 1
        spans.append((start, match.end(), key, value))
    return spans


def _remove_webshop_constraint_spans(text: str, spans: List[Tuple[int, int, str, str]]) -> str:
    if not spans:
        return text
    parts: List[str] = []
    cursor = 0
    for start, end, _, _ in sorted(spans, key=lambda item: item[0]):
        if start < cursor:
            continue
        parts.append(text[cursor:start])
        cursor = end
    parts.append(text[cursor:])
    cleaned = "".join(parts)
    cleaned = re.sub(r"\b(with|and|for)\s*(,|$)", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r",\s*,+", ", ", cleaned)
    return cleaned


def _extract_webshop_gender_from_main_text(text: str) -> str:
    normalized = normalize_token(_normalize_webshop_goal_text(text))
    tokens = normalized.split()
    for gender in ("women", "men", "girls", "boys"):
        if gender in tokens:
            return gender
    return ""


def parse_webshop_goal(goal: str) -> Dict[str, str]:
    lowered = _normalize_webshop_goal_text(goal.strip())
    normalized = normalize_token(goal)
    parsed = {
        'task_type': infer_webshop_task_type(goal),
        'query': normalized,
        'size': '',
        'color': '',
        'price_upper': '',
        'product_hint': '',
        'product_phrase': '',
        'gender': '',
        'required_terms': [],
        'attribute_constraints': {},
    }

    keyed_constraints = {}
    price_match = re.search(r'price lower than\s*([0-9]+(?:\.[0-9]+)?)', lowered, re.IGNORECASE)
    if price_match:
        parsed['price_upper'] = price_match.group(1)

    stripped_goal = re.sub(r'^find me\s+', '', lowered, flags=re.IGNORECASE)
    constraint_spans = _webshop_constraint_spans(stripped_goal)
    for _, _, key, value in constraint_spans:
        keyed_constraints[key] = value

    main_text = _remove_webshop_constraint_spans(stripped_goal, constraint_spans)
    main_text = re.sub(
        r',?\s*(?:and\s*)?price lower than\s*[0-9]+(?:\.[0-9]+)?\s*dollars?',
        '',
        main_text,
        flags=re.IGNORECASE,
    )
    main_text = re.sub(r',\s*and\s*', ', ', main_text)
    main_text = re.sub(r'\s+', ' ', main_text).strip(' ,')

    parsed['attribute_constraints'] = keyed_constraints
    parsed['color'] = keyed_constraints.get('color', '')
    parsed['size'] = keyed_constraints.get('size', '')
    parsed['gender'] = _extract_webshop_gender_from_main_text(main_text)

    stripped = main_text
    parsed['query'] = normalize_token(stripped)
    parsed['product_phrase'] = _extract_webshop_product_phrase(stripped)
    parsed['product_hint'] = parsed['task_type'].replace('_', ' ')

    residual = normalize_token(stripped)
    for value in keyed_constraints.values():
        if value:
            residual = residual.replace(value, ' ')
    for phrase in [parsed['product_phrase'], parsed['gender'], parsed['product_hint']]:
        if phrase:
            residual = residual.replace(phrase, ' ')
    residual = re.sub(r'\b(with|for|and|or|daily wear|price lower than|find me)\b', ' ', residual)
    required_terms: List[str] = []
    for segment in re.split(r',| with | for ', residual):
        term = normalize_token(segment)
        if not term or len(term) < 3:
            continue
        if term not in required_terms:
            required_terms.append(term)
        tokens = term.split()
        if len(tokens) > 4:
            for connector in (" and ", " with ", " for "):
                for subterm in normalize_token(segment).split(connector):
                    subterm = normalize_token(subterm)
                    if subterm and 3 <= len(subterm) and subterm not in required_terms:
                        required_terms.append(subterm)
            for ngram_size in (2, 3):
                for start in range(0, max(0, len(tokens) - ngram_size + 1)):
                    ngram = " ".join(tokens[start:start + ngram_size])
                    if ngram and ngram not in required_terms:
                        required_terms.append(ngram)
    parsed['required_terms'] = required_terms[:6]
    return parsed


def parse_alfworld_goal(goal: str) -> Dict[str, str]:
    lowered = normalize_token(goal)
    parsed = {
        "task_type": infer_alfworld_task_type(goal),
        "target_object": "",
        "target_receptacle": "",
        "toggle_object": "",
        "object_count": "1",
        "heat_tool": "",
        "cool_tool": "",
        "clean_tool": "",
        "work_receptacle": "",
        "source_receptacle": "",
    }
    if "look at" in lowered and "under" in lowered:
        match = re.search(r"look at ([a-z0-9_ ]+) under ([a-z0-9_ ]+)", lowered)
        if match:
            parsed["target_object"] = normalize_token(match.group(1))
            parsed["toggle_object"] = normalize_token(match.group(2))
            if parsed["toggle_object"] == "desklamp":
                parsed["work_receptacle"] = "desk"
        return parsed

    if "examine" in lowered and "desklamp" in lowered:
        match = re.search(r"examine ([a-z0-9_ ]+) with ([a-z0-9_ ]+)", lowered)
        if match:
            parsed["target_object"] = normalize_token(match.group(1))
            parsed["toggle_object"] = normalize_token(match.group(2))
            if parsed["toggle_object"] == "desklamp":
                parsed["work_receptacle"] = "desk"
        return parsed

    quantity_match = re.search(r"put two ([a-z0-9_ ]+) (?:in|on) ([a-z0-9_ ]+)", lowered)
    if quantity_match:
        parsed["target_object"] = normalize_token(quantity_match.group(1))
        parsed["target_receptacle"] = normalize_token(quantity_match.group(2))
        parsed["object_count"] = "2"
        return parsed

    find_two_match = re.search(r"find two ([a-z0-9_ ]+) and put them (?:in|on) ([a-z0-9_ ]+)", lowered)
    if find_two_match:
        parsed["target_object"] = normalize_token(find_two_match.group(1))
        parsed["target_receptacle"] = normalize_token(find_two_match.group(2))
        parsed["object_count"] = "2"
        return parsed

    chained_stateful_match = re.search(
        r"(?:heat|cool|clean) ([a-z0-9_ ]+) and put it (?:in|on) ([a-z0-9_ ]+)",
        lowered,
    )
    if chained_stateful_match:
        parsed["target_object"] = normalize_token(chained_stateful_match.group(1))
        parsed["target_receptacle"] = normalize_token(chained_stateful_match.group(2))
        return parsed

    stateful_match = re.search(r"put (?:a )?(?:hot|cool|clean) ([a-z0-9_ ]+) (?:in|on) ([a-z0-9_ ]+)", lowered)
    if stateful_match:
        parsed["target_object"] = normalize_token(stateful_match.group(1))
        parsed["target_receptacle"] = normalize_token(stateful_match.group(2))
        return parsed

    generic_match = re.search(r"put ([a-z0-9_ ]+) (?:in|on) ([a-z0-9_ ]+)", lowered)
    if generic_match:
        parsed["target_object"] = normalize_token(generic_match.group(1))
        parsed["target_receptacle"] = normalize_token(generic_match.group(2))
        return parsed

    return parsed


def parse_scienceworld_goal(goal: str, task_name: str = "") -> Dict[str, str]:
    raw_goal = goal.strip()
    if not task_name:
        task_name_match = re.search(r"\[taskname:\s*([^\]]+)\]", raw_goal, re.IGNORECASE)
        if task_name_match:
            task_name = task_name_match.group(1).strip()
    goal_text = re.sub(r"^\s*\[taskname:\s*[^\]]+\]\s*", "", raw_goal, flags=re.IGNORECASE).strip()
    lowered = normalize_token(raw_goal)
    lowered_goal_text = normalize_token(goal_text)
    task_name_norm = normalize_token(task_name)
    parsed = {
        "task_name": task_name,
        "task_type": infer_scienceworld_task_type(task_name or goal),
        "task_subtype": infer_scienceworld_task_subtype(goal_text) or infer_scienceworld_task_subtype(task_name),
        "target_object": "",
        "target_seed": "",
        "target_container": "",
        "target_room": "",
        "source_room": "",
        "delivery_room": "",
        "condition_target_room": "",
        "target_object_type": "",
        "requires_focus": False,
        "measurement_device": "",
        "conditional_containers": {},
        "conditional_targets": [],
        "focus_sequence": [],
        "focus_aliases": [],
        "query": lowered,
    }

    source_room_match = re.search(
        r"(?:located around|can be found in|is found in|are found in)(?:\s+the)?\s+(kitchen|foundry|workshop|bathroom|outside|living room|bedroom|greenhouse|art studio|hallway)",
        goal_text,
        re.IGNORECASE,
    )
    if source_room_match:
        parsed["source_room"] = normalize_token(source_room_match.group(1))
        parsed["target_room"] = parsed["source_room"]
    delivery_room_match = re.search(
        r"\b(?:red|green|blue|orange|purple|yellow)\s+box\s+in(?:\s+the)?\s+(kitchen|foundry|workshop|bathroom|outside|living room|bedroom|greenhouse|art studio|hallway)",
        goal_text,
        re.IGNORECASE,
    )
    if delivery_room_match:
        parsed["delivery_room"] = normalize_token(delivery_room_match.group(1))
        if not parsed["target_room"]:
            parsed["target_room"] = parsed["delivery_room"]
    room_match = re.search(
        r"(?:in|to|inside|around)(?:\s+the)?\s+(kitchen|foundry|workshop|bathroom|outside|living room|bedroom|greenhouse|art studio|hallway)",
        goal_text,
        re.IGNORECASE,
    )
    if room_match and not parsed["target_room"]:
        parsed["target_room"] = normalize_token(room_match.group(1))
    condition_room_match = re.search(
        r"\bboxes?\s+are\s+located\s+around(?:\s+the)?\s+(kitchen|foundry|workshop|bathroom|outside|living room|bedroom|greenhouse|art studio|hallway)",
        goal_text,
        re.IGNORECASE,
    )
    if condition_room_match:
        parsed["condition_target_room"] = normalize_token(condition_room_match.group(1))
        if not parsed["delivery_room"]:
            parsed["delivery_room"] = parsed["condition_target_room"]

    box_match = re.search(r"(?:place|put|move)[^.]*?(?:in|to)(?:\s+the)?\s+((?:red|green|blue|orange|purple|yellow)\s+box)", goal_text, re.IGNORECASE)
    if not box_match:
        box_match = re.search(r"((?:red|green|blue|orange|purple|yellow)\s+box)", goal_text, re.IGNORECASE)
    if box_match:
        parsed["target_container"] = normalize_token(box_match.group(1))
    for condition_match in re.finditer(
        r"(?:^|[.!?]\s*)if\s+(.+?)\s*,\s*(?:(focus on)|(place|put|move))\s+(?:it|[a-z0-9 \-]+)?\s*(?:in|to)?(?:\s+the)?\s+((?:red|green|blue|orange|purple|yellow)\s+box)",
        goal_text,
        flags=re.IGNORECASE,
    ):
        condition, focus_word, _move_word, container = condition_match.groups()
        target = normalize_token(container)
        action_type = "focus" if focus_word else "move"
        condition_text = normalize_token(condition)
        threshold_match = re.search(r"\b(above|below)\s+(-?\d+(?:\.\d+)?)", condition, flags=re.IGNORECASE)
        comparator = threshold_match.group(1).lower() if threshold_match else ""
        threshold = float(threshold_match.group(2)) if threshold_match else None
        parsed["conditional_containers"][condition_text] = target
        condition_target = {"condition": condition_text, "target": target, "action_type": action_type}
        if comparator:
            condition_target["comparator"] = comparator
            condition_target["threshold"] = threshold
        parsed["conditional_targets"].append(condition_target)
    if parsed["conditional_targets"] and len({item.get("target", "") for item in parsed["conditional_targets"]}) > 1:
        parsed["target_container"] = ""

    if any(token in lowered_goal_text for token in ["focus on", "find animal", "find plant", "find living thing", "find non living thing"]):
        parsed["requires_focus"] = True

    for phrase in ["non living thing", "living thing", "animal", "plant", "fruit", "component", "substance", "liquid"]:
        if phrase in lowered_goal_text:
            parsed["target_object_type"] = normalize_token(phrase)
            break

    measure_match = re.search(
        r"(?:measure(?:\s+the)?(?:\s+(?:temperature|melting point))?(?:\s+of)?|use\s+thermometer\s+on)\s+([a-z0-9 \-]+?)(?:,|\.| which| if|$)",
        goal_text,
        re.IGNORECASE,
    )
    if measure_match and not parsed["target_object"]:
        parsed["target_object"] = normalize_token(measure_match.group(1))

    for pattern in [
        r"determine if\s+([a-z0-9 \-]+)\s+is electrically conductive",
        r"change\s+the\s+state\s+of\s+matter\s+of\s+([a-z0-9 \-]+?)(?:\.|,|$)",
        r"(?:boil|freeze|melt)\s+([a-z0-9 \-]+)",
        r"measure(?: the)? melting point of\s+([a-z0-9 \-]+)",
        r"use thermometer on\s+([a-z0-9 \-]+)",
        r"next\s*,?\s+focus\s+on\s+([a-z0-9 \-]+?)(?:\.|,| if|$)",
        r"focus on\s+([a-z0-9 \-]+?)(?:\.|,| if|$)",
        r"move\s+([a-z0-9 \-]+)\s+to\s+(?:the\s+)?(?:red|green|blue|orange|purple)\s+box",
        r"find\s+(?:an|a|the)?\s*([a-z0-9 \-]+)\s+and move",
    ]:
        match = re.search(pattern, goal_text, re.IGNORECASE)
        if match:
            candidate = normalize_token(match.group(1))
            generic_target = candidate in {
                "thing",
                "object",
                "item",
                "substance",
                "liquid",
                parsed.get("target_object_type", ""),
            }
            if candidate and candidate != parsed.get("measurement_device") and (
                not generic_target or not parsed.get("target_object")
            ):
                parsed["target_object"] = candidate
            break

    growth_seed_match = re.search(r"grow a\s+([a-z0-9 \-]+?)\s+plant from seed", goal_text, re.IGNORECASE)
    if growth_seed_match:
        seed_root = normalize_token(growth_seed_match.group(1))
        if seed_root:
            parsed["target_seed"] = f"{seed_root} seed"
            if not parsed["target_object"] or parsed["target_object"] in {"seed", "plant"} or parsed["target_object"].endswith("plant from seed"):
                parsed["target_object"] = parsed["target_seed"]
            if not parsed["target_room"]:
                seed_room_match = re.search(
                    r"seeds can be found in(?:\s+the)?\s+(kitchen|foundry|workshop|bathroom|outside|living room|bedroom|greenhouse|art studio|hallway)",
                    goal_text,
                    re.IGNORECASE,
                )
                if seed_room_match:
                    parsed["source_room"] = normalize_token(seed_room_match.group(1))
                    parsed["target_room"] = parsed["source_room"]
    growth_fruit_match = None if growth_seed_match else re.search(r"grow a\s+([a-z0-9 \-]+?)\.", goal_text, re.IGNORECASE)
    if growth_fruit_match:
        fruit_root = normalize_token(growth_fruit_match.group(1))
        if fruit_root:
            parsed["target_seed"] = f"{fruit_root} seed"
            parsed["target_object"] = fruit_root
            parsed["requires_focus"] = True
            if not parsed["target_object_type"]:
                parsed["target_object_type"] = "fruit"

    paint_match = re.search(r"use chemistry to create\s+([a-z0-9 \-]+paint)", goal_text, re.IGNORECASE)
    if paint_match:
        paint_name = normalize_token(paint_match.group(1))
        if paint_name:
            parsed["target_object"] = paint_name
            parsed["requires_focus"] = True
            if not parsed["target_object_type"]:
                parsed["target_object_type"] = "paint"

    if "thermometer" in lowered:
        parsed["measurement_device"] = "thermometer"
    if parsed.get("target_object") in {"thing", "object", "item"}:
        parsed["target_object"] = ""
    if parsed.get("target_object") and parsed.get("target_object") == parsed.get("target_object_type"):
        parsed["target_object"] = ""
    if parsed.get("target_object") == parsed.get("measurement_device"):
        parsed["target_object"] = ""

    if not parsed["task_name"] and task_name_norm:
        parsed["task_name"] = task_name_norm
    if not parsed["target_object_type"] and task_name_norm:
        if "find animal" in task_name_norm:
            parsed["target_object_type"] = "animal"
        elif "find plant" in task_name_norm:
            parsed["target_object_type"] = "plant"
        elif "find living thing" in task_name_norm:
            parsed["target_object_type"] = "living thing"
        elif "find non living thing" in task_name_norm:
            parsed["target_object_type"] = "non living thing"

    focus_sequence = []
    focus_aliases = []
    for match in re.finditer(
        r"\b(?:first|next|then)\s*,?\s+focus\s+on\s+(?:the |a |an )?([a-z0-9 \-]+?)(?:\.|,| if| then| next|$)",
        goal_text,
        flags=re.IGNORECASE,
    ):
        focus_target = normalize_token(match.group(1))
        if focus_target in {"thing", "object", "item"}:
            focus_aliases.append("object")
        elif focus_target:
            focus_sequence.append(focus_target)
    if focus_sequence:
        if parsed.get("target_object") or parsed.get("target_seed"):
            explicit_target_tokens = set(normalize_token(parsed.get("target_object", "") + " " + parsed.get("target_seed", "")).split())
            type_tokens = set(normalize_token(parsed.get("target_object_type", "")).split())
            filtered_sequence = []
            for value in focus_sequence:
                value_tokens = set(normalize_token(value).split())
                if not value_tokens:
                    continue
                if value_tokens == {"object"}:
                    filtered_sequence.append(value)
                    continue
                if type_tokens and value_tokens <= type_tokens and not (value_tokens & explicit_target_tokens):
                    continue
                filtered_sequence.append(value)
            focus_sequence = filtered_sequence
        parsed["focus_sequence"] = list(dict.fromkeys(focus_sequence))
    if focus_aliases:
        parsed["focus_aliases"] = list(dict.fromkeys(focus_aliases))
    return parsed


def _placeholder_role(value: str, task_context: Dict[str, str]) -> Tuple[str, Optional[str]]:
    normalized = normalize_token(value)
    if task_context.get("target_object") and normalized == task_context["target_object"]:
        return "{target_object}", "target_object"
    if task_context.get("target_receptacle") and normalized == task_context["target_receptacle"]:
        return "{target_receptacle}", "target_receptacle"
    if task_context.get("toggle_object") and normalized == task_context["toggle_object"]:
        return "{toggle_object}", "toggle_object"
    if normalized in {"microwave", "fridge", "sinkbasin", "bathtubbasin", "desklamp"}:
        role = {
            "microwave": "heat_tool",
            "fridge": "cool_tool",
            "sinkbasin": "clean_tool",
            "bathtubbasin": "clean_tool",
            "desklamp": "toggle_object",
        }[normalized]
        return "{" + role + "}", role
    return normalized, None


def _normalize_alfworld_phrase(value: str) -> str:
    normalized = normalize_token(value)
    normalized = re.sub(r"\b(first|second|third|held|clean|hot|heated|cooled|cool|target|destination|necessary)\b", " ", normalized)
    normalized = re.sub(r"\b(inside|it|them|there|task|object|objects|requirements|complete)\b", " ", normalized)
    normalized = re.sub(r"\b(back|already open|already opened|potential|common|other|another)\b", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _resolve_alfworld_object(value: str, task_context: Dict[str, str]) -> str:
    normalized = _normalize_alfworld_phrase(value)
    target_object = task_context.get("target_object", "")
    if not normalized and target_object:
        return target_object
    if target_object:
        target_tokens = set(target_object.split())
        normalized_tokens = set(normalized.split())
        if target_object in normalized or target_tokens & normalized_tokens:
            return target_object
    return normalized


def _resolve_alfworld_receptacle(value: str, task_context: Dict[str, str]) -> str:
    normalized = _normalize_alfworld_phrase(value)
    target_receptacle = task_context.get("target_receptacle", "")
    if target_receptacle:
        target_tokens = set(target_receptacle.split())
        normalized_tokens = set(normalized.split())
        if target_receptacle in normalized or target_tokens & normalized_tokens:
            return target_receptacle
    aliases = {
        "garbage can": "garbagecan",
        "soap bottle": "soapbottle",
        "toilet paper": "toiletpaper",
        "coffee table": "coffeetable",
        "side table": "sidetable",
        "dining table": "diningtable",
    }
    for alias, canonical in aliases.items():
        normalized = re.sub(rf"\b{re.escape(alias)}\b", canonical, normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _parse_alfworld_natural_action(
    normalized_action: str,
    bind_value,
    task_context: Dict[str, str],
) -> Optional[str]:
    """Map natural-language memory actions onto ALFWorld atomic action types."""
    text = normalized_action

    def bind_local(role_key: str, raw_value: str):
        bind_value(role_key, raw_value)

    def object_phrase(raw_value: str) -> str:
        return _resolve_alfworld_object(raw_value, task_context)

    def receptacle_phrase(raw_value: str) -> str:
        return _resolve_alfworld_receptacle(raw_value, task_context)

    nav_place_match = re.search(
        r"^(?:navigate|go|move|return)\s+(?:back\s+)?to\s+(.+?)(?:\s+(?:and\s+)?open\s+it)?\s+and\s+(?:place|put)\s+(.+?)(?:\s+(?:inside|into|in|on|to)(?:\s+(?:it|there))?)?$",
        text,
    )
    if nav_place_match:
        destination = receptacle_phrase(nav_place_match.group(1))
        obj = object_phrase(nav_place_match.group(2))
        if obj and destination:
            bind_local("object", obj)
            bind_local("destination", destination)
            return "move"

    open_place_match = re.search(
        r"^open\s+(.+?)\s+and\s+(?:place|put)\s+(.+?)(?:\s+(?:inside|into|in|on|to)(?:\s+(?:it|there))?)?$",
        text,
    )
    if open_place_match:
        destination = receptacle_phrase(open_place_match.group(1))
        obj = object_phrase(open_place_match.group(2))
        if obj and destination:
            bind_local("object", obj)
            bind_local("destination", destination)
            return "move"

    nav_take_match = re.search(
        r"^(?:navigate|go|move|return)\s+(?:back\s+)?to\s+(.+?)(?:\s+(?:and\s+)?open\s+it)?\s+and\s+(?:pick up|take|retrieve|acquire|get)\s+(.+?)(?:\s+from\s+(?:it|there))?$",
        text,
    )
    if nav_take_match:
        source = receptacle_phrase(nav_take_match.group(1))
        obj = object_phrase(nav_take_match.group(2))
        if obj and source:
            bind_local("object", obj)
            bind_local("source", source)
            return "take"

    open_take_match = re.search(
        r"^open\s+(.+?)\s+and\s+(?:pick up|take|retrieve|acquire|get)\s+(.+?)(?:\s+from\s+(?:it|there))?$",
        text,
    )
    if open_take_match:
        source = receptacle_phrase(open_take_match.group(1))
        obj = object_phrase(open_take_match.group(2))
        if obj and source:
            bind_local("object", obj)
            bind_local("source", source)
            return "take"

    move_match = re.search(
        r"(?:place|put|bring|move)\s+(.+?)\s+(?:inside|into|in|on|to)\s+(.+?)(?:\s+to complete.*)?$",
        text,
    )
    if move_match:
        obj = object_phrase(move_match.group(1))
        destination = receptacle_phrase(move_match.group(2))
        if obj and destination:
            bind_local("object", obj)
            bind_local("destination", destination)
            return "move"

    implicit_place_match = re.search(r"(?:navigate|go|move|return)\s+to\s+(.+?)\s+and\s+place\s+(.+?)\s+(?:inside|in|on|to)?\s*$", text)
    if implicit_place_match:
        destination = receptacle_phrase(implicit_place_match.group(1))
        obj = object_phrase(implicit_place_match.group(2))
        if obj and destination:
            bind_local("object", obj)
            bind_local("destination", destination)
            return "move"

    take_match = re.search(
        r"(?:pick up|take|retrieve|acquire|get)\s+(.+?)\s+from\s+(.+?)$",
        text,
    )
    if take_match:
        obj = object_phrase(take_match.group(1))
        source = receptacle_phrase(take_match.group(2))
        if obj and source:
            bind_local("object", obj)
            bind_local("source", source)
            return "take"

    search_take_match = re.search(
        r"(?:search|find|locate).*(?:for\s+(.+?)\s+and\s+)?(?:pick up|take|retrieve|acquire|get)\s+(.+?)(?:\s+from\s+(.+?))?$",
        text,
    )
    if search_take_match:
        obj = object_phrase(search_take_match.group(2) or search_take_match.group(1) or task_context.get("target_object", ""))
        source = receptacle_phrase(search_take_match.group(3) or task_context.get("source_receptacle", ""))
        if obj:
            bind_local("object", obj)
            if source:
                bind_local("source", source)
            return "take"

    pick_bare_match = re.search(r"^(?:pick up|pick|take|retrieve|acquire|get)\s+(.+?)$", text)
    if pick_bare_match:
        obj = object_phrase(pick_bare_match.group(1))
        source = receptacle_phrase(task_context.get("source_receptacle", ""))
        if obj:
            bind_local("object", obj)
            if source:
                bind_local("source", source)
            return "take"

    process_match = re.search(r"\b(heat|cool|clean|slice)\s+(.+?)(?:\s+with\s+(.+?))?$", text)
    if process_match:
        process_type = process_match.group(1)
        obj = object_phrase(process_match.group(2))
        tool = receptacle_phrase(process_match.group(3) or task_context.get(f"{process_type}_tool", ""))
        if obj:
            bind_local("object", obj)
            if tool:
                bind_local("tool", tool)
            return process_type

    open_match = re.search(r"\bopen\s+(.+?)(?:\s+to\s+.*)?$", text)
    if open_match:
        receptacle = receptacle_phrase(open_match.group(1))
        if receptacle:
            bind_local("receptacle", receptacle)
            return "open"

    use_match = re.search(r"\b(?:turn on|use)\s+(.+?)$", text)
    if use_match:
        obj = object_phrase(use_match.group(1))
        if obj:
            bind_local("object", obj)
            return "use"

    go_match = re.search(r"\b(?:navigate|go|move|return)\s+(?:back\s+)?to\s+(.+?)(?:\s+(?:and|to|with)\s+.*)?$", text)
    if go_match:
        location = receptacle_phrase(go_match.group(1))
        if location:
            bind_local("location", location)
            return "go_to"

    if text.startswith(("observe", "scan", "survey", "start in", "start episode")) or text == "start":
        return "observe_room"
    if text.startswith(("search", "find", "locate", "systematically search", "help")):
        return "observe_room"

    return None


def _scienceworld_placeholder_role(value: str, task_context: Dict[str, str]) -> Tuple[str, Optional[str]]:
    stripped = value.strip()
    lowered = normalize_token(stripped)
    explicit_placeholders = {
        "<obj>": "target_object",
        "<object>": "target_object",
        "obj": "target_object",
        "object": "target_object",
        "<loc>": "target_room",
        "<room>": "target_room",
        "loc": "target_room",
        "room": "target_room",
        "<appliance>": "target_container",
        "<container>": "target_container",
        "container": "target_container",
        "<substance>": "target_object",
        "substance": "target_object",
        "<living thing>": "target_object",
        "<targetobject>": "target_object",
    }
    if stripped.startswith("{") and stripped.endswith("}"):
        role = stripped[1:-1]
        return stripped, role
    if lowered in explicit_placeholders:
        role = explicit_placeholders[lowered]
        return "{" + role + "}", role
    if stripped.isupper() and len(stripped) <= 8:
        if "LOC" in stripped or "ROOM" in stripped:
            return "{target_room}", "target_room"
        return "{target_object}", "target_object"
    if task_context.get("target_object") and lowered == task_context["target_object"]:
        return "{target_object}", "target_object"
    if task_context.get("target_container") and lowered == task_context["target_container"]:
        return "{target_container}", "target_container"
    if task_context.get("target_room") and lowered == task_context["target_room"]:
        return "{target_room}", "target_room"
    return lowered, None


def _scienceworld_room_from_text(text: str) -> str:
    match = re.search(
        r"\b(kitchen|foundry|workshop|bathroom|outside|living room|bedroom|greenhouse|art studio|hallway)\b",
        text or "",
        re.IGNORECASE,
    )
    if match:
        return match.group(1)
    if re.search(r"\boutside (?:area|location)\b", text or "", re.IGNORECASE):
        return "outside"
    return ""


def _scienceworld_clean_phrase(value: str) -> str:
    text = normalize_token(value)
    text = re.sub(r"\b(correct|target|goal|required|specific|identified|selected|current|initial|starting)\b", " ", text)
    text = re.sub(r"\b(task|requirement|requirements|condition|state|environment|surroundings|layout)\b", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _parse_scienceworld_natural_action(
    normalized_action: str,
    bind_value,
    task_context: Dict[str, str],
) -> Optional[str]:
    text = normalize_token(normalized_action)
    if not text:
        return "unknown"
    if text in {"start_episode", "start episode", "start"}:
        return "look_around"

    if text.startswith(("observe", "scan", "survey", "inventory and observe")):
        return "look_around"
    if text.startswith("look around"):
        return "look_around"
    if text.startswith("wait "):
        return "wait1"

    room = _scienceworld_room_from_text(text)
    nav_match = re.search(r"^(?:go|navigate|return|teleport|move)\s+(?:back\s+)?to\s+(.+)$", text)
    if nav_match and room:
        bind_value("room", room)
        return "teleport"

    nav_take_match = re.search(
        r"^(?:go|navigate|return|teleport|move)\s+(?:back\s+)?to\s+.+?\s+and\s+(?:pick up|take|retrieve|acquire|get|collect)\s+(.+)$",
        text,
    )
    if nav_take_match:
        obj = _scienceworld_clean_phrase(nav_take_match.group(1))
        if obj:
            bind_value("object", obj)
            return "pick_up"

    nav_focus_match = re.search(
        r"^(?:go|navigate|return|teleport|move)\s+(?:back\s+)?to\s+.+?\s+and\s+(?:locate|find|focus on|identify)\s+(.+)$",
        text,
    )
    if nav_focus_match:
        obj = _scienceworld_clean_phrase(nav_focus_match.group(1))
        if obj:
            bind_value("object", obj)
            return "focus"

    place_match = re.search(r"^(?:place|put|move)\s+(.+?)\s+(?:inside|into|in|on|to)\s+(.+)$", text)
    if place_match:
        obj = _scienceworld_clean_phrase(place_match.group(1))
        dst = _scienceworld_clean_phrase(place_match.group(2))
        if obj and dst:
            bind_value("object", obj)
            bind_value("destination", dst)
            return "move"

    take_match = re.search(r"^(?:pick up|take|retrieve|acquire|get|collect)\s+(.+?)(?:\s+from\s+(.+))?$", text)
    if take_match:
        obj = _scienceworld_clean_phrase(take_match.group(1))
        if obj:
            bind_value("object", obj)
            return "pick_up"

    focus_match = re.search(r"(?:focus on|locate and focus on|identify and focus on|locate|find|search for|identify)\s+(.+)$", text)
    if focus_match:
        obj = _scienceworld_clean_phrase(focus_match.group(1))
        if obj and obj not in {"goal", "room"}:
            bind_value("object", obj)
            return "focus"

    measure_match = re.search(
        r"^(?:measure|test|check|determine)\s+(?:the\s+)?(?:temperature|melting point|conductivity)?(?:\s+of)?\s+(.+?)(?:\s+with\s+(.+))?$",
        text,
    )
    if measure_match and not text.startswith("determine if "):
        obj = _scienceworld_clean_phrase(measure_match.group(1))
        tool = _scienceworld_clean_phrase(measure_match.group(2) or task_context.get("measurement_device", ""))
        if obj and tool:
            bind_value("object", tool)
            bind_value("target", obj)
            return "use"
        if obj:
            bind_value("object", obj)
            return "focus"

    if text.startswith(("inspect ", "review ", "monitor ")):
        obj = _scienceworld_clean_phrase(re.sub(r"^(inspect|review|monitor)\s+", "", text))
        obj = re.sub(r"\b(?:contents|state|status|temperature|changes?)\b", " ", obj)
        obj = re.sub(r"\s+", " ", obj).strip()
        if obj and obj not in {"environment", "room", "task"}:
            bind_value("object", obj)
            return "focus"
        return "look_around"

    prepare_match = re.search(r"^prepare\s+(.+?)(?:\s+for\s+.+)?$", text)
    if prepare_match:
        obj = _scienceworld_clean_phrase(prepare_match.group(1))
        if obj:
            bind_value("object", obj)
            return "focus"

    return None


def canonicalize_action_string(action: str) -> str:
    return normalize_token(action)


def parse_alfworld_action(
    action: str,
    task_context: Optional[Dict[str, str]] = None,
    op_id: str = "",
    support: int = 0,
) -> AtomicOp:
    task_context = task_context or {}
    raw_action = action.strip()
    normalized_action = normalize_token(raw_action)
    placeholders: Dict[str, str] = {}
    action_type = normalized_action.split()[0] if normalized_action else "unknown"
    args: Dict[str, str] = {}

    def bind_value(role_key: str, raw_value: str):
        bound_value, placeholder_role = _placeholder_role(raw_value, task_context)
        args[role_key] = bound_value
        if placeholder_role is not None:
            placeholders[role_key] = placeholder_role

    def bind_split_action(next_action_type: str, body: str, delimiter: str, left_key: str, right_key: str) -> bool:
        nonlocal action_type
        if delimiter not in body:
            return False
        left, right = body.split(delimiter, 1)
        left = left.strip()
        right = right.strip()
        if not left or not right:
            return False
        action_type = next_action_type
        bind_value(left_key, left)
        bind_value(right_key, right)
        return True

    is_composite_memory_action = bool(
        re.search(r"\b(and|then)\b", normalized_action)
        and re.search(
            r"\b(place|put|move|pick up|take|retrieve|acquire|get|heat|cool|clean|slice|open|use|turn on|pick)\b",
            normalized_action,
        )
    )
    if is_composite_memory_action:
        parsed_action_type = _parse_alfworld_natural_action(normalized_action, bind_value, task_context)
        if parsed_action_type:
            action_type = parsed_action_type

    if args or action_type == "observe_room":
        pass
    elif normalized_action.startswith("go to "):
        action_type = "go_to"
        bind_value("location", normalized_action[len("go to "):])
    elif normalized_action.startswith("open "):
        action_type = "open"
        bind_value("receptacle", normalized_action[len("open "):])
    elif normalized_action.startswith("close "):
        action_type = "close"
        bind_value("receptacle", normalized_action[len("close "):])
    elif normalized_action.startswith("take ") and " from " in normalized_action:
        bind_split_action("take", normalized_action[len("take "):], " from ", "object", "source")
    elif normalized_action.startswith("move ") and " to " in normalized_action:
        bind_split_action("move", normalized_action[len("move "):], " to ", "object", "destination")
    elif normalized_action.startswith("put ") and " in " in normalized_action:
        bind_split_action("move", normalized_action[len("put "):], " in ", "object", "destination")
    elif normalized_action.startswith("put ") and " on " in normalized_action:
        bind_split_action("move", normalized_action[len("put "):], " on ", "object", "destination")
    elif normalized_action.startswith("use "):
        action_type = "use"
        bind_value("object", normalized_action[len("use "):])
    elif normalized_action.startswith("heat ") and " with " in normalized_action:
        bind_split_action("heat", normalized_action[len("heat "):], " with ", "object", "tool")
    elif normalized_action.startswith("cool ") and " with " in normalized_action:
        bind_split_action("cool", normalized_action[len("cool "):], " with ", "object", "tool")
    elif normalized_action.startswith("clean ") and " with " in normalized_action:
        bind_split_action("clean", normalized_action[len("clean "):], " with ", "object", "tool")
    elif normalized_action.startswith("slice ") and " with " in normalized_action:
        bind_split_action("slice", normalized_action[len("slice "):], " with ", "object", "tool")
    elif normalized_action.startswith("examine "):
        action_type = "examine"
        bind_value("object", normalized_action[len("examine "):])
    elif normalized_action == "look":
        action_type = "look"
    elif normalized_action == "inventory":
        action_type = "inventory"
    elif normalized_action in {"observe room layout and available furniture", "start episode", "start_episode"}:
        action_type = "observe_room"
    else:
        parsed_action_type = _parse_alfworld_natural_action(normalized_action, bind_value, task_context)
        action_type = parsed_action_type or action_type or "unknown"

    if not args and action_type not in {"look", "inventory", "observe_room"}:
        parsed_action_type = _parse_alfworld_natural_action(normalized_action, bind_value, task_context)
        if parsed_action_type and args:
            action_type = parsed_action_type
        elif parsed_action_type == "observe_room":
            action_type = parsed_action_type

    normalized_parts = [action_type]
    if args:
        for key in sorted(args.keys()):
            normalized_parts.append(f"{key}={args[key]}")
    normalized = "|".join(normalized_parts)

    return AtomicOp(
        op_id=op_id or normalized,
        env_name="alfworld",
        action_type=action_type,
        args=args,
        raw_action=raw_action,
        normalized_action=normalized,
        placeholders=placeholders,
        support=support,
    )


def parse_scienceworld_action(
    action: str,
    task_context: Optional[Dict[str, str]] = None,
    op_id: str = "",
    support: int = 0,
) -> AtomicOp:
    task_context = task_context or {}
    raw_action = action.strip()
    lowered = raw_action.lower().strip()
    normalized_action_text = normalize_token(raw_action)
    placeholders: Dict[str, str] = {}
    args: Dict[str, str] = {}
    action_type = "unknown"

    def bind_value(role_key: str, raw_value: str):
        bound_value, placeholder_role = _scienceworld_placeholder_role(raw_value, task_context)
        args[role_key] = bound_value
        if placeholder_role is not None:
            placeholders[role_key] = placeholder_role

    def extract_room_from_move_tail(raw_tail: str) -> str:
        tail = raw_tail.strip()
        lowered_tail = tail.lower()
        lowered_tail = re.sub(r"^(to\s+)", "", lowered_tail).strip()
        lowered_tail = re.sub(r"^(the\s+)", "", lowered_tail).strip()
        room_pattern = r"(kitchen|foundry|workshop|bathroom|outside|living room|bedroom|greenhouse|art studio|hallway)"
        match = re.search(room_pattern, lowered_tail, re.IGNORECASE)
        if match:
            return match.group(1)
        if "outside location" in lowered_tail:
            return "outside"
        return ""

    if lowered == "look around":
        action_type = "look_around"
    elif lowered == "inventory":
        action_type = "inventory"
    elif lowered == "task":
        action_type = "task"
    elif lowered == "reset task":
        action_type = "reset_task"
    elif lowered == "wait":
        action_type = "wait"
    elif lowered == "wait1":
        action_type = "wait1"
    elif lowered.startswith("teleport to "):
        action_type = "teleport"
        bind_value("room", raw_action[len("teleport to "):])
    elif lowered.startswith("go to "):
        action_type = "teleport"
        destination = raw_action[len("go to "):]
        if lowered.startswith("go to door to "):
            destination = raw_action[len("go to door to "):]
        elif lowered.endswith(" door"):
            destination = raw_action[len("go to "):-len(" door")]
        elif lowered.startswith("go to ") and lowered.endswith(" door"):
            destination = raw_action[len("go to "):-len(" door")]
        bind_value("room", extract_room_from_move_tail(destination) or destination)
    elif lowered.startswith("pick up "):
        action_type = "pick_up"
        bind_value("object", raw_action[len("pick up "):])
    elif lowered.startswith("take "):
        action_type = "pick_up"
        bind_value("object", raw_action[len("take "):])
    elif lowered.startswith("eat "):
        action_type = "eat"
        bind_value("object", raw_action[len("eat "):])
    elif lowered.startswith("put down "):
        action_type = "put_down"
        bind_value("object", raw_action[len("put down "):])
    elif lowered.startswith("focus on "):
        action_type = "focus"
        bind_value("object", raw_action[len("focus on "):])
    elif lowered.startswith("move to ") or lowered.startswith("move to the "):
        action_type = "teleport"
        move_tail = raw_action[len("move "):]
        room = extract_room_from_move_tail(move_tail)
        bind_value("room", room or move_tail)
    elif lowered.startswith("move ") and " to " in lowered:
        action_type = "move"
        obj, dst = raw_action[len("move "):].split(" to ", 1)
        bind_value("object", obj)
        bind_value("destination", dst)
    elif lowered.startswith("look at "):
        action_type = "look_at"
        bind_value("object", raw_action[len("look at "):])
    elif lowered.startswith("look in "):
        action_type = "examine"
        bind_value("object", raw_action[len("look in "):])
    elif lowered.startswith("examine "):
        action_type = "examine"
        bind_value("object", raw_action[len("examine "):])
    elif lowered.startswith("read "):
        action_type = "read"
        bind_value("object", raw_action[len("read "):])
    elif lowered.startswith("open "):
        action_type = "open"
        bind_value("object", raw_action[len("open "):])
    elif lowered.startswith("close "):
        action_type = "close"
        bind_value("object", raw_action[len("close "):])
    elif lowered.startswith("activate "):
        action_type = "activate"
        bind_value("object", raw_action[len("activate "):])
    elif lowered.startswith("deactivate "):
        action_type = "deactivate"
        bind_value("object", raw_action[len("deactivate "):])
    elif lowered.startswith("disconnect "):
        action_type = "disconnect"
        bind_value("object", raw_action[len("disconnect "):])
    elif lowered.startswith("connect ") and " to " in lowered:
        action_type = "connect"
        src, dst = raw_action[len("connect "):].split(" to ", 1)
        bind_value("source", src)
        bind_value("target", dst)
    elif lowered.startswith("pour ") and " into " in lowered:
        action_type = "pour"
        src, dst = raw_action[len("pour "):].split(" into ", 1)
        bind_value("source", src)
        bind_value("destination", dst)
    elif lowered.startswith("dunk ") and " into " in lowered:
        action_type = "pour"
        src, dst = raw_action[len("dunk "):].split(" into ", 1)
        bind_value("source", src)
        bind_value("destination", dst)
    elif lowered.startswith("mix "):
        action_type = "mix"
        bind_value("object", raw_action[len("mix "):])
    elif lowered.startswith("use ") and " on " in lowered:
        action_type = "use"
        obj, target = raw_action[len("use "):].split(" on ", 1)
        bind_value("object", obj)
        bind_value("target", target)
    elif lowered.startswith("use "):
        action_type = "use"
        bind_value("object", raw_action[len("use "):])
    else:
        parsed_action_type = _parse_scienceworld_natural_action(normalized_action_text, bind_value, task_context)
        action_type = parsed_action_type or "unknown"

    normalized_parts = [action_type]
    if args:
        for key in sorted(args.keys()):
            normalized_parts.append(f"{key}={args[key]}")
    normalized = "|".join(normalized_parts)

    return AtomicOp(
        op_id=op_id or normalized,
        env_name="scienceworld",
        action_type=action_type,
        args=args,
        raw_action=raw_action,
        normalized_action=normalized,
        placeholders=placeholders,
        support=support,
    )


def parse_webshop_action(
    action: str,
    task_context: Optional[Dict[str, str]] = None,
    op_id: str = "",
    support: int = 0,
) -> AtomicOp:
    lowered = action.strip().lower()
    task_context = task_context or {}
    if lowered.startswith("search[") and lowered.endswith("]"):
        query = lowered[7:-1]
        return AtomicOp(
            op_id=op_id or "",
            env_name="webshop",
            action_type="search",
            args={"query": normalize_token(query)},
            raw_action=action.strip(),
            normalized_action=f"search|query={normalize_token(query)}",
            placeholders={},
            support=support,
        )
    if lowered.startswith("click[") and lowered.endswith("]"):
        target = lowered[6:-1].strip()
        normalized_target = normalize_token(target)
        action_type = "click"
        args = {"target": normalized_target}
        placeholders = {}
        if normalized_target in {"buy now"}:
            action_type = "buy"
            args = {}
        elif normalized_target in {"back to search", "prev", "next"} or "prev" in normalized_target or "next" in normalized_target:
            action_type = "navigate"
        elif target.startswith("[") and target.endswith("]"):
            token = normalize_token(target.strip("[]"))
            if "size" in token:
                action_type = "select_size"
                args = {"value": "{size_constraint}"}
                placeholders = {"value": "size_constraint"}
            elif "color" in token:
                action_type = "select_color"
                args = {"value": "{color_constraint}"}
                placeholders = {"value": "color_constraint"}
        elif re.fullmatch(r"b[0-9a-z]{9}", normalized_target):
            action_type = "click_product"
            args = {"asin": "{product_asin}"}
            placeholders = {"asin": "product_asin"}
        elif task_context.get("size") and normalized_target == task_context["size"]:
            action_type = "select_size"
            args = {"value": "{size_constraint}"}
            placeholders = {"value": "size_constraint"}
        elif task_context.get("color") and normalized_target == task_context["color"]:
            action_type = "select_color"
            args = {"value": "{color_constraint}"}
            placeholders = {"value": "color_constraint"}
        elif normalized_target in {"description", "features", "reviews"}:
            action_type = "inspect"
            args = {"target": normalized_target}
        return AtomicOp(
            op_id=op_id or "",
            env_name="webshop",
            action_type=action_type,
            args=args,
            raw_action=action.strip(),
            normalized_action="|".join([action_type] + [f"{key}={value}" for key, value in sorted(args.items())]),
            placeholders=placeholders,
            support=support,
        )
    return AtomicOp(
        op_id=op_id or "",
        env_name="webshop",
        action_type="unknown",
        args={"raw": canonicalize_action_string(lowered)},
        raw_action=action.strip(),
        normalized_action=f"unknown|raw={canonicalize_action_string(lowered)}",
        placeholders={},
        support=support,
    )
