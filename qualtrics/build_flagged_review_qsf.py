#!/usr/bin/env python3
"""Patch an exported QSF so review blocks appear only when flagged."""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


FLOW_ID_RE = re.compile(r"^FL_(\d+)$")
QID_RE = re.compile(r"^QID(\d+)$")

COMPLETION_GATE_BLOCK_DESCRIPTION = "Completed Questions, Decide if review or not"
COMPLETION_GATE_TAG_BASE = "completion_gate_decision"
COMPLETION_GATE_QUESTION_TEXT = (
    "You have finished. Please click continue to review questions that you flagged for review "
    "or select quit."
)
COMPLETION_GATE_REVIEW_CHOICE_TEXT = "Review flagged questions"
COMPLETION_GATE_QUIT_CHOICE_TEXT = "Quit"


@dataclass(frozen=True)
class LogicRow:
    question_id: str
    flag_question_id: str
    review_block_id: str
    logical_valid_id: str


def normalize_token(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip()).lower()


def strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", " ", text)


def extract_item_id(text: str) -> str:
    plain = strip_html(text)
    match = re.search(r"Item ID:\s*([^\n\r]+)", plain, flags=re.IGNORECASE)
    return match.group(1).strip() if match else ""


def load_logic_rows(path: Path) -> list[LogicRow]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"question_id", "flag_question_id", "review_block_id", "logical_valid_id"}
        if reader.fieldnames is None:
            raise ValueError(f"Missing header in logic map: {path}")
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"Logic map missing columns: {', '.join(sorted(missing))}")

        rows: list[LogicRow] = []
        for line_number, row in enumerate(reader, start=2):
            question_id = (row.get("question_id") or "").strip()
            flag_question_id = (row.get("flag_question_id") or "").strip()
            review_block_id = (row.get("review_block_id") or "").strip()
            logical_valid_id = (row.get("logical_valid_id") or "").strip()
            if not question_id or not flag_question_id or not review_block_id or not logical_valid_id:
                raise ValueError(f"{path}:{line_number} has missing required values")
            rows.append(
                LogicRow(
                    question_id=question_id,
                    flag_question_id=flag_question_id,
                    review_block_id=review_block_id,
                    logical_valid_id=logical_valid_id,
                )
            )
    if not rows:
        raise ValueError(f"No rows found in logic map: {path}")
    return rows


def get_element_by_type(qsf: dict[str, Any], element_type: str) -> dict[str, Any]:
    for element in qsf.get("SurveyElements", []):
        if element.get("Element") == element_type:
            return element
    raise ValueError(f"QSF missing SurveyElements entry with Element={element_type!r}")


def first_choice_id(payload: dict[str, Any]) -> str:
    choice_order = payload.get("ChoiceOrder")
    if isinstance(choice_order, list) and choice_order:
        return str(choice_order[0])
    choices = payload.get("Choices")
    if isinstance(choices, dict) and choices:
        return str(sorted(choices.keys(), key=str)[0])
    raise ValueError("Question has no selectable choices")


def collect_questions(
    qsf: dict[str, Any],
) -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, str]]:
    qid_by_tag: dict[str, str] = {}
    tag_by_qid: dict[str, str] = {}
    first_choice_by_qid: dict[str, str] = {}
    flag_qid_by_item_id: dict[str, str] = {}

    for element in qsf.get("SurveyElements", []):
        if element.get("Element") != "SQ":
            continue
        qid = str(element.get("PrimaryAttribute") or "")
        payload = element.get("Payload") or {}
        if not isinstance(payload, dict) or not qid:
            continue

        tag = str(payload.get("DataExportTag") or "").strip()
        if tag:
            qid_by_tag[normalize_token(tag)] = qid
            tag_by_qid[qid] = tag

        try:
            first_choice_by_qid[qid] = first_choice_id(payload)
        except ValueError:
            pass

        question_text = str(payload.get("QuestionText") or "")
        item_id = extract_item_id(question_text)
        if item_id and "optional flag" in normalize_token(question_text):
            flag_qid_by_item_id[normalize_token(item_id)] = qid

    return qid_by_tag, tag_by_qid, first_choice_by_qid, flag_qid_by_item_id


def collect_blocks(
    qsf: dict[str, Any], tag_by_qid: dict[str, str]
) -> tuple[dict[str, str], dict[str, str]]:
    bl_element = get_element_by_type(qsf, "BL")
    payload = bl_element.get("Payload")
    if isinstance(payload, list):
        blocks = payload
    elif isinstance(payload, dict):
        # Some Qualtrics exports store blocks in a dict keyed by numeric strings.
        blocks = [value for value in payload.values() if isinstance(value, dict)]
    else:
        raise ValueError("QSF BL payload is neither list nor dict")

    block_id_by_desc: dict[str, str] = {}
    block_id_by_logical_valid_tag: dict[str, str] = {}
    for block in blocks:
        if not isinstance(block, dict):
            continue
        block_id = str(block.get("ID") or "")
        description = str(block.get("Description") or "")
        if not block_id:
            continue

        if description:
            block_id_by_desc[normalize_token(description)] = block_id

        for element in block.get("BlockElements", []):
            if not isinstance(element, dict):
                continue
            if element.get("Type") != "Question":
                continue
            qid = str(element.get("QuestionID") or "")
            tag = tag_by_qid.get(qid, "")
            if tag and tag.endswith("_logical_valid"):
                block_id_by_logical_valid_tag[normalize_token(tag)] = block_id

    return block_id_by_desc, block_id_by_logical_valid_tag


def get_survey_id(qsf: dict[str, Any]) -> str:
    survey_entry = qsf.get("SurveyEntry")
    if isinstance(survey_entry, dict):
        survey_id = survey_entry.get("SurveyID")
        if isinstance(survey_id, str) and survey_id.strip():
            return survey_id
    for element in qsf.get("SurveyElements", []):
        if not isinstance(element, dict):
            continue
        survey_id = element.get("SurveyID")
        if isinstance(survey_id, str) and survey_id.strip():
            return survey_id
    return ""


def iter_sq_payloads(qsf: dict[str, Any]):
    for element in qsf.get("SurveyElements", []):
        if not isinstance(element, dict):
            continue
        if element.get("Element") != "SQ":
            continue
        payload = element.get("Payload")
        if not isinstance(payload, dict):
            continue
        qid = str(element.get("PrimaryAttribute") or "")
        if not qid:
            continue
        yield element, payload, qid


def make_unique_completion_tag(qsf: dict[str, Any]) -> str:
    existing_tags = {
        normalize_token(str(payload.get("DataExportTag") or ""))
        for _, payload, _ in iter_sq_payloads(qsf)
    }
    base = COMPLETION_GATE_TAG_BASE
    candidate = base
    suffix = 2
    while normalize_token(candidate) in existing_tags:
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


def make_next_qid(qsf: dict[str, Any]) -> str:
    existing_qids = {qid for _, _, qid in iter_sq_payloads(qsf)}
    max_seen = max(
        (
            int(match.group(1))
            for qid in existing_qids
            for match in [QID_RE.fullmatch(qid)]
            if match
        ),
        default=0,
    )
    next_num = max_seen + 1
    while True:
        candidate = f"QID{next_num}"
        if candidate not in existing_qids:
            return candidate
        next_num += 1


def ensure_completion_gate_question(
    qsf: dict[str, Any],
) -> tuple[str, dict[str, Any], bool]:
    completion_tag_prefix = normalize_token(COMPLETION_GATE_TAG_BASE)
    for element, payload, qid in iter_sq_payloads(qsf):
        tag = normalize_token(str(payload.get("DataExportTag") or ""))
        if tag == completion_tag_prefix or tag.startswith(f"{completion_tag_prefix}_"):
            return qid, payload, False

    qid = make_next_qid(qsf)
    export_tag = make_unique_completion_tag(qsf)
    survey_id = get_survey_id(qsf)

    new_payload = {
        "QuestionText": COMPLETION_GATE_QUESTION_TEXT,
        "DataExportTag": export_tag,
        "QuestionID": qid,
        "QuestionType": "MC",
        "Selector": "SAVR",
        "SubSelector": "TX",
        "QuestionDescription": COMPLETION_GATE_BLOCK_DESCRIPTION,
        "Choices": {
            "1": {"Display": COMPLETION_GATE_REVIEW_CHOICE_TEXT},
            "2": {"Display": COMPLETION_GATE_QUIT_CHOICE_TEXT},
        },
        "ChoiceOrder": ["1", "2"],
        "Validation": {"Settings": {"Type": "None"}},
        "Language": [],
    }
    new_element = {
        "SurveyID": survey_id,
        "Element": "SQ",
        "PrimaryAttribute": qid,
        "SecondaryAttribute": COMPLETION_GATE_BLOCK_DESCRIPTION,
        "TertiaryAttribute": None,
        "Payload": new_payload,
    }
    survey_elements = qsf.get("SurveyElements")
    if not isinstance(survey_elements, list):
        raise ValueError("QSF SurveyElements is not a list")
    survey_elements.append(new_element)
    return qid, new_payload, True


def iter_blocks_payload(bl_element: dict[str, Any]) -> tuple[Any, list[dict[str, Any]]]:
    payload = bl_element.get("Payload")
    if isinstance(payload, list):
        blocks = [block for block in payload if isinstance(block, dict)]
    elif isinstance(payload, dict):
        blocks = [value for value in payload.values() if isinstance(value, dict)]
    else:
        raise ValueError("QSF BL payload is neither list nor dict")
    return payload, blocks


def collect_block_ids(bl_element: dict[str, Any]) -> set[str]:
    _, blocks = iter_blocks_payload(bl_element)
    return {str(block.get("ID") or "") for block in blocks if str(block.get("ID") or "")}


def make_unique_block_id(bl_element: dict[str, Any], base: str = "BL_completion_gate") -> str:
    existing_ids = collect_block_ids(bl_element)
    candidate = base
    suffix = 2
    while candidate in existing_ids:
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


def append_block(bl_element: dict[str, Any], block: dict[str, Any]) -> None:
    payload, _ = iter_blocks_payload(bl_element)
    if isinstance(payload, list):
        payload.append(block)
        return
    if isinstance(payload, dict):
        numeric_keys = [int(key) for key in payload if str(key).isdigit()]
        next_key_num = max(numeric_keys, default=0) + 1
        while str(next_key_num) in payload:
            next_key_num += 1
        payload[str(next_key_num)] = block
        return
    raise ValueError("QSF BL payload is neither list nor dict")


def ensure_completion_gate_block(
    qsf: dict[str, Any], completion_question_qid: str
) -> tuple[str, bool]:
    bl_element = get_element_by_type(qsf, "BL")
    _, blocks = iter_blocks_payload(bl_element)
    normalized_desc = normalize_token(COMPLETION_GATE_BLOCK_DESCRIPTION)

    for block in blocks:
        if normalize_token(str(block.get("Description") or "")) != normalized_desc:
            continue
        block_id = str(block.get("ID") or "")
        if not block_id:
            continue
        block_elements = block.setdefault("BlockElements", [])
        if not isinstance(block_elements, list):
            block_elements = []
            block["BlockElements"] = block_elements
        has_question = any(
            isinstance(item, dict)
            and item.get("Type") == "Question"
            and str(item.get("QuestionID") or "") == completion_question_qid
            for item in block_elements
        )
        if not has_question:
            block_elements.append({"Type": "Question", "QuestionID": completion_question_qid})
        return block_id, False

    new_block_id = make_unique_block_id(bl_element)
    new_block = {
        "Type": "Standard",
        "SubType": "",
        "Description": COMPLETION_GATE_BLOCK_DESCRIPTION,
        "ID": new_block_id,
        "BlockElements": [{"Type": "Question", "QuestionID": completion_question_qid}],
        "Options": {
            "BlockLocking": "false",
            "RandomizeQuestions": "false",
            "BlockVisibility": "Collapsed",
        },
    }
    append_block(bl_element, new_block)
    return new_block_id, True


def find_choice_id_by_display(payload: dict[str, Any], choice_text: str) -> str | None:
    choices = payload.get("Choices")
    if not isinstance(choices, dict):
        return None
    target = normalize_token(choice_text)
    for choice_id, choice_payload in choices.items():
        if not isinstance(choice_payload, dict):
            continue
        display = normalize_token(str(choice_payload.get("Display") or ""))
        if display == target:
            return str(choice_id)
    return None


def get_completion_gate_quit_choice_id(payload: dict[str, Any]) -> str:
    quit_choice_id = find_choice_id_by_display(payload, COMPLETION_GATE_QUIT_CHOICE_TEXT)
    if quit_choice_id:
        return quit_choice_id

    choice_order = payload.get("ChoiceOrder")
    if isinstance(choice_order, list) and len(choice_order) >= 2:
        return str(choice_order[1])

    choices = payload.get("Choices")
    if isinstance(choices, dict) and choices:
        sorted_ids = sorted((str(choice_id) for choice_id in choices), key=str)
        if len(sorted_ids) >= 2:
            return sorted_ids[1]
        return sorted_ids[0]

    raise ValueError("Completion gate question has no selectable choices")


def build_identifier_maps(logic_rows: list[LogicRow]) -> tuple[dict[str, str], dict[str, str]]:
    question_alias_by_id: dict[str, str] = {}
    tag_alias_by_old_tag: dict[str, str] = {}

    for index, row in enumerate(logic_rows, start=1):
        question_alias = f"Q{index:03d}"
        question_alias_by_id[row.question_id] = question_alias
        question_alias_by_id[row.question_id.replace("-", "_")] = question_alias

        tag_alias_by_old_tag[row.question_id] = question_alias
        tag_alias_by_old_tag[row.flag_question_id] = f"{question_alias}_flag"
        tag_alias_by_old_tag[row.logical_valid_id] = f"{question_alias}_logical_valid"

        if row.logical_valid_id.endswith("_logical_valid"):
            stem = row.logical_valid_id[: -len("_logical_valid")]
            tag_alias_by_old_tag[f"{stem}_medical_accuracy"] = f"{question_alias}_medical_accuracy"
            tag_alias_by_old_tag[f"{stem}_logical_failure_modes"] = (
                f"{question_alias}_logical_failure_modes"
            )
            tag_alias_by_old_tag[f"{stem}_rationale_text"] = f"{question_alias}_comment"
            tag_alias_by_old_tag[f"{stem}_comment"] = f"{question_alias}_comment"

    return question_alias_by_id, tag_alias_by_old_tag


def scrub_visible_identifiers(
    text: str,
    question_alias_by_id: dict[str, str],
    replacements: dict[str, str],
) -> str:
    if not text:
        return text

    output = text
    output = re.sub(r"(?im)^\s*Model folder:\s*[^\n\r<]*(?:\r?\n)?", "", output)
    output = re.sub(r"(?im)^\s*Linked flag question ID:\s*[^\n\r<]*(?:\r?\n)?", "", output)

    def replace_item_line(match: re.Match[str]) -> str:
        raw_id = match.group(1).strip()
        alias = (
            question_alias_by_id.get(raw_id)
            or question_alias_by_id.get(raw_id.replace("-", "_"))
            or question_alias_by_id.get(raw_id.replace("_", "-"))
            or "Question"
        )
        return f"Question ID: {alias}"

    output = re.sub(
        r"(?im)^\s*Item ID:\s*([^\n\r<]+)\s*$",
        replace_item_line,
        output,
    )

    for old, new in sorted(replacements.items(), key=lambda item: len(item[0]), reverse=True):
        output = output.replace(old, new)

    output = re.sub(r"^\s*ABMS\d{8}[_A-Za-z0-9.\-]+\.?\s+", "", output)
    output = re.sub(r"\n{3,}", "\n\n", output).strip()
    return output


def anonymize_question_identifiers(qsf: dict[str, Any], logic_rows: list[LogicRow]) -> None:
    question_alias_by_id, tag_alias_by_old_tag = build_identifier_maps(logic_rows)

    for element in qsf.get("SurveyElements", []):
        if element.get("Element") != "SQ":
            continue
        payload = element.get("Payload")
        if not isinstance(payload, dict):
            continue

        old_tag = payload.get("DataExportTag")
        if isinstance(old_tag, str) and old_tag in tag_alias_by_old_tag:
            payload["DataExportTag"] = tag_alias_by_old_tag[old_tag]

        question_text = payload.get("QuestionText")
        if isinstance(question_text, str):
            payload["QuestionText"] = scrub_visible_identifiers(
                question_text,
                question_alias_by_id=question_alias_by_id,
                replacements=tag_alias_by_old_tag,
            )

        question_description = payload.get("QuestionDescription")
        if isinstance(question_description, str):
            payload["QuestionDescription"] = scrub_visible_identifiers(
                question_description,
                question_alias_by_id=question_alias_by_id,
                replacements=tag_alias_by_old_tag,
            )


def flow_id_num(value: Any) -> int | None:
    if not isinstance(value, str):
        return None
    match = FLOW_ID_RE.fullmatch(value)
    return int(match.group(1)) if match else None


def iter_flow_ids_in_payload(flow_payload: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    root_id = flow_payload.get("FlowID")
    if isinstance(root_id, str):
        ids.append(root_id)

    def walk(items: list[Any]) -> None:
        for item in items:
            if not isinstance(item, dict):
                continue
            flow_id = item.get("FlowID")
            if isinstance(flow_id, str) and flow_id:
                ids.append(flow_id)
            nested = item.get("Flow")
            if isinstance(nested, list):
                walk(nested)

    flow_items = flow_payload.get("Flow")
    if isinstance(flow_items, list):
        walk(flow_items)
    return ids


def make_flow_id_factory_from_payload(flow_payload: dict[str, Any]):
    max_seen = max(
        (
            value
            for value in (
                flow_id_num(flow_id)
                for flow_id in iter_flow_ids_in_payload(flow_payload)
            )
            if value is not None
        ),
        default=0,
    )

    count_num: int | None = None
    properties = flow_payload.get("Properties")
    if isinstance(properties, dict):
        count_value = properties.get("Count")
        if isinstance(count_value, int):
            count_num = count_value
        elif isinstance(count_value, str) and count_value.isdigit():
            count_num = int(count_value)

    base = max(max_seen, count_num or 0)
    next_num = base + 1

    def make() -> str:
        nonlocal next_num
        value = f"FL_{next_num}"
        next_num += 1
        return value

    return make


def bump_flow_count(flow_payload: dict[str, Any]) -> None:
    properties = flow_payload.get("Properties")
    if not isinstance(properties, dict) or "Count" not in properties:
        return

    new_max = max(
        (
            value
            for value in (
                flow_id_num(flow_id)
                for flow_id in iter_flow_ids_in_payload(flow_payload)
            )
            if value is not None
        ),
        default=0,
    )
    old_count = properties.get("Count")
    if isinstance(old_count, int):
        properties["Count"] = max(old_count, new_max)
    elif isinstance(old_count, str) and old_count.isdigit():
        properties["Count"] = str(max(int(old_count), new_max))
    else:
        properties["Count"] = new_max


def collect_block_ids_from_flow(item: dict[str, Any]) -> set[str]:
    block_ids: set[str] = set()
    if item.get("Type") in {"Block", "Standard"}:
        block_id = item.get("ID")
        if isinstance(block_id, str) and block_id:
            block_ids.add(block_id)
    nested = item.get("Flow")
    if isinstance(nested, list):
        for child in nested:
            if isinstance(child, dict):
                block_ids.update(collect_block_ids_from_flow(child))
    return block_ids


def make_selected_branch(
    flag_qid: str,
    choice_id: str,
    review_block_id: str,
    make_flow_id,
    block_flow_type: str = "Block",
    branch_description: str = "",
) -> dict[str, Any]:
    choice_locator = f"q://{flag_qid}/SelectableChoice/{choice_id}"
    expr = {
        "LogicType": "Question",
        "QuestionID": flag_qid,
        "QuestionIDFromLocator": flag_qid,
        "QuestionIsInLoop": "no",
        "ChoiceLocator": choice_locator,
        "LeftOperand": choice_locator,
        "Operator": "Selected",
        "Type": "Expression",
        "Description": (
            '<span class="ConjDesc">If</span> '
            f'<span class="QuestionDesc">{flag_qid}</span> '
            f'<span class="LeftOpDesc">{choice_id}</span> '
            '<span class="OpDesc">Is Selected</span> '
        ),
    }
    branch = {
        "Type": "Branch",
        "FlowID": make_flow_id(),
        "Description": branch_description or "New Branch",
        "Flow": [
            {
                "Type": block_flow_type,
                "ID": review_block_id,
                "FlowID": make_flow_id(),
                "Autofill": [],
            }
        ],
        "BranchLogic": {
            "0": {
                "0": expr,
                "Type": "If",
            },
            "Type": "BooleanExpression",
        },
    }
    return branch


def make_end_survey_branch(
    question_qid: str,
    choice_id: str,
    make_flow_id,
    branch_description: str = "New Branch",
) -> dict[str, Any]:
    choice_locator = f"q://{question_qid}/SelectableChoice/{choice_id}"
    expr = {
        "LogicType": "Question",
        "QuestionID": question_qid,
        "QuestionIDFromLocator": question_qid,
        "QuestionIsInLoop": "no",
        "ChoiceLocator": choice_locator,
        "LeftOperand": choice_locator,
        "Operator": "Selected",
        "Type": "Expression",
        "Description": (
            '<span class="ConjDesc">If</span> '
            f'<span class="QuestionDesc">{question_qid}</span> '
            f'<span class="LeftOpDesc">{choice_id}</span> '
            '<span class="OpDesc">Is Selected</span> '
        ),
    }
    return {
        "Type": "Branch",
        "FlowID": make_flow_id(),
        "Description": branch_description,
        "BranchLogic": {
            "0": {
                "0": expr,
                "Type": "If",
            },
            "Type": "BooleanExpression",
        },
        "Flow": [
            {
                "Type": "EndSurvey",
                "FlowID": make_flow_id(),
            }
        ],
    }


def branch_matches_selected_choice(
    item: dict[str, Any], question_qid: str, choice_id: str
) -> bool:
    if item.get("Type") != "Branch":
        return False
    logic = item.get("BranchLogic")
    if not isinstance(logic, dict):
        return False
    group = logic.get("0")
    if not isinstance(group, dict):
        return False
    expr = group.get("0")
    if not isinstance(expr, dict):
        return False
    if str(expr.get("QuestionID") or "") != question_qid:
        return False
    choice_locator = str(expr.get("ChoiceLocator") or expr.get("LeftOperand") or "")
    return choice_locator.endswith(f"/SelectableChoice/{choice_id}")


def branch_has_end_survey_child(item: dict[str, Any]) -> bool:
    children = item.get("Flow")
    if not isinstance(children, list):
        return False
    return any(
        isinstance(child, dict) and child.get("Type") == "EndSurvey"
        for child in children
    )


def patch_qsf_for_flagged_review(
    qsf: dict[str, Any],
    logic_rows: list[LogicRow],
    anonymize_identifiers: bool = True,
    add_completion_gate: bool = True,
) -> tuple[dict[str, Any], int, int]:
    fl_element = get_element_by_type(qsf, "FL")
    flow_payload = fl_element.get("Payload")
    if not isinstance(flow_payload, dict):
        raise ValueError("QSF FL payload is not an object")
    flow = flow_payload.get("Flow")
    if not isinstance(flow, list):
        raise ValueError("QSF FL payload does not contain Flow list")

    completion_question_qid = ""
    completion_question_payload: dict[str, Any] | None = None
    completion_block_id = ""
    completion_quit_choice_id = ""
    if add_completion_gate:
        completion_question_qid, completion_question_payload, _ = ensure_completion_gate_question(qsf)
        completion_block_id, _ = ensure_completion_gate_block(qsf, completion_question_qid)
        completion_quit_choice_id = get_completion_gate_quit_choice_id(completion_question_payload)

    qid_by_tag, tag_by_qid, first_choice_by_qid, flag_qid_by_item_id = collect_questions(qsf)
    block_id_by_desc, block_id_by_logical_valid_tag = collect_blocks(qsf, tag_by_qid)

    resolved: list[tuple[LogicRow, str, str, str]] = []
    for row in logic_rows:
        flag_qid = qid_by_tag.get(normalize_token(row.flag_question_id))
        if not flag_qid:
            flag_qid = flag_qid_by_item_id.get(normalize_token(row.question_id))
        if not flag_qid:
            raise ValueError(
                f"Could not resolve flag question in QSF for item {row.question_id} "
                f"(expected tag {row.flag_question_id})"
            )

        choice_id = first_choice_by_qid.get(flag_qid)
        if not choice_id:
            raise ValueError(f"Flag question {flag_qid} has no selectable choices")

        review_block_id = block_id_by_desc.get(normalize_token(row.review_block_id))
        if not review_block_id:
            review_block_id = block_id_by_logical_valid_tag.get(normalize_token(row.logical_valid_id))
        if not review_block_id:
            raise ValueError(
                f"Could not resolve review block in QSF for {row.review_block_id} "
                f"(logical id {row.logical_valid_id})"
            )

        resolved.append((row, flag_qid, choice_id, review_block_id))

    review_block_ids = {entry[3] for entry in resolved}
    removed = 0
    filtered_flow: list[dict[str, Any]] = []
    for item in flow:
        if not isinstance(item, dict):
            filtered_flow.append(item)
            continue
        if (
            add_completion_gate
            and completion_question_qid
            and completion_quit_choice_id
            and branch_matches_selected_choice(
                item,
                question_qid=completion_question_qid,
                choice_id=completion_quit_choice_id,
            )
            and branch_has_end_survey_child(item)
        ):
            continue
        item_block_ids = collect_block_ids_from_flow(item)
        if add_completion_gate and completion_block_id and completion_block_id in item_block_ids:
            continue
        if item_block_ids.intersection(review_block_ids):
            removed += 1
            continue
        filtered_flow.append(item)

    branch_block_flow_type = "Block"
    if any(
        isinstance(item, dict) and item.get("Type") == "Standard"
        for item in filtered_flow
    ):
        branch_block_flow_type = "Standard"

    make_flow_id = make_flow_id_factory_from_payload(flow_payload)
    if add_completion_gate and completion_block_id:
        filtered_flow.append(
            {
                "Type": branch_block_flow_type,
                "ID": completion_block_id,
                "FlowID": make_flow_id(),
                "Autofill": [],
            }
        )
        filtered_flow.append(
            make_end_survey_branch(
                question_qid=completion_question_qid,
                choice_id=completion_quit_choice_id,
                make_flow_id=make_flow_id,
                branch_description="New Branch",
            )
        )

    added = 0
    for _, flag_qid, choice_id, review_block_id in resolved:
        filtered_flow.append(
            make_selected_branch(
                flag_qid=flag_qid,
                choice_id=choice_id,
                review_block_id=review_block_id,
                make_flow_id=make_flow_id,
                block_flow_type=branch_block_flow_type,
                branch_description=f"If {flag_qid} is selected",
            )
        )
        added += 1

    flow_payload["Flow"] = filtered_flow
    bump_flow_count(flow_payload)

    if anonymize_identifiers:
        anonymize_question_identifiers(qsf, logic_rows)

    return qsf, removed, added


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a flagged-only review QSF by patching Survey Flow in an exported QSF."
        )
    )
    parser.add_argument(
        "--input-qsf",
        type=Path,
        required=True,
        help=(
            "Input QSF exported from Qualtrics after importing "
            "the *_with_review_blocks.txt survey."
        ),
    )
    parser.add_argument(
        "--logic-map",
        type=Path,
        default=Path("qualtrics/ABMS20260101_flag_to_review_logic_map.csv"),
        help="Flag-to-review mapping CSV from qualtrics/build_review_blocks.py.",
    )
    parser.add_argument(
        "--output-qsf",
        type=Path,
        default=Path("qualtrics/ABMS20260101_sample_flagged_review.qsf"),
        help="Output QSF path with flagged-only review branches.",
    )
    parser.add_argument(
        "--keep-identifiers",
        action="store_true",
        help="Keep original question identifiers and model-linked tags in text/export tags.",
    )
    parser.add_argument(
        "--no-completion-gate",
        action="store_true",
        help=(
            "Do not add the completion decision block and quit branch "
            "before flagged-review branches."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input_qsf.is_file():
        raise FileNotFoundError(f"Input QSF not found: {args.input_qsf}")
    if not args.logic_map.is_file():
        raise FileNotFoundError(f"Logic map CSV not found: {args.logic_map}")

    logic_rows = load_logic_rows(args.logic_map)
    with args.input_qsf.open("r", encoding="utf-8") as handle:
        qsf = json.load(handle)

    patched, removed, added = patch_qsf_for_flagged_review(
        qsf,
        logic_rows,
        anonymize_identifiers=not args.keep_identifiers,
        add_completion_gate=not args.no_completion_gate,
    )

    args.output_qsf.parent.mkdir(parents=True, exist_ok=True)
    with args.output_qsf.open("w", encoding="utf-8") as handle:
        json.dump(patched, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(
        f"Wrote {args.output_qsf} with {added} flagged review branches "
        f"(removed {removed} pre-existing review flow entries; "
        f"completion gate {'disabled' if args.no_completion_gate else 'enabled'})."
    )


if __name__ == "__main__":
    main()
