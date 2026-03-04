#!/usr/bin/env python3
"""Split a 300-question flagged-review survey into balanced 5-rater subsets."""

from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import itertools
import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


LETTER_MAP = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
INTRO_BLOCK_ID = "MedEvalArena_Introduction"
INTRO_TEXT_TEMPLATE = (
    "Welcome to the MedEvalArena question dataset. Thank you for agreeing to participate.\n\n"
    "You will have {question_count} questions to answer. This portion of the exam is anticipated to take "
    "approximately 20 minutes, and you have up to 24 hours to take the study.\n\n"
    "Please note that these questions are designed to be ‘adversarial’ or difficult for Large "
    "Language Models (LLMs) such as ChatGPT. Therefore, using an LLM could lead to poor "
    "performance. Also, this dataset has been tested against commonly used LLMs. If your answers "
    "are identical to LLM performance, you may not be compensated.\n\n"
    "After each question, you will be asked whether to optionally flag the question for subsequent "
    "review if you feel that the question is NOT logically valid or is NOT medically accurate. "
    "After the exam, you will be given the chance to comment or select reasons why the question is "
    "NOT logically valid or is NOT medically accurate. This will be helpful feedback for improving "
    "the examination.\n\n"
    "To continue to the exam, please select click the continue arrow below."
)


@dataclass(frozen=True)
class Assignment:
    question_id: str
    stratum_id: str
    rater_id: str
    assignment_type: str
    pair_id: str
    seed: int
    run_id: str


@dataclass(frozen=True)
class LogicRow:
    question_id: str
    flag_question_id: str
    review_block_id: str
    logical_valid_id: str


def normalize_token(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip()).lower()


def sanitize_identifier(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9_]+", "_", value).strip("_")
    if not token:
        raise ValueError(f"Could not build identifier from value: {value!r}")
    return token


def build_intro_text(question_count: int) -> str:
    return INTRO_TEXT_TEMPLATE.format(question_count=question_count)


def option_col_sort_key(col_name: str) -> tuple[int, str]:
    suffix = col_name.removeprefix("option_")
    if len(suffix) == 1 and suffix in LETTER_MAP:
        return (LETTER_MAP.index(suffix), col_name)
    return (10_000, col_name)


def parse_raters(value: str) -> list[str]:
    raters = [token.strip() for token in value.split(",") if token.strip()]
    if len(raters) < 2:
        raise ValueError("Need at least two raters")
    if len(set(raters)) != len(raters):
        raise ValueError("Rater IDs must be unique")
    return raters


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def load_local_module(module_filename: str, module_name: str):
    module_path = Path(__file__).with_name(module_filename)
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module: {module_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_answer_key(path: Path, stratum_column: str) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"No header found in {path}")
        required = {"question_id", stratum_column}
        missing = required.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"Answer key missing required columns: {', '.join(sorted(missing))}")

        rows: list[dict[str, str]] = []
        seen_ids: set[str] = set()
        for line_number, row in enumerate(reader, start=2):
            question_id = (row.get("question_id") or "").strip()
            stratum_id = (row.get(stratum_column) or "").strip()
            if not question_id:
                raise ValueError(f"{path}:{line_number} missing question_id")
            if not stratum_id:
                raise ValueError(f"{path}:{line_number} missing {stratum_column}")
            if question_id in seen_ids:
                raise ValueError(f"Duplicate question_id detected: {question_id}")
            seen_ids.add(question_id)
            cleaned = {key: (value or "").strip() for key, value in row.items()}
            rows.append(cleaned)
    return rows, list(reader.fieldnames)


def validate_dataset(
    rows: list[dict[str, str]],
    stratum_column: str,
    expected_strata: int,
    expected_questions_per_stratum: int,
    min_questions_per_stratum: int,
    required_sample_per_stratum: int,
) -> dict[str, list[dict[str, str]]]:
    rows_by_stratum: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        stratum_id = row[stratum_column]
        rows_by_stratum.setdefault(stratum_id, []).append(row)

    strata = sorted(rows_by_stratum)
    if expected_strata > 0 and len(strata) != expected_strata:
        raise ValueError(
            f"Expected {expected_strata} strata but found {len(strata)} "
            f"({', '.join(strata)})"
        )

    for stratum_id, stratum_rows in sorted(rows_by_stratum.items()):
        count = len(stratum_rows)
        if count < min_questions_per_stratum:
            raise ValueError(
                f"Stratum {stratum_id!r} has {count} questions; "
                f"need at least {min_questions_per_stratum}"
            )
        if expected_questions_per_stratum > 0 and count != expected_questions_per_stratum:
            raise ValueError(
                f"Stratum {stratum_id!r} has {count} questions; "
                f"expected exactly {expected_questions_per_stratum}"
            )
        if count < required_sample_per_stratum:
            raise ValueError(
                f"Stratum {stratum_id!r} has {count} questions; "
                f"cannot sample required {required_sample_per_stratum}"
            )
    return rows_by_stratum


def generate_assignments(
    rows_by_stratum: dict[str, list[dict[str, str]]],
    raters: list[str],
    seed: int,
    run_id: str,
) -> tuple[list[Assignment], list[dict[str, Any]], dict[str, set[str]]]:
    rng = random.Random(seed)
    pairs = list(itertools.combinations(raters, 2))
    assignments: list[Assignment] = []
    overlap_rows: list[dict[str, Any]] = []
    questions_by_rater: dict[str, set[str]] = {rater: set() for rater in raters}

    for stratum_id in sorted(rows_by_stratum):
        stratum_rows = rows_by_stratum[stratum_id]
        sample_size = len(pairs) + len(raters)
        sampled_rows = rng.sample(stratum_rows, sample_size)

        pairs_shuffled = list(pairs)
        rng.shuffle(pairs_shuffled)
        for index, pair in enumerate(pairs_shuffled):
            question_id = sampled_rows[index]["question_id"]
            pair_id = "".join(pair)
            overlap_rows.append(
                {
                    "run_id": run_id,
                    "seed": seed,
                    "stratum_id": stratum_id,
                    "pair_id": pair_id,
                    "question_id": question_id,
                }
            )
            for rater_id in pair:
                assignments.append(
                    Assignment(
                        question_id=question_id,
                        stratum_id=stratum_id,
                        rater_id=rater_id,
                        assignment_type="shared_pair",
                        pair_id=pair_id,
                        seed=seed,
                        run_id=run_id,
                    )
                )
                questions_by_rater[rater_id].add(question_id)

        unique_rows = sampled_rows[len(pairs) :]
        raters_shuffled = list(raters)
        rng.shuffle(raters_shuffled)
        for question_row, rater_id in zip(unique_rows, raters_shuffled):
            question_id = question_row["question_id"]
            assignments.append(
                Assignment(
                    question_id=question_id,
                    stratum_id=stratum_id,
                    rater_id=rater_id,
                    assignment_type="unique",
                    pair_id="",
                    seed=seed,
                    run_id=run_id,
                )
            )
            questions_by_rater[rater_id].add(question_id)

    return assignments, overlap_rows, questions_by_rater


def validate_assignments(
    assignments: list[Assignment],
    overlap_rows: list[dict[str, Any]],
    rows_by_stratum: dict[str, list[dict[str, str]]],
    raters: list[str],
) -> None:
    strata = sorted(rows_by_stratum)
    pairs = list(itertools.combinations(raters, 2))
    expected_per_rater_per_stratum = len(raters)
    expected_total_per_rater = len(strata) * expected_per_rater_per_stratum
    expected_per_stratum_assignments = len(raters) * expected_per_rater_per_stratum
    expected_total_assignments = expected_per_stratum_assignments * len(strata)
    expected_overlap_rows = len(pairs) * len(strata)

    if len(assignments) != expected_total_assignments:
        raise ValueError(
            f"Assignment size mismatch: got {len(assignments)}, expected {expected_total_assignments}"
        )
    if len(overlap_rows) != expected_overlap_rows:
        raise ValueError(
            f"Overlap size mismatch: got {len(overlap_rows)}, expected {expected_overlap_rows}"
        )

    by_rater: dict[str, list[Assignment]] = {rater: [] for rater in raters}
    by_stratum: dict[str, list[Assignment]] = {stratum: [] for stratum in strata}
    for assignment in assignments:
        by_rater.setdefault(assignment.rater_id, []).append(assignment)
        by_stratum.setdefault(assignment.stratum_id, []).append(assignment)

    for rater_id, rater_assignments in sorted(by_rater.items()):
        if len(rater_assignments) != expected_total_per_rater:
            raise ValueError(
                f"Rater {rater_id} has {len(rater_assignments)} assignments; "
                f"expected {expected_total_per_rater}"
            )
        question_ids = [assignment.question_id for assignment in rater_assignments]
        if len(question_ids) != len(set(question_ids)):
            raise ValueError(f"Rater {rater_id} has duplicate question_id assignments")

        counts_by_stratum: dict[str, int] = {}
        for assignment in rater_assignments:
            counts_by_stratum[assignment.stratum_id] = counts_by_stratum.get(assignment.stratum_id, 0) + 1
        for stratum_id in strata:
            count = counts_by_stratum.get(stratum_id, 0)
            if count != expected_per_rater_per_stratum:
                raise ValueError(
                    f"Rater {rater_id}, stratum {stratum_id}: {count} assignments; "
                    f"expected {expected_per_rater_per_stratum}"
                )

    for stratum_id, stratum_assignments in sorted(by_stratum.items()):
        if len(stratum_assignments) != expected_per_stratum_assignments:
            raise ValueError(
                f"Stratum {stratum_id} has {len(stratum_assignments)} assignments; "
                f"expected {expected_per_stratum_assignments}"
            )

        by_question: dict[str, list[Assignment]] = {}
        for assignment in stratum_assignments:
            by_question.setdefault(assignment.question_id, []).append(assignment)

        unique_question_ids = set(by_question)
        expected_unique = len(pairs) + len(raters)
        if len(unique_question_ids) != expected_unique:
            raise ValueError(
                f"Stratum {stratum_id} has {len(unique_question_ids)} unique selected questions; "
                f"expected {expected_unique}"
            )

        shared_count = 0
        unique_count = 0
        for question_id, question_assignments in by_question.items():
            types = {item.assignment_type for item in question_assignments}
            if len(types) != 1:
                raise ValueError(f"Question {question_id} in stratum {stratum_id} has mixed assignment types")
            assignment_type = next(iter(types))
            if assignment_type == "shared_pair":
                if len(question_assignments) != 2:
                    raise ValueError(
                        f"Shared question {question_id} in stratum {stratum_id} has "
                        f"{len(question_assignments)} ratings; expected 2"
                    )
                shared_count += 1
            elif assignment_type == "unique":
                if len(question_assignments) != 1:
                    raise ValueError(
                        f"Unique question {question_id} in stratum {stratum_id} has "
                        f"{len(question_assignments)} ratings; expected 1"
                    )
                unique_count += 1
            else:
                raise ValueError(f"Unsupported assignment_type: {assignment_type}")

        if shared_count != len(pairs):
            raise ValueError(
                f"Stratum {stratum_id} has {shared_count} shared questions; expected {len(pairs)}"
            )
        if unique_count != len(raters):
            raise ValueError(
                f"Stratum {stratum_id} has {unique_count} unique questions; expected {len(raters)}"
            )


def build_exam_and_key_rows(
    assignments: list[Assignment],
    question_by_id: dict[str, dict[str, str]],
    raters: list[str],
    stratum_column: str,
    seed: int,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    strata = sorted({assignment.stratum_id for assignment in assignments})
    group_code_by_stratum = {stratum_id: f"G{index + 1}" for index, stratum_id in enumerate(strata)}

    assignments_by_rater: dict[str, list[Assignment]] = {rater: [] for rater in raters}
    for assignment in assignments:
        assignments_by_rater.setdefault(assignment.rater_id, []).append(assignment)

    exam_rows_by_rater: dict[str, list[dict[str, Any]]] = {}
    key_rows_by_rater: dict[str, list[dict[str, Any]]] = {}
    rng = random.Random(seed + 10_000)

    for rater_id in raters:
        rater_assignments = list(assignments_by_rater.get(rater_id, []))
        rater_assignments.sort(key=lambda item: (item.stratum_id, item.question_id, item.assignment_type))
        rng.shuffle(rater_assignments)

        exam_rows: list[dict[str, Any]] = []
        key_rows: list[dict[str, Any]] = []
        for display_order, assignment in enumerate(rater_assignments, start=1):
            source_row = question_by_id[assignment.question_id]
            stratum_id = source_row[stratum_column]
            group_code = group_code_by_stratum[stratum_id]

            exam_row: dict[str, Any] = {
                "run_id": assignment.run_id,
                "seed": assignment.seed,
                "rater_id": assignment.rater_id,
                "display_order": display_order,
                "question_id": assignment.question_id,
                "stratum_id": assignment.stratum_id,
                "group_code": group_code,
                "assignment_type": assignment.assignment_type,
                "pair_id": assignment.pair_id,
            }
            for key, value in source_row.items():
                if key in {"answer", "answer_index"}:
                    continue
                if key in exam_row:
                    continue
                exam_row[key] = value

            key_row: dict[str, Any] = {
                "run_id": assignment.run_id,
                "seed": assignment.seed,
                "rater_id": assignment.rater_id,
                "display_order": display_order,
                "question_id": assignment.question_id,
                "stratum_id": assignment.stratum_id,
                "group_code": group_code,
                "assignment_type": assignment.assignment_type,
                "pair_id": assignment.pair_id,
            }
            for key, value in source_row.items():
                if key in key_row:
                    continue
                key_row[key] = value

            exam_rows.append(exam_row)
            key_rows.append(key_row)

        exam_rows_by_rater[rater_id] = exam_rows
        key_rows_by_rater[rater_id] = key_rows

    return exam_rows_by_rater, key_rows_by_rater


def write_rater_base_survey(
    output_path: Path,
    key_rows: list[dict[str, Any]],
    stratum_column: str,
) -> None:
    if not key_rows:
        raise ValueError(f"No rows available to write survey: {output_path}")

    option_columns = sorted(
        [name for name in key_rows[0].keys() if name.startswith("option_")],
        key=option_col_sort_key,
    )
    if not option_columns:
        raise ValueError(f"No option_* columns found for survey output: {output_path}")

    rows_by_stratum: dict[str, list[dict[str, Any]]] = {}
    for row in key_rows:
        stratum_id = str(row.get(stratum_column) or row.get("stratum_id") or "")
        if not stratum_id:
            raise ValueError(f"Row missing stratum value for {stratum_column}")
        rows_by_stratum.setdefault(stratum_id, []).append(row)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    intro_text = build_intro_text(len(key_rows))
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("[[AdvancedFormat]]\n\n")
        handle.write(f"[[Block:{INTRO_BLOCK_ID}]]\n\n")
        handle.write("[[Question:DB]]\n")
        handle.write(f"{intro_text}\n\n")

        for stratum_id in sorted(rows_by_stratum):
            block_id = sanitize_identifier(stratum_id)
            handle.write(f"[[Block:{block_id}]]\n\n")

            def display_order_key(row: dict[str, Any]) -> int:
                raw_value = str(row.get("display_order") or "").strip()
                return int(raw_value) if raw_value.isdigit() else 999_999

            stratum_rows = sorted(
                rows_by_stratum[stratum_id],
                key=display_order_key,
            )
            for row_index, row in enumerate(stratum_rows):
                if row_index > 0:
                    handle.write("[[PageBreak]]\n\n")
                question_id = str(row.get("question_id") or "")
                flag_question_id = str(row.get("flag_question_id") or "")
                question_text = str(row.get("question") or "").strip()
                if not question_id or not flag_question_id or not question_text:
                    raise ValueError(
                        f"Row missing question_id/flag_question_id/question for block {stratum_id}"
                    )

                option_values = [
                    str(row.get(col_name) or "").strip()
                    for col_name in option_columns
                    if str(row.get(col_name) or "").strip()
                ]
                if len(option_values) < 2:
                    raise ValueError(
                        f"Question {question_id} has fewer than 2 options in {output_path}"
                    )

                handle.write("[[Question:MC:SingleAnswer:Vertical]]\n")
                handle.write(f"[[ID:{question_id}]]\n")
                handle.write(f"{question_text}\n")
                handle.write("[[Choices]]\n")
                for option in option_values:
                    handle.write(f"{option}\n")
                handle.write("\n\n")

                handle.write("[[Question:MC:MultipleAnswer:Vertical]]\n")
                handle.write(f"[[ID:{flag_question_id}]]\n")
                handle.write(
                    f"Item ID: {question_id}\n"
                    "Optional flag (select in addition to your answer if this item "
                    "needs end-of-survey validity/accuracy review).\n"
                )
                handle.write("[[Choices]]\n")
                handle.write("Flag this question for later review\n\n")


def write_rater_surveys_with_review_blocks(
    output_dir: Path,
    raters: list[str],
    stratum_column: str,
) -> list[str]:
    build_review_module = load_local_module("build_review_blocks.py", "build_review_blocks")
    created_paths: list[str] = []

    for rater_id in raters:
        answer_key_path = output_dir / f"answer_key_{rater_id}.csv"
        base_survey_path = output_dir / f"survey_{rater_id}.txt"
        with_review_path = output_dir / f"survey_{rater_id}_with_review_blocks.txt"
        logic_map_path = output_dir / f"flag_to_review_logic_map_{rater_id}.csv"

        with answer_key_path.open("r", encoding="utf-8", newline="") as handle:
            key_rows = list(csv.DictReader(handle))
        if not key_rows:
            raise ValueError(f"No rows in answer key: {answer_key_path}")

        write_rater_base_survey(
            output_path=base_survey_path,
            key_rows=key_rows,
            stratum_column=stratum_column,
        )

        items = build_review_module.parse_items(answer_key_path)
        base_text = base_survey_path.read_text(encoding="utf-8")
        with with_review_path.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(base_text.rstrip())
            handle.write("\n\n")
            build_review_module.write_review_blocks(handle, items, use_page_breaks=True)
        build_review_module.write_logic_map_csv(logic_map_path, items)

        created_paths.extend(
            [
                str(base_survey_path),
                str(with_review_path),
                str(logic_map_path),
            ]
        )

    return created_paths


def get_element_by_type(qsf: dict[str, Any], element_type: str) -> dict[str, Any]:
    for element in qsf.get("SurveyElements", []):
        if element.get("Element") == element_type:
            return element
    raise ValueError(f"QSF missing SurveyElements entry with Element={element_type!r}")


def load_logic_rows(path: Path) -> list[LogicRow]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Missing header in logic map: {path}")
        required = {"question_id", "flag_question_id", "review_block_id", "logical_valid_id"}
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


def patch_input_qsf_for_flagged_review(
    qsf: dict[str, Any],
    logic_rows: list[LogicRow],
    keep_identifiers: bool,
) -> dict[str, Any]:
    module = load_local_module("build_flagged_review_qsf.py", "build_flagged_review_qsf")

    patch_fn = getattr(module, "patch_qsf_for_flagged_review", None)
    if patch_fn is None:
        raise RuntimeError(
            f"build_flagged_review_qsf.py does not expose patch_qsf_for_flagged_review"
        )

    patched_qsf, _, _ = patch_fn(
        qsf,
        logic_rows,
        anonymize_identifiers=not keep_identifiers,
    )
    return patched_qsf


def build_tag_alias_by_old_tag(logic_rows: list[LogicRow]) -> dict[str, str]:
    tag_alias_by_old_tag: dict[str, str] = {}
    for index, row in enumerate(logic_rows, start=1):
        question_alias = f"Q{index:03d}"
        tag_alias_by_old_tag[row.question_id] = question_alias
        tag_alias_by_old_tag[row.question_id.replace("-", "_")] = question_alias
        tag_alias_by_old_tag[row.question_id.replace("_", "-")] = question_alias
        tag_alias_by_old_tag[row.flag_question_id] = f"{question_alias}_flag"
        tag_alias_by_old_tag[row.logical_valid_id] = f"{question_alias}_logical_valid"

        if row.logical_valid_id.endswith("_logical_valid"):
            stem = row.logical_valid_id[: -len("_logical_valid")]
            tag_alias_by_old_tag[f"{stem}_medical_accuracy"] = f"{question_alias}_medical_accuracy"
            tag_alias_by_old_tag[f"{stem}_logical_failure_modes"] = f"{question_alias}_logical_failure_modes"
            tag_alias_by_old_tag[f"{stem}_rationale_text"] = f"{question_alias}_comment"
            tag_alias_by_old_tag[f"{stem}_comment"] = f"{question_alias}_comment"
    return tag_alias_by_old_tag


def resolve_tag(
    original_tag: str,
    actual_tag_by_normalized: dict[str, str],
    alias_by_old_tag: dict[str, str],
) -> str | None:
    candidates = [
        original_tag,
        original_tag.replace("-", "_"),
        original_tag.replace("_", "-"),
    ]
    alias = alias_by_old_tag.get(original_tag) or alias_by_old_tag.get(original_tag.replace("-", "_"))
    if alias:
        candidates.extend([alias, alias.replace("-", "_"), alias.replace("_", "-")])

    seen: set[str] = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        normalized = normalize_token(candidate)
        if normalized in actual_tag_by_normalized:
            return actual_tag_by_normalized[normalized]
    return None


def filter_block_elements(
    block_elements: list[dict[str, Any]],
    keep_question_ids: set[str],
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for element in block_elements:
        if not isinstance(element, dict):
            continue
        element_type = str(element.get("Type") or "")
        if element_type == "Question":
            question_id = str(element.get("QuestionID") or "")
            if question_id in keep_question_ids:
                kept.append(element)
        else:
            kept.append(element)

    cleaned: list[dict[str, Any]] = []
    for index, element in enumerate(kept):
        element_type = str(element.get("Type") or "")
        if element_type != "Page Break":
            cleaned.append(element)
            continue
        if not cleaned:
            continue
        if str(cleaned[-1].get("Type") or "") == "Page Break":
            continue
        has_next_question = any(
            isinstance(next_element, dict) and str(next_element.get("Type") or "") == "Question"
            for next_element in kept[index + 1 :]
        )
        if not has_next_question:
            continue
        cleaned.append(element)
    return cleaned


def split_qsf_for_rater(
    base_qsf: dict[str, Any],
    selected_question_ids: set[str],
    logic_rows: list[LogicRow],
    run_id: str,
    rater_id: str,
) -> dict[str, Any]:
    qsf = copy.deepcopy(base_qsf)

    actual_tag_by_normalized: dict[str, str] = {}
    qid_by_tag: dict[str, str] = {}
    tag_by_qid: dict[str, str] = {}
    payload_by_qid: dict[str, dict[str, Any]] = {}
    for element in qsf.get("SurveyElements", []):
        if element.get("Element") != "SQ":
            continue
        qid = str(element.get("PrimaryAttribute") or "")
        payload = element.get("Payload")
        if not qid or not isinstance(payload, dict):
            continue
        payload_by_qid[qid] = payload
        tag = str(payload.get("DataExportTag") or "")
        if tag:
            normalized = normalize_token(tag)
            actual_tag_by_normalized[normalized] = tag
            qid_by_tag[tag] = qid
            tag_by_qid[qid] = tag

    logic_by_question = {normalize_token(row.question_id): row for row in logic_rows}
    alias_by_old_tag = build_tag_alias_by_old_tag(logic_rows)

    bl_element = get_element_by_type(qsf, "BL")
    bl_payload = bl_element.get("Payload")

    if isinstance(bl_payload, list):
        block_items: list[tuple[str, dict[str, Any]]] = [
            (str(index), block) for index, block in enumerate(bl_payload) if isinstance(block, dict)
        ]
        bl_payload_type = "list"
    elif isinstance(bl_payload, dict):
        block_items = [
            (str(key), block)
            for key, block in sorted(
                bl_payload.items(),
                key=lambda item: int(item[0]) if str(item[0]).isdigit() else str(item[0]),
            )
            if isinstance(block, dict)
        ]
        bl_payload_type = "dict"
    else:
        raise ValueError("QSF BL payload is neither list nor dict")

    block_id_by_desc: dict[str, str] = {}
    block_id_by_logical_valid_tag: dict[str, str] = {}
    for _, block in block_items:
        block_id = str(block.get("ID") or "")
        if not block_id:
            continue
        description = str(block.get("Description") or "")
        if description:
            block_id_by_desc[normalize_token(description)] = block_id

        block_elements = block.get("BlockElements")
        if not isinstance(block_elements, list):
            continue
        for element in block_elements:
            if not isinstance(element, dict):
                continue
            if str(element.get("Type") or "") != "Question":
                continue
            qid = str(element.get("QuestionID") or "")
            tag = tag_by_qid.get(qid, "")
            if tag.endswith("_logical_valid"):
                block_id_by_logical_valid_tag[normalize_token(tag)] = block_id

    selected_tags: set[str] = set()
    selected_review_block_ids: set[str] = set()
    for question_id in selected_question_ids:
        logic_row = logic_by_question.get(normalize_token(question_id))
        if logic_row is None:
            raise ValueError(f"No logic-map row found for question_id: {question_id}")

        main_tag = resolve_tag(question_id, actual_tag_by_normalized, alias_by_old_tag)
        if main_tag is None:
            raise ValueError(f"Could not resolve main question tag in QSF: {question_id}")
        flag_tag = resolve_tag(logic_row.flag_question_id, actual_tag_by_normalized, alias_by_old_tag)
        if flag_tag is None:
            raise ValueError(f"Could not resolve flag question tag in QSF: {logic_row.flag_question_id}")
        logical_valid_tag = resolve_tag(
            logic_row.logical_valid_id,
            actual_tag_by_normalized,
            alias_by_old_tag,
        )

        selected_tags.add(main_tag)
        selected_tags.add(flag_tag)

        review_block_id = block_id_by_desc.get(normalize_token(logic_row.review_block_id))
        if review_block_id is None and logical_valid_tag is not None:
            review_block_id = block_id_by_logical_valid_tag.get(normalize_token(logical_valid_tag))
        if review_block_id is None:
            review_block_id = block_id_by_logical_valid_tag.get(
                normalize_token(logic_row.logical_valid_id)
            )
        if review_block_id is None:
            raise ValueError(
                f"Could not resolve review block for question_id {question_id} "
                f"(review_block_id={logic_row.review_block_id}, logical_valid_id={logic_row.logical_valid_id})"
            )
        selected_review_block_ids.add(review_block_id)

    kept_block_items: list[tuple[str, dict[str, Any]]] = []
    keep_question_ids: set[str] = set()

    for key, block in block_items:
        block_id = str(block.get("ID") or "")
        block_elements = block.get("BlockElements")
        if not block_id or not isinstance(block_elements, list):
            continue

        question_ids_in_block = [
            str(element.get("QuestionID") or "")
            for element in block_elements
            if isinstance(element, dict) and str(element.get("Type") or "") == "Question"
        ]
        tags_in_block = {tag_by_qid.get(question_id, "") for question_id in question_ids_in_block}

        is_intro_block = "introduction" in normalize_token(str(block.get("Description") or ""))
        if not is_intro_block:
            for question_id in question_ids_in_block:
                payload = payload_by_qid.get(question_id, {})
                tag = normalize_token(tag_by_qid.get(question_id, ""))
                if tag == "intro" or str(payload.get("QuestionType") or "") == "DB":
                    is_intro_block = True
                    break

        if block_id in selected_review_block_ids or is_intro_block:
            new_block = copy.deepcopy(block)
            kept_block_items.append((key, new_block))
            for question_id in question_ids_in_block:
                keep_question_ids.add(question_id)
            continue

        has_selected_tag = any(tag and tag in selected_tags for tag in tags_in_block)
        if not has_selected_tag:
            continue

        keep_qids_for_block = {
            question_id
            for question_id in question_ids_in_block
            if tag_by_qid.get(question_id, "") in selected_tags
        }
        new_block_elements = filter_block_elements(block_elements, keep_qids_for_block)
        kept_qids_after_filter = [
            str(element.get("QuestionID") or "")
            for element in new_block_elements
            if isinstance(element, dict) and str(element.get("Type") or "") == "Question"
        ]
        if not kept_qids_after_filter:
            continue
        new_block = copy.deepcopy(block)
        new_block["BlockElements"] = new_block_elements
        kept_block_items.append((key, new_block))
        for question_id in kept_qids_after_filter:
            keep_question_ids.add(question_id)

    kept_block_ids = {str(block.get("ID") or "") for _, block in kept_block_items}

    if bl_payload_type == "list":
        bl_element["Payload"] = [block for _, block in kept_block_items]
    else:
        bl_element["Payload"] = {key: block for key, block in kept_block_items}

    fl_element = get_element_by_type(qsf, "FL")
    fl_payload = fl_element.get("Payload")
    if not isinstance(fl_payload, dict):
        raise ValueError("QSF FL payload is not an object")
    flow_items = fl_payload.get("Flow")
    if not isinstance(flow_items, list):
        raise ValueError("QSF FL payload does not contain Flow list")

    def filter_flow(items: list[Any]) -> list[Any]:
        filtered: list[Any] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("Type") or "")
            item_flow = item.get("Flow")

            if item_type in {"Standard", "Block"}:
                block_id = str(item.get("ID") or "")
                if block_id in kept_block_ids:
                    filtered.append(item)
                continue

            if isinstance(item_flow, list):
                new_nested = filter_flow(item_flow)
            else:
                new_nested = []

            if item_type == "Branch":
                if not new_nested:
                    continue
                new_item = copy.deepcopy(item)
                new_item["Flow"] = new_nested
                filtered.append(new_item)
                continue

            if item_type == "EndSurvey":
                filtered.append(item)
                continue

            if isinstance(item_flow, list):
                if not new_nested:
                    continue
                new_item = copy.deepcopy(item)
                new_item["Flow"] = new_nested
                filtered.append(new_item)
                continue

            filtered.append(item)
        return filtered

    fl_payload["Flow"] = filter_flow(flow_items)

    new_survey_elements: list[dict[str, Any]] = []
    for element in qsf.get("SurveyElements", []):
        if element.get("Element") != "SQ":
            new_survey_elements.append(element)
            continue
        qid = str(element.get("PrimaryAttribute") or "")
        if qid in keep_question_ids:
            new_survey_elements.append(element)
    qsf["SurveyElements"] = new_survey_elements

    survey_entry = qsf.get("SurveyEntry")
    if isinstance(survey_entry, dict):
        original_name = str(survey_entry.get("SurveyName") or "Survey")
        survey_entry["SurveyName"] = f"{original_name}_{run_id}_{rater_id}"

    return qsf


def write_split_qsf_files(
    input_qsf: Path,
    logic_map: Path,
    selected_by_rater: dict[str, set[str]],
    output_dir: Path,
    output_prefix: str,
    run_id: str,
    auto_patch_input_qsf: bool = True,
    keep_identifiers: bool = False,
) -> dict[str, str]:
    with input_qsf.open("r", encoding="utf-8") as handle:
        base_qsf = json.load(handle)
    logic_rows = load_logic_rows(logic_map)
    if auto_patch_input_qsf:
        base_qsf = patch_input_qsf_for_flagged_review(
            qsf=base_qsf,
            logic_rows=logic_rows,
            keep_identifiers=keep_identifiers,
        )

    output_paths: dict[str, str] = {}
    for rater_id, selected_question_ids in sorted(selected_by_rater.items()):
        split_qsf = split_qsf_for_rater(
            base_qsf=base_qsf,
            selected_question_ids=selected_question_ids,
            logic_rows=logic_rows,
            run_id=run_id,
            rater_id=rater_id,
        )
        output_path = output_dir / f"{output_prefix}_{rater_id}.qsf"
        write_json(output_path, split_qsf)
        output_paths[rater_id] = str(output_path)
    return output_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Split a 300-question answer key into five 30-question rater exams "
            "with controlled pairwise overlap across strata."
        )
    )
    parser.add_argument(
        "--input-answer-key",
        type=Path,
        default=Path("qualtrics/ABMS20260101_sample_answer_key.csv"),
        help="Input CSV with at least question_id + stratum column.",
    )
    parser.add_argument(
        "--stratum-column",
        type=str,
        default="llm_folder",
        help="Column used as stratum_id (default: llm_folder).",
    )
    parser.add_argument(
        "--raters",
        type=str,
        default="A,B,C,D,E",
        help="Comma-separated rater IDs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260220,
        help="Deterministic random seed.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default="",
        help="Run identifier stamped in all outputs. Defaults to split_flagged_review_seed<seed>.",
    )
    parser.add_argument(
        "--expected-strata",
        type=int,
        default=6,
        help="Expected number of strata. Set 0 to disable.",
    )
    parser.add_argument(
        "--expected-questions-per-stratum",
        type=int,
        default=50,
        help="Expected size per stratum. Set 0 to disable exact-count check.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("qualtrics/split_flagged_review"),
        help="Output directory for exams, assignment reports, and answer keys.",
    )
    parser.add_argument(
        "--input-qsf",
        type=Path,
        default=None,
        help=(
            "Optional QSF to split into per-rater QSF files. This can be either: "
            "(a) a pre-patched flagged-review QSF, or (b) a baseline exported QSF "
            "from Step 3 when auto-patch is enabled (default)."
        ),
    )
    parser.add_argument(
        "--logic-map",
        type=Path,
        default=Path("qualtrics/ABMS20260101_flag_to_review_logic_map.csv"),
        help="Logic-map CSV used to resolve flag/review linkage for QSF splitting.",
    )
    parser.add_argument(
        "--output-qsf-prefix",
        type=str,
        default="split_flagged_review",
        help="Filename prefix for per-rater QSF outputs.",
    )
    parser.add_argument(
        "--skip-auto-patch-input-qsf",
        action="store_true",
        help=(
            "Do not auto-run flagged-review flow patching on --input-qsf before splitting. "
            "Use this only if input QSF is already fully patched."
        ),
    )
    parser.add_argument(
        "--keep-identifiers",
        action="store_true",
        help=(
            "When auto-patching input QSF, keep original model-linked identifiers "
            "instead of anonymizing."
        ),
    )
    parser.add_argument(
        "--no-write-rater-surveys",
        action="store_true",
        help=(
            "Do not write per-rater Qualtrics Advanced Format text files "
            "(`survey_<rater>.txt` and `survey_<rater>_with_review_blocks.txt`)."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input_answer_key.is_file():
        raise FileNotFoundError(f"Input answer key not found: {args.input_answer_key}")

    raters = parse_raters(args.raters)
    pairs = list(itertools.combinations(raters, 2))
    required_sample_per_stratum = len(pairs) + len(raters)
    min_questions_per_stratum = required_sample_per_stratum

    run_id = args.run_id.strip() or f"split_flagged_review_seed{args.seed}"
    answer_rows, answer_fieldnames = load_answer_key(args.input_answer_key, args.stratum_column)
    rows_by_stratum = validate_dataset(
        rows=answer_rows,
        stratum_column=args.stratum_column,
        expected_strata=args.expected_strata,
        expected_questions_per_stratum=args.expected_questions_per_stratum,
        min_questions_per_stratum=min_questions_per_stratum,
        required_sample_per_stratum=required_sample_per_stratum,
    )

    assignments, overlap_rows, selected_by_rater = generate_assignments(
        rows_by_stratum=rows_by_stratum,
        raters=raters,
        seed=args.seed,
        run_id=run_id,
    )
    validate_assignments(
        assignments=assignments,
        overlap_rows=overlap_rows,
        rows_by_stratum=rows_by_stratum,
        raters=raters,
    )

    question_by_id = {row["question_id"]: row for row in answer_rows}
    exam_rows_by_rater, key_rows_by_rater = build_exam_and_key_rows(
        assignments=assignments,
        question_by_id=question_by_id,
        raters=raters,
        stratum_column=args.stratum_column,
        seed=args.seed,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    master_rows = [
        {
            "question_id": assignment.question_id,
            "stratum_id": assignment.stratum_id,
            "rater_id": assignment.rater_id,
            "assignment_type": assignment.assignment_type,
            "pair_id": assignment.pair_id,
            "seed": assignment.seed,
            "run_id": assignment.run_id,
        }
        for assignment in assignments
    ]
    master_rows.sort(key=lambda item: (item["rater_id"], item["stratum_id"], item["question_id"]))
    overlap_rows.sort(key=lambda item: (item["stratum_id"], item["pair_id"]))

    write_csv(
        args.output_dir / "master_assignment.csv",
        master_rows,
        fieldnames=[
            "question_id",
            "stratum_id",
            "rater_id",
            "assignment_type",
            "pair_id",
            "seed",
            "run_id",
        ],
    )
    write_csv(
        args.output_dir / "overlap_report.csv",
        overlap_rows,
        fieldnames=["stratum_id", "pair_id", "question_id", "seed", "run_id"],
    )
    write_json(args.output_dir / "master_assignment.json", master_rows)
    write_json(args.output_dir / "overlap_report.json", overlap_rows)

    exam_fieldnames = [
        "run_id",
        "seed",
        "rater_id",
        "display_order",
        "question_id",
        "stratum_id",
        "group_code",
        "assignment_type",
        "pair_id",
    ] + [
        field
        for field in answer_fieldnames
        if field not in {"answer", "answer_index", "question_id", args.stratum_column}
    ]
    key_fieldnames = [
        "run_id",
        "seed",
        "rater_id",
        "display_order",
        "question_id",
        "stratum_id",
        "group_code",
        "assignment_type",
        "pair_id",
    ] + [
        field for field in answer_fieldnames if field != "question_id"
    ]

    for rater_id in raters:
        exam_rows = exam_rows_by_rater[rater_id]
        key_rows = key_rows_by_rater[rater_id]
        write_csv(args.output_dir / f"exam_{rater_id}.csv", exam_rows, fieldnames=exam_fieldnames)
        write_json(args.output_dir / f"exam_{rater_id}.json", exam_rows)
        write_csv(args.output_dir / f"answer_key_{rater_id}.csv", key_rows, fieldnames=key_fieldnames)
        write_json(args.output_dir / f"answer_key_{rater_id}.json", key_rows)

    created_rater_survey_paths: list[str] = []
    if not args.no_write_rater_surveys:
        created_rater_survey_paths = write_rater_surveys_with_review_blocks(
            output_dir=args.output_dir,
            raters=raters,
            stratum_column=args.stratum_column,
        )

    qsf_outputs: dict[str, str] = {}
    if args.input_qsf is not None:
        if not args.input_qsf.is_file():
            raise FileNotFoundError(f"Input QSF not found: {args.input_qsf}")
        if not args.logic_map.is_file():
            raise FileNotFoundError(f"Logic map not found: {args.logic_map}")
        qsf_outputs = write_split_qsf_files(
            input_qsf=args.input_qsf,
            logic_map=args.logic_map,
            selected_by_rater=selected_by_rater,
            output_dir=args.output_dir,
            output_prefix=args.output_qsf_prefix,
            run_id=run_id,
            auto_patch_input_qsf=not args.skip_auto_patch_input_qsf,
            keep_identifiers=args.keep_identifiers,
        )
    else:
        print("No --input-qsf provided; wrote assignment/exam outputs only (no per-rater QSF files).")

    summary = {
        "run_id": run_id,
        "seed": args.seed,
        "raters": raters,
        "num_strata": len(rows_by_stratum),
        "questions_per_stratum_in_source": {
            stratum_id: len(rows) for stratum_id, rows in sorted(rows_by_stratum.items())
        },
        "selected_unique_questions_total": len(set(item["question_id"] for item in master_rows)),
        "total_assignments": len(master_rows),
        "questions_per_exam": {rater: len(exam_rows_by_rater[rater]) for rater in raters},
        "rater_survey_files": created_rater_survey_paths,
        "qsf_outputs": qsf_outputs,
    }
    write_json(args.output_dir / "run_summary.json", summary)

    print(
        f"Wrote split assignment package to {args.output_dir} "
        f"(raters={','.join(raters)}, total_assignments={len(master_rows)}, "
        f"unique_questions={summary['selected_unique_questions_total']})."
    )
    if qsf_outputs:
        print(f"Wrote {len(qsf_outputs)} per-rater QSF files with prefix {args.output_qsf_prefix}.")
    elif created_rater_survey_paths:
        print(
            "Wrote per-rater Qualtrics text surveys; import each "
            "`survey_<rater>_with_review_blocks.txt` into Qualtrics."
        )


if __name__ == "__main__":
    main()
