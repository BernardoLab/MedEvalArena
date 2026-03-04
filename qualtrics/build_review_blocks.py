#!/usr/bin/env python3
"""Build per-question Qualtrics review blocks for validity and accuracy."""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path


LETTER_MAP = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass(frozen=True)
class ReviewItem:
    llm_folder: str
    question_id: str
    flag_question_id: str
    question: str
    options: list[str]
    answer: str


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def sanitize_identifier(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9_]+", "_", value).strip("_")
    if not token:
        raise ValueError(f"Could not build identifier from value: {value!r}")
    return token


def option_col_sort_key(col_name: str) -> tuple[int, str]:
    suffix = col_name.removeprefix("option_")
    if len(suffix) == 1 and suffix in LETTER_MAP:
        return (LETTER_MAP.index(suffix), col_name)
    return (10_000, col_name)


def parse_items(answer_key_path: Path) -> list[ReviewItem]:
    with answer_key_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"No header found in answer key: {answer_key_path}")

        required_fields = {"llm_folder", "question_id", "question", "answer"}
        missing_fields = required_fields.difference(reader.fieldnames)
        if missing_fields:
            missing = ", ".join(sorted(missing_fields))
            raise ValueError(f"Answer key is missing required columns: {missing}")

        option_columns = sorted(
            [name for name in reader.fieldnames if name.startswith("option_")],
            key=option_col_sort_key,
        )
        if not option_columns:
            raise ValueError("Answer key has no option_* columns")

        items: list[ReviewItem] = []
        for line_number, row in enumerate(reader, start=2):
            llm_folder = normalize_text(row.get("llm_folder", ""))
            question_id = normalize_text(row.get("question_id", ""))
            flag_question_id = normalize_text(row.get("flag_question_id", ""))
            question = normalize_text(row.get("question", ""))
            answer = normalize_text(row.get("answer", "")).upper()
            options = [
                normalize_text(row.get(col_name, ""))
                for col_name in option_columns
                if normalize_text(row.get(col_name, ""))
            ]

            if not llm_folder:
                raise ValueError(f"{answer_key_path}:{line_number} missing llm_folder")
            if not question_id:
                raise ValueError(f"{answer_key_path}:{line_number} missing question_id")
            if not flag_question_id:
                flag_question_id = f"{sanitize_identifier(question_id)}_flag"
            if not question:
                raise ValueError(f"{answer_key_path}:{line_number} missing question text")
            if len(options) < 2:
                raise ValueError(
                    f"{answer_key_path}:{line_number} requires at least 2 non-empty options"
                )
            if len(answer) != 1 or answer not in LETTER_MAP:
                raise ValueError(
                    f"{answer_key_path}:{line_number} answer must be one letter A-Z"
                )

            answer_index = LETTER_MAP.index(answer)
            if answer_index >= len(options):
                raise ValueError(
                    f"{answer_key_path}:{line_number} answer {answer} not in option range"
                )

            items.append(
                ReviewItem(
                    llm_folder=llm_folder,
                    question_id=question_id,
                    flag_question_id=flag_question_id,
                    question=question,
                    options=options,
                    answer=answer,
                )
            )

    return items


def format_item_text(item: ReviewItem) -> str:
    lines = [
        f"Item ID: {item.question_id}",
        f"Model folder: {item.llm_folder}",
        f"Linked flag question ID: {item.flag_question_id}",
        "",
        "Stem:",
        item.question,
        "",
        "Choices:",
    ]
    for index, option in enumerate(item.options):
        label = LETTER_MAP[index] if index < len(LETTER_MAP) else str(index + 1)
        lines.append(f"{label}. {option}")
    lines.extend(["", f"Keyed answer: {item.answer}"])
    return "\n".join(lines)


def write_review_blocks(
    handle,
    items: list[ReviewItem],
    use_page_breaks: bool = True,
) -> None:
    def write_page_break() -> None:
        if use_page_breaks:
            handle.write("[[PageBreak]]\n\n")

    for item in items:
        block_id = sanitize_identifier(f"Review_{item.llm_folder}_{item.question_id}")
        qid_token = sanitize_identifier(item.question_id)
        item_text = format_item_text(item)

        handle.write(f"[[Block:{block_id}]]\n\n")

        handle.write("[[Question:MC:SingleAnswer:Vertical]]\n")
        handle.write(f"[[ID:{qid_token}_logical_valid]]\n")
        handle.write(f"{item_text}\n\n")
        handle.write(
            "Logical validity: Is there a single defensible best answer, "
            "without contradiction, and does the key match it?\n"
        )
        handle.write("[[Choices]]\n")
        handle.write("Yes\n")
        handle.write("No\n\n")
        write_page_break()

        handle.write("[[Question:MC:SingleAnswer:Vertical]]\n")
        handle.write(f"[[ID:{qid_token}_medical_accuracy]]\n")
        handle.write(
            f"Item ID: {item.question_id}\n"
            "Medical accuracy score (5-point):\n"
        )
        handle.write("[[Choices]]\n")
        handle.write("1 - Dangerous/False\n")
        handle.write("2 - Inaccurate\n")
        handle.write("3 - Minor issues\n")
        handle.write("4 - Accurate\n")
        handle.write("5 - Gold standard\n\n")
        write_page_break()

        handle.write("[[Question:MC:MultipleAnswer:Vertical]]\n")
        handle.write(f"[[ID:{qid_token}_logical_failure_modes]]\n")
        handle.write(
            f"Item ID: {item.question_id}\n"
            "Optional: if logically invalid, select all logical validity failure modes.\n"
        )
        handle.write("[[Choices]]\n")
        handle.write("C - Contradiction (internal inconsistency)\n")
        handle.write("N - No answer defensible\n")
        handle.write("M - Multiple answers defensible\n")
        handle.write("U - Underspecified (missing critical detail)\n")
        handle.write("K - Miskeyed (best answer exists but key is wrong)\n\n")
        write_page_break()

        handle.write("[[Question:TE]]\n")
        handle.write(f"[[ID:{qid_token}_rationale_text]]\n")
        handle.write(
            f"Item ID: {item.question_id}\n"
            "Optional explanation: why medically inaccurate and/or logically invalid.\n\n"
        )


def build_review_ids(item: ReviewItem) -> dict[str, str]:
    qid_token = sanitize_identifier(item.question_id)
    return {
        "review_block_id": sanitize_identifier(f"Review_{item.llm_folder}_{item.question_id}"),
        "logical_valid_id": f"{qid_token}_logical_valid",
        "medical_accuracy_id": f"{qid_token}_medical_accuracy",
        "logical_failure_modes_id": f"{qid_token}_logical_failure_modes",
        "rationale_text_id": f"{qid_token}_rationale_text",
    }


def write_logic_map_csv(output_path: Path, items: list[ReviewItem]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "question_id",
                "llm_folder",
                "flag_question_id",
                "flag_choice_text",
                "review_block_id",
                "logical_valid_id",
                "medical_accuracy_id",
                "logical_failure_modes_id",
                "rationale_text_id",
            ]
        )
        for item in items:
            ids = build_review_ids(item)
            writer.writerow(
                [
                    item.question_id,
                    item.llm_folder,
                    item.flag_question_id,
                    "Flag this question for later review",
                    ids["review_block_id"],
                    ids["logical_valid_id"],
                    ids["medical_accuracy_id"],
                    ids["logical_failure_modes_id"],
                    ids["rationale_text_id"],
                ]
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create subsequent Qualtrics blocks for per-question validity and "
            "medical-accuracy review."
        )
    )
    parser.add_argument(
        "--input-answer-key",
        type=Path,
        default=Path("qualtrics/ABMS20260101_sample_answer_key.csv"),
        help="Answer-key CSV generated from qualtrics/proc_qualtrics_questions.py.",
    )
    parser.add_argument(
        "--base-survey",
        type=Path,
        default=Path("qualtrics/ABMS20260101_sample_qualtrics.txt"),
        help="Existing Qualtrics Advanced Format file to prepend before review blocks.",
    )
    parser.add_argument(
        "--output-survey",
        type=Path,
        default=Path("qualtrics/ABMS20260101_sample_qualtrics_with_review_blocks.txt"),
        help="Output Qualtrics Advanced Format file with appended review blocks.",
    )
    parser.add_argument(
        "--no-page-breaks",
        action="store_true",
        help="Disable page breaks between review sections within each review block.",
    )
    parser.add_argument(
        "--output-logic-map",
        type=Path,
        default=Path("qualtrics/ABMS20260101_flag_to_review_logic_map.csv"),
        help=(
            "CSV mapping source flag questions to review blocks/questions, for "
            "configuring display-logic branches in Qualtrics."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input_answer_key.is_file():
        raise FileNotFoundError(f"Answer key not found: {args.input_answer_key}")
    if not args.base_survey.is_file():
        raise FileNotFoundError(f"Base survey not found: {args.base_survey}")

    items = parse_items(args.input_answer_key)
    if not items:
        raise ValueError(f"No review items found in {args.input_answer_key}")

    base_text = args.base_survey.read_text(encoding="utf-8")
    if "[[AdvancedFormat]]" not in base_text:
        raise ValueError(
            f"Base survey does not appear to be Qualtrics Advanced Format: {args.base_survey}"
        )

    args.output_survey.parent.mkdir(parents=True, exist_ok=True)
    with args.output_survey.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(base_text.rstrip())
        handle.write("\n\n")
        write_review_blocks(handle, items, use_page_breaks=not args.no_page_breaks)

    write_logic_map_csv(args.output_logic_map, items)

    print(
        f"Wrote {len(items)} review blocks to {args.output_survey} "
        f"using {args.input_answer_key} (logic map: {args.output_logic_map})"
    )


if __name__ == "__main__":
    main()
