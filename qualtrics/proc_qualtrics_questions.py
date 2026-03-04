#!/usr/bin/env python3
"""Sample ABMS quiz questions and export a Qualtrics-compatible survey file."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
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


def build_intro_text(question_count: int) -> str:
    return INTRO_TEXT_TEMPLATE.format(question_count=question_count)


@dataclass(frozen=True)
class QuestionRecord:
    llm_folder: str
    quiz_id: str
    question_id: str
    flag_question_id: str
    question: str
    options: list[str]
    answer: str
    answer_index: int
    source_file: Path
    abms_specialty: str


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def sanitize_identifier(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9_]+", "_", value).strip("_")
    if not token:
        raise ValueError(f"Could not build identifier from value: {value!r}")
    return token


def parse_answer(payload: dict[str, Any], options_len: int) -> tuple[str, int]:
    answer = payload.get("answer")
    answer_index = payload.get("answer_index")

    if isinstance(answer_index, int):
        if answer_index < 0 or answer_index >= options_len:
            raise ValueError(f"answer_index out of range: {answer_index}")
        return LETTER_MAP[answer_index], answer_index

    if not isinstance(answer, str):
        raise ValueError("missing answer and answer_index")
    answer = answer.strip().upper()
    if len(answer) != 1:
        raise ValueError(f"invalid answer value: {answer!r}")
    answer_index = LETTER_MAP.find(answer)
    if answer_index < 0 or answer_index >= options_len:
        raise ValueError(f"answer {answer!r} out of range for {options_len} options")
    return answer, answer_index


def load_questions_from_jsonl(jsonl_path: Path, llm_folder: str) -> list[QuestionRecord]:
    records: list[QuestionRecord] = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{jsonl_path}:{line_number} is not valid JSON"
                ) from exc

            if not isinstance(payload, dict):
                raise ValueError(f"{jsonl_path}:{line_number} is not a JSON object")

            question = payload.get("question")
            question_id = payload.get("question_id")
            quiz_id = payload.get("quiz_id")
            options = payload.get("options")

            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"{jsonl_path}:{line_number} missing question")
            if not isinstance(question_id, str) or not question_id.strip():
                raise ValueError(f"{jsonl_path}:{line_number} missing question_id")
            if not isinstance(quiz_id, str) or not quiz_id.strip():
                raise ValueError(f"{jsonl_path}:{line_number} missing quiz_id")
            if not isinstance(options, list) or len(options) < 2:
                raise ValueError(f"{jsonl_path}:{line_number} options must be a list")
            if not all(isinstance(option, str) and option.strip() for option in options):
                raise ValueError(f"{jsonl_path}:{line_number} options must be non-empty strings")

            answer, answer_index = parse_answer(payload, len(options))

            records.append(
                QuestionRecord(
                    llm_folder=llm_folder,
                    quiz_id=quiz_id,
                    question_id=question_id,
                    flag_question_id=f"{sanitize_identifier(question_id)}_flag",
                    question=normalize_text(question),
                    options=[normalize_text(option) for option in options],
                    answer=answer,
                    answer_index=answer_index,
                    source_file=jsonl_path,
                    abms_specialty=str(payload.get("abms_specialty") or ""),
                )
            )
    return records


def collect_questions_by_llm(input_root: Path) -> dict[str, list[QuestionRecord]]:
    llm_questions: dict[str, list[QuestionRecord]] = {}
    for llm_dir in sorted(path for path in input_root.iterdir() if path.is_dir()):
        jsonl_files = sorted(llm_dir.glob("*.jsonl"))
        if not jsonl_files:
            continue
        records: list[QuestionRecord] = []
        for jsonl_file in jsonl_files:
            records.extend(load_questions_from_jsonl(jsonl_file, llm_dir.name))
        if records:
            llm_questions[llm_dir.name] = records
    return llm_questions


def sample_questions(
    llm_questions: dict[str, list[QuestionRecord]],
    questions_per_llm: int,
    seed: int,
) -> dict[str, list[QuestionRecord]]:
    if questions_per_llm <= 0:
        raise ValueError("questions_per_llm must be > 0")

    rng = random.Random(seed)
    sampled: dict[str, list[QuestionRecord]] = {}
    for llm_folder, records in sorted(llm_questions.items()):
        if len(records) < questions_per_llm:
            raise ValueError(
                f"LLM folder {llm_folder!r} has {len(records)} questions, "
                f"but {questions_per_llm} were requested"
            )
        picks = rng.sample(records, questions_per_llm)
        sampled[llm_folder] = sorted(picks, key=lambda item: item.question_id)
    return sampled


def write_qualtrics_advanced_format(
    output_path: Path,
    sampled_questions: dict[str, list[QuestionRecord]],
    include_flag_option: bool = True,
) -> None:
    total_questions = sum(len(records) for records in sampled_questions.values())
    intro_text = build_intro_text(total_questions)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("[[AdvancedFormat]]\n\n")
        handle.write(f"[[Block:{INTRO_BLOCK_ID}]]\n\n")
        handle.write("[[Question:DB]]\n")
        handle.write(f"{intro_text}\n\n")
        question_counter = 0
        for llm_folder, records in sampled_questions.items():
            handle.write(f"[[Block:{llm_folder}]]\n\n")
            for record in records:
                if include_flag_option and question_counter > 0:
                    handle.write("[[PageBreak]]\n\n")
                handle.write("[[Question:MC:SingleAnswer:Vertical]]\n")
                handle.write(f"[[ID:{record.question_id}]]\n")
                handle.write(f"{record.question}\n")
                handle.write("[[Choices]]\n")
                for option in record.options:
                    handle.write(f"{option}\n")
                handle.write("\n\n")

                if include_flag_option:
                    handle.write("[[Question:MC:MultipleAnswer:Vertical]]\n")
                    handle.write(f"[[ID:{record.flag_question_id}]]\n")
                    handle.write(
                        f"Item ID: {record.question_id}\n"
                        "Optional flag (select in addition to your answer if this item "
                        "needs end-of-survey validity/accuracy review).\n"
                    )
                    handle.write("[[Choices]]\n")
                    handle.write("Flag this question for later review\n\n")
                question_counter += 1


def write_answer_key_csv(output_path: Path, sampled_questions: dict[str, list[QuestionRecord]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    flat_records = [
        record
        for llm_folder in sorted(sampled_questions)
        for record in sampled_questions[llm_folder]
    ]
    max_options = max(len(record.options) for record in flat_records)
    option_headers = [f"option_{LETTER_MAP[index]}" for index in range(max_options)]

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "llm_folder",
                "quiz_id",
                "question_id",
                "answer_question_id",
                "flag_question_id",
                "abms_specialty",
                "question",
                *option_headers,
                "answer",
                "answer_index",
                "source_file",
            ]
        )
        for record in flat_records:
            option_values = record.options + [""] * (max_options - len(record.options))
            writer.writerow(
                [
                    record.llm_folder,
                    record.quiz_id,
                    record.question_id,
                    record.question_id,
                    record.flag_question_id,
                    record.abms_specialty,
                    record.question,
                    *option_values,
                    record.answer,
                    record.answer_index,
                    str(record.source_file),
                ]
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sample random ABMS questions from each LLM folder and export "
            "a Qualtrics Advanced Format survey file."
        )
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("quizzes/quizzes_ABMS20260101"),
        help="Directory containing per-LLM folders with JSONL quiz files.",
    )
    parser.add_argument(
        "--questions-per-llm",
        type=int,
        default=5,
        help="How many random questions to sample from each LLM folder.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20260101,
        help="Random seed for deterministic sampling.",
    )
    parser.add_argument(
        "--output-qualtrics",
        type=Path,
        default=Path("qualtrics/ABMS20260101_sample_qualtrics.txt"),
        help="Path for the Qualtrics Advanced Format output file.",
    )
    parser.add_argument(
        "--output-answer-key",
        type=Path,
        default=Path("qualtrics/ABMS20260101_sample_answer_key.csv"),
        help="Path for the companion CSV answer key.",
    )
    parser.add_argument(
        "--no-flag-option",
        action="store_true",
        help="Disable the optional flag question under each answer item.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input_root.is_dir():
        raise FileNotFoundError(f"Input root not found: {args.input_root}")

    llm_questions = collect_questions_by_llm(args.input_root)
    if not llm_questions:
        raise ValueError(f"No JSONL questions found in {args.input_root}")

    sampled_questions = sample_questions(
        llm_questions,
        questions_per_llm=args.questions_per_llm,
        seed=args.seed,
    )
    write_qualtrics_advanced_format(
        args.output_qualtrics,
        sampled_questions,
        include_flag_option=not args.no_flag_option,
    )
    write_answer_key_csv(args.output_answer_key, sampled_questions)

    total_questions = sum(len(records) for records in sampled_questions.values())
    print(
        "Wrote "
        f"{total_questions} questions from {len(sampled_questions)} LLM folders to "
        f"{args.output_qualtrics} and {args.output_answer_key}"
    )


if __name__ == "__main__":
    main()
