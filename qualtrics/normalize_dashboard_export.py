#!/usr/bin/env python3
"""Normalize a Qualtrics dashboard-export CSV into pandas-friendly tables."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd


MAIN_QUESTION_PATTERN = re.compile(r"^Q\d{3}$")
DEFAULT_RAW_DIR = Path("qualtrics/dashboard_exports/raw")
DEFAULT_NORMALIZED_DIR = Path("qualtrics/dashboard_exports/normalized")


@dataclass
class Block:
    block_id: int
    dashboard: str
    page: str
    title: str
    description: str
    base_question_id: str
    question_part: str
    block_index_for_description: int
    table_type: str
    headers: list[str]
    rows: list[list[str]]


def clean_cell(value: str) -> str:
    return value.replace("\r\n", "\n").replace("\r", "\n").strip()


def clean_row(row: Sequence[str]) -> list[str]:
    return [clean_cell(cell) for cell in row]


def is_blank_row(row: Sequence[str]) -> bool:
    return len(row) == 0 or all(clean_cell(cell) == "" for cell in row)


def is_metadata_prefix(value: str) -> bool:
    return value.startswith(("Dashboard:", "Page:", "Title:", "Description:"))


def split_description(description: str) -> tuple[str, str]:
    match = re.match(r"^(Q\d+)(?:_(.+))?$", description)
    if not match:
        return description, "other"
    base_question_id = match.group(1)
    question_part = match.group(2) or "answer"
    return base_question_id, question_part


def classify_table_type(description: str, headers: Sequence[str]) -> str:
    if not headers:
        return "empty"

    header_0 = clean_cell(headers[0])
    header_1 = clean_cell(headers[1]).lower() if len(headers) > 1 else ""
    header_2 = clean_cell(headers[2]).lower() if len(headers) > 2 else ""

    if header_0.startswith("Average ("):
        return "summary_stats"
    if description.endswith("_comment"):
        return "text_responses"
    if header_1 == "count" and header_2 == "number of responses":
        return "choice_counts"
    if header_1 == "count" and header_2 == "count":
        return "choice_percentages"
    if header_1 == "count":
        return "choice_counts_single_metric"
    return "generic"


def parse_numeric(value: str) -> tuple[float | None, str]:
    raw = clean_cell(value)
    if not raw:
        return None, "empty"

    normalized = raw.replace(",", "")
    if normalized.endswith("%"):
        try:
            return float(normalized[:-1]) / 100.0, "percent"
        except ValueError:
            return None, "text"

    try:
        return float(normalized), "number"
    except ValueError:
        return None, "text"


def normalize_for_match(value: str) -> str:
    return " ".join(clean_cell(value).split()).casefold()


def strip_question_prefix(prompt: str, survey_question_id: str) -> str:
    text = clean_cell(prompt)
    if not text:
        return ""

    pattern_exact = rf"^{re.escape(survey_question_id)}\s*-\s*"
    text = re.sub(pattern_exact, "", text)
    text = re.sub(r"^Q\d+\s*-\s*", "", text)
    return text.strip()


def serialize_text_list(values: Sequence[str]) -> str:
    cleaned = [clean_cell(value) for value in values if clean_cell(value)]
    return " | ".join(cleaned)


def collect_selected_options(observations_df: pd.DataFrame, question_part: str) -> pd.DataFrame:
    selected = observations_df[
        (observations_df["question_part"] == question_part)
        & observations_df["table_type"].fillna("").str.startswith("choice_")
        & observations_df["metric_key"].isin(["count", "percent"])
        & observations_df["value_num"].fillna(0).gt(0)
        & observations_df["option_text"].fillna("").str.strip().ne("")
    ].copy()

    if selected.empty:
        return pd.DataFrame(columns=["base_question_id", "selected_options"])

    selected = selected.sort_values(["base_question_id", "row_index", "option_text"])
    selected = selected.drop_duplicates(["base_question_id", "option_text"], keep="first")

    grouped = (
        selected.groupby("base_question_id", sort=True)["option_text"].agg(list).reset_index()
    )
    grouped = grouped.rename(columns={"option_text": "selected_options"})
    return grouped


def collect_comment_text(observations_df: pd.DataFrame) -> pd.DataFrame:
    comments = observations_df[
        (observations_df["question_part"] == "comment")
        & (observations_df["metric_key"] == "response_text")
        & observations_df["value_raw"].fillna("").str.strip().ne("")
    ].copy()

    if comments.empty:
        return pd.DataFrame(columns=["base_question_id", "review_comment"])

    comments = comments.sort_values(["base_question_id", "row_index", "value_raw"])
    comments = comments.drop_duplicates(["base_question_id", "value_raw"], keep="first")
    grouped = comments.groupby("base_question_id", sort=True)["value_raw"].agg(list).reset_index()
    grouped["review_comment"] = grouped["value_raw"].apply(serialize_text_list)
    return grouped[["base_question_id", "review_comment"]]


def load_answer_key(answer_key_path: Path | None) -> pd.DataFrame:
    if answer_key_path is None:
        return pd.DataFrame()
    if not answer_key_path.exists():
        return pd.DataFrame()

    answer_key_df = pd.read_csv(answer_key_path, dtype=str).fillna("")
    required = {"question", "question_id", "answer"}
    if not required.issubset(set(answer_key_df.columns)):
        return pd.DataFrame()
    return answer_key_df


def map_selected_options_to_letters(row: pd.Series) -> str:
    option_map: dict[str, str] = {}
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        column = f"option_{letter}"
        if column not in row:
            continue
        option_text = clean_cell(str(row.get(column, "")))
        if option_text:
            option_map[normalize_for_match(option_text)] = letter

    selected = row.get("respondent_selected_options", [])
    if not isinstance(selected, list):
        return ""

    letters: list[str] = []
    for option_text in selected:
        letter = option_map.get(normalize_for_match(str(option_text)), "")
        if letter:
            letters.append(letter)
    return " | ".join(letters)


def pick_true_answer_text(row: pd.Series) -> str:
    true_letter = clean_cell(str(row.get("true_answer_letter", ""))).upper()
    if not true_letter:
        return ""

    column = f"option_{true_letter}"
    if column not in row:
        return ""
    return clean_cell(str(row.get(column, "")))


def build_question_answer_truth_df(
    blocks_df: pd.DataFrame,
    observations_df: pd.DataFrame,
    answer_key_path: Path | None,
) -> pd.DataFrame:
    question_blocks = blocks_df[
        (blocks_df["question_part"] == "answer")
        & blocks_df["description"].str.match(MAIN_QUESTION_PATTERN, na=False)
        & blocks_df["table_type"].fillna("").str.startswith("choice_")
    ].copy()
    if question_blocks.empty:
        return pd.DataFrame(
            columns=[
                "survey_question_id",
                "question_stem",
                "respondent_answer_text",
                "respondent_answer_letter",
                "true_answer_text",
                "true_answer_letter",
                "is_correct",
                "answer_key_question_id",
                "answer_key_quiz_id",
                "answer_key_llm_folder",
                "answer_key_abms_specialty",
            ]
        )

    question_blocks = question_blocks.sort_values(["description", "block_id"])
    question_blocks = question_blocks.drop_duplicates("description", keep="first")
    question_blocks["survey_question_id"] = question_blocks["description"]
    question_blocks["question_stem"] = question_blocks.apply(
        lambda row: strip_question_prefix(str(row["question_prompt"]), str(row["description"])),
        axis=1,
    )
    question_blocks["question_stem_norm"] = question_blocks["question_stem"].apply(normalize_for_match)

    selected_answers = collect_selected_options(observations_df, question_part="answer")
    question_df = question_blocks.merge(
        selected_answers,
        left_on="survey_question_id",
        right_on="base_question_id",
        how="left",
    )
    question_df["respondent_selected_options"] = question_df["selected_options"].apply(
        lambda values: values if isinstance(values, list) else []
    )
    question_df["respondent_answer_text"] = question_df["respondent_selected_options"].apply(
        serialize_text_list
    )

    answer_key_df = load_answer_key(answer_key_path)
    if not answer_key_df.empty:
        answer_key_df["question_stem_norm"] = answer_key_df["question"].apply(normalize_for_match)
        answer_key_df = answer_key_df.sort_values("question_id")
        answer_key_df = answer_key_df.drop_duplicates("question_stem_norm", keep="first")
        answer_key_df = answer_key_df.rename(
            columns={
                "question_id": "answer_key_question_id",
                "quiz_id": "answer_key_quiz_id",
                "llm_folder": "answer_key_llm_folder",
                "abms_specialty": "answer_key_abms_specialty",
                "answer": "true_answer_letter",
            }
        )
        merge_columns = [
            "question_stem_norm",
            "answer_key_question_id",
            "answer_key_quiz_id",
            "answer_key_llm_folder",
            "answer_key_abms_specialty",
            "true_answer_letter",
        ] + [column for column in answer_key_df.columns if column.startswith("option_")]
        question_df = question_df.merge(
            answer_key_df[merge_columns],
            on="question_stem_norm",
            how="left",
        )
    else:
        question_df["answer_key_question_id"] = ""
        question_df["answer_key_quiz_id"] = ""
        question_df["answer_key_llm_folder"] = ""
        question_df["answer_key_abms_specialty"] = ""
        question_df["true_answer_letter"] = ""

    question_df["respondent_answer_letter"] = question_df.apply(
        map_selected_options_to_letters,
        axis=1,
    )
    question_df["true_answer_letter"] = question_df["true_answer_letter"].fillna("").astype(str).str.upper()
    question_df["true_answer_text"] = question_df.apply(pick_true_answer_text, axis=1)

    has_response = question_df["respondent_answer_letter"].str.strip().ne("")
    has_truth = question_df["true_answer_letter"].str.strip().ne("")
    question_df["is_correct"] = ""
    answerable = has_response & has_truth
    question_df.loc[answerable, "is_correct"] = (
        question_df.loc[answerable, "respondent_answer_letter"]
        == question_df.loc[answerable, "true_answer_letter"]
    )

    output_columns = [
        "survey_question_id",
        "question_stem",
        "respondent_answer_text",
        "respondent_answer_letter",
        "true_answer_text",
        "true_answer_letter",
        "is_correct",
        "answer_key_question_id",
        "answer_key_quiz_id",
        "answer_key_llm_folder",
        "answer_key_abms_specialty",
    ]
    question_df = question_df[output_columns].sort_values("survey_question_id")
    return question_df


def build_review_followup_df(
    observations_df: pd.DataFrame,
    question_answer_truth_df: pd.DataFrame,
) -> pd.DataFrame:
    base_questions = question_answer_truth_df[
        ["survey_question_id", "respondent_answer_text", "respondent_answer_letter", "true_answer_text", "true_answer_letter", "is_correct"]
    ].copy()
    base_questions = base_questions.rename(columns={"survey_question_id": "base_question_id"})

    flag_selected = collect_selected_options(observations_df, question_part="flag")
    flag_selected = flag_selected.rename(columns={"selected_options": "flag_selected_options"})
    flag_selected["flag_selected_text"] = flag_selected["flag_selected_options"].apply(serialize_text_list)
    flag_selected["flagged_for_review"] = flag_selected["flag_selected_text"].str.strip().ne("")

    logical_valid = collect_selected_options(observations_df, question_part="logical_valid")
    logical_valid["logical_valid_response"] = logical_valid["selected_options"].apply(serialize_text_list)
    logical_valid = logical_valid[["base_question_id", "logical_valid_response"]]

    medical_accuracy = collect_selected_options(observations_df, question_part="medical_accuracy")
    medical_accuracy["medical_accuracy_response"] = medical_accuracy["selected_options"].apply(serialize_text_list)
    medical_accuracy = medical_accuracy[["base_question_id", "medical_accuracy_response"]]

    logical_failure_modes = collect_selected_options(
        observations_df,
        question_part="logical_failure_modes",
    )
    logical_failure_modes["logical_failure_modes_response"] = logical_failure_modes[
        "selected_options"
    ].apply(serialize_text_list)
    logical_failure_modes = logical_failure_modes[
        ["base_question_id", "logical_failure_modes_response"]
    ]

    comments = collect_comment_text(observations_df)

    review_df = base_questions.merge(flag_selected, on="base_question_id", how="left")
    review_df = review_df.merge(logical_valid, on="base_question_id", how="left")
    review_df = review_df.merge(medical_accuracy, on="base_question_id", how="left")
    review_df = review_df.merge(logical_failure_modes, on="base_question_id", how="left")
    review_df = review_df.merge(comments, on="base_question_id", how="left")

    review_df["flagged_for_review"] = (
        review_df["flagged_for_review"].astype("boolean").fillna(False).astype(bool)
    )
    for column in [
        "flag_selected_text",
        "logical_valid_response",
        "medical_accuracy_response",
        "logical_failure_modes_response",
        "review_comment",
    ]:
        review_df[column] = review_df[column].fillna("")

    review_df["needs_review_followup"] = (
        review_df["flagged_for_review"]
        | review_df["logical_valid_response"].str.strip().ne("")
        | review_df["medical_accuracy_response"].str.strip().ne("")
        | review_df["logical_failure_modes_response"].str.strip().ne("")
        | review_df["review_comment"].str.strip().ne("")
    )
    review_df = review_df[review_df["needs_review_followup"]].copy()

    review_df = review_df.rename(columns={"base_question_id": "survey_question_id"})
    output_columns = [
        "survey_question_id",
        "flagged_for_review",
        "flag_selected_text",
        "logical_valid_response",
        "medical_accuracy_response",
        "logical_failure_modes_response",
        "review_comment",
        "respondent_answer_text",
        "respondent_answer_letter",
        "true_answer_text",
        "true_answer_letter",
        "is_correct",
    ]
    review_df = review_df[output_columns].sort_values("survey_question_id")
    return review_df


def metric_key(metric_name: str, value_kind: str, metric_index: int) -> str:
    name = clean_cell(metric_name).lower()

    if name.startswith("average"):
        return "average"
    if name.startswith("minimum"):
        return "minimum"
    if name.startswith("maximum"):
        return "maximum"
    if name.startswith("standard deviation"):
        return "standard_deviation"
    if name.startswith("variance"):
        return "variance"
    if name == "number of responses":
        return "number_of_responses"
    if name == "response_text":
        return "response_text"
    if name == "count" and value_kind == "percent":
        return "percent"
    if name == "count" and value_kind == "number":
        return "count"

    fallback = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
    if fallback:
        return fallback
    return f"col_{metric_index}"


def parse_dashboard_export(path: Path) -> list[Block]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        csv_rows = [clean_row(row) for row in csv.reader(handle)]

    blocks: list[Block] = []
    dashboard = ""
    page = ""
    title = ""
    description_counts: Counter[str] = Counter()

    index = 0
    block_id = 0
    total_rows = len(csv_rows)

    while index < total_rows:
        row = csv_rows[index]
        if is_blank_row(row):
            index += 1
            continue

        first = row[0]
        if first.startswith("Dashboard:"):
            dashboard = first.split(":", 1)[1].strip()
            index += 1
            continue
        if first.startswith("Page:"):
            page = first.split(":", 1)[1].strip()
            index += 1
            continue
        if first.startswith("Title:"):
            title = first.split(":", 1)[1].strip()
            index += 1
            continue
        if not first.startswith("Description:"):
            index += 1
            continue

        description = first.split(":", 1)[1].strip()
        index += 1

        while index < total_rows and is_blank_row(csv_rows[index]):
            index += 1
        if index >= total_rows:
            break

        header_row = csv_rows[index]
        header_first = header_row[0] if header_row else ""
        if is_metadata_prefix(header_first):
            continue

        headers = clean_row(header_row)
        index += 1

        data_rows: list[list[str]] = []
        while index < total_rows:
            candidate = csv_rows[index]
            if is_blank_row(candidate):
                index += 1
                break

            candidate_first = candidate[0] if candidate else ""
            if is_metadata_prefix(candidate_first):
                break

            data_rows.append(clean_row(candidate))
            index += 1

        description_counts[description] += 1
        block_id += 1
        base_question_id, question_part = split_description(description)
        table_type = classify_table_type(description, headers)

        blocks.append(
            Block(
                block_id=block_id,
                dashboard=dashboard,
                page=page,
                title=title,
                description=description,
                base_question_id=base_question_id,
                question_part=question_part,
                block_index_for_description=description_counts[description],
                table_type=table_type,
                headers=headers,
                rows=data_rows,
            )
        )

    return blocks


def build_blocks_df(blocks: Sequence[Block]) -> pd.DataFrame:
    max_headers = max((len(block.headers) for block in blocks), default=0)
    records: list[dict[str, object]] = []

    for block in blocks:
        record: dict[str, object] = {
            "block_id": block.block_id,
            "dashboard": block.dashboard,
            "page": block.page,
            "description": block.description,
            "base_question_id": block.base_question_id,
            "question_part": block.question_part,
            "block_index_for_description": block.block_index_for_description,
            "table_type": block.table_type,
            "title": block.title,
            "question_prompt": block.headers[0] if block.headers else "",
            "header_count": len(block.headers),
            "data_row_count": len(block.rows),
        }
        for idx in range(max_headers):
            key = f"header_{idx + 1}"
            record[key] = block.headers[idx] if idx < len(block.headers) else ""
        records.append(record)

    return pd.DataFrame(records)


def build_observations_df(blocks: Sequence[Block]) -> pd.DataFrame:
    records: list[dict[str, object]] = []

    for block in blocks:
        common = {
            "block_id": block.block_id,
            "dashboard": block.dashboard,
            "page": block.page,
            "description": block.description,
            "base_question_id": block.base_question_id,
            "question_part": block.question_part,
            "block_index_for_description": block.block_index_for_description,
            "table_type": block.table_type,
            "title": block.title,
            "question_prompt": block.headers[0] if block.headers else "",
        }

        if block.table_type == "text_responses":
            for row_index, row in enumerate(block.rows, start=1):
                response_text = row[0] if row else ""
                records.append(
                    {
                        **common,
                        "row_index": row_index,
                        "option_text": "",
                        "metric_index": 1,
                        "metric_name": "response_text",
                        "metric_key": "response_text",
                        "value_raw": response_text,
                        "value_num": None,
                        "value_kind": "text",
                    }
                )
            continue

        if block.table_type == "summary_stats":
            for row_index, row in enumerate(block.rows, start=1):
                for metric_index in range(max(len(row), len(block.headers))):
                    metric_name = (
                        block.headers[metric_index]
                        if metric_index < len(block.headers)
                        else f"col_{metric_index + 1}"
                    )
                    value_raw = row[metric_index] if metric_index < len(row) else ""
                    value_num, value_kind = parse_numeric(value_raw)
                    key = metric_key(metric_name, value_kind, metric_index + 1)
                    records.append(
                        {
                            **common,
                            "row_index": row_index,
                            "option_text": "",
                            "metric_index": metric_index + 1,
                            "metric_name": metric_name,
                            "metric_key": key,
                            "value_raw": value_raw,
                            "value_num": value_num,
                            "value_kind": value_kind,
                        }
                    )
            continue

        for row_index, row in enumerate(block.rows, start=1):
            option_text = row[0] if row else ""
            metric_start = 1 if len(block.headers) > 1 else 0
            metric_count = max(len(row), len(block.headers))
            for metric_index in range(metric_start, metric_count):
                metric_name = (
                    block.headers[metric_index]
                    if metric_index < len(block.headers)
                    else f"col_{metric_index + 1}"
                )
                value_raw = row[metric_index] if metric_index < len(row) else ""
                value_num, value_kind = parse_numeric(value_raw)
                key = metric_key(metric_name, value_kind, metric_index + 1)
                records.append(
                    {
                        **common,
                        "row_index": row_index,
                        "option_text": option_text,
                        "metric_index": metric_index + 1,
                        "metric_name": metric_name,
                        "metric_key": key,
                        "value_raw": value_raw,
                        "value_num": value_num,
                        "value_kind": value_kind,
                    }
                )

    return pd.DataFrame(records)


def default_prefix(input_path: Path) -> str:
    stem = input_path.stem
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_.")
    return sanitized or "dashboard_export"


def write_outputs(
    blocks_df: pd.DataFrame,
    observations_df: pd.DataFrame,
    question_answer_truth_df: pd.DataFrame,
    review_followup_df: pd.DataFrame,
    output_dir: Path,
    prefix: str,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    blocks_path = output_dir / f"{prefix}_blocks.csv"
    observations_path = output_dir / f"{prefix}_observations.csv"
    question_answer_truth_path = output_dir / f"{prefix}_question_answer_truth.csv"
    review_followup_path = output_dir / f"{prefix}_review_followup.csv"
    summary_path = output_dir / f"{prefix}_summary.json"

    blocks_df.to_csv(blocks_path, index=False)
    observations_df.to_csv(observations_path, index=False)
    question_answer_truth_df.to_csv(question_answer_truth_path, index=False)
    review_followup_df.to_csv(review_followup_path, index=False)

    summary = {
        "blocks_rows": int(len(blocks_df)),
        "observations_rows": int(len(observations_df)),
        "question_answer_truth_rows": int(len(question_answer_truth_df)),
        "review_followup_rows": int(len(review_followup_df)),
        "table_type_counts": blocks_df["table_type"].value_counts().to_dict()
        if "table_type" in blocks_df
        else {},
        "description_count": int(blocks_df["description"].nunique())
        if "description" in blocks_df
        else 0,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {
        "blocks": blocks_path,
        "observations": observations_path,
        "question_answer_truth": question_answer_truth_path,
        "review_followup": review_followup_path,
        "summary": summary_path,
    }


def process_single_export(
    input_path: Path,
    output_dir: Path,
    answer_key_path: Path | None,
    prefix_override: str = "",
) -> tuple[dict[str, Path], dict[str, int]]:
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    blocks = parse_dashboard_export(input_path)
    if not blocks:
        raise ValueError(f"No parseable blocks found in: {input_path}")

    blocks_df = build_blocks_df(blocks)
    observations_df = build_observations_df(blocks)
    question_answer_truth_df = build_question_answer_truth_df(
        blocks_df=blocks_df,
        observations_df=observations_df,
        answer_key_path=answer_key_path,
    )
    review_followup_df = build_review_followup_df(
        observations_df=observations_df,
        question_answer_truth_df=question_answer_truth_df,
    )

    prefix = prefix_override.strip() if prefix_override else default_prefix(input_path)
    output_paths = write_outputs(
        blocks_df=blocks_df,
        observations_df=observations_df,
        question_answer_truth_df=question_answer_truth_df,
        review_followup_df=review_followup_df,
        output_dir=output_dir,
        prefix=prefix,
    )
    counts = {
        "blocks_rows": int(len(blocks_df)),
        "observations_rows": int(len(observations_df)),
        "question_answer_truth_rows": int(len(question_answer_truth_df)),
        "review_followup_rows": int(len(review_followup_df)),
        "graded_rows": int(question_answer_truth_df["is_correct"].isin([True, False]).sum()),
        "correct_rows": int((question_answer_truth_df["is_correct"] == True).sum()),
    }
    return output_paths, counts


def infer_default_answer_key() -> Path | None:
    candidate = Path("qualtrics/ABMS20260101_sample_answer_key.csv")
    return candidate if candidate.exists() else None


def infer_rater_letter_from_filename(input_path: Path) -> str | None:
    stem = input_path.stem.upper()
    if stem in {"A", "B", "C", "D", "E"}:
        return stem

    tokens = [token for token in re.split(r"[^A-Z0-9]+", stem) if token]
    letter_tokens = [token for token in tokens if token in {"A", "B", "C", "D", "E"}]
    if len(letter_tokens) == 1:
        return letter_tokens[0]
    return None


def infer_split_answer_key_for_input(input_path: Path) -> Path | None:
    letter = infer_rater_letter_from_filename(input_path)
    if not letter:
        return None
    candidate = Path("qualtrics/split_flagged_review") / f"answer_key_{letter}.csv"
    return candidate if candidate.exists() else None


def resolve_answer_key_for_input(
    input_path: Path,
    explicit_answer_key: Path | None,
) -> Path | None:
    if explicit_answer_key is not None:
        return explicit_answer_key
    split_answer_key = infer_split_answer_key_for_input(input_path)
    if split_answer_key is not None:
        return split_answer_key
    return infer_default_answer_key()


def scan_raw_csv_files(raw_dir: Path) -> list[Path]:
    if not raw_dir.exists():
        return []
    return sorted(path for path in raw_dir.iterdir() if path.is_file() and path.suffix.lower() == ".csv")


def status_for_csv(csv_path: Path, output_dir: Path) -> tuple[str, dict[str, Path]]:
    prefix = default_prefix(csv_path)
    outputs = {
        "question_answer_truth": output_dir / f"{prefix}_question_answer_truth.csv",
        "review_followup": output_dir / f"{prefix}_review_followup.csv",
        "blocks": output_dir / f"{prefix}_blocks.csv",
        "observations": output_dir / f"{prefix}_observations.csv",
        "summary": output_dir / f"{prefix}_summary.json",
    }
    required = [outputs["question_answer_truth"], outputs["review_followup"]]
    required_exist = sum(path.exists() for path in required)
    all_exist = all(path.exists() for path in outputs.values())
    if required_exist == 0:
        return "unprocessed", outputs
    if required_exist == len(required) and all_exist:
        return "processed", outputs
    return "partial", outputs


def compute_accuracy_from_question_answer_truth(
    question_answer_truth_path: Path,
) -> tuple[int, int, str]:
    if not question_answer_truth_path.exists():
        return 0, 0, "-"

    try:
        table = pd.read_csv(question_answer_truth_path, dtype=str, keep_default_na=False)
    except Exception:
        return 0, 0, "error"

    if "is_correct" not in table.columns:
        return 0, 0, "-"

    values = table["is_correct"].astype(str).str.strip().str.lower()
    is_true = values.isin({"true", "1", "yes"})
    is_false = values.isin({"false", "0", "no"})
    graded = int((is_true | is_false).sum())
    correct = int(is_true.sum())

    if graded == 0:
        return correct, graded, "-"
    accuracy_pct = 100.0 * correct / graded
    return correct, graded, f"{correct}/{graded} ({accuracy_pct:.1f}%)"


def parse_selection(selection: str, max_index: int) -> list[int]:
    tokens = re.split(r"[,\s]+", selection.strip())
    indices: list[int] = []
    for token in tokens:
        if not token:
            continue
        if not token.isdigit():
            continue
        value = int(token)
        if 1 <= value <= max_index:
            indices.append(value)
    return sorted(set(indices))


def print_dashboard_table(
    csv_files: list[Path],
    raw_dir: Path,
    output_dir: Path,
) -> list[tuple[Path, str, str]]:
    print("\nQualtrics Dashboard Export Processor")
    print(f"Raw dir: {raw_dir}")
    print(f"Normalized dir: {output_dir}")
    print("")
    print(f"{'#':>3}  {'Status':<11}  {'Accuracy':<20}  File")
    print("-" * 100)
    rows: list[tuple[Path, str, str]] = []
    for idx, csv_path in enumerate(csv_files, start=1):
        status, outputs = status_for_csv(csv_path, output_dir)
        _, _, accuracy_text = compute_accuracy_from_question_answer_truth(
            outputs["question_answer_truth"]
        )
        rows.append((csv_path, status, accuracy_text))
        print(f"{idx:>3}  {status:<11}  {accuracy_text:<20}  {csv_path.name}")
    return rows


def run_dashboard_mode(
    raw_dir: Path,
    output_dir: Path,
    explicit_answer_key: Path | None,
) -> None:
    while True:
        csv_files = scan_raw_csv_files(raw_dir)
        if not csv_files:
            print(f"No CSV files found in raw directory: {raw_dir}")
            return

        rows = print_dashboard_table(csv_files, raw_dir, output_dir)
        answer_key_text = (
            str(explicit_answer_key)
            if explicit_answer_key
            else "auto (filename letter -> split answer key, else default sample key)"
        )
        print(f"\nAnswer key: {answer_key_text}")
        print("Commands: [numbers] process selected | a process all unprocessed | r refresh | q quit")
        selection = input("Select files to process: ").strip().lower()

        if selection in {"q", "quit", "exit"}:
            return
        if selection in {"r", "refresh", ""}:
            continue

        to_process: list[Path] = []
        if selection == "a":
            for csv_path, status, _ in rows:
                if status != "processed":
                    to_process.append(csv_path)
            if not to_process:
                print("No unprocessed files found.")
                continue
        else:
            indices = parse_selection(selection, len(rows))
            if not indices:
                print("Invalid selection. Enter indices like '1' or '1,3'.")
                continue
            for index in indices:
                to_process.append(rows[index - 1][0])

        for csv_path in to_process:
            try:
                resolved_answer_key = resolve_answer_key_for_input(
                    input_path=csv_path,
                    explicit_answer_key=explicit_answer_key,
                )
                output_paths, counts = process_single_export(
                    input_path=csv_path,
                    output_dir=output_dir,
                    answer_key_path=resolved_answer_key,
                    prefix_override="",
                )
                print(f"\nProcessed: {csv_path.name}")
                print(
                    "Answer key used: "
                    f"{resolved_answer_key if resolved_answer_key else 'None (truth comparison disabled)'}"
                )
                print(f"Question/Answer/Truth: {output_paths['question_answer_truth']}")
                print(f"Review follow-up: {output_paths['review_followup']}")
                print(
                    f"Rows: q/a/truth={counts['question_answer_truth_rows']}, "
                    f"review={counts['review_followup_rows']}, "
                    f"graded={counts['graded_rows']}, correct={counts['correct_rows']}"
                )
            except Exception as exc:
                print(f"\nFailed: {csv_path.name} -> {exc}")

        print("\nReturning to main selection menu...")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Normalize a Qualtrics dashboard-export CSV into tidy, pandas-friendly CSV files."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=False,
        help="Path to one dashboard-export CSV file (direct mode).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_NORMALIZED_DIR,
        help="Directory where normalized CSV files will be written.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="",
        help="Output filename prefix. Defaults to a sanitized input filename stem.",
    )
    parser.add_argument(
        "--answer-key",
        type=Path,
        default=None,
        help=(
            "Optional answer-key CSV (e.g., ABMS20260101_sample_answer_key.csv) "
            "for joining true answers."
        ),
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help=(
            "Interactive mode: scan raw CSV files, show processed status, and choose files to process."
        ),
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Raw CSV directory for --dashboard mode.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.answer_key is not None and not args.answer_key.exists():
        raise FileNotFoundError(f"Provided --answer-key not found: {args.answer_key}")
    explicit_answer_key = args.answer_key

    if args.dashboard:
        run_dashboard_mode(
            raw_dir=args.raw_dir,
            output_dir=args.output_dir,
            explicit_answer_key=explicit_answer_key,
        )
        return

    if args.input is None:
        print("Provide --input for direct mode or use --dashboard for interactive mode.", file=sys.stderr)
        raise SystemExit(2)

    resolved_answer_key = resolve_answer_key_for_input(
        input_path=args.input,
        explicit_answer_key=explicit_answer_key,
    )
    output_paths, counts = process_single_export(
        input_path=args.input,
        output_dir=args.output_dir,
        answer_key_path=resolved_answer_key,
        prefix_override=args.prefix,
    )

    print(f"Parsed {counts['blocks_rows']} blocks and {counts['observations_rows']} observations.")
    print(
        "Answer key used: "
        f"{resolved_answer_key if resolved_answer_key else 'None (truth comparison disabled)'}"
    )
    print(
        f"Comparison summary: graded={counts['graded_rows']}, "
        f"correct={counts['correct_rows']}"
    )
    print(f"Blocks CSV: {output_paths['blocks']}")
    print(f"Observations CSV: {output_paths['observations']}")
    print(f"Question/Answer/Truth CSV: {output_paths['question_answer_truth']}")
    print(f"Review follow-up CSV: {output_paths['review_followup']}")
    print(f"Summary JSON: {output_paths['summary']}")


if __name__ == "__main__":
    main()
