#!/usr/bin/env python3
"""Patch exported per-rater QSF files so review blocks only show when flagged."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any


def normalize_token(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip()).lower()


def parse_raters(value: str) -> list[str]:
    raters = [token.strip() for token in value.split(",") if token.strip()]
    if not raters:
        raise ValueError("Need at least one rater")
    if len(set(raters)) != len(raters):
        raise ValueError("Rater IDs must be unique")
    return raters


def load_local_module(module_filename: str, module_name: str):
    module_path = Path(__file__).with_name(module_filename)
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module: {module_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def infer_rater_from_filename(stem: str, raters: list[str]) -> str | None:
    tokens = [token for token in re.split(r"[^A-Za-z0-9]+|_", stem) if token]
    token_hits = {token.upper() for token in tokens if token.upper() in {r.upper() for r in raters}}
    if len(token_hits) == 1:
        token = next(iter(token_hits))
        for rater in raters:
            if rater.upper() == token:
                return rater
    return None


def collect_qsf_tags(qsf: dict[str, Any]) -> set[str]:
    tags: set[str] = set()
    for element in qsf.get("SurveyElements", []):
        if element.get("Element") != "SQ":
            continue
        payload = element.get("Payload")
        if not isinstance(payload, dict):
            continue
        tag = payload.get("DataExportTag")
        if isinstance(tag, str) and tag.strip():
            tags.add(normalize_token(tag))
    return tags


def logic_match_score(qsf_tags: set[str], logic_rows: list[Any]) -> int:
    score = 0
    for row in logic_rows:
        question_id = str(row.question_id)
        flag_question_id = str(row.flag_question_id)
        candidates = {
            question_id,
            question_id.replace("-", "_"),
            question_id.replace("_", "-"),
            flag_question_id,
            flag_question_id.replace("-", "_"),
            flag_question_id.replace("_", "-"),
        }
        if any(normalize_token(candidate) in qsf_tags for candidate in candidates):
            score += 1
    return score


def choose_rater_for_qsf(
    qsf: dict[str, Any],
    raters: list[str],
    logic_rows_by_rater: dict[str, list[Any]],
    filename_rater: str | None,
) -> tuple[str, str, dict[str, int]]:
    qsf_tags = collect_qsf_tags(qsf)
    scores = {
        rater: logic_match_score(qsf_tags, logic_rows_by_rater[rater])
        for rater in raters
    }
    best_score = max(scores.values(), default=0)
    winners = [rater for rater, score in scores.items() if score == best_score and score > 0]

    if len(winners) == 1:
        return winners[0], "logic_score", scores
    if len(winners) > 1:
        if filename_rater and filename_rater in winners:
            return filename_rater, "logic_score_tie_broken_by_filename", scores
        raise ValueError(f"Ambiguous rater match. Scores: {scores}")

    if filename_rater:
        return filename_rater, "filename_only", scores

    raise ValueError(f"Could not determine rater for QSF (no tag matches). Scores: {scores}")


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Patch exported per-rater QSF files so review blocks appear only when "
            "that question was flagged."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("qualtrics/qsf_pre"),
        help="Directory containing exported per-rater QSF files from Qualtrics.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("qualtrics/qsf_post"),
        help="Directory for patched per-rater QSF outputs.",
    )
    parser.add_argument(
        "--input-glob",
        type=str,
        default="*.qsf",
        help="Glob pattern for input QSF files within --input-dir.",
    )
    parser.add_argument(
        "--logic-map-dir",
        type=Path,
        default=Path("qualtrics/split_flagged_review"),
        help="Directory containing per-rater logic maps from split step.",
    )
    parser.add_argument(
        "--logic-map-template",
        type=str,
        default="flag_to_review_logic_map_{rater}.csv",
        help="Filename template for per-rater logic map files.",
    )
    parser.add_argument(
        "--raters",
        type=str,
        default="A,B,C,D,E",
        help="Comma-separated rater IDs.",
    )
    parser.add_argument(
        "--keep-identifiers",
        action="store_true",
        help="Keep original model-linked identifiers (disable anonymization).",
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
    raters = parse_raters(args.raters)

    if not args.input_dir.is_dir():
        raise FileNotFoundError(f"Input QSF directory not found: {args.input_dir}")
    if not args.logic_map_dir.is_dir():
        raise FileNotFoundError(f"Logic-map directory not found: {args.logic_map_dir}")

    build_module = load_local_module("build_flagged_review_qsf.py", "build_flagged_review_qsf_batch")

    logic_rows_by_rater: dict[str, list[Any]] = {}
    for rater in raters:
        logic_map_path = args.logic_map_dir / args.logic_map_template.format(rater=rater)
        if not logic_map_path.is_file():
            raise FileNotFoundError(f"Logic map for rater {rater} not found: {logic_map_path}")
        logic_rows_by_rater[rater] = build_module.load_logic_rows(logic_map_path)

    input_paths = sorted(args.input_dir.glob(args.input_glob))
    if not input_paths:
        raise FileNotFoundError(
            f"No QSF files matched {args.input_glob!r} in {args.input_dir}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []

    for input_path in input_paths:
        with input_path.open("r", encoding="utf-8") as handle:
            qsf = json.load(handle)

        filename_rater = infer_rater_from_filename(input_path.stem, raters)
        selected_rater, resolution_mode, scores = choose_rater_for_qsf(
            qsf=qsf,
            raters=raters,
            logic_rows_by_rater=logic_rows_by_rater,
            filename_rater=filename_rater,
        )

        patched, removed, added = build_module.patch_qsf_for_flagged_review(
            qsf,
            logic_rows_by_rater[selected_rater],
            anonymize_identifiers=not args.keep_identifiers,
            add_completion_gate=not args.no_completion_gate,
        )

        output_path = args.output_dir / f"{input_path.stem}_flagged_review.qsf"
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(patched, handle, indent=2, ensure_ascii=False)
            handle.write("\n")

        summary_rows.append(
            {
                "input_qsf": str(input_path),
                "output_qsf": str(output_path),
                "rater_id": selected_rater,
                "resolution_mode": resolution_mode,
                "score_map": json.dumps(scores, sort_keys=True),
                "logic_rows": len(logic_rows_by_rater[selected_rater]),
                "removed_review_flow_entries": removed,
                "added_branches": added,
                "completion_gate_enabled": not args.no_completion_gate,
            }
        )

    write_csv(
        args.output_dir / "qsf_patch_summary.csv",
        summary_rows,
        fieldnames=[
            "input_qsf",
            "output_qsf",
            "rater_id",
            "resolution_mode",
            "score_map",
            "logic_rows",
            "removed_review_flow_entries",
            "added_branches",
            "completion_gate_enabled",
        ],
    )
    write_json(args.output_dir / "qsf_patch_summary.json", summary_rows)

    print(
        f"Patched {len(summary_rows)} QSF files from {args.input_dir} to {args.output_dir} "
        "(review blocks now display only for flagged questions)."
    )


if __name__ == "__main__":
    main()
