#!/usr/bin/env python3
"""Import a Qualtrics TXT survey and export it as QSF via Qualtrics API v3."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import requests


DATACENTER_ID = "iad1"
ORG_ID = "ucsf"
DEFAULT_OWNER_USER_ID = "UR_6X77rAfnBNw7ECq"
DEFAULT_USERNAME = "sf125600#ucsf"
DEFAULT_TOKEN_ENV = "QUALTRICS_API_TOKEN"
DEFAULT_TIMEOUT_SECONDS = 60
DEFAULT_MAX_WAIT_SECONDS = 600

RETRYABLE_EXPORT_STATUSES = {404, 409, 429, 500, 502, 503, 504}


class QualtricsApiError(RuntimeError):
    """Raised for API responses that should fail the workflow."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        response_body: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response_body = response_body


@dataclass(frozen=True)
class RequestResult:
    status_code: int
    payload: Any
    text: str


def build_base_url(datacenter: str, explicit_base_url: str | None) -> str:
    if explicit_base_url:
        return explicit_base_url.rstrip("/")
    dc = datacenter.strip()
    if not dc:
        raise ValueError("datacenter cannot be empty")
    return f"https://{dc}.qualtrics.com/API/v3"


def truncate(text: str, max_chars: int = 2000) -> str:
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}...<truncated>"


def parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


class QualtricsClient:
    """Small wrapper around Qualtrics API v3 requests."""

    def __init__(
        self,
        *,
        token: str,
        datacenter: str,
        base_url: str | None,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
        max_429_retries: int = 5,
    ) -> None:
        self.token = token
        self.datacenter = datacenter
        self.base_url = build_base_url(datacenter, base_url)
        self.timeout_seconds = timeout_seconds
        self.max_429_retries = max_429_retries
        self.session = requests.Session()

    def request(
        self,
        method: str,
        path: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        raise_on_error: bool = True,
    ) -> RequestResult:
        if not path.startswith("/"):
            path = f"/{path}"
        url = f"{self.base_url}{path}"

        merged_headers = {
            "X-API-TOKEN": self.token,
            "Accept": "application/json",
        }
        if headers:
            merged_headers.update(headers)

        retries = 0
        backoff_seconds = 1.0

        while True:
            try:
                response = self.session.request(
                    method=method,
                    url=url,
                    headers=merged_headers,
                    params=params,
                    json=json_body,
                    files=files,
                    data=data,
                    timeout=self.timeout_seconds,
                )
            except requests.RequestException as exc:
                raise QualtricsApiError(
                    f"Network error during {method} {path}: {exc}"
                ) from exc

            if response.status_code == 429 and retries < self.max_429_retries:
                retry_after = parse_retry_after(response.headers.get("Retry-After"))
                sleep_seconds = retry_after if retry_after is not None else backoff_seconds
                time.sleep(max(sleep_seconds, 0.5))
                retries += 1
                backoff_seconds = min(backoff_seconds * 2, 30.0)
                continue

            break

        parsed_payload: Any
        text = response.text or ""
        try:
            parsed_payload = response.json() if text else None
        except ValueError:
            parsed_payload = None

        result = RequestResult(
            status_code=response.status_code,
            payload=parsed_payload,
            text=text,
        )

        if raise_on_error and not (200 <= response.status_code < 300):
            if parsed_payload is None:
                body_preview = truncate(text)
            else:
                body_preview = truncate(json.dumps(parsed_payload, ensure_ascii=False))
            raise QualtricsApiError(
                f"HTTP {response.status_code} for {method} {path}: {body_preview}",
                status_code=response.status_code,
                response_body=text,
            )

        return result


def derive_default_survey_name(input_path: Path) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{input_path.stem}_{timestamp}"


def sanitize_filename(name: str) -> str:
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip())
    return token.strip("._") or "qualtrics_export"


def resolve_output_path(output_arg: Path, input_path: Path, survey_name: str) -> Path:
    output = output_arg.expanduser()
    if output.exists() and output.is_dir():
        return output / f"{sanitize_filename(survey_name)}.qsf"

    output_text = str(output)
    if output_text.lower().endswith(".qsf"):
        return output
    return Path(f"{output_text}.qsf")


def extract_survey_id(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    result = payload.get("result")
    if isinstance(result, dict):
        survey_id = result.get("id") or result.get("surveyId")
        if isinstance(survey_id, str):
            return survey_id
    return ""


def default_mime_candidates(input_path: Path) -> list[str]:
    suffix = input_path.suffix.lower()
    if suffix == ".qsf":
        return [
            "application/vnd.qualtrics.survey.qsf",
            "application/json",
            "application/octet-stream",
        ]
    if suffix == ".txt":
        return [
            "text/plain",
            "application/vnd.qualtrics.survey.txt",
            # Qualtrics tenants can accept TXT payloads via DOC survey mime.
            "application/vnd.qualtrics.survey.doc",
            "application/octet-stream",
        ]
    if suffix in {".doc", ".docx"}:
        return [
            "application/vnd.qualtrics.survey.doc",
            "application/msword",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ]
    return [
        "text/plain",
        "application/vnd.qualtrics.survey.doc",
        "application/vnd.qualtrics.survey.qsf",
        "application/octet-stream",
    ]


def import_txt_survey(
    client: QualtricsClient,
    *,
    input_path: Path,
    survey_name: str,
    mime_override: str | None,
) -> tuple[str, str]:
    mime_candidates = [mime_override] if mime_override else default_mime_candidates(input_path)
    last_error: QualtricsApiError | None = None

    for mime in mime_candidates:
        with input_path.open("rb") as handle:
            files = {
                "file": (input_path.name, handle, mime),
            }
            data = {"name": survey_name}
            try:
                response = client.request("POST", "/surveys", files=files, data=data)
            except QualtricsApiError as exc:
                last_error = exc
                continue

        survey_id = extract_survey_id(response.payload)
        if not survey_id:
            raise QualtricsApiError(
                "Import response missing result.id/surveyId",
                status_code=response.status_code,
                response_body=response.text,
            )
        return survey_id, mime

    if last_error is not None:
        raise last_error
    raise QualtricsApiError("Import failed before any request was attempted")


def fetch_survey_qsf(client: QualtricsClient, survey_id: str, *, raise_on_error: bool) -> RequestResult:
    return client.request(
        "GET",
        f"/survey-definitions/{survey_id}",
        params={"format": "qsf"},
        raise_on_error=raise_on_error,
    )


def poll_until_qsf_ready(
    client: QualtricsClient,
    *,
    survey_id: str,
    max_wait_seconds: int,
    initial_delay_seconds: int,
    max_delay_seconds: int = 30,
) -> tuple[Any, int]:
    deadline = time.monotonic() + max_wait_seconds
    delay = max(initial_delay_seconds, 1)
    attempts = 0
    last_status = None
    last_body = ""

    while True:
        attempts += 1
        response = fetch_survey_qsf(client, survey_id, raise_on_error=False)
        last_status = response.status_code
        last_body = response.text

        if 200 <= response.status_code < 300:
            if response.payload is None:
                raise QualtricsApiError(
                    "Export returned success status but no JSON body",
                    status_code=response.status_code,
                    response_body=response.text,
                )
            return response.payload, attempts

        if response.status_code not in RETRYABLE_EXPORT_STATUSES:
            raise QualtricsApiError(
                (
                    f"Export failed with non-retryable status {response.status_code}: "
                    f"{truncate(response.text)}"
                ),
                status_code=response.status_code,
                response_body=response.text,
            )

        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError(
                (
                    f"Timed out waiting for survey export readiness after {attempts} attempts. "
                    f"Last status={last_status}, body={truncate(last_body)}"
                )
            )

        sleep_seconds = min(delay, max_delay_seconds)
        remaining = max(deadline - now, 0)
        time.sleep(min(sleep_seconds, remaining))
        delay = min(delay * 2, max_delay_seconds)


def pick_qsf_payload(export_payload: Any) -> Any:
    if isinstance(export_payload, dict):
        result = export_payload.get("result")
        if isinstance(result, dict):
            return result
    return export_payload


def write_json_utf8(path: Path, payload: Any, *, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"Output already exists (use --force): {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def cleanup_survey(client: QualtricsClient, survey_id: str) -> tuple[bool, str]:
    candidate_paths = [f"/survey-definitions/{survey_id}", f"/surveys/{survey_id}"]
    errors: list[str] = []

    for path in candidate_paths:
        response = client.request("DELETE", path, raise_on_error=False)
        if 200 <= response.status_code < 300:
            return True, path
        errors.append(f"{path}: {response.status_code}")

    return False, "; ".join(errors)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Import a local Qualtrics .txt survey and export it as .qsf via Qualtrics API v3."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to input Qualtrics .txt file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output .qsf path (or output directory).",
    )
    parser.add_argument(
        "--survey-name",
        type=str,
        default="",
        help="Survey name to create in Qualtrics. Defaults to input stem + timestamp.",
    )
    parser.add_argument(
        "--datacenter",
        type=str,
        default=DATACENTER_ID,
        help=f"Qualtrics datacenter ID (default: {DATACENTER_ID}).",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="",
        help="Optional full base URL override (e.g. https://iad1.qualtrics.com/API/v3).",
    )
    parser.add_argument(
        "--api-token-env",
        type=str,
        default=DEFAULT_TOKEN_ENV,
        help=f"Environment variable containing API token (default: {DEFAULT_TOKEN_ENV}).",
    )
    parser.add_argument(
        "--mime",
        type=str,
        default="",
        help="Optional MIME type override for import file upload (e.g. text/plain).",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Delete created survey from Qualtrics after successful export.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite output file if it already exists.",
    )
    parser.add_argument(
        "--max-wait-seconds",
        type=int,
        default=DEFAULT_MAX_WAIT_SECONDS,
        help=f"Max seconds to wait for QSF readiness (default: {DEFAULT_MAX_WAIT_SECONDS}).",
    )
    parser.add_argument(
        "--initial-delay-seconds",
        type=int,
        default=2,
        help="Initial poll delay in seconds (default: 2).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    input_path = args.input.expanduser()
    if not input_path.is_file():
        print(f"Input file not found: {input_path}", file=sys.stderr)
        return 1

    token = os.getenv(args.api_token_env, "").strip()
    if not token:
        print(
            f"Missing API token. Set env var: {args.api_token_env}",
            file=sys.stderr,
        )
        return 1

    survey_name = args.survey_name.strip() or derive_default_survey_name(input_path)
    output_path = resolve_output_path(args.output, input_path, survey_name)

    try:
        client = QualtricsClient(
            token=token,
            datacenter=args.datacenter,
            base_url=args.base_url or None,
        )
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    try:
        survey_id, used_mime = import_txt_survey(
            client,
            input_path=input_path,
            survey_name=survey_name,
            mime_override=args.mime.strip() or None,
        )
    except QualtricsApiError as exc:
        print(f"Import failed: {exc}", file=sys.stderr)
        return 2

    print(
        "Imported survey, "
        f"surveyId={survey_id}, user={DEFAULT_USERNAME} ({DEFAULT_OWNER_USER_ID}), "
        f"org={ORG_ID}, dc={args.datacenter}, mime={used_mime}"
    )

    try:
        export_payload, attempts = poll_until_qsf_ready(
            client,
            survey_id=survey_id,
            max_wait_seconds=max(args.max_wait_seconds, 1),
            initial_delay_seconds=max(args.initial_delay_seconds, 1),
        )
    except (TimeoutError, QualtricsApiError) as exc:
        print(f"Export failed: {exc}", file=sys.stderr)
        return 3

    qsf_payload = pick_qsf_payload(export_payload)
    if not isinstance(qsf_payload, dict):
        print(
            "Export payload was not a JSON object; refusing to write invalid QSF.",
            file=sys.stderr,
        )
        return 3

    try:
        write_json_utf8(output_path, qsf_payload, force=args.force)
    except OSError as exc:
        print(f"Failed writing output: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote QSF to {output_path} (poll attempts={attempts}).")

    if args.cleanup:
        deleted, detail = cleanup_survey(client, survey_id)
        if deleted:
            print(f"Cleanup complete: deleted survey {survey_id} via {detail}.")
        else:
            print(
                f"Warning: cleanup failed for survey {survey_id} ({detail}).",
                file=sys.stderr,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
