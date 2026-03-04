# Qualtrics Survey Regeneration Pipeline (ABMS20260101)

This guide rebuilds the full Qualtrics package from `quizzes/quizzes_ABMS20260101` through final QSF import.

## What each step does

- **Step 1 (`proc_qualtrics_questions.py`)**: samples questions per stratum (LLM folder), writes the base Qualtrics Advanced Format survey text, and writes a full answer-key CSV.
- **Step 2 (`build_review_blocks.py`)**: appends per-question review items (logical validity + medical accuracy) and writes a flag-to-review logic map.
- **Step 3 (`split_flagged_review_qsf.py`, default)**: creates five balanced 30-question rater bundles (A–E), separate answer keys, overlap reports, and per-rater Qualtrics text surveys.
- **Step 4 (`txt_to_qsf_api.py`, recommended)**: imports each per-rater survey text file via Qualtrics API and exports each as QSF into `qualtrics/qsf_pre/` (manual UI path remains available).
- **Step 5 (`patch_qsf_pre_flagged_review.py`)**: patches exported per-rater QSFs so review blocks appear only for flagged questions and adds a completion decision gate by default.
- **Optional Step 6 (`split_flagged_review_qsf.py --input-qsf ...`)**: if you have one baseline monolithic QSF, auto-patches/splits it into per-rater QSF files.
- **Optional Step 7 (`build_flagged_review_qsf.py`)**: legacy single-survey patch path; builds one flagged-review QSF instead of per-rater surveys.
- **Optional Step 8 (single-survey import)**: imports that one patched QSF as a single production survey.

## Prerequisites

From the repo root:

```bash
uv venv .venv
source .venv/bin/activate
uv sync
```

You can keep using `uv run ...` for all commands below.

## Step 1) Sample questions and build base Qualtrics text (300 total)

Compute the per-LLM sample size for a total of 300:

```bash
TOTAL_QUESTIONS=300
LLM_COUNT=$(find quizzes/quizzes_ABMS20260101 -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')
QUESTIONS_PER_LLM=$((TOTAL_QUESTIONS / LLM_COUNT))
if [ $((QUESTIONS_PER_LLM * LLM_COUNT)) -ne "${TOTAL_QUESTIONS}" ]; then
  echo "${TOTAL_QUESTIONS} is not divisible by LLM_COUNT=${LLM_COUNT}. Pick a new total or update sampling logic."
  exit 1
fi
echo "TOTAL_QUESTIONS=${TOTAL_QUESTIONS}, LLM_COUNT=${LLM_COUNT}, QUESTIONS_PER_LLM=${QUESTIONS_PER_LLM}"
```

Generate the base survey text and answer key:

```bash
uv run qualtrics/proc_qualtrics_questions.py \
  --input-root quizzes/quizzes_ABMS20260101 \
  --questions-per-llm "${QUESTIONS_PER_LLM}" \
  --seed 20260101 \
  --output-qualtrics qualtrics/ABMS20260101_sample_qualtrics.txt \
  --output-answer-key qualtrics/ABMS20260101_sample_answer_key.csv
```

Expected result: `Wrote 300 questions ...`.

## Step 2) Append review blocks and logic-map CSV (optional for default split path)

```bash
uv run qualtrics/build_review_blocks.py \
  --input-answer-key qualtrics/ABMS20260101_sample_answer_key.csv \
  --base-survey qualtrics/ABMS20260101_sample_qualtrics.txt \
  --output-survey qualtrics/ABMS20260101_sample_qualtrics_with_review_blocks.txt \
  --output-logic-map qualtrics/ABMS20260101_flag_to_review_logic_map.csv
```

This creates:
- `qualtrics/ABMS20260101_sample_qualtrics_with_review_blocks.txt`
- `qualtrics/ABMS20260101_flag_to_review_logic_map.csv`

If you are using the default per-rater split workflow (Step 3 + Step 4), you can skip Step 2.
Step 2 is mainly for legacy single-survey workflows.

## Step 3) Split 300-question pool into 5 rater bundles (30 each) [Default]

Assignment design implemented by `split_flagged_review_qsf.py`:
- Uses 6 strata (default `--stratum-column llm_folder`) with expected 50 questions each.
- Per stratum, samples 15 unique questions.
- Assigns 10 as shared pairwise items (AB, AC, AD, AE, BC, BD, BE, CD, CE, DE).
- Assigns remaining 5 as unique items (one per rater).
- Therefore each rater gets 5 per stratum (4 shared + 1 unique) = 30 total.
- Across all raters: 150 total assignments, 90 unique sampled questions, and 60 pair-overlap records.

This produces:
- `exam_A.csv|json` … `exam_E.csv|json`
- `answer_key_A.csv|json` … `answer_key_E.csv|json`
- `master_assignment.csv|json`
- `overlap_report.csv|json`
- `run_summary.json` (seed/run_id/count summary)
- `survey_A.txt` … `survey_E.txt`
- `survey_A_with_review_blocks.txt` … `survey_E_with_review_blocks.txt`
- `flag_to_review_logic_map_A.csv` … `flag_to_review_logic_map_E.csv`

Recommended command:

```bash
uv run qualtrics/split_flagged_review_qsf.py \
  --input-answer-key qualtrics/ABMS20260101_sample_answer_key.csv \
  --output-dir qualtrics/split_flagged_review \
  --seed 20260220
```

## Step 4) Convert per-rater TXT surveys to QSF (API, recommended)

Set your Qualtrics API token:

```bash
export QUALTRICS_API_TOKEN=...
```

Then run conversion for each rater (`A` … `E`):

```bash
for r in A B C D E; do
  uv run qualtrics/txt_to_qsf_api.py \
    --input "qualtrics/split_flagged_review/survey_${r}_with_review_blocks.txt" \
    --survey-name "MedEvalArena_20260220${r}" \
    --output "qualtrics/qsf_pre/MedEvalArena_20260220${r}.qsf" \
    --cleanup \
    --force
done
```

This writes per-rater QSF files under `qualtrics/qsf_pre/`.

### Step 4 (manual fallback) Qualtrics UI import/export

For each rater (`A` … `E`):
1. Import `qualtrics/split_flagged_review/survey_<rater>_with_review_blocks.txt`
2. Export that survey as QSF
3. Save exported files under `qualtrics/qsf_pre/`

These per-rater files are much smaller than a monolithic 300-question + all-review-blocks import.
For reference, the monolithic file (`qualtrics/ABMS20260101_sample_qualtrics_with_review_blocks.txt`) has:
- 307 blocks
- 1801 questions

## Step 5) Patch exported per-rater QSF files to flagged-only review flow

```bash
uv run qualtrics/patch_qsf_pre_flagged_review.py \
  --input-dir qualtrics/qsf_pre \
  --output-dir qualtrics/qsf_post \
  --logic-map-dir qualtrics/split_flagged_review \
  --raters A,B,C,D,E
```

Outputs:
- Patched per-rater QSFs in `qualtrics/qsf_post/`
- `qualtrics/qsf_post/qsf_patch_summary.csv`
- `qualtrics/qsf_post/qsf_patch_summary.json`

By default, Step 5 now inserts a completion gate block ("Completed Questions, Decide if review or not")
before review branches, with an EndSurvey branch for the "Quit" choice.

To opt out and keep the old behavior:

```bash
uv run qualtrics/patch_qsf_pre_flagged_review.py \
  --input-dir qualtrics/qsf_pre \
  --output-dir qualtrics/qsf_post \
  --logic-map-dir qualtrics/split_flagged_review \
  --raters A,B,C,D,E \
  --no-completion-gate
```

## Optional Step 6) Generate per-rater QSF files from one monolithic QSF

If you already have a successfully exported monolithic QSF, you can auto-split it:

```bash
uv run qualtrics/split_flagged_review_qsf.py \
  --input-answer-key qualtrics/ABMS20260101_sample_answer_key.csv \
  --input-qsf tmp/MedEvalArena_20260219.qsf \
  --logic-map qualtrics/ABMS20260101_flag_to_review_logic_map.csv \
  --output-dir qualtrics/split_flagged_review \
  --output-qsf-prefix split_flagged_review \
  --seed 20260220
```

This writes:
- `split_flagged_review_A.qsf` … `split_flagged_review_E.qsf`

Notes:
- By default, `--input-qsf` is auto-patched for flagged-review logic before splitting.
- If your `--input-qsf` is already patched, add `--skip-auto-patch-input-qsf`.
- To keep model-linked identifiers during auto-patch, add `--keep-identifiers`.

## Optional Step 7) Build one single flagged-review QSF (legacy path)

```bash
uv run qualtrics/build_flagged_review_qsf.py \
  --input-qsf tmp/MedEvalArena_20260219.qsf \
  --logic-map qualtrics/ABMS20260101_flag_to_review_logic_map.csv \
  --output-qsf qualtrics/ABMS20260101_sample_flagged_review.qsf
```

By default, this step also anonymizes model-identifying question IDs/tags in respondent-facing question text and data export tags.

If you explicitly need original identifiers, add:

```bash
--keep-identifiers
```

## Optional Step 8) Import single-survey QSF (legacy path)

Import:
- `qualtrics/ABMS20260101_sample_flagged_review.qsf`

Use this imported survey as the production version (flagged review appears only for flagged questions).

## Optional sanity checks

Check that no model names remain in survey question text or export tags:

```bash
rg -n '"Question(Text|Description)"\\s*:\\s*".*(claude|grok|gemini|gpt|deepseek|kimi)' qualtrics/ABMS20260101_sample_flagged_review.qsf
rg -n '"DataExportTag"\\s*:\\s*".*(claude|grok|gemini|gpt|deepseek|kimi)' qualtrics/ABMS20260101_sample_flagged_review.qsf
```

Both commands should return no matches.

## Dashboard export normalization (for analysis)

If you export a **Dashboard** CSV from Qualtrics (non-rectangular format), normalize it into tidy
tables with:

```bash
.venv/bin/python qualtrics/normalize_dashboard_export.py \
  --input /path/to/dashboard-export.csv \
  --answer-key qualtrics/ABMS20260101_sample_answer_key.csv \
  --output-dir qualtrics/dashboard_exports/normalized
```

Outputs:
- `<prefix>_blocks.csv`: one row per parsed dashboard block (metadata + headers)
- `<prefix>_observations.csv`: one row per metric value (`metric_key`, numeric parsing, option text)
- `<prefix>_question_answer_truth.csv`: `Q###` question IDs with respondent answer and true answer
- `<prefix>_review_followup.csv`: questions flagged for review with logical/accuracy follow-up responses
- `<prefix>_summary.json`: row counts and table-type summary

### Interactive processing dashboard

To scan `qualtrics/dashboard_exports/raw` for CSV files, show whether each file is already
processed, and choose which files to process:

```bash
.venv/bin/python qualtrics/normalize_dashboard_export.py --dashboard
```

Menu commands:
- `1` or `1,3`: process selected rows by index
- `a`: process all unprocessed files
- `r`: refresh list
- `q`: quit
- `Accuracy` column in the menu is computed from `<prefix>_question_answer_truth.csv` as
  `correct/graded (percent)`

Answer-key behavior:
- By default, each raw file auto-resolves its key from filename letter:
  `A.csv -> qualtrics/split_flagged_review/answer_key_A.csv` (same for `B`–`E`)
- If no letter-specific key is found, it falls back to `qualtrics/ABMS20260101_sample_answer_key.csv`
- You can override with `--answer-key /path/to/key.csv`
