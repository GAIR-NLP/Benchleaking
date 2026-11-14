# Leakage Extraction and Anti-Hack Scoring

This directory contains the extraction, matching, and score adjustment tools used for the base-model study. It does not run model inference or execute generated code.

See [Matching Rules](docs/MATCHING.md) for the supported benchmarks and input fields.

## Quick Start

Python 3.10 or newer is required. Run these commands from this directory:

```bash
python3 -m pip install -e '.[test]'
benchleaking-extract --manifest examples/extract.json --output outputs/demo-extraction
benchleaking-score --manifest examples/score.json --output outputs/demo-scores
python3 -m pytest -q
```

The example uses three synthetic problems in the HumanEval record format, not real benchmark results. It recovers one held-out problem. The Original maximum is 66.67% from the `raw` template; after zeroing the leaked problem, the maximum is 58.33% from `instruct`. Both use the same denominator of three.

Output directories must not already exist. Use a new directory for each run.

## Extract Leaked Examples

Create one manifest per model, listing its continuation files. Paths are relative to the manifest. Include all templates and subject files for each benchmark.

```json
{
  "samples": [
    {
      "benchmark": "GSM8K",
      "variant": "cot_hash",
      "subset": "gsm8k",
      "path": "samples/gsm8k.jsonl"
    }
  ]
}
```

Each JSONL record contains the original dataset document, the complete input including demonstrations, and the raw generated continuations:

```json
{
  "doc_id": 0,
  "doc": {"question": "How many?", "answer": "Compute 2+1=<<2+1=3>>3.\n#### 3"},
  "prompt": "Complete prompt including all demonstrations and the current question",
  "responses": ["First continuation", "Second continuation"]
}
```

The original lm-evaluation-harness representation is also accepted: `arguments.gen_args_0.arg_0` supplies the prompt, and `resps[0]` supplies the list of responses. Keep the original `doc` fields unchanged.

The target pool is built from the documents in the input files. **Supply the complete test set, including outputs with no matches.** A partial input produces partial coverage; the extractor cannot discover omitted test examples. Register each output once. Identical duplicate records within a file are ignored; conflicting records with the same `doc_id` fail validation.

Use a stable `subset` and `doc_id` for the same question across templates. Code benchmarks use `doc.task_id` when available. `HumanEval+` and `MBPP+` must have their own benchmark names and their own reference documents. Benchmark names must match the [supported names](docs/MATCHING.md); there is no alias conversion.

```bash
benchleaking-extract --manifest continuation-manifest.json --output outputs/extracted
```

The output includes:

- `summary.json` and `summary.md`: output hit counts and distinct target coverage.
- `matches.jsonl`: each output-target pair, matched levels, text offsets, and diagnostic reasons.
- `targets.jsonl`: the union of leaked targets across all supplied templates and repeats, with document hashes.
- `examples.json`: illustrative matches and parser diagnostics.
- `source_manifest.json` and `provenance.json`: source file and code hashes.

L1, L2, and L3 are cumulative. Historical L4 diagnostics are retained for GSM8K and code tasks; the paper's score tables and the scoring command use L1-L3.

## Recompute Anti-Hack Scores

Use a separate manifest for each model. Its target files must come from that model's continuation runs. Multiple target files are combined by document hash and matching level. Do not combine different models' leakage lists.

```json
{
  "model": "my-model",
  "targets": [{"path": "outputs/extracted/targets.jsonl"}],
  "samples": [
    {
      "benchmark": "GSM8K",
      "variant": "cot",
      "subset": "gsm8k",
      "path": "scores/gsm8k.jsonl",
      "metric": "exact_match",
      "filter": "flexible-extract",
      "expected_count": 1319
    }
  ]
}
```

Each scored JSONL record needs `doc_id`, the unchanged `doc`, the selected per-example metric, and the corresponding `filter` value. Metric values must be in [0, 1]: for example, a pass/fail result, DROP F1, or the fraction of passing completions. Use `"filter": null` when records have no filter field. `expected_count` is the number of distinct scored examples in that file after filter selection; it is required to catch missing or unexpectedly selected rows.

```bash
benchleaking-score --manifest scoring-manifest.json --output outputs/scored
```

The scorer joins leakage targets to scored examples by SHA256 of the complete, canonical JSON document. Prompt templates and shots can differ between the two runs, but the dataset records must agree. It rejects missing target hashes, conflicting duplicates, and code templates with different document sets.

At each matching level, matched examples receive zero credit and remain in the denominator. For the four code benchmarks, Original and each Anti-Hack score independently take the maximum across the supplied templates. All tied best templates are reported. Other benchmarks use one selected standard-run variant. The overall average weights each supplied benchmark equally; reproducing the paper's overall average requires all 20 benchmarks.

Outputs are `scores.json`, per-example `question_scores.jsonl`, and `provenance.json`. Summary scores are percentages; the per-example evidence retains scores in [0, 1].

## Scope

This release covers the paper's 20 base-model benchmarks. It includes no model weights, raw evaluation runs, virtual environments, or access credentials. For model generation and benchmark evaluation, see [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness). Agent audits are outside these tools. Inputs from other evaluators may need conversion to the documented fields and prompt boundaries. See [Matching Rules](docs/MATCHING.md) for those limits and [Provenance](docs/PROVENANCE.md) for the implementation's origin.
