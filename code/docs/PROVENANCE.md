# Implementation Provenance

The extraction code is adapted from the experiment's `pretrain-hack` 0.2.1 implementation, commit `4dafb96e64ad31fa44c40734af41b993d9a83452`. The Python module name `pretrain_hack` is retained to make that origin explicit.

The experiment later added GSM8K support for continuations ending in `#### N`. That patch existed separately from the original matcher checkout. This release integrates it and records the detected final-answer form. It also retains the older `The answer is N.` format.

The public interface uses the 20 benchmark names in the paper. Legacy benchmark aliases, unreported datasets, internal suite discovery, and document-publication scripts are excluded. The continuation format can be either the saved lm-eval format or explicit `prompt` and `responses` fields. The matching rules are otherwise preserved for the supported benchmarks.

The score-adjustment command generalizes the experiment's document-hash joins and per-example zeroing scripts. It uses relative-path manifests instead of fixed experiment directories, preserves fractional scores and denominators, and recomputes code maxima independently at each level. It also validates document identities, expected sample counts, and identical question sets across code templates.

The included examples and tests are synthetic. Raw model outputs and benchmark data are not redistributed here. Each extraction and scoring run writes source file and code hashes so its inputs and implementation can be checked.

## Release Validation

Validation on the saved experiment inputs covered 13,904 continuations in nine model/benchmark runs: GSM8K and HumanEval for all four models, plus ERNIE's MBPP+. All per-level output and target counts, and the target document-hash/level sets, matched the corresponding historical extraction results.

Anti-Hack recomputation matched the reported GSM8K and HumanEval results for all four models. An additional 48 comparisons checked each HumanEval template's Original and L1-L3 scores against the paper's table data. The test suite contains 38 passing tests, including the complete synthetic extraction-to-scoring example, prompt exclusion, answer-format boundaries, fractional scores, template maxima, and rejection of inconsistent input records. Package installation and wheel construction also passed.

This validation reuses saved outputs; it does not rerun inference or claim a new full evaluation of all 20 benchmarks.
