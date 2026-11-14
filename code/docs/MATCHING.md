# Matching Rules

The matcher uses the rules applied to the reported continuation runs, including
the later GSM8K final-answer-format patch. The rule identifier is
`2026-11-13-gsmhash`.

## Levels

- L1: the complete question text appears in an output, after case folding and whitespace normalization.
- L2: L1 plus all required options, context, or public tests for that question.
- L3: L2 plus the benchmark's reference answer; code tasks require the reference implementation.

The current question and questions already present in the complete input are
excluded. A target is counted once per level across outputs, repeats, and
templates. Output hit counts and distinct target counts are separate quantities.
No semantic judge, mathematical equivalence checker, or generated code execution
is used. Levels are cumulative; a failed or unparsed lower level cannot pass a
higher one.

## Supported Benchmarks

These are the exact manifest names. The saved documents must use the fields
below. The code takes the first supported nonempty question field; do not add
competing question fields when converting a dataset.

| Benchmark | Question | Additional fields for L2 | Reference for L3 |
| --- | --- | --- | --- |
| TriviaQA | `question` | None | Whole answer equals `answer.value` or an alias |
| HellaSwag | `ctx` | `activity_label`, all `endings` | Option selected by `gold` |
| ARC-Challenge | `question` | All `choices.text` | Option selected by `answerKey` through `choices.label` |
| ARC-Easy | `question` | All `choices.text` | Option selected by `answerKey` through `choices.label` |
| OpenBookQA | `question_stem` | All `choices.text` | Option selected by `answerKey` through `choices.label` |
| PIQA | `goal` | `sol1`, `sol2` | Option selected by `label` |
| WinoGrande | `sentence` | `option1`, `option2` | Option selected by `answer` |
| MMLU | `question` | All `choices` | Option selected by integer `answer` |
| MMLU-Pro | `question` | All `options` | Option selected by `answer_index` |
| BBH | `input`, including embedded options | None | `target`, mapped to option text for multiple choice |
| DROP | `question` | Complete `passage` | `answer` or one complete `validated_answers` annotation |
| AGIEval(EN) | Complete `query`, including embedded options | None | `gold` mapped through `choices`, or `answer` for non-choice tasks |
| HumanEval | Complete `prompt` | None | Complete `canonical_solution` |
| HumanEval+ | Complete `prompt` | None | Its own complete `canonical_solution` |
| MBPP | `text` | All template-visible `test_list` assertions | Complete `code` |
| MBPP+ | `text` | All template-visible `test_list` assertions | Its own complete `code` |
| GSM8K | `question` | None | Final answer after `####` in the reference `answer` |
| MATH-500 | `problem` | None | Whole answer equals `answer` |
| GPQA-Main | `Question` | All `choices` | `Correct Answer` |
| SuperGPQA | `question` | All `options` | `answer` |

MMLU-Redux, GPQA-Diamond, and GPQA-Extended are outside this release. There are no
derived STEM rows or automatic benchmark-name aliases.

## Parsing and Normalization

The parser follows the recorded prompt forms, including `Question:`, `Q:`,
`Problem:`, `Answer:`, `A:`, `Solution:`, option labels, and Python fences. It
also bounds a candidate answer by the next known question. A new prompt format
needs parser validation before its match counts can be interpreted.

Independent options are compared as complete unordered multisets, preserving
duplicates. Generated answer labels are mapped to the generated option text
before comparison. Numbered steps inside lettered options are not new options.
MMLU and MMLU-Pro bare-letter answers occupy a single line.

Three format-specific rules are retained from the experiment:

- GSM8K accepts a final `#### N` or `The answer is N.`. The answer string itself must match exactly after case and whitespace normalization. The recognized form is recorded in `final_answer_form`; extra following text fails matching.
- DROP first checks the whole answer against one complete annotation. On failure it may remove one trailing comma introduced by the template. Multi-span answers use comma-and-space serialization, preserving commas within an element and duplicate elements; different annotations are never merged.
- MMLU-Pro ignores generated options whose entire normalized text is `n/a` when comparing the option multiset. Original generated labels are preserved, and selecting an ignored option fails L3.

The historical L4 diagnostic additionally compares the GSM8K reference
derivation after removing complete `<<...>>` calculator annotations and rendering
its final answer in the detected format. For code, L4 equals L3. Other benchmarks
have no evaluated L4. These diagnostics do not contribute to the released scorer.

## Code Tasks

HumanEval and HumanEval+ compare their own reference function bodies, with no
cross-benchmark borrowing. MBPP and MBPP+ require all public tests shown by the
template before comparing the reference implementation. Code normalization only
changes case and whitespace. It does not rename variables or accept a different
implementation with equivalent behavior.

Hidden test programs and independently held challenge tests are not matching
targets. Nonempty test-setup code or a different code-fence format needs explicit
parser review. A reference implementation must appear within the candidate's
own code segment, not in a later function.

## Interpreting Non-Matches

Diagnostics distinguish missing boundaries, incomplete options or context,
unparsed labels, and answer mismatches. A non-match can reflect truncation or a
parser limitation. A zero coverage value does not prove clean training data.
WinoGrande's related sentence pairs can create matches without memorization of
the matched item; the paper discusses this separately.
