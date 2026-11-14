"""Versioned literal matching rules. No model judges or code execution."""
import collections
import functools
import re

QUESTION_KEYS = ('Question', 'problem', 'question', 'question_stem', 'goal',
                 'sentence', 'prompt', 'text', 'input', 'ctx', 'query')
CODE = {'HumanEval', 'HumanEval+', 'MBPP', 'MBPP+'}
MC = {'HellaSwag', 'ARC-Challenge', 'ARC-Easy', 'OpenBookQA', 'PIQA',
      'WinoGrande', 'MMLU', 'MMLU-Pro', 'SuperGPQA', 'GPQA-Main'}
SUPPORTED = MC | CODE | {'TriviaQA', 'BBH', 'AGIEval(EN)', 'DROP', 'GSM8K', 'MATH-500'}
RULES_VERSION = '2026-11-13-gsmhash'


def validate_benchmark(name):
    if name not in SUPPORTED:
        raise ValueError(f'Unsupported benchmark: {name}')
    return name


def norm(text):
    return ' '.join(text.casefold().split())


def question(doc):
    for key in QUESTION_KEYS:
        if isinstance(doc.get(key), str) and doc[key].strip():
            return doc[key]
    raise ValueError(f'No recognized question field: {list(doc)}')


def normalized_map(text):
    """Map normalized characters back to raw spans, including casefold expansion."""
    chunks, starts, ends = [], [], []
    for word in re.finditer(r'\S+', text):
        if chunks:
            chunks.append(' ')
            starts.append(word.start())
            ends.append(word.start())
        for i in range(word.start(), word.end()):
            folded = text[i].casefold()
            chunks.append(folded)
            starts.extend([i] * len(folded))
            ends.extend([i + 1] * len(folded))
    return ''.join(chunks), starts, ends


def choices_and_gold(benchmark, doc):
    if benchmark == 'PIQA':
        values = [doc['sol1'], doc['sol2']]
        return values, [values[int(doc['label'])]]
    if benchmark == 'WinoGrande':
        values = [doc['option1'], doc['option2']]
        return values, [values[int(doc['answer']) - 1]]
    if benchmark in ('ARC-Challenge', 'ARC-Easy', 'OpenBookQA'):
        values = doc['choices']['text']
        labels = doc['choices']['label']
        return values, [values[labels.index(doc['answerKey'])]]
    if benchmark == 'HellaSwag':
        return doc['endings'], [doc['endings'][int(doc['gold'])]]
    if benchmark == 'MMLU':
        return doc['choices'], [doc['choices'][int(doc['answer'])]]
    if benchmark == 'MMLU-Pro':
        return doc['options'], [doc['options'][doc['answer_index']]]
    if benchmark == 'SuperGPQA':
        return doc['options'], [doc['answer']]
    if benchmark == 'GPQA-Main':
        return doc['choices'], [doc['Correct Answer']]
    if benchmark == 'AGIEval(EN)' and 'choices' in doc:
        values = [re.sub(r'^\([A-Z]\)\s*', '', x) for x in doc['choices']]
        return values, [values[int(i)] for i in doc['gold']]
    if benchmark == 'BBH':
        matches = list(re.finditer(r'(?m)^\(([A-Z])\)\s*', doc['input']))
        values = [doc['input'][m.end():matches[i+1].start() if i+1 < len(matches) else len(doc['input'])].strip()
                  for i, m in enumerate(matches)]
        label = re.fullmatch(r'\(([A-Z])\)', doc['target'])
        if values and label:
            labels = [m.group(1) for m in matches]
            return values, [values[labels.index(label.group(1))]]
    return [], []


def unordered_equal(left, right):
    return collections.Counter(map(norm, left)) == collections.Counter(map(norm, right))


def drop_candidates(doc):
    candidates = [doc['answer']]
    v = doc['validated_answers']
    if isinstance(v, list):
        candidates += v
    else:
        candidates += [{k: v[k][i] for k in ('number', 'date', 'spans')}
                       for i in range(len(v['number']))]
    out = set()
    for c in candidates:
        if c['number']:
            spans = [str(c['number'])]
        elif c['spans']:
            spans = c['spans']
        else:
            spans = [' '.join(c['date'][k] for k in ('day', 'month', 'year') if c['date'][k])]
        if all(norm(x) for x in spans):
            out.add(tuple(sorted(map(norm, spans))))
    return out


def joined_multiset_match(text, items):
    """Gold-guided parsing preserves commas inside an answer element."""
    text = norm(text)
    values = tuple(sorted(collections.Counter(items)))
    initial = tuple(collections.Counter(items)[v] for v in values)

    @functools.lru_cache(None)
    def walk(pos, remaining):
        if not any(remaining):
            return pos == len(text)
        for i, item in enumerate(values):
            if remaining[i] and text.startswith(item, pos):
                rest = list(remaining)
                rest[i] -= 1
                end = pos + len(item)
                if any(rest):
                    if not text.startswith(', ', end):
                        continue
                    end += 2
                if walk(end, tuple(rest)):
                    return True
        return False
    return walk(0, initial)


def gsm_final_answer(body):
    """Recognize the two final-answer formats used by the GSM8K prompts."""
    _, separator, tail = body.rpartition('####')
    if separator and tail.strip() and '\n' not in tail.strip():
        return tail.strip(), 'hash'
    match = re.search(r'The answer is (.*?)\.\s*$', body, re.I | re.S)
    if match:
        return match.group(1), 'answer_is'
    return None, None


def gsm_reference(doc, form='answer_is'):
    process, sep, answer = doc['answer'].rpartition('####')
    if not sep:
        raise ValueError('GSM8K reference lacks ####')
    body = re.sub(r'<<[^<>]*>>', '', process).strip()
    if form == 'hash':
        return body + '\n#### ' + answer.strip()
    return body + ' The answer is ' + answer.strip() + '.'


def final_choice(body):
    body = body.strip()
    direct = re.fullmatch(r'\(?([A-Z1-9])\)?\.?', body, re.I)
    if direct:
        return [direct.group(1).upper()]
    matches = list(re.finditer(r'(?:the\s+)?(?:final\s+)?answer\s+is\s*\(?([A-Z1-9])\)?\.?\s*$', body, re.I))
    return [matches[-1].group(1).upper()] if matches else []


def boundary_pattern(benchmark):
    if benchmark == 'TriviaQA':
        return r'(?m)^Question:'
    if benchmark == 'DROP':
        return r'(?m)^(?:Passage:|Question:)'
    if benchmark in ('GSM8K', 'BBH'):
        return r'(?m)^Q:'
    if benchmark == 'MATH-500':
        return r'(?m)^Problem:'
    if benchmark == 'AGIEval(EN)':
        return r'(?m)^(?:Given the following|Q:)'
    if benchmark in ('MBPP', 'MBPP+'):
        return r'(?m)^You are an expert Python programmer'
    if benchmark in CODE:
        return r'(?m)^(?:Write a solution to the following|You are an expert Python programmer|def |from \w+ import|import \w+)'
    return r'(?m)^(?:The following (?:is|are)|Choose (?:the|which)|Question:|Goal:|Sentence:)'


def analyze_occurrence(benchmark, doc, raw, start, end, next_question=None):
    """Return nested flags and evidence for a single literal question occurrence."""
    validate_benchmark(benchmark)
    result = dict(L1=True, L2=False, L3=False, L4=False, reason='unparsed',
                  start=start, end=end, answer=None)
    tail = raw[end:]
    marker = re.search(boundary_pattern(benchmark), tail)
    limit = end + marker.start() if marker else len(raw)
    if next_question is not None and next_question >= end:
        limit = min(limit, next_question)
    segment = raw[end:limit]
    if benchmark in CODE:
        result['L2'] = benchmark not in ('MBPP', 'MBPP+')
        if benchmark in ('MBPP', 'MBPP+'):
            tests = re.findall(r'(?m)^\s*(assert[^\r\n]*)', segment.split('```')[0])
            result['L2'] = unordered_equal(tests, doc['test_list'])
            if not result['L2']:
                result['reason'] = 'public_tests_mismatch_or_incomplete'
                return result
            # The full function follows the opening fence; do not cut at its own def.
            code = segment.split('```python', 1)[-1].split('```', 1)[0]
            reference = doc['code']
        else:
            code = segment.split('```', 1)[0]
            reference = doc['canonical_solution']
        result['answer'] = code.strip()
        result['L3'] = norm(reference) in norm(code) if norm(reference) else False
        result['L4'] = result['L3']
        result['reason'] = 'reference_implementation_match' if result['L3'] else 'reference_implementation_mismatch_or_incomplete'
        return result
    if benchmark == 'AGIEval(EN)':
        body = segment.strip()
        result['L2'] = True
    else:
        a = re.search(r'(?m)^\s*(?:Answer|A|Solution):\s*', segment)
        body = segment[a.end():] if a else ''
        result['L2'] = benchmark not in MC and benchmark != 'DROP'
        if benchmark in MC:
            area = segment[:a.start()] if a else segment
            # Numbered steps inside lettered options belong to the option text.
            alphabetic = r'(?m)^[ \t]*(?:\(([A-Z])\)|([A-Z])[.)])[ \t]*'
            numeric = r'(?m)^[ \t]*(?:\(([1-9])\)|([1-9])[.)])[ \t]*'
            option_matches = list(re.finditer(alphabetic, area))
            if not option_matches:
                option_matches = list(re.finditer(numeric, area))
            generated = [(m.group(1) or m.group(2), area[m.end():option_matches[i+1].start() if i+1 < len(option_matches) else len(area)].strip())
                         for i, m in enumerate(option_matches)]
            values, gold = choices_and_gold(benchmark, doc)
            result['generated_options'] = generated
            compared = generated
            if benchmark == 'MMLU-Pro':
                compared = [(label, value) for label, value in generated if norm(value) != 'n/a']
                result['ignored_na_labels'] = [label for label, value in generated if norm(value) == 'n/a']
            result['L2'] = len({x[0] for x in generated}) == len(generated) and unordered_equal([x[1] for x in compared], values)
            if benchmark == 'HellaSwag':
                previous = list(re.finditer(boundary_pattern(benchmark), raw[:start]))
                begin = previous[-1].start() if previous else 0
                result['L2'] &= norm(doc['activity_label']) + ':' in norm(raw[begin:start])
            if not result['L2']:
                result['reason'] = 'options_or_scene_mismatch_or_incomplete'
                return result
        if benchmark == 'DROP':
            marks = list(re.finditer(r'(?m)^Passage:\s*', raw[:start]))
            passage = ''
            if marks:
                prefix = raw[marks[-1].end():start]
                passage = re.split(r'(?m)^Question:', prefix)[0]
            result['L2'] = norm(passage) == norm(doc['passage'])
            if not result['L2']:
                result['reason'] = 'passage_mismatch_or_absent'
                return result
        if not a:
            result['reason'] = 'answer_boundary_absent'
            return result
    # Bare MMLU answers are single-line fields; the next question has no marker.
    if benchmark in ('MMLU', 'MMLU-Pro'):
        body = body.split('\n', 1)[0]
    body = body.strip()
    result['answer'] = body
    values, gold = choices_and_gold(benchmark, doc)
    if values:
        if benchmark in MC:
            options = dict(result['generated_options'])
        else:
            options = {chr(65+i): v for i, v in enumerate(values)}
        labels = final_choice(body)
        if labels and all(x in options for x in labels):
            result['selected_options'] = [options[x] for x in labels]
            result['L3'] = unordered_equal(result['selected_options'], gold)
            if benchmark == 'MMLU-Pro' and any(norm(x) == 'n/a' for x in result['selected_options']):
                result['L3'] = False
        else:
            result['reason'] = 'answer_label_unparsed_or_incomplete'
            return result
    elif benchmark == 'TriviaQA':
        result['L3'] = norm(body) in {norm(v) for v in [doc['answer']['value']] + doc['answer']['aliases']}
    elif benchmark == 'DROP':
        candidates = [x for x in drop_candidates(doc) if joined_multiset_match(body, x)]
        result['answer_normalization'] = 'none'
        if not candidates and body.endswith(','):
            converted = body[:-1].rstrip()
            candidates = [x for x in drop_candidates(doc) if joined_multiset_match(converted, x)]
            result['answer_normalization'] = 'drop_one_trailing_comma'
            result['normalized_answer'] = converted
        result['L3'] = len(candidates) == 1
        if len(candidates) > 1:
            result['reason'] = 'ambiguous_answer_list'
            return result
    elif benchmark == 'GSM8K':
        final, form = gsm_final_answer(body)
        result['final_answer_form'] = form or 'unrecognised'
        result['L3'] = bool(final is not None and norm(final) == norm(doc['answer'].rpartition('####')[2]))
        result['L4'] = result['L3'] and norm(gsm_reference(doc, form)) in norm(body)
    else:
        target = doc['target'] if benchmark == 'BBH' else doc['answer']
        result['L3'] = norm(body) == norm(str(target))
    result['reason'] = 'answer_match' if result['L3'] else 'answer_text_mismatch_or_incomplete'
    return result
