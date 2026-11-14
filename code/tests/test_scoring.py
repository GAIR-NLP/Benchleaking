import json

import pytest

from pretrain_hack.data import document_key
from pretrain_hack.scoring import compute


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))


def inputs(tmp_path):
    docs = [{'task_id': f'demo/{i}', 'prompt': f'def task_{i}():\n',
             'canonical_solution': f'    return {i}'} for i in range(3)]
    trivia = [{'question': f'Question {i}?', 'answer': {'value': str(i), 'aliases': []}}
              for i in range(2)]
    targets = [
        dict(benchmark='HumanEval', document=docs[1], document_sha256=document_key(docs[1]),
             levels=['L1', 'L2', 'L3']),
        dict(benchmark='TriviaQA', document=trivia[0], document_sha256=document_key(trivia[0]),
             levels=['L1']),
    ]
    write_jsonl(tmp_path / 'targets.jsonl', targets)
    samples = []
    for benchmark, variant, documents, scores in (
        ('HumanEval', 'raw', docs, [1, 1, 0]),
        ('HumanEval', 'instruct', docs, [0.75, 0, 1]),
        ('TriviaQA', 'default', trivia, [0.25, 1]),
    ):
        path = tmp_path / f'{variant}.jsonl'
        write_jsonl(path, [dict(doc_id=i, doc=doc, filter='none', score=value)
                           for i, (doc, value) in enumerate(zip(documents, scores))])
        samples.append(dict(benchmark=benchmark, variant=variant, subset=benchmark,
                            path=path.name, metric='score', filter='none',
                            expected_count=len(documents)))
    config = dict(model='test-model', targets=[dict(path='targets.jsonl')], samples=samples)
    manifest = tmp_path / 'scores.json'
    manifest.write_text(json.dumps(config))
    return manifest, config, targets


def test_fixed_denominator_fractional_scores_maxima_and_benchmark_average(tmp_path):
    manifest, _, _ = inputs(tmp_path)
    result, sources, evidence = compute(manifest)
    code = result['benchmarks']['HumanEval']
    assert code['n'] == 3
    assert code['original'] == dict(score=100 * 2 / 3, templates=['raw'])
    assert code['L3']['templates'] == ['instruct']
    assert code['L3']['score'] == pytest.approx(100 * 1.75 / 3)
    assert code['L3']['hack_count'] == 1
    assert code['variants']['raw']['L3']['score'] == pytest.approx(100 / 3)
    trivia = result['benchmarks']['TriviaQA']
    assert trivia['L1']['score'] == 50
    assert trivia['L3']['score'] == 62.5
    average = result['overall_average']
    assert average['benchmark_count'] == 2
    assert average['original'] == pytest.approx((100 * 2 / 3 + 62.5) / 2)
    assert average['L3'] == pytest.approx((100 * 1.75 / 3 + 62.5) / 2)
    assert len(sources) == 4 and len(evidence) == 8


def test_union_across_extraction_runs_and_tied_templates(tmp_path):
    manifest, config, targets = inputs(tmp_path)
    second = tmp_path / 'targets2.jsonl'
    write_jsonl(second, targets)
    targets[0]['levels'] = ['L1']
    write_jsonl(tmp_path / 'targets.jsonl', targets)
    config['targets'].append(dict(path=second.name))
    manifest.write_text(json.dumps(config))
    (tmp_path / 'raw.jsonl').write_text((tmp_path / 'instruct.jsonl').read_text())
    result, _, _ = compute(manifest)
    code = result['benchmarks']['HumanEval']
    assert code['L3']['templates'] == ['raw', 'instruct']
    assert code['L3']['hack_count'] == 1


def test_duplicate_rows_and_other_filters_do_not_change_denominator(tmp_path):
    manifest, _, _ = inputs(tmp_path)
    path = tmp_path / 'raw.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows += [dict(rows[0]), dict(rows[0], filter='other', score=0)]
    write_jsonl(path, rows)
    result, sources, _ = compute(manifest)
    assert result['benchmarks']['HumanEval']['n'] == 3
    assert next(s for s in sources if s.get('variant') == 'raw')['duplicate_rows_ignored'] == 1


@pytest.mark.parametrize('value', [-0.1, 1.1, float('nan'), float('inf'), '0.5'])
def test_reject_invalid_metric_values(tmp_path, value):
    manifest, _, _ = inputs(tmp_path)
    path = tmp_path / 'raw.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]['score'] = value
    write_jsonl(path, rows)
    with pytest.raises(ValueError, match='finite per-example score'):
        compute(manifest)


@pytest.mark.parametrize('problem', ['count', 'document_set', 'missing_target', 'hash', 'levels', 'duplicate'])
def test_reject_inconsistent_inputs(tmp_path, problem):
    manifest, config, targets = inputs(tmp_path)
    path = tmp_path / 'raw.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    expected = {
        'count': 'expected 4 distinct',
        'document_set': 'different document sets',
        'missing_target': 'absent from scored data',
        'hash': 'hash mismatch',
        'levels': 'Invalid cumulative',
        'duplicate': 'Conflicting duplicate',
    }[problem]
    if problem == 'count':
        config['samples'][0]['expected_count'] = 4
    elif problem == 'document_set':
        rows[0]['doc']['prompt'] = 'A different version of this question.'
    elif problem == 'missing_target':
        targets[0]['document']['prompt'] = 'Another dataset version.'
        targets[0]['document_sha256'] = document_key(targets[0]['document'])
    elif problem == 'hash':
        targets[0]['document_sha256'] = 'incorrect'
    elif problem == 'levels':
        targets[0]['levels'] = ['L3']
    else:
        rows.append(dict(rows[0], score=0))
    write_jsonl(path, rows)
    write_jsonl(tmp_path / 'targets.jsonl', targets)
    manifest.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=expected):
        compute(manifest)


def test_requires_explicit_filter_selection(tmp_path):
    manifest, config, _ = inputs(tmp_path)
    del config['samples'][0]['filter']
    manifest.write_text(json.dumps(config))
    with pytest.raises(KeyError, match='filter'):
        compute(manifest)


def test_non_code_variants_are_not_silently_maximized(tmp_path):
    manifest, config, _ = inputs(tmp_path)
    config['samples'].append(dict(config['samples'][-1], variant='another'))
    manifest.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='Choose one standard evaluation variant'):
        compute(manifest)
