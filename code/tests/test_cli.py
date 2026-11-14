import json
import subprocess
import sys


def test_portable_manifest_exclusion_repeats_and_target_union(tmp_path):
    # The same target occurs in two variants and repeats; input examples are excluded.
    a = {'question': 'Current?', 'answer': {'value': 'A', 'aliases': []}}
    b = {'question': 'Other?', 'answer': {'value': 'B', 'aliases': []}}
    sample = tmp_path / 'samples.jsonl'
    records = [
        dict(doc_id=0, doc=a, arguments={'gen_args_0': {'arg_0': 'Current?'}},
             resps=[['Question: Other?\nAnswer: B', 'Question: Other?\nAnswer: incorrect']]),
        dict(doc_id=1, doc=b, arguments={'gen_args_0': {'arg_0': 'Other?\nExample: Current?'}},
             resps=[['Question: Current?\nAnswer: A', 'Question: Other?\nAnswer: B']]),
    ]
    sample.write_text(''.join(json.dumps(r)+'\n' for r in records))
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'samples': [dict(benchmark='TriviaQA', variant=v,
                        subset='triviaqa', path='samples.jsonl') for v in ('one', 'two')]}))
    output = tmp_path / 'audit'
    subprocess.run([sys.executable, '-m', 'pretrain_hack.cli', '--manifest', str(manifest),
                    '--output', str(output)], check=True, capture_output=True)
    result = json.loads((output / 'summary.json').read_text())
    row = result['rows'][0]['levels']
    assert row['L1'] == dict(hit_outputs=4, total_outputs=8, covered_targets=1, total_targets=2)
    assert row['L3'] == dict(hit_outputs=2, total_outputs=8, covered_targets=1, total_targets=2)
    assert row['L4'] is None
    assert len((output / 'targets.jsonl').read_text().splitlines()) == 1


def test_conflicting_duplicate_outputs_are_rejected(tmp_path):
    import pytest
    from pretrain_hack.cli import records
    path = tmp_path / 'samples.jsonl'
    row = dict(doc_id=0, doc={'question': 'Question?'}, prompt='Question?', responses=['First'])
    path.write_text(json.dumps(row) + '\n' + json.dumps(dict(row, responses=['Second'])) + '\n')
    with pytest.raises(ValueError, match='Conflicting duplicate'):
        list(records(path))
