import json
from pathlib import Path
import subprocess
import sys

import pytest


def test_documented_extraction_and_scoring_example(tmp_path):
    examples = Path(__file__).resolve().parents[1] / 'examples'
    extracted = tmp_path / 'extracted'
    subprocess.run([sys.executable, '-m', 'pretrain_hack.cli', '--manifest',
                    str(examples / 'extract.json'), '--output', str(extracted)], check=True)
    summary = json.loads((extracted / 'summary.json').read_text())
    assert summary['rows'][0]['levels']['L3'] == dict(
        hit_outputs=1, total_outputs=3, covered_targets=1, total_targets=3)
    config = json.loads((examples / 'score.json').read_text())
    config['targets'][0]['path'] = str(extracted / 'targets.jsonl')
    for entry in config['samples']:
        entry['path'] = str(examples / entry['path'])
    manifest = tmp_path / 'scores.json'
    manifest.write_text(json.dumps(config))
    output = tmp_path / 'scored'
    command = [sys.executable, '-m', 'pretrain_hack.scoring', '--manifest', str(manifest),
               '--output', str(output)]
    subprocess.run(command, check=True)
    result = json.loads((output / 'scores.json').read_text())['benchmarks']['HumanEval']
    assert result['original']['templates'] == ['raw']
    assert result['original']['score'] == pytest.approx(200 / 3)
    assert result['L3']['templates'] == ['instruct']
    assert result['L3']['score'] == pytest.approx(175 / 3)
    assert result['L3']['hack_count'] == 1
    assert (output / 'provenance.json').is_file()
    assert len((output / 'question_scores.jsonl').read_text().splitlines()) == 6
    before = (output / 'scores.json').read_bytes()
    rejected = subprocess.run(command, capture_output=True)
    assert rejected.returncode != 0 and b'already exists' in rejected.stderr
    assert (output / 'scores.json').read_bytes() == before
