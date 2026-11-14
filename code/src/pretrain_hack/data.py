"""Record identity and manifest paths shared by extraction and scoring."""
import hashlib
import json
from pathlib import Path


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def document_key(document):
    canonical = json.dumps(document, ensure_ascii=False, sort_keys=True,
                           separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def resolve_path(base, value):
    path = Path(value)
    return path if path.is_absolute() else base / path


def prompt_and_responses(row):
    if 'prompt' in row:
        prompt, responses = row['prompt'], row['responses']
    else:
        prompt = row['arguments']['gen_args_0']['arg_0']
        responses = row['resps'][0]
    if not isinstance(prompt, str):
        raise ValueError('The complete input prompt must be a string')
    if not isinstance(responses, list) or not responses or not all(isinstance(x, str) for x in responses):
        raise ValueError('Responses must be a nonempty list of strings')
    return prompt, responses
