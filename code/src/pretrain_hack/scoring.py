"""Zero leaked examples at a fixed denominator, then recompute template maxima."""
import argparse
import collections
import json
import math
from pathlib import Path

from .data import digest, document_key, resolve_path
from .matching import CODE, RULES_VERSION, validate_benchmark

LEVELS = ('L1', 'L2', 'L3')


def load_targets(entries, base):
    targets = collections.defaultdict(lambda: collections.defaultdict(set))
    sources = []
    if not entries:
        raise ValueError('At least one targets file is required, even if it contains no matches')
    for entry in entries:
        path = resolve_path(base, entry['path'])
        with path.open() as handle:
            for line in handle:
                row = json.loads(line)
                benchmark = validate_benchmark(row['benchmark'])
                key = document_key(row['document'])
                if row['document_sha256'] != key:
                    raise ValueError(f'Target document hash mismatch in {path}')
                levels = set(row['levels'])
                if (not levels or not levels <= {'L1', 'L2', 'L3', 'L4'}
                        or any(level in levels and not set(LEVELS[:i]) <= levels
                               for i, level in enumerate(LEVELS))
                        or ('L4' in levels and 'L3' not in levels)):
                    raise ValueError(f'Invalid cumulative target levels in {path}: {levels}')
                targets[benchmark][key].update(levels)
        sources.append(dict(kind='targets', path=str(path), sha256=digest(path)))
    return targets, sources


def summarize(rows):
    denominator = len(rows)
    original = 100 * math.fsum(row['score'] for row in rows) / denominator
    result = dict(n=denominator, original=original)
    for level in LEVELS:
        result[level] = dict(
            hack_count=sum(level in row['hack_levels'] for row in rows),
            score=100 * math.fsum(row['score'] for row in rows
                                  if level not in row['hack_levels']) / denominator,
        )
    return result


def compute(manifest_path):
    config = json.loads(manifest_path.read_text())
    base = manifest_path.parent
    targets, sources = load_targets(config['targets'], base)
    grouped = collections.defaultdict(lambda: collections.defaultdict(dict))
    registered = set()
    if not config['samples']:
        raise ValueError('No scored sample files were supplied')
    for entry in config['samples']:
        benchmark = validate_benchmark(entry['benchmark'])
        variant, subset, metric = (entry[key] for key in ('variant', 'subset', 'metric'))
        # A null filter explicitly selects records without a filter field.
        selected_filter = entry['filter']
        expected = entry['expected_count']
        if isinstance(expected, bool) or not isinstance(expected, int) or expected <= 0:
            raise ValueError('expected_count must be a positive integer')
        path = resolve_path(base, entry['path'])
        source_id = (benchmark, variant, subset, path.resolve())
        if source_id in registered:
            raise ValueError(f'Duplicate scored sample entry: {source_id}')
        registered.add(source_id)
        local = {}
        duplicates = 0
        with path.open() as handle:
            for line in handle:
                row = json.loads(line)
                if row.get('filter') != selected_filter:
                    continue
                value = row[metric]
                if isinstance(value, bool):
                    value = int(value)
                if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f'{metric} must be a finite per-example score in [0, 1]: {path}')
                key = document_key(row['doc'])
                identity = (str(row['doc'].get('task_id', row['doc_id'])) if benchmark in CODE
                            else (subset, str(row['doc_id'])))
                item = dict(benchmark=benchmark, variant=variant, subset=subset,
                            doc_id=row['doc_id'], document_sha256=key, score=value,
                            hack_levels=sorted(targets[benchmark].get(key, set()) & set(LEVELS)),
                            source_file=str(path))
                if identity in local:
                    previous = local[identity]
                    if (previous['document_sha256'], previous['score']) != (key, value):
                        raise ValueError(f'Conflicting duplicate sample {identity} in {path}')
                    duplicates += 1
                    continue
                local[identity] = item
        if len(local) != expected:
            raise ValueError(f'{path}: expected {expected} distinct scored examples, found {len(local)}')
        overlap = grouped[benchmark][variant].keys() & local.keys()
        if overlap:
            raise ValueError(f'Overlapping sample IDs across files for {benchmark}/{variant}: {overlap}')
        grouped[benchmark][variant].update(local)
        sources.append(dict(kind='scores', benchmark=benchmark, variant=variant, subset=subset,
                            path=str(path), sha256=digest(path), metric=metric,
                            filter=selected_filter, expected_count=expected,
                            duplicate_rows_ignored=duplicates))
    benchmarks = {}
    evidence = []
    for benchmark, variants in grouped.items():
        if benchmark not in CODE and len(variants) != 1:
            raise ValueError(f'Choose one standard evaluation variant for {benchmark}')
        universes = [collections.Counter(row['document_sha256'] for row in rows.values())
                     for rows in variants.values()]
        if any(universe != universes[0] for universe in universes[1:]):
            raise ValueError(f'Templates use different document sets for {benchmark}')
        missing = targets[benchmark].keys() - universes[0].keys()
        if missing:
            raise ValueError(f'{benchmark}: {len(missing)} leaked document hashes are absent from scored data; '
                             'check dataset versions and document fields')
        summaries = {variant: summarize(list(rows.values())) for variant, rows in variants.items()}
        result = dict(n=sum(universes[0].values()), variants=summaries)
        for level in ('original', *LEVELS):
            scores = {variant: row['original'] if level == 'original' else row[level]['score']
                      for variant, row in summaries.items()}
            best = max(scores.values())
            result[level] = dict(score=best, templates=[name for name, value in scores.items() if value == best])
            if level != 'original':
                result[level]['hack_count'] = next(iter(summaries.values()))[level]['hack_count']
        benchmarks[benchmark] = result
        for rows in variants.values():
            evidence.extend(rows.values())
    average = {level: math.fsum(row[level]['score'] for row in benchmarks.values()) / len(benchmarks)
               for level in ('original', *LEVELS)}
    average.update(benchmark_count=len(benchmarks), benchmarks=list(benchmarks))
    return dict(schema_version=1, model=config['model'], units='percent',
                rules_version=RULES_VERSION, benchmarks=benchmarks, overall_average=average), sources, evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True,
                        help='One model: targets files and standard-run scored sample files')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    try:
        result, sources, evidence = compute(args.manifest)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'scores.json').write_text(json.dumps(result, indent=2) + '\n')
    with (args.output / 'question_scores.jsonl').open('w') as handle:
        for row in evidence:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    provenance = dict(sources=sources, manifest_sha256=digest(args.manifest),
                      rules_version=RULES_VERSION,
                      code_sha256={path.name: digest(path) for path in Path(__file__).parent.glob('*.py')})
    (args.output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps(dict(output=str(args.output), overall_average=result['overall_average'])))


if __name__ == '__main__':
    main()
