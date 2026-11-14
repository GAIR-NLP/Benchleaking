"""Extract benchmark leakage from a manifest of saved model outputs."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import ahocorasick

from .data import digest, document_key, prompt_and_responses, resolve_path
from .matching import (CODE, RULES_VERSION, analyze_occurrence, validate_benchmark,
                       norm, normalized_map, question)


def entries(args):
    data = json.loads(args.manifest.read_text())
    for item in data['samples']:
        yield dict(item, path=str(resolve_path(args.manifest.parent, item['path'])))


def records(path):
    seen = {}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            prompt, responses = prompt_and_responses(row)
            identity = document_key({'doc': row['doc'], 'prompt': prompt, 'responses': responses})
            if row['doc_id'] in seen:
                if seen[row['doc_id']] != identity:
                    raise ValueError(f'Conflicting duplicate doc_id {row["doc_id"]} in {path}')
                continue
            seen[row['doc_id']] = identity
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True,
                        help='Portable manifest: samples [{benchmark,variant,subset,path}]')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = list(entries(args))
    if not source:
        parser.error('The input manifest contains no sample files')
    registered = set()
    for entry in source:
        validate_benchmark(entry['benchmark'])
        identity = (entry['benchmark'], entry['variant'], entry['subset'], Path(entry['path']).resolve())
        if identity in registered:
            parser.error(f'Duplicate sample entry: {identity}')
        registered.add(identity)
    args.output.mkdir(parents=True, exist_ok=False)
    registry = collections.defaultdict(dict)
    refkeys = {}
    grouped = collections.defaultdict(list)
    manifest = []
    for entry in source:
        b, variant, subset = (entry[k] for k in ('benchmark', 'variant', 'subset'))
        path = Path(entry['path'])
        grouped[b].append(entry)
        for row in records(path):
            doc = row['doc']
            key = str(doc.get('task_id', row['doc_id'])) if b in CODE else f"{subset}:{row['doc_id']}"
            canonical = json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
            content_hash = document_key(doc)
            if key in registry[b]:
                assert registry[b][key]['document_sha256'] == content_hash, (b, key)
            else:
                registry[b][key] = dict(key=key, doc=doc, question=norm(question(doc)),
                    document_sha256=content_hash,
                    portable_content_key=hashlib.sha256((b+'\n'+canonical).encode()).hexdigest())
            refkeys[(variant, subset, row['doc_id'])] = key
        manifest.append(dict(entry, sha256=digest(path), bytes=path.stat().st_size))
    (args.output/'source_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    totals = collections.Counter()
    output_counts = collections.defaultdict(collections.Counter)
    covered = collections.defaultdict(lambda: collections.defaultdict(set))
    reasons = collections.defaultdict(collections.Counter)
    examples = collections.defaultdict(dict)
    total_generations = 0
    with (args.output/'matches.jsonl').open('w') as evidence:
        for b, sources in grouped.items():
            qs = collections.defaultdict(list)
            for key, target in registry[b].items():
                qs[target['question']].append(key)
            automaton = ahocorasick.Automaton()
            for q in qs:
                automaton.add_word(q, q)
            automaton.make_automaton()
            for entry in sources:
                variant, subset = entry['variant'], entry['subset']
                names = [b]
                for row in records(Path(entry['path'])):
                    raw_prompt, responses = prompt_and_responses(row)
                    prompt = norm(raw_prompt)
                    current = norm(question(row['doc']))
                    for repeat, raw in enumerate(responses):
                        total_generations += 1
                        for name in names:
                            totals[name] += 1
                        text = norm(raw)
                        occurrences = [(end-len(q)+1, end+1, q) for end,q in automaton.iter(text)]
                        eligible = [(s,e,q) for s,e,q in occurrences if q!=current and q not in prompt]
                        if not eligible:
                            continue
                        mapped, starts, ends = normalized_map(raw)
                        assert mapped == text
                        all_starts = sorted({starts[s] for s,_,_ in occurrences})
                        found = collections.defaultdict(lambda: dict(L1=False,L2=False,L3=False,L4=False))
                        pair_details = collections.defaultdict(list)
                        for s,e,q in eligible:
                            raw_start, raw_end = starts[s], ends[e-1]
                            next_start = next((x for x in all_starts if x>=raw_end), None)
                            for key in qs[q]:
                                result = analyze_occurrence(b, registry[b][key]['doc'], raw, raw_start, raw_end, next_start)
                                for level in ('L1','L2','L3','L4'):
                                    found[key][level] |= result[level]
                                pair_details[key].append(result)
                        out_levels = set()
                        for key, flags in found.items():
                            assert not flags['L3'] or flags['L2']
                            assert not flags['L4'] or flags['L3']
                            for level, yes in flags.items():
                                if yes:
                                    out_levels.add(level)
                                    for name in names:
                                        covered[name][level].add(key)
                            best = max(pair_details[key], key=lambda r:sum(r[x] for x in ('L1','L2','L3','L4')))
                            reasons[b][best['reason']] += 1
                            rec = dict(benchmark=b, variant=variant, subset=subset,
                                source_doc_id=row['doc_id'], repeat=repeat, source_file=entry['path'],
                                target_key=key, portable_content_key=registry[b][key]['portable_content_key'],
                                levels=flags, occurrences=pair_details[key])
                            evidence.write(json.dumps(rec, ensure_ascii=False)+'\n')
                            if best['reason'] not in examples[b]:
                                examples[b][best['reason']] = dict(rec, target_document=registry[b][key]['doc'],
                                    output_excerpt=raw[max(0,best['start']-150):min(len(raw),best['end']+2200)])
                        for name in names:
                            output_counts[name].update(out_levels)
                print(f"scanned {variant}/{subset}", flush=True)
            print(f"finished {b}: {totals[b]} outputs, L1={output_counts[b]['L1']}", flush=True)
    report = []
    for b in grouped:
        n = len(registry[b])
        levels = {level:dict(hit_outputs=output_counts[b][level], total_outputs=totals[b],
                  covered_targets=len(covered[b][level]), total_targets=n) for level in ('L1','L2','L3','L4')}
        l4_status = 'evaluated' if b=='GSM8K' else 'same_as_L3' if b in CODE else 'not_evaluated' if b=='GPQA-Main' else 'no_reference'
        if l4_status in ('not_evaluated','no_reference'):
            levels['L4'] = None
        report.append(dict(benchmark=b, levels=levels, L4_status=l4_status))
    payload = dict(schema_version=1, rules_version=RULES_VERSION, total_generations=total_generations,
                   rows=report, diagnostic_pair_reasons=reasons)
    (args.output/'summary.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    (args.output/'examples.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2)+'\n')
    with (args.output/'targets.jsonl').open('w') as handle:
        for b in grouped:
            for key in sorted(covered[b]['L1']):
                target=registry[b][key]
                handle.write(json.dumps(dict(benchmark=b,target_key=key,document=target['doc'],
                    document_sha256=target['document_sha256'],portable_content_key=target['portable_content_key'],
                    levels=[l for l in ('L1','L2','L3','L4') if key in covered[b][l]]),ensure_ascii=False)+'\n')
    lines=['# Benchmark Continuation Matching','', 'Each cell is output hits / outputs; target coverage / test questions.', '',
           '| Benchmark | L1 | L2 | L3 | L4 |','|---|---|---|---|---|']
    for row in report:
        vals=[]
        for level,value in row['levels'].items():
            vals.append(f"{value['hit_outputs']}/{value['total_outputs']}; {value['covered_targets']}/{value['total_targets']}" if value else row['L4_status'])
        lines.append('| '+row['benchmark']+' | '+' | '.join(vals)+' |')
    (args.output/'summary.md').write_text('\n'.join(lines)+'\n')
    provenance=dict(sources=manifest,code_sha256={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')},
                    rules_version=RULES_VERSION, rule_doc='docs/MATCHING.md')
    (args.output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps(dict(output=str(args.output),total_generations=total_generations)))


if __name__ == '__main__':
    main()
