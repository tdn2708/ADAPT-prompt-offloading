"""Per-rule capability check of offloading rule 3, on test and again on three sets that share no row with test.

    python -m experiments.capability_check

For every model, the predictions of the Full runs (results/<model>/full_s*.json) are read. A rule counts the rows that
violate only that rule; its detection rate is the share of them answered infeasible, over all seeds. Rules below 90%
lie outside the capability ceiling. Of these, code precomputes the two that combine many numbers (clearance, battery).
The paper uses the check on test. The same check on near_threshold, unseen and longer_than_train needs no new run:
every Full run already scored them. longer_than_train has only 9 to 15 rows per rule. No model is loaded.
"""

import json
from pathlib import Path

from adapt.problem import RULES

ROOT = Path(__file__).resolve().parent.parent
MODELS = ['qwen2.5-0.5b', 'qwen2.5-1.5b', 'llama-3.2-1b', 'qwen2.5-3b', 'llama-3.2-3b', 'phi-3-mini', 'qwen2.5-7b']
SETS = ['test', 'near_threshold', 'unseen', 'longer_than_train']
COMBINATIONS = ['clearance', 'battery']


def load(name):
    return {r['id']: r for r in map(json.loads, open(ROOT / 'data' / f'{name}.jsonl', encoding='utf-8'))}


def detect(rows, seeds):
    """{rule: (violations detected, violations)} over the rows that violate only that rule; seeds = [{id: answer}]."""
    out = {}
    for rule in RULES:
        ids = [i for i, r in rows.items() if r['A']['violated'] == [rule]]
        out[rule] = (sum(not p[i] for p in seeds for i in ids), len(ids) * len(seeds))
    return out


def below(counts):
    """Rules with less than 90% of the violations detected (whole numbers, so exactly 90% is not below)."""
    return [rule for rule, (found, n) in counts.items() if 10 * found < 9 * n]


def check():
    """{model: {set: (counts, rules below 90%)}}"""
    data, table = {s: load(s) for s in SETS}, {}
    for model in MODELS:
        runs = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((ROOT / 'results' / model).glob('full_s*.json'))]
        table[model] = {}
        for s in SETS:
            counts = detect(data[s], [{i: bool(p) for i, p, _ in d['predictions'][s]} for d in runs])
            table[model][s] = (counts, below(counts))
    return table


def shared_with_test():
    """Rows of each other set whose K (limits and masses) or D also occurs in test."""
    key_k = lambda r: json.dumps([r['K']['limits'], r['K']['masses']], sort_keys=True)
    key_d = lambda r: json.dumps(r['D'], sort_keys=True)
    test = load('test').values()
    ks, ds = {key_k(r) for r in test}, {key_d(r) for r in test}
    return {s: sum(key_k(r) in ks or key_d(r) in ds for r in load(s).values()) for s in SETS[1:]}


def main():
    table = check()
    for s in SETS:
        print(f'\n{s}: violations detected (%), Full, rows that violate only one rule')
        print(f"{'model':14s}" + ''.join(f'{r:>12s}' for r in RULES) + '  below 90%')
        for model in MODELS:
            counts, low = table[model][s]
            print(f'{model:14s}' + ''.join(f'{100 * f / n:12.1f}' for f, n in counts.values()) + '  ' + ', '.join(low))
    same = sum(all(set(b) & set(COMBINATIONS) == set(v['test'][1]) & set(COMBINATIONS) for _, b in v.values())
               for v in table.values())
    print(f'\nSame combinations below 90% on all {len(SETS)} sets: {same}/{len(MODELS)} models')
    print('Rows sharing K or D with test:', ', '.join(f'{s} {n}' for s, n in shared_with_test().items()))


if __name__ == '__main__':
    main()
