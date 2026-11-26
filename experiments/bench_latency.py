"""Decision time and prompt length, measured in detail (protocol fixed before the run).

    python -m experiments.bench_latency --name qwen2.5-0.5b --model Qwen/Qwen2.5-0.5B-Instruct --out results/latency
    python -m experiments.bench_latency --name qwen2.5-7b --model Qwen/Qwen2.5-7B-Instruct --load-4bit --lora-unmerged ...
    python -m experiments.bench_latency ... --n 100 --repeats 1 --levels full,compressed          # CPU session

1. Tokens: the prompt length of every row of every split at every level (no model needed, only the tokenizer).
2. Time: every test row (or --n rows spread evenly) at every level, --repeats times, batch 1, the levels of one row in a
   random order (seeded), after --warmup rows at every level. One decision is split into the stages it runs on the robot:
       precompute  code computes clearance_min and battery_needed from D and K (code levels only; 0 elsewhere)
       assemble    the prompt text is built from G, K, D (and the computed values) with the chat template
       tokenize    text -> token ids (CPU)
       transfer    token ids -> device (GPU only; synchronised)
       forward     1 forward pass over the prompt, logits of the last position only (CUDA events on a GPU)
       readout     the 2 answer logits -> CPU, True if the logit of ' True' exceeds that of ' False'
   e2e is the wall-clock time from the start of precompute to the answer on the CPU (perf_counter, synchronised).
   There is no decoding step: the answer is the 1 token after 'Feasible:'.
3. Peak GPU memory of one decision per level, on the longest test prompt of that level.

Weights: the base instruct weights. A fine-tuned model of this study has the same shapes once LoRA is merged into W, so
its decision time is the same. The 7B reference keeps its adapter separate (4-bit base, adapter not merged); with
--lora-unmerged an untrained LoRA of the same rank and targets is attached, so the timed computation matches it.
Writes <out>/<name>.json with every timed call; nothing is averaged away.
"""

import argparse
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from adapt.problem import need  # noqa: E402
from adapt.prompts import CHOICES, PREFIX, TEMPLATE_KW, Prompter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ['train', 'val', 'test', 'near_threshold', 'd_pairs', 'k_pairs', 'g_pairs', 'unseen', 'longer_than_train',
          'free_form']
ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True)
ap.add_argument('--model', required=True)
ap.add_argument('--out', default=str(ROOT / 'results' / 'latency'))
ap.add_argument('--data', default=str(ROOT / 'data'))
ap.add_argument('--levels', default='full,compressed,compressed_code,full_code')
ap.add_argument('--token-levels', default='full,compressed,compressed_code,full_code',
                help='levels counted on every split (llmlingua2 is added for the rows it exists for)')
ap.add_argument('--n', type=int, default=0, help='test rows timed, spread evenly (0: all)')
ap.add_argument('--repeats', type=int, default=3)
ap.add_argument('--warmup', type=int, default=10)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--load-4bit', action='store_true')
ap.add_argument('--lora-unmerged', action='store_true', help='attach an untrained LoRA r16 (not merged), as the 7B runs')
ap.add_argument('--lora-targets', default='q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj')
ap.add_argument('--tokens-only', action='store_true')
a = ap.parse_args()
OUT = Path(a.out) / f'{a.name}.json'
if OUT.exists():
    print(f'{OUT} exists, skipped')
    raise SystemExit(0)
OUT.parent.mkdir(parents=True, exist_ok=True)

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
AMP = torch.bfloat16 if DEV == 'cuda' and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
tok = AutoTokenizer.from_pretrained(a.model)
P = Prompter(tok)


def load(name):
    p = Path(a.data) / f'{name}.jsonl'
    return [json.loads(l) for l in open(p, encoding='utf-8')] if p.exists() else None


def n_tok(text):
    return len(tok(text, add_special_tokens=False)['input_ids'])


def stats(x):
    x = np.asarray(x, dtype=float)
    return {'n': int(x.size), 'mean': float(x.mean()), 'sd': float(x.std(ddof=1)) if x.size > 1 else 0.0,
            'min': float(x.min()), 'p50': float(np.median(x)), 'p90': float(np.percentile(x, 90)),
            'p99': float(np.percentile(x, 99)), 'max': float(x.max())}


# ---- 1. tokens on every split -------------------------------------------------------------------------------------------
t0 = time.time()
lingua_ids = {json.loads(l)['id'] for l in open(Path(a.data) / 'llmlingua2.jsonl', encoding='utf-8')} \
    if (Path(a.data) / 'llmlingua2.jsonl').exists() else set()
tokens, test_tokens = {}, {}
for split in SPLITS:
    rows = load(split)
    if rows is None:
        continue
    tokens[split] = {}
    for lv in a.token_levels.split(','):
        counts = [n_tok(P.text(r, lv)) for r in rows]
        tokens[split][lv] = stats(counts)
        if split == 'test':
            test_tokens[lv] = counts
    have = [r for r in rows if r['id'] in lingua_ids]
    if have:
        counts = [n_tok(P.text(r, 'llmlingua2')) for r in have]
        tokens[split]['llmlingua2'] = stats(counts)
        if split == 'test':
            test_tokens['llmlingua2'] = counts
print(f'[tokens] {sum(len(v) for v in tokens.values())} (split, level) cells in {time.time() - t0:.0f} s', flush=True)
for lv, s in tokens['test'].items():
    print(f"[tokens] test {lv}: mean {s['mean']:.1f} sd {s['sd']:.1f} min {s['min']:.0f} max {s['max']:.0f}", flush=True)

log = {'name': a.name, 'model': a.model, 'args': vars(a), 'device': DEV, 'torch': torch.__version__,
       'transformers': transformers.__version__, 'python': platform.python_version(), 'os': platform.platform(),
       'tokens': tokens, 'test_tokens_per_row': test_tokens}
if a.tokens_only:
    json.dump(log, open(OUT, 'w'), indent=1)
    print('saved', OUT)
    raise SystemExit(0)

# ---- model --------------------------------------------------------------------------------------------------------------
if a.load_4bit:
    from transformers import BitsAndBytesConfig
    model = AutoModelForCausalLM.from_pretrained(a.model, device_map={'': 0}, quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=AMP, bnb_4bit_use_double_quant=True))
else:
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=AMP if DEV == 'cuda' else torch.float32).to(DEV)
if a.lora_unmerged:
    from peft import LoraConfig, get_peft_model
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=16, lora_dropout=0.0, task_type='CAUSAL_LM',
                                             target_modules=a.lora_targets.split(',')))
model.eval()
log |= {'amp': str(AMP) if DEV == 'cuda' else 'float32', 'attn_implementation': getattr(model.config, '_attn_implementation', None),
        'threads': torch.get_num_threads(), 'cpu_count': os.cpu_count()}
if DEV == 'cuda':
    log |= {'gpu': torch.cuda.get_device_name(0), 'cuda': torch.version.cuda,
            'model_mem_gb': torch.cuda.memory_allocated() / 2**30}


def answer_ids():
    chat = tok.apply_chat_template([{'role': 'user', 'content': 'Q'}], tokenize=False, add_generation_prompt=True,
                                   **TEMPLATE_KW)
    base = tok(chat + PREFIX, add_special_tokens=False)['input_ids']
    return {y: tok(chat + PREFIX + w, add_special_tokens=False)['input_ids'][len(base)] for y, w in CHOICES.items()}


ID = answer_ids()
ID_T, ID_F = ID[True], ID[False]
CODE_LEVELS = ('compressed_code', 'full_code')


def sync():
    if DEV == 'cuda':
        torch.cuda.synchronize()


def decide(row, lv):
    """One decision from the raw row; returns (answer, n_tokens, stage times in ms)."""
    sync()
    s0 = time.perf_counter()
    if lv in CODE_LEVELS:                                  # the computed values, as the robot's code would produce them
        _ = (min(row['D']['clearance']), round(need(row['K'], row['D']), 2))
    s1 = time.perf_counter()
    text = P.text(row, lv)                                 # prompts.py recomputes the same 2 values inside the text
    s2 = time.perf_counter()
    ids = tok(text, add_special_tokens=False, return_tensors='pt')
    s3 = time.perf_counter()
    ids = {k: v.to(DEV) for k, v in ids.items()}
    sync()
    s4 = time.perf_counter()
    with torch.no_grad(), torch.autocast(DEV, dtype=AMP, enabled=DEV == 'cuda'):
        if DEV == 'cuda':
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            lg = model(**ids, logits_to_keep=1).logits[0, -1]
            e1.record()
        else:
            lg = model(**ids, logits_to_keep=1).logits[0, -1]
    sync()
    s5 = time.perf_counter()
    ans = bool(lg[ID_T].float().item() > lg[ID_F].float().item())
    s6 = time.perf_counter()
    fwd = e0.elapsed_time(e1) if DEV == 'cuda' else 1000 * (s5 - s4)
    ms = lambda x, y: 1000 * (y - x)
    return ans, ids['input_ids'].shape[1], {'precompute': ms(s0, s1), 'assemble': ms(s1, s2), 'tokenize': ms(s2, s3),
                                             'transfer': ms(s3, s4), 'forward': fwd, 'forward_wall': ms(s4, s5),
                                             'readout': ms(s5, s6), 'e2e': ms(s0, s6)}


# ---- 2. time ------------------------------------------------------------------------------------------------------------
levels = a.levels.split(',')
test = load('test')
rows = test if not a.n else test[::max(1, len(test) // a.n)][:a.n]
rng = random.Random(a.seed)
for r in test[:a.warmup]:
    for lv in levels:
        decide(r, lv)
calls = {lv: {k: [] for k in ('row', 'repeat', 'tokens', 'answer', 'precompute', 'assemble', 'tokenize', 'transfer',
                              'forward', 'forward_wall', 'readout', 'e2e')} for lv in levels}
# a run stopped by the time limit leaves <name>.partial.json (saved every 50 rows); the next run times only the rest.
# The level order of the rows already timed is drawn again from the same seed, so the resumed order is the same.
PARTIAL = Path(a.out) / f'{a.name}.partial.json'
done = set()
if PARTIAL.exists():
    calls = json.load(open(PARTIAL))['time']
    done = set(zip(calls[levels[0]]['repeat'], calls[levels[0]]['row']))
    print(f'[time] resuming: {len(done)} (repeat, row) already timed', flush=True)
log['resumed_from'] = len(done)
t0 = time.time()
for rep in range(a.repeats):
    for i, r in enumerate(rows):
        order = rng.sample(levels, len(levels))            # random order: clock or heat drift hits every level alike
        if (rep, r['id']) in done:
            continue
        for lv in order:
            ans, n, t = decide(r, lv)
            c = calls[lv]
            c['row'].append(r['id']); c['repeat'].append(rep); c['tokens'].append(n); c['answer'].append(ans)
            for k, v in t.items():
                c[k].append(v)
        if i % 50 == 0:
            tmp = PARTIAL.with_suffix('.tmp')               # write then rename: a kill mid-write leaves the old file
            with open(tmp, 'w') as f:
                json.dump({'time': calls}, f)
            os.replace(tmp, PARTIAL)
        if i % 100 == 0:
            print(f'[time] repeat {rep + 1}/{a.repeats} row {i}/{len(rows)} {time.time() - t0:.0f} s', flush=True)
log['time'] = calls
log['time_summary'] = {lv: {k: stats(calls[lv][k]) for k in ('tokens', 'precompute', 'assemble', 'tokenize', 'transfer',
                                                               'forward', 'readout', 'e2e')} for lv in levels}
log['time_seconds'] = time.time() - t0
for lv in levels:
    s = log['time_summary'][lv]
    print(f"[time] {lv}: tokens {s['tokens']['mean']:.0f}, forward {s['forward']['mean']:.1f} ± {s['forward']['sd']:.1f} ms, "
          f"e2e {s['e2e']['mean']:.1f} (p50 {s['e2e']['p50']:.1f}, p99 {s['e2e']['p99']:.1f}) ms", flush=True)

# ---- 3. peak memory per level (longest test prompt of the level) ---------------------------------------------------------
if DEV == 'cuda':
    log['peak_mem_gb'] = {}
    for lv in levels:
        longest = max(test, key=lambda r: n_tok(P.text(r, lv)))
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        decide(longest, lv)
        log['peak_mem_gb'][lv] = {'tokens': n_tok(P.text(longest, lv)), 'gb': torch.cuda.max_memory_allocated() / 2**30}
    print('[mem]', log['peak_mem_gb'], flush=True)
json.dump(log, open(OUT, 'w'))
if PARTIAL.exists():
    PARTIAL.unlink()                                     # the full file holds every call of the partial one
print('saved', OUT)
