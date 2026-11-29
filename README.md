# iADAPT 1.0: Information-Aware Prompt Offloading

Code, data and run files for the paper *iADAPT 1.0: Information-Aware Prompt Offloading for Small Language Models in
Robotic Decision-Making* (under review).

A small language model (SLM) on a robot decides whether a pick-and-place request can be carried out. The iADAPT 1.0
architecture splits the information of one decision by its source and by how often it changes: the **user goal** (G),
the **prior world knowledge** (K), the **dynamic environmental data** from the sensors (D) and the **action** (A). The
prompt offloading framework follows from that split, with three offloading rules:

1. drop the fixed part: the role sentence, the question, the measurement descriptions and the rule sentences of K are
   removed from the prompt, and the model learns their meaning during fine-tuning (LoRA);
2. keep every changing part: the request G and every number of K and D stay, each with only its field name;
3. hand to code the combinations beyond the model's capability: a per-rule capability check finds the rules a model
   handles (at least 90% of the violations detected); a combination outside that ceiling (the narrowest clearance along
   a route, the battery a route needs) is precomputed by code as one number, and the model still compares it with the
   limit.

The check uses the Full runs and, for each rule, the test samples that violate only that rule. Repeating it on the
near-threshold, unseen and longer than train sets, which share no sample with test, gives the same choice for every
model (`python -m experiments.capability_check`). No test sample is used for training or checkpoint selection.

The proposed system is **Offloaded + code**: the offloaded prompt plus the 2 precomputed values.

## Layout

```
adapt/                     the problem and the data
  problem.py              six feasibility rules, the text of K, the answer A
  generate.py             data generator                       python -m adapt.generate
  verify.py               the single validity check of a row
  prompts.py              prompt levels (full, offloaded, + code) and the progressive schedule
  cot.py                  step-by-step rationales (the "Step by step" configuration)
  kaggle.py               two-GPU lanes used to run the experiments on Kaggle
experiments/
  run.py                  fine-tune (LoRA) and score one configuration
  run_cot.py              the same for step-by-step answers
  run_extract.py          the "Object naming" baseline (the model names the object, code checks the rules)
  capability_check.py     the per-rule capability check on test and on 3 other sets (printed)
  bench_latency.py        decision time and prompt length on every test row -> results/latency/
  audit.py, audit_x4.py   independent audit of the data             -> data/AUDIT*.md
  report.py               data statistics, reference points without a language model -> data/REPORT.md
  prompt_tokens.py        tokens per prompt level                    -> data/PROMPTS.md
  export_dashboard.py     tables from the run files                  -> results/dashboard/*.json
  paper_numbers.py        every number of the paper                  -> outputs/numbers.tex
  fig_forest_wide.py      Figure 4 of the paper (accuracy against Full, 95% CI) -> outputs/fig_forest_wide.pdf
  fig_map_wide.py         Figure 5 of the paper (violation detection per rule)  -> outputs/fig_map_wide.pdf
  fig_forest.py, fig_forest_col.py, fig_map.py   earlier layouts of Figures 4 and 5 (same values)
tools/
  make_lingua.py          LLMLingua-2 compression of the train, val and test prompts -> data/llmlingua2.jsonl
  make_paraphrase.py      the free-form requests                      -> data/free_form.jsonl
  rename_to_paper_names.py  the renaming of the run files (see the last section)
tests/                    python -m pytest -q
data/                     the dataset (see data/README.md)
results/                  one JSON per run: configuration, curves, scores and every prediction
  latency/gpu, latency/cpu  decision time per model, with the session log and the machine description
```

## Configuration names

Run files are `results/<model>/<configuration>_s<seed>.json`. The configuration names in the files were fixed before the
paper adopted the word "offloading", so the offloaded prompt is still called `compressed` there:

| Paper | Run files and `--level` |
|---|---|
| Full | `full` |
| Offloaded | `compressed` |
| Progressive | `progressive` |
| Progressive over 4 levels | `progressive_4_levels` |
| Offloaded + code (proposed) | `compressed_code` |
| Full + code | `full_code` |
| Full retrained (Full on Phi-3-mini, trained again with the seeds of Offloaded + code) | `full_rerun` |
| Step by step | `step_by_step` |
| LLMLingua-2 | `llmlingua2` |
| Zero-shot | `zero_shot` |
| Object naming | `object_naming` |

"Compression" in the paper means token-level compression (LLMLingua-2).

## Reproduce

```
pip install -r requirements.txt
python -m pytest -q                                  # the problem, the generator, the prompts
python -m adapt.generate                              # rebuilds data/*.jsonl, identical to the files here
python -m experiments.audit
python -m experiments.report
python -m experiments.prompt_tokens                  # needs the Qwen2.5 and Phi-3 tokenizers
python -m experiments.export_dashboard
python -m experiments.paper_numbers                  # every number of the paper from results/ and data/
python -m experiments.capability_check                # the per-rule capability check on 4 sets
python experiments/fig_forest_wide.py                # Figure 4; uses the font Linux Libertine O if installed
python experiments/fig_map_wide.py                    # Figure 5; uses the font Linux Libertine O if installed
```

One run (GPU), for example Phi-3-mini, Offloaded + code, seed 5, with the options of
`results/phi-3-mini/compressed_code_s5.json`:

```
python -m experiments.run --name compressed_code_s5 --model unsloth/Phi-3-mini-4k-instruct --level compressed_code \
    --steps 1200 \
    --batch 8 --micro-batch 4 --eval-batch 8 --lora-targets all-linear --seed 5 \
    --sets test,near_threshold,d_pairs,k_pairs,g_pairs,unseen,longer_than_train,free_form --out results/my_runs
```

`python -m experiments.run --help` lists every option; the exact options of every reported run are stored in its JSON
file in `results/`. The runs used Kaggle sessions with two NVIDIA T4 GPUs (PyTorch 2.11.0); Llama-3.2 needs a Hugging
Face account that accepted its license.

## Decision time

Decision time runs from receiving G, K and D to the 1-token answer: code computation, prompt assembly, tokenization,
transfer to the device, 1 forward pass and the readout of the answer. `experiments/bench_latency.py` times every stage
separately on all 960 test rows and stores every timed call:

- GPU (`results/latency/gpu/`): NVIDIA T4, fp16, batch 1, 3 repeats, levels `full`, `compressed`, `compressed_code`,
  `full_code`; 7 models, Qwen2.5-7B with 4-bit weights.
- CPU (`results/latency/cpu/`): Kaggle CPU session, Intel Xeon 2.20GHz, 2 threads, float32, 1 repeat, levels `full` and
  `compressed`; 4 models. Phi-3-mini ran in 2 sessions (2 logs).

```
python -m experiments.bench_latency --name qwen2.5-0.5b --model Qwen/Qwen2.5-0.5B-Instruct --out results/latency/gpu
python -m experiments.bench_latency --name qwen2.5-7b --model Qwen/Qwen2.5-7B-Instruct --load-4bit --lora-unmerged \
    --out results/latency/gpu
python -m experiments.bench_latency --name qwen2.5-0.5b --model Qwen/Qwen2.5-0.5B-Instruct --repeats 1 --warmup 3 \
    --levels full,compressed --token-levels full,compressed --out results/latency/cpu
```

## Runs not reported in the paper

Every run we made is kept. The runs the paper reports are in `results/<model>/` and `results/latency/`; the variants we
tried and do not report are in `results/exploratory/`, plus one earlier timing folder:

- `exploratory/qwen2.5-1.5b/compressed_mass_sentences_*`, `progressive_mass_sentences_*`,
  `compressed_payload_rule_mass_sentences_*`: offloaded prompts that keep the mass sentence, or the mass sentence and the
  payload rule sentence (the paper reports only the one that keeps the payload rule sentence,
  `qwen2.5-1.5b/compressed_payload_rule_*`).
- `exploratory/phi-3-mini/full_2400_steps_s3407.json`, `progressive_4_levels_2400_steps_s3407.json`: Phi-3-mini trained
  for 2,400 steps on the same data.
- `exploratory/qwen2.5-3b/`: Qwen2.5-3B trained for 1,200 steps (the paper uses 2,400 steps), and Offloaded with
  gradient clipping (`compressed_grad_clip_*`).
- `exploratory/*/step_by_step_compressed_*`, `*_longer_eval_*`: Step by step on the offloaded prompt, and a rerun with
  a longer answer limit to score the longer-than-train set.
- `exploratory/qwen2.5-7b/zero_shot.json`: Qwen2.5-7B zero-shot with a one-token answer; the paper reports its
  step-by-step answer.
- `exploratory/latency_cpu_amd/`: the CPU timing of Qwen2.5-0.5B in a session that ran on an AMD EPYC CPU instead of
  the Intel CPU of the other CPU sessions, so it is not comparable and was run again.
- `cpu_latency/` and `exploratory/cpu_latency_team/`: an earlier, smaller CPU timing (Kaggle CPU and the authors'
  machine), replaced in the paper by `latency/`.

## Names used while the experiments ran

The runs were made with short working codes and renamed once, after the last training run, by
`tools/rename_to_paper_names.py`. Only names changed: every number, prediction and generation in the run files is as the
run wrote it, and the field `out` of each run file still holds the folder of the Kaggle session that made it. The full
mapping is in that script; the main names:

| Paper | Run files | Working code |
|---|---|---|
| Full | `full` | `P1` |
| Offloaded | `compressed` | `P2` |
| Progressive | `progressive` | `P3lin` |
| Progressive over 4 levels | `progressive_4_levels` | `P3` |
| Offloaded + code (proposed) | `compressed_code` | `P2d` |
| Full + code | `full_code` | `P1d` |
| Full retrained | `full_rerun` | `P1` in `phi3_r4_s*/` |
| Step by step | `step_by_step` | `C1` |
| LLMLingua-2 | `llmlingua2` | `P2lingua` |
| Zero-shot | `zero_shot` | `ZS` |
| Object naming | `object_naming` | `EX` |
| Prompt levels (the offloading steps) | `full`, `no_role_question`, `no_field_descriptions`, `compressed`, `compressed_code`, `full_code`, `llmlingua2` | `L0`, `L1`, `L2`, `L3`, `L3d`, `L0d`, `L0lingua` |
| Test sets | `near_threshold`, `d_pairs`, `k_pairs`, `g_pairs`, `unseen`, `longer_than_train`, `free_form` | `e1_near`, `e2_dpair`, `e3_kpair`, `e4_gpair`, `e5_heldout`, `e6_longer`, `e7_paraphrase` |
| Model folders | `qwen2.5-0.5b`, `qwen2.5-1.5b`, `qwen2.5-3b`, `qwen2.5-7b`, `llama-3.2-1b`, `llama-3.2-3b`, `phi-3-mini` | `q05`, `q15`, `q3b`, `q7b`, `l1b`, `l3b`, `phi3` |

## License

MIT, see `LICENSE`.
