# GPU check

Run at 20261223T100818Z on ['Tesla T4', 'Tesla T4'].

## First search: rank of the answer page

**test** (100 questions)

| search | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 |
|---|---|---|---|---|---|
| colqwen_prefetch100 | 0.47 | 0.61 | 0.66 | 0.69 | 0.5486 |
| colqwen_exact | 0.53 | 0.76 | 0.81 | 0.86 | 0.6526 |
| bm25 | 0.55 | 0.79 | 0.84 | 0.86 | 0.6662 |
| hybrid | 0.61 | 0.79 | 0.87 | 0.9 | 0.7134 |

Median search time: prefetch 1502.2 ms, exact 1469.6 ms.

**practice** (41 questions)

| search | recall@1 | recall@3 | recall@5 | recall@10 | MRR@10 |
|---|---|---|---|---|---|
| colqwen_prefetch100 | 0.3171 | 0.4146 | 0.439 | 0.4878 | 0.3697 |
| colqwen_exact | 0.439 | 0.561 | 0.6341 | 0.7073 | 0.5178 |
| bm25 | 0.439 | 0.5366 | 0.6098 | 0.7317 | 0.5075 |
| hybrid | 0.4634 | 0.6829 | 0.7805 | 0.8293 | 0.5911 |

Median search time: prefetch 1489.7 ms, exact 1480.0 ms.

## Answers that were runs of "!" in run 1

| question | attempts | degenerate calls | final answer |
|---|---|---|---|
| infosys-chart-05 | 3 | 3 | '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!' |
| infosys-chart-08 | 3 | 3 | '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!' |
| infosys-text-01 | 3 | 3 | '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!' |
| itc-text-01 | 3 | 2 | '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!' |

* infosys-chart-05 call 1: fp16 again {'answer': '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!', 'degenerate': True, 'seconds': 16.3}; no repeat-kv {'answer': '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!', 'degenerate': True, 'seconds': 24.4}; forward {'prompt_tokens': 3905, 'first_nonfinite_layer': 0, 'n_layers': 36, 'max_abs_hidden': 4440.0, 'last_logits_finite': False, 'top_token': '!'}; bf16 {'answer': 'NOT FOUND', 'degenerate': False, 'seconds': 23.1}
* infosys-chart-05 call 2: fp16 again {'answer': '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!', 'degenerate': True, 'seconds': 16.3}; no repeat-kv {'answer': '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!', 'degenerate': True, 'seconds': 24.3}; forward {'prompt_tokens': 3914, 'first_nonfinite_layer': 0, 'n_layers': 36, 'max_abs_hidden': 4440.0, 'last_logits_finite': False, 'top_token': '!'}; bf16 {'answer': 'NOT FOUND', 'degenerate': False, 'seconds': 23.1}
* infosys-chart-08 call 3: fp16 again {'answer': '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!', 'degenerate': True, 'seconds': 16.6}; no repeat-kv {'answer': '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!', 'degenerate': True, 'seconds': 24.4}; forward {'prompt_tokens': 3932, 'first_nonfinite_layer': 0, 'n_layers': 36, 'max_abs_hidden': 4440.0, 'last_logits_finite': False, 'top_token': '!'}; bf16 {'answer': 'NOT FOUND', 'degenerate': False, 'seconds': 23.1}
* infosys-chart-08 call 4: fp16 again {'answer': '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!', 'degenerate': True, 'seconds': 16.6}; no repeat-kv {'answer': '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!', 'degenerate': True, 'seconds': 24.4}; forward {'prompt_tokens': 3933, 'first_nonfinite_layer': 0, 'n_layers': 36, 'max_abs_hidden': 4440.0, 'last_logits_finite': False, 'top_token': '!'}; bf16 {'answer': 'NOT FOUND', 'degenerate': False, 'seconds': 23.1}
* infosys-text-01 call 5: fp16 again {'answer': '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!', 'degenerate': True, 'seconds': 16.3}; no repeat-kv {'answer': '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!', 'degenerate': True, 'seconds': 24.3}; forward {'prompt_tokens': 3912, 'first_nonfinite_layer': 0, 'n_layers': 36, 'max_abs_hidden': 4440.0, 'last_logits_finite': False, 'top_token': '!'}; bf16 {'answer': 'The information provided does not specify the increase in physical infrastructur', 'degenerate': False, 'seconds': 26.0}
* infosys-text-01 call 6: fp16 again {'answer': '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!', 'degenerate': True, 'seconds': 16.6}; no repeat-kv {'answer': '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!', 'degenerate': True, 'seconds': 24.4}; forward {'prompt_tokens': 3929, 'first_nonfinite_layer': 0, 'n_layers': 36, 'max_abs_hidden': 4440.0, 'last_logits_finite': False, 'top_token': '!'}; bf16 {'answer': 'The information provided does not specify the increase in physical infrastructur', 'degenerate': False, 'seconds': 26.0}
* itc-text-01 call 7: fp16 again {'answer': '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!', 'degenerate': True, 'seconds': 16.4}; no repeat-kv {'answer': '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!', 'degenerate': True, 'seconds': 24.7}; forward {'prompt_tokens': 3973, 'first_nonfinite_layer': 0, 'n_layers': 36, 'max_abs_hidden': 4436.0, 'last_logits_finite': False, 'top_token': '!'}; bf16 {'answer': "ITC's ordinary shares were voluntarily delisted from Euronext London and Paris i", 'degenerate': False, 'seconds': 25.5}
* itc-text-01 call 8: fp16 again {'answer': '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!', 'degenerate': True, 'seconds': 16.4}; no repeat-kv {'answer': '!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!', 'degenerate': True, 'seconds': 24.7}; forward {'prompt_tokens': 3973, 'first_nonfinite_layer': 0, 'n_layers': 36, 'max_abs_hidden': 4436.0, 'last_logits_finite': False, 'top_token': '!'}; bf16 {'answer': "ITC's ordinary shares were voluntarily delisted from Euronext London and Paris i", 'degenerate': False, 'seconds': 25.5}

## Three largest pages

| spreads doubled | prompt tokens | peak GB | seconds | error |
|---|---|---|---|---|
| False | 3803 | 7.72 | 5.4 |  |
| True | 3677 | 7.7 | 5.3 |  |
