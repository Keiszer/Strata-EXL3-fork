# Decode sweep: spec depth x draft confidence, structured prompts

Guard: a rep is dropped when distinct < 20% or an adjacent 8-token span repeats.

| prompt | spec | conf | reps | dropped | **tok/s (median)** | tokens/round | window | accept% | distinct% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code | 6 | 0.50 | 3 | 0 | **83.0** | 2.45 | 3.07 | 72.7 | 44.1 |
| code | 8 | 0.30 | 3 | 0 | **86.1** | 3.47 | 5.16 | 57.5 | 45.9 |
| code | 8 | 0.50 | 3 | 0 | **87.3** | 2.99 | 4.03 | 64.7 | 43.4 |
| code | 8 | 0.70 | 3 | 0 | **99.3** | 3.21 | 3.65 | 83.1 | 38.7 |
| prose | 6 | 0.50 | 3 | 2 | **50.8** | 1.19 | 1.66 | 28.8 | 20.9 |
| prose | 8 | 0.30 | 3 | 0 | **75.4** | 2.62 | 4.35 | 49.1 | 43.9 |
| prose | 8 | 0.50 | 3 | 0 | **79.7** | 2.39 | 3.10 | 63.2 | 44.3 |
| prose | 8 | 0.70 | 3 | 2 | **75.4** | 2.04 | 2.41 | 74.2 | 44.1 |
| report | 6 | 0.50 | 3 | 2 | **85.9** | 2.61 | 3.25 | 71.4 | 44.5 |
| report | 8 | 0.30 | 3 | 0 | **83.0** | 2.96 | 4.53 | 53.6 | 46.5 |
| report | 8 | 0.50 | 3 | 1 | **78.2** | 2.34 | 3.10 | 63.4 | 49.7 |
| report | 8 | 0.70 | 3 | 2 | **77.3** | 2.12 | 2.33 | 84.5 | 47.5 |

## Best cell per prompt (healthy reps only)

| prompt | spec | conf | tok/s |
| --- | ---: | ---: | ---: |
| code | 8 | 0.70 | 99.3 |
| prose | 8 | 0.50 | 79.7 |
| report | 6 | 0.50 | 85.9 |

9 of 36 reps dropped by the guard.
