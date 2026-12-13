# Decode sweep: spec depth x draft confidence, structured prompts

Guard: a rep is dropped when distinct < 20% or an adjacent 8-token span repeats.

| prompt | spec | conf | reps | dropped | **tok/s (median)** | tokens/round | window | accept% | distinct% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code | 8 | 0.50 | 3 | 0 | **86.3** | 3.06 | 3.97 | 63.9 | 47.1 |
| prose | 8 | 0.50 | 3 | 0 | **65.2** | 1.68 | 2.25 | 57.2 | 54.3 |
| report | 8 | 0.50 | 3 | 0 | **76.0** | 2.23 | 3.24 | 61.5 | 50.4 |

## Best cell per prompt (healthy reps only)

| prompt | spec | conf | tok/s |
| --- | ---: | ---: | ---: |
| code | 8 | 0.50 | 86.3 |
| prose | 8 | 0.50 | 65.2 |
| report | 8 | 0.50 | 76.0 |

0 of 9 reps dropped by the guard.
