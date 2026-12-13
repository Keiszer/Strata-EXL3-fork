# Decode sweep: spec depth x draft confidence, structured prompts

Guard: a rep is dropped when distinct < 20% or an adjacent 8-token span repeats.

| prompt | spec | conf | reps | dropped | **tok/s (median)** | tokens/round | window | accept% | distinct% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code | 8 | 0.50 | 3 | 1 | **104.2** | 3.77 | 4.64 | 76.0 | 38.6 |
| prose | 8 | 0.50 | 3 | 0 | **77.5** | 2.30 | 3.12 | 61.3 | 43.9 |
| report | 8 | 0.50 | 3 | 0 | **78.5** | 2.52 | 3.53 | 60.6 | 47.5 |

## Best cell per prompt (healthy reps only)

| prompt | spec | conf | tok/s |
| --- | ---: | ---: | ---: |
| code | 8 | 0.50 | 104.2 |
| prose | 8 | 0.50 | 77.5 |
| report | 8 | 0.50 | 78.5 |

1 of 9 reps dropped by the guard.
