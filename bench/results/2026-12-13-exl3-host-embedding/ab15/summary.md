# ab15 summary: STRATA_EXL3_EMB host vs vram, 15 prompts x 2 arms x 3 rep(s) (CLI runner)

Rows: 90 total, 90 exit=0, 0 failed. arm_confirmed=1 on 90/90 rows. timing_source counts: cli_stats=90. profile_source counts: none=90.
Per-prompt arm values are medians across reps (max rep in these rows: 3); across prompts, medians are over the per-prompt deltas of medians.
Paired deltas match host and vram rows on the rep column, host - vram.

## Per-prompt decode (arm medians across reps; delta of medians, host - vram)

| prompt | domain | decode vram med | decode host med | delta of medians | paired deltas by rep | paired min | paired max | vram spread | host spread | slots vram med | slots host med |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prose1 | prose | 66.26 | 66.98 | 0.72 | -2.33, -3.11, 4.78 | -3.11 | 4.78 | 4.65 | 7.93 | 113 | 130 |
| prose2 | prose | 63.97 | 66.29 | 2.32 | 2.32, 8.89, -5.18 | -5.18 | 8.89 | 6.19 | 7.88 | 113 | 130 |
| prose3 | prose | 56.23 | 58.40 | 2.17 | -4.11, 2.79, 3.54 | -4.11 | 3.54 | 5.13 | 3.14 | 113 | 130 |
| math1 | math | 95.81 | 85.43 | -10.38 | -18.43, -7.73, -10.38 | -18.43 | -7.73 | 17.01 | 6.31 | 113 | 130 |
| math2 | math | 96.84 | 100.96 | 4.12 | 2.46, 19.49, -1.15 | -1.15 | 19.49 | 17.29 | 5.53 | 113 | 130 |
| math3 | math | 72.34 | 69.49 | -2.85 | 5.97, -3.92, -15.07 | -15.07 | 5.97 | 19.47 | 2.64 | 113 | 130 |
| science1 | science | 67.88 | 71.38 | 3.50 | 6.87, -5.88, 3.50 | -5.88 | 6.87 | 8.09 | 4.66 | 113 | 130 |
| science2 | science | 73.21 | 73.69 | 0.48 | 1.52, -1.90, 0.48 | -1.90 | 1.52 | 1.31 | 2.11 | 113 | 130 |
| science3 | science | 79.27 | 83.00 | 3.73 | 17.20, -13.52, 4.57 | -13.52 | 17.20 | 19.52 | 14.90 | 113 | 130 |
| creative1 | creative | 73.93 | 113.40 | 39.47 | 11.32, 0.69, 41.45 | 0.69 | 41.45 | 55.13 | 46.48 | 113 | 130 |
| creative2 | creative | 74.32 | 75.74 | 1.42 | 12.57, -6.88, 2.49 | -6.88 | 12.57 | 30.01 | 28.23 | 113 | 130 |
| creative3 | creative | 59.91 | 62.79 | 2.88 | 11.01, 2.26, 2.33 | 2.26 | 11.01 | 1.92 | 7.38 | 113 | 130 |
| code1 | code | 120.40 | 122.30 | 1.90 | -2.75, 8.87, -2.65 | -2.75 | 8.87 | 5.28 | 10.89 | 113 | 130 |
| code2 | code | 75.22 | 77.19 | 1.97 | -1.12, 2.40, -4.30 | -4.30 | 2.40 | 3.09 | 6.70 | 113 | 130 |
| code3 | code | 88.55 | 83.56 | -4.99 | -2.70, -29.67, 2.56 | -29.67 | 2.56 | 15.78 | 18.74 | 113 | 130 |

## Per-prompt breakdown deltas (delta of arm medians across reps, host - vram; CLI --stats lines)

| prompt | wait for rings | pool | host | commit | dispatch plan | dispatch activation quantize | dispatch jobs | dispatch run | CPU experts distinct/layer (count, not ms) | CPU experts routed/layer (count, not ms) | adaptive tier swaps (total) | adaptive tier ms/round | exl3 prof plan ms/window (median) | exl3 prof prep ms/window (median) | exl3 prof join ms/window (median) | exl3 prof plan ms/window (mean) | exl3 prof prep ms/window (mean) | exl3 prof join ms/window (mean) | per token (wall clock ms/token) | phase PLE | phase embed | phase LAYERS | phase head | phase readback | phase sample | token graph wait for rings ms/token | token graph pool ms/token | token graph flushes | token graph positions | layer balance slot moves | layer balance total slots |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prose1 | 0.097 | -0.339 | 0.008 | -0.001 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  | -0.002 | -0.098 | -0.043 | -0.004 | -0.070 | -0.042 | -0.163 | -0.007 | -0.272 | -0.130 | 0.000 | 0.004 | -0.002 | -0.071 | -0.075 | 0.000 | 0.000 | 88.000 | 816.000 |
| prose2 | -0.048 | -0.863 | -0.012 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  | -0.004 | -0.125 | -0.055 | -0.007 | -0.116 | -0.077 | -0.548 | 0.001 | -0.269 | -0.151 | -0.001 | 0.000 | 0.002 | -0.064 | -0.081 | 0.000 | 0.000 | 5.000 | 816.000 |
| prose3 | 0.062 | -0.251 | -0.007 | -0.001 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  | -0.002 | -0.048 | -0.035 | -0.002 | -0.051 | -0.033 | -0.660 | -0.004 | -0.262 | -0.135 | 0.000 | 0.000 | -0.001 | -0.070 | -0.068 | 0.000 | 0.000 | 93.000 | 816.000 |
| math1 | -0.175 | -0.994 | 0.004 | 0.003 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  | 0.007 | -0.082 | -0.076 | 0.013 | -0.095 | -0.065 | 1.269 | -0.011 | -0.253 | -0.086 | 0.000 | 0.008 | 0.001 | -0.031 | -0.067 | 0.000 | 0.000 | 96.000 | 816.000 |
| math2 | 0.127 | -0.715 | 0.005 | 0.002 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  | 0.007 | -0.025 | -0.080 | 0.011 | -0.062 | -0.076 | -0.421 | 0.011 | -0.251 | -0.066 | 0.003 | 0.004 | 0.002 | -0.062 | -0.020 | 0.000 | 0.000 | 35.000 | 816.000 |
| math3 | -0.045 | -0.063 | -0.006 | 0.004 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  | -0.002 | -0.008 | 0.002 | 0.003 | -0.018 | -0.014 | 0.567 | -0.004 | -0.255 | -0.113 | 0.000 | 0.004 | -0.001 | -0.070 | -0.034 | 0.000 | 0.000 | 218.000 | 816.000 |
| science1 | -0.059 | -0.653 | 0.004 | -0.002 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  | -0.006 | -0.128 | -0.065 | -0.008 | -0.119 | -0.069 | -0.723 | 0.005 | -0.264 | -0.054 | 0.000 | 0.009 | 0.001 | -0.025 | 0.015 | 0.000 | 0.000 | 159.000 | 816.000 |
| science2 | 0.014 | -0.676 | -0.005 | 0.003 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  | 0.009 | -0.069 | -0.050 | 0.008 | -0.078 | -0.055 | -0.089 | 0.005 | -0.268 | 0.030 | 0.000 | -0.007 | -0.003 | -0.019 | 0.061 | 0.000 | 0.000 | 101.000 | 816.000 |
| science3 | 0.167 | 0.083 | -0.001 | -0.003 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  | -0.013 | -0.121 | -0.017 | -0.018 | -0.072 | -0.022 | -0.567 | -0.013 | -0.261 | -0.029 | -0.001 | -0.005 | -0.001 | -0.027 | -0.009 | 0.000 | 0.000 | 254.000 | 816.000 |
| creative1 | 1.115 | 1.412 | -0.001 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  | 0.007 | -0.058 | -0.027 | 0.012 | -0.044 | -0.024 | -4.709 | 0.004 | -0.263 | 0.003 | -0.001 | -0.004 | 0.000 | -0.018 | 0.043 | 0.000 | 0.000 | 138.000 | 816.000 |
| creative2 | 0.707 | 1.346 | 0.007 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  | -0.006 | -0.022 | -0.013 | -0.008 | 0.021 | -0.001 | -0.253 | -0.002 | -0.259 | -0.083 | 0.002 | 0.007 | 0.001 | -0.077 | -0.021 | 0.000 | 0.000 | 135.000 | 816.000 |
| creative3 | 0.009 | -0.559 | -0.001 | -0.001 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  | 0.002 | -0.041 | -0.023 | -0.002 | -0.052 | -0.028 | -0.765 | -0.002 | -0.254 | -0.106 | 0.000 | -0.001 | 0.000 | -0.076 | -0.029 | 0.000 | 0.000 | 41.000 | 816.000 |
| code1 | 0.032 | -0.696 | -0.012 | -0.003 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  | -0.010 | -0.144 | -0.075 | -0.010 | -0.171 | -0.081 | -0.130 | -0.002 | -0.252 | -0.189 | 0.002 | 0.002 | 0.003 | -0.105 | -0.101 | 0.000 | 0.000 | 120.000 | 816.000 |
| code2 | -0.116 | -0.851 | -0.012 | -0.002 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  | -0.009 | -0.128 | -0.066 | -0.013 | -0.112 | -0.057 | -0.339 | -0.001 | -0.254 | -0.100 | 0.001 | 0.002 | 0.001 | -0.070 | -0.042 | 0.000 | 0.000 | 147.000 | 816.000 |
| code3 | -0.121 | -0.106 | 0.008 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  | -0.001 | -0.013 | -0.015 | 0.003 | -0.006 | -0.004 | 0.674 | -0.017 | -0.259 | -0.145 | 0.000 | 0.005 | 0.000 | -0.077 | -0.057 | 0.000 | 0.000 | 270.000 | 816.000 |

Median delta (host - vram) over prompts:

| component | all prompts | code | creative | math | prose | science |
| --- | --- | --- | --- | --- | --- | --- |
| wait for rings | 0.014 | -0.116 | 0.707 | -0.045 | 0.062 | 0.014 |
| pool | -0.559 | -0.696 | 1.346 | -0.715 | -0.339 | -0.653 |
| host | -0.001 | -0.012 | -0.001 | 0.004 | -0.007 | -0.001 |
| commit | 0.000 | -0.002 | 0.000 | 0.003 | -0.001 | -0.002 |
| dispatch plan | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| dispatch activation quantize | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| dispatch jobs | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| dispatch run | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| CPU experts distinct/layer (count, not ms) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| CPU experts routed/layer (count, not ms) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| adaptive tier swaps (total) |  |  |  |  |  |  |
| adaptive tier ms/round |  |  |  |  |  |  |
| exl3 prof plan ms/window (median) | -0.002 | -0.009 | 0.002 | 0.007 | -0.002 | -0.006 |
| exl3 prof prep ms/window (median) | -0.069 | -0.128 | -0.041 | -0.025 | -0.098 | -0.121 |
| exl3 prof join ms/window (median) | -0.043 | -0.066 | -0.023 | -0.076 | -0.043 | -0.050 |
| exl3 prof plan ms/window (mean) | -0.002 | -0.010 | -0.002 | 0.011 | -0.004 | -0.008 |
| exl3 prof prep ms/window (mean) | -0.070 | -0.112 | -0.044 | -0.062 | -0.070 | -0.078 |
| exl3 prof join ms/window (mean) | -0.042 | -0.057 | -0.024 | -0.065 | -0.042 | -0.055 |
| per token (wall clock ms/token) | -0.339 | -0.130 | -0.765 | 0.567 | -0.548 | -0.567 |
| phase PLE | -0.002 | -0.002 | -0.002 | -0.004 | -0.004 | 0.005 |
| phase embed | -0.259 | -0.254 | -0.259 | -0.253 | -0.269 | -0.264 |
| phase LAYERS | -0.100 | -0.145 | -0.083 | -0.086 | -0.135 | -0.029 |
| phase head | 0.000 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 |
| phase readback | 0.002 | 0.002 | -0.001 | 0.004 | 0.000 | -0.005 |
| phase sample | 0.000 | 0.001 | 0.000 | 0.001 | -0.001 | -0.001 |
| token graph wait for rings ms/token | -0.070 | -0.077 | -0.076 | -0.062 | -0.070 | -0.025 |
| token graph pool ms/token | -0.034 | -0.057 | -0.021 | -0.034 | -0.075 | 0.015 |
| token graph flushes | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| token graph positions | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| layer balance slot moves | 120.000 | 147.000 | 135.000 | 96.000 | 88.000 | 159.000 |
| layer balance total slots | 816.000 | 816.000 | 816.000 | 816.000 | 816.000 | 816.000 |

Note: the dispatch line printed all zeros on 90 successful row(s) (dispatch_printed_zero=1). Those are printed zeros, not a measurement that dispatch costs nothing; do not read the dispatch deltas above as times.

## Across prompts: decode delta of medians (host - vram), tok/s

- all prompts (n=15): median 1.97
- code (n=3): median 1.90
- creative (n=3): median 2.88
- math (n=3): median -2.85
- prose (n=3): median 2.17
- science (n=3): median 3.50
- favour host (delta > 0): 12 prompts; favour vram: 3; tie: 0 (n=15)
- sign-test style: 12 of 15 prompts positive; under no effect the expected count is 7.5 of 15. (Plain count, no p-value.)

## Across prompts: embed phase delta of medians (phase_embed_ms, host - vram; lower is better)

- all prompts (n=15): median -0.259 ms
- favour host (embed delta < 0, host phase lower): 15 prompts; favour vram: 0; tie: 0 (n=15)
- sign-test style: 15 of 15 prompts favour host (lower embed on host); under no effect the expected count is 7.5 of 15. (Plain count, no p-value.)

## Within-arm run-to-run spread (max-min decode tok/s across reps, per prompt)

- median spread across prompts: vram 8.09 tok/s, host 7.38 tok/s (per-prompt spreads are in the decode table above)

## Data-completeness verdict

PASS: 90 rows exit=0 and arm confirmed on every row (got 90/90 exit=0 of 90 rows, arm_confirmed=1 on 90/90). This verdict covers data completeness only; whether the decode delta and its breakdown favour host is read from the tables above.
