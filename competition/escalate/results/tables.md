Held-out test families, greedy decoding, splits A / B / C (mean, then per split). Invalid replies count as confident wrong answers.

| Model | Local accuracy ↑ | Invalid ↓ | Selective acc. @75% answered ↑ | AURC ↓ | ECE ↓ | Brier ↓ |
|---|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 (base) | 0.713 (0.730 / 0.677 / 0.733) | 0.050 (0.053 / 0.057 / 0.040) | 0.751 (0.773 / 0.720 / 0.760) | 0.212 (0.194 / 0.251 / 0.191) | 0.262 (0.245 / 0.299 / 0.243) | 0.266 (0.250 / 0.301 / 0.248) |
| **Escalate-4B (released)** | 0.712 (0.730 / 0.697 / 0.710) | 0.033 (0.017 / 0.040 / 0.043) | 0.825 (0.849 / 0.822 / 0.804) | 0.154 (0.144 / 0.167 / 0.151) | 0.197 (0.195 / 0.184 / 0.213) | 0.205 (0.203 / 0.193 / 0.219) |
| + offline GRPO (not released) | 0.658 (0.677 / 0.637 / 0.660) | 0.174 (0.167 / 0.187 / 0.170) | 0.679 (0.693 / 0.671 / 0.671) | 0.318 (0.296 / 0.328 / 0.332) | 0.322 (0.299 / 0.343 / 0.325) | 0.322 (0.298 / 0.343 / 0.324) |
| distilled from Neon traces (not released) | 0.469 (0.490 / 0.453 / 0.463) | 0.007 (0.007 / 0.007 / 0.007) | 0.477 (0.484 / 0.458 / 0.489) | 0.540 (0.524 / 0.574 / 0.523) | 0.432 (0.411 / 0.447 / 0.437) | 0.436 (0.419 / 0.449 / 0.441) |

Routing (illustrative, using stored answers of Qwen3-32B as the stronger model):

| Model | Escalations needed to reach 95% of the stronger model ↓ | Own escalation rate | Twin separation ↑ |
|---|---|---|---|
| Qwen3-4B-Instruct-2507 (base) | 0.680 (0.683 / 0.717 / 0.640) | 0.002 (0.007 / 0.000 / 0.000) | 0.468 (0.418 / 0.510 / 0.475) |
| **Escalate-4B (released)** | 0.516 (0.360 / 0.620 / 0.567) | 0.207 (0.220 / 0.187 / 0.213) | 0.613 (0.633 / 0.561 / 0.644) |
| + offline GRPO (not released) | 0.820 (0.830 / 0.850 / 0.780) | 0.019 (0.023 / 0.020 / 0.013) | 0.041 (0.048 / 0.030 / 0.047) |
| distilled from Neon traces (not released) | 0.908 (0.937 / 0.877 / 0.910) | 0.000 (0.000 / 0.000 / 0.000) | 0.000 (0.000 / 0.000 / 0.000) |
