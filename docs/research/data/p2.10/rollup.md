# P2.10 cross-hardware roll-up

Devices: `github_arm64_linux, github_macos_arm64, github_x86_64`
Models: `mobilenetv2, resnet50, squeezenet1.1`

## T1 — Additive MAPE per (device × model)

| device | mobilenetv2 | resnet50 | squeezenet1.1 |
|---|---|---|---|
| github_arm64_linux | 10.1% | 20.6% | 10.5% |
| github_macos_arm64 | 52.0% | 53.1% | 19.8% |
| github_x86_64 | 6.7% | 6.2% | 11.7% |

## T2 — Pooled LOO: additive vs best non-additive candidate per device

| device | n_models | additive pooled MAPE | best non-additive | its pooled MAPE | gap (pp) | additive wins? |
|---|---|---|---|---|---|---|
| github_arm64_linux | 3 | 13.8% | p2.7 | 24.7% | +10.9 | yes |
| github_macos_arm64 | 3 | 41.6% | p2.7 | 59.7% | +18.1 | yes |
| github_x86_64 | 3 | 8.2% | max_fp32 | 11.9% | +3.7 | yes |

## T3 — Mechanism sign per (device × model)

`delta_us = median_residual(stranded) − median_residual(contiguous)`. A `+` sign means isolating the high-resolution head is *more expensive* than fusing it with the next fp32 layer; a `−` sign means it is *cheaper*.

| device | mobilenetv2 | resnet50 | squeezenet1.1 |
|---|---|---|---|
| github_arm64_linux | − (-177 µs, ratio 0.60) | − (-1946 µs, ratio 0.55) | + (+1067 µs, ratio 0.56) |
| github_macos_arm64 | + (+4676 µs, ratio 0.67) | + (+18560 µs, ratio 0.67) | + (+1425 µs, ratio 0.85) |
| github_x86_64 | + (+204 µs, ratio 0.82) | + (+1063 µs, ratio 0.76) | + (+3765 µs, ratio 1.15) |

