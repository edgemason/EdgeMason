# P2.10 cross-hardware roll-up

Devices: `github_arm64_linux, github_macos_arm64, github_win_x86_64, github_x86_64, pi5_arm64`
Models: `mobilenetv2, resnet18, resnet50, squeezenet1.1`

## T1 — Additive MAPE per (device × model)

| device | mobilenetv2 | resnet18 | resnet50 | squeezenet1.1 |
|---|---|---|---|---|
| github_arm64_linux | 9.3% | 28.6% | 21.1% | 10.1% |
| github_macos_arm64 | 21.1% | 62.3% | 51.6% | 23.8% |
| github_win_x86_64 | 5.7% | 8.9% | 15.7% | 17.9% |
| github_x86_64 | 6.6% | 21.7% | 6.3% | 18.6% |
| pi5_arm64 | 9.0% | 25.0% | 17.2% | 12.0% |

## T2 — Pooled LOO: additive vs best non-additive candidate per device

| device | n_models | additive pooled MAPE | best non-additive | its pooled MAPE | gap (pp) | additive wins? |
|---|---|---|---|---|---|---|
| github_arm64_linux | 4 | 17.3% | p2.7 | 24.2% | +7.0 | yes |
| github_macos_arm64 | 4 | 39.7% | p2.7 | 53.6% | +13.9 | yes |
| github_win_x86_64 | 4 | 12.1% | p2.7 | 23.3% | +11.3 | yes |
| github_x86_64 | 4 | 13.3% | max_fp32 | 19.1% | +5.8 | yes |
| pi5_arm64 | 4 | 15.8% | p2.7 | 19.2% | +3.5 | yes |

## T3 — Mechanism sign per (device × model)

`delta_us = median_residual(stranded) − median_residual(contiguous)`. A `+` sign means isolating the high-resolution head is *more expensive* than fusing it with the next fp32 layer; a `−` sign means it is *cheaper*.

| device | mobilenetv2 | resnet18 | resnet50 | squeezenet1.1 |
|---|---|---|---|---|
| github_arm64_linux | − (-100 µs, ratio 0.61) | + (+1967 µs, ratio 0.67) | − (-3356 µs, ratio 0.56) | + (+958 µs, ratio 0.56) |
| github_macos_arm64 | − (-617 µs, ratio 0.59) | + (+159 µs, ratio 0.70) | + (+16541 µs, ratio 0.62) | + (+2482 µs, ratio 0.66) |
| github_win_x86_64 | − (-234 µs, ratio 0.76) | + (+2227 µs, ratio 0.86) | + (+1252 µs, ratio 0.62) | + (+3120 µs, ratio 1.54) |
| github_x86_64 | + (+222 µs, ratio 0.79) | + (+2047 µs, ratio 0.74) | + (+1066 µs, ratio 0.76) | + (+3665 µs, ratio 1.49) |
| pi5_arm64 | − (-1068 µs, ratio 0.59) | + (+4582 µs, ratio 0.69) | − (-117 µs, ratio 0.57) | + (+4101 µs, ratio 0.60) |

