# Simulator error against paired targets

Test split, 4800 tuples, source hue 0 to each of the 9 target hues.
MAE in 8-bit grey levels (0-255), averaged over RGB. PSNR in dB, mean over images.
Hue acc: evaluation conditioner returns the requested hue index.

| method | MAE image | MAE object (core) | MAE background | PSNR | hue acc |
|---|---|---|---|---|---|
| no change | 15.97 | 115.5 | 0.00 | 14.4 | 0.000 |
| hsv | 2.89 | 7.2 | 0.00 | 22.8 | 1.000 |
| crude | 8.29 | 47.1 | 0.00 | 19.3 | 1.000 |
| bleed | 16.94 | 47.1 | 0.00 | 14.7 | 1.000 |

Object MAE per target hue:

| method | h1 | h2 | h3 | h4 | h5 | h6 | h7 | h8 | h9 |
|---|---|---|---|---|---|---|---|---|---|
| no change | 43.0 | 81.4 | 124.2 | 167.1 | 207.7 | 167.1 | 124.2 | 81.4 | 43.0 |
| hsv | 5.8 | 7.1 | 7.2 | 8.4 | 8.2 | 8.4 | 7.1 | 7.0 | 5.7 |
| crude | 64.2 | 84.5 | 49.6 | 56.5 | 82.7 | 20.3 | 16.7 | 24.3 | 25.2 |
| bleed | 64.2 | 84.5 | 49.6 | 56.5 | 82.7 | 20.3 | 16.7 | 24.3 | 25.2 |
