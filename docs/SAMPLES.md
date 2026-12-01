# Listening samples

The [GitHub Pages gallery](https://kyudan1.github.io/Korean-Qwen3-TTS/) contains **16 voice previews** and **6 numeric examples**, all mono 24 kHz WAV.
These are full-length listening samples, not the 0.56-second fragments used by the release smoke checks.

## Voice previews

The voice previews are the existing public Korean voice samples. Display names and exact speaker IDs are kept separate:

- 민준 → `minjoon`
- 승연 → `seungyeon`
- 말자 → `byungchul`
- 수자 → `mansu`

The other displayed names map directly to the corresponding model IDs in `voices.json`.
Source information and input text are recorded in `voices.json`; WAV hashes and durations are in `sample-manifest.json`.

## Numbers and units

The original numeric examples used 민준. Those three existing recordings are preserved.
Three additional recordings were generated with the **published Minji checkpoint** through the local Qwen inference runtime.
Each sample displays its actual input text. In particular, the Minjoon input uses `85퍼센트`, while the new Minji input uses the literal string `85%`.
The new Minji prompts were passed unchanged; no number-to-word preprocessing was added.

| Category | Included forms |
| --- | --- |
| Date, time and money | `2026년 8월 13일`, `3시 30분`, `12만 4,500원` |
| Percentages and digital units | `85%` / `85퍼센트`, `2.4기가바이트`, `120메가비트` |
| Decimals and measurements | `27.5도`, `3.2킬로미터`, `750그램` |

These examples demonstrate practical Korean narration inputs. They are not an accuracy benchmark or a guarantee that every voice will read every expression correctly.

## Update the page

Edit `voices.json` / `numbers.json` or replace the WAV files, then run from the repository root:

```bash
python scripts/build_demo.py
python -m http.server 8765 --directory docs
```

The build uses only the Python standard library. `index.html` and `sample-manifest.json` are generated and committed.
GitHub Pages serves the `docs/` directory from `main`; no server, account, API token or GPU is needed to play the samples.
