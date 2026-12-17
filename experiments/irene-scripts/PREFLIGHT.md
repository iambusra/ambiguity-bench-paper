# Preflight — November 10, 2026

Checked on macOS ARM64 with an isolated Python 3.12 environment.

| Check | Outcome |
|---|---|
| Python compilation and CLI help | Passed |
| Offline scorer/runner regression tests | 17 passed |
| Authenticated data plan | 4,466 recordings: 1,206 Contrast, 3,260 Perception |
| Historical sarcasm overlap | All 388 matched current release by original audio SHA-256 |
| Model roster | 10 non-Oruk entries including previously attempted GPT Audio 1.5 |
| Default expanded evaluation slots | 27,572 per model; fewer actual calls due to exact-input caching |
| Real audio retrieval | First audio retrieved from release Parquet; source byte count and SHA-256 verified |
| Real audio decoding | Passed mono 16 kHz decoding |
| OpenAI model-list check | Authenticated; exact `gpt-audio-1.5` endpoint listed |
| Live inference preflight | Stopped on first request: HTTP 429, `credit_balance_exhausted` |
| Failure handling | Error receipt retained, no retries, no subsequent requests |
| Rescoring partial run | Passed; missing attempts and incomplete coverage retained, views separate |
| Vertex inference readiness | No ADC file/project configuration on this machine |
| Local GPU inference readiness | Apple Silicon host; no CUDA backend for these adapters |

The four-call cap was not reached: only **one inference request was attempted**, and it failed for exhausted credits. No successful model predictions or scientific performance findings were produced. Raw preflight receipts, predictions, downloaded audio, and the virtual environment remain local and are not committed.

The offline tests cover model union/exclusion, answer mapping and parsing, paired discrimination, order instability, missing denominators, duplicate trials, continuous-vs-categorical scoring, view separation, category pair diagnostics, prompt exclusions, ties, corrections/regressions, text caching, resume/rescore, changed-data rejection, uncertain receipt rejection, and corrupt prepared audio rejection.

A successful OpenAI live test needs available credits. Gemini needs Vertex credentials/project plus endpoint access. Qwen, Voxtral, and Gemma need qualified CUDA environments. The GPU adapters have not been executed in this preflight. Provider endpoint listing does not establish successful inference or a general model capability result.
