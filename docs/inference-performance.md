# AIGIS 1.3.0 performance and limits

[Installation](research-release.md#windows-browser-launch) · [Prediction settings](architecture.md) · [Rollback](history.md)

The Windows installation uses the same fitted models for the browser, HTTP service, Python API and CLI. The workspace and `aigis batch` keep workers available across requests. Separate invocations of `aigis predict` each start a new process. Switching catalogues unloads the previous models.

## Deployment checks in 1.3.0

The [ordinary prediction replay](evidence/release-1.3.md) matched all 160 reference target rows under the same admission conditions. On Windows the Established worker selects learned admission at startup with at least 7.25 GiB of available physical memory and up to 160 rows. Otherwise the calibrated molecular order can differ. Use a single fitted session. Simultaneous encoders can exhaust memory even when both sessions passed the startup check. Close other fitted sessions before retrying a failed request.

The five-medicine browser check on the release laptop took about 99 seconds for Full human proteome and 51 seconds for Established targets. These are single observations under concurrent load. The older measurements below retain their original software and hardware context.

## Additional targets in 1.2.1

The installed Windows build ran these browser requests on 1 January 2027. Each row is a single elapsed time in the same session. Input mix, model changes, available memory and disk load affect the timings.

| Request | Time |
| --- | ---: |
| Aspirin and four controls, both catalogues | 69.5 s |
| Four rows including a repeat and an invalid input | 76.8 s |
| Joint Prediction with measurements, one recipient | 49.8 s |
| Ordinary Reviewed prediction after switching tasks | 73.8 s |

The final ranking matched the stored ordinary prediction. These observations do not measure a controlled speed change between releases.

## Additional targets in 1.2.0

The installed Windows wheel ran these requests in one local session on 31 December 2026. Each time is a single observation. The workloads differ in size and catalogue, so the times do not establish which strategy is faster.

| Request | Input and coverage | Elapsed |
| --- | --- | ---: |
| Additional targets, Independent Prediction | Four rows, including a repeated compound and an invalid row. Three results across both catalogues | 42.6 s |
| Additional targets, Joint Prediction | One measured donor and one receiving compound, Established only | 27.9 s |
| Ordinary Target prediction | One Reviewed compound after the discovery requests | 46.8 s |

The installed version reproduced every result row in four saved 24.7 cases covering independent inputs, a simulated measured panel, weak-only history and a related form. The subsequent ordinary Reviewed result matched v1.1.1. The local regression run recorded 610 passes, 109 skips and no failures. Both GitHub software checks and website deployment passed on the [production commit](https://github.com/bokang-shi/AIGIS/commit/e210b4f85fb596955c8b05f49ed36f631ce6c13e).

The two tasks share a local queue. A history job releases resident ordinary models, so the next ordinary prediction may reload them. See the [workspace guide](additional-targets.md) for eligibility and the [historical comparison](evidence/additional-targets.md) for predictive performance.

## How long does a prediction take?

The following measurements come from the 30 December 2026 v1.1.1 release candidate on a Windows laptop with a Ryzen AI 9 HX 370, 32 GiB RAM and an RTX 5080 Laptop GPU with 16 GiB VRAM. The controller used three CPU threads. These are individual observations. Hardware, input structures, memory pressure and model residency all affect the elapsed time.

| Established targets with learned ranking | v1.1.0 CLI | v1.1.1 workspace |
| --- | ---: | ---: |
| One molecule, Independent, Balanced | 478.75 s | 119.51 s, first request |
| Six molecules, Joint, Balanced | 674.44 s | 94.19 s, new library in the same session |
| Same six, exact repeat | — | 1.29 s |
| Same six, Selective with response | — | 13.33 s |
| Same single, Selective with response | — | 6.09 s |

The old measurements include process startup. The six-input reference run included profiling. Workspace times run from **Predict** to the displayed result, including model loads on first use. Opening the service took another 11 seconds on the test system. The six-input result used resident workers with no previous admission for that library. Exact repeats measure reuse. They cannot predict the time for unseen molecules.

Up to eight ordered admission results can be retained in session memory for 30 minutes. Matching uses the inputs under the same verified installation. Changing the objective or response reruns the affected calculations. The private installation cache holds fitted data and compiled libraries. It is separate from session predictions.

## Library size

The following measurements used already loaded workers. The middle column measures the calibrated Established panel alone. It excludes the additional learned proposal and ordering. The last column measures the local full-proteome path. One initial full-proteome prediction took 39.65 seconds before reuse.

| Inputs | Calibrated panel | Full human proteome |
| ---: | ---: | ---: |
| 1 | 0.28 s | 2.02 s |
| 6 | 1.15 s | 9.49 s |
| 16 | 5.27 s | 21.41 s |
| 32 | 10.45 s | 40.27 s |
| 64 | 20.77 s | 84.26 s |
| 160 | 46.73 s | 212.32 s |

- The workspace accepts up to **512 submitted rows**. Learned Established ranking requires at most **160 submitted rows**, an eligible request and sufficient memory. Larger requests use calibrated evidence. There is no end-to-end learned timing here for a 160-row library.
- Joint Prediction uses the whole submitted library. Splitting a library changes the peer evidence. For Windows Joint inputs above 128 rows the calibrated panel uses the reference geometry calculation because the tested native SIMD build failed its self-check on some systems.
- The 20,429-protein catalogue has its own fitted path. Full-proteome Joint Prediction supports Balanced only. Enabling response adds work and leaves the rank order unchanged.

## Memory and storage

The desktop setup needs 26 GiB of free disk space during installation, in addition to the original private models. The tested derived cache occupied about 22.4 GiB. Preserve the operator manifest and original assets.

| Observed peak, six-input Joint run | v1.1.0 process | Resident workspace |
| --- | ---: | ---: |
| Working set | 15.31 GiB | 14.03 GiB |
| Private committed memory | 16.86 GiB | 23.26 GiB |
| Device memory, system-wide | 9.52 GiB | 10.92 GiB |

Keeping models resident increases committed memory. With response enabled the session reached 24.57 GiB of private memory. Windows checks for at least 7.25 GiB of available physical memory at session startup for learned ranking. This is an eligibility check. Later allocations still depend on RAM, page-file headroom and GPU memory. The workspace discloses when it starts with calibrated evidence only. If a learned worker fails, the request stops. Close unused applications and restart AIGIS before retrying.

## Prediction parity in 1.1.1

The release candidate matched the v1.1.0 reference on four distinct learned requests (14 input rows, 140 ranked targets) covering Independent and Joint Prediction, Balanced, and Selective with response. The comparison checked ranks, values, statuses and scientific evidence, excluding the release identifier and the run-specific admission proof. The calibrated panel matched across all six sizes above (279 rows, 2,790 ranks). Full-proteome comparisons matched at 1, 6 and 16 inputs. The remaining full-proteome rows report timings only.

A second check used the installed 1.1.1 wheel through a browser with the default configuration. It reproduced all 140 ranked targets, scores, statuses and evidence across a single full-proteome query (42.34 s), one learned Established query (126.74 s), a six-row learned Joint request (78.50 s) and its Selective version with response (14.55 s). These cases overlap the release-candidate examples.

The measurements check implementation consistency on example requests. No new predictive benchmark or reserved evaluation was run. The [technical reference](study/README.md) still describes the same six scientific stages.
