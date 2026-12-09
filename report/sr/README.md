# Speech Recognition (SR) course material

> **Draft.** Structure and links are in place; the written report is still to come.

This folder collects the Speech Recognition view of the study: how recognition accuracy of the three models
changes with noise level and noise type, which errors they make, and how fast they respond.

## What belongs here

- WER/CER versus SNR (Clean, 20, 10, 5, 0 dB) and WER degradation
- Effect of the noise category
- Error types (substitutions, deletions, insertions) and examples
- Latency for short chunks and the real-time factor
- SR-specific discussion and limitations

## Sources in this repository

| Topic | Files |
|---|---|
| WER/CER per condition | [`summary_by_model_condition.csv`](../../output/results/test/summary_by_model_condition.csv), [`wer_vs_snr.png`](../../output/plots/test/wer_vs_snr.png), [`cer_vs_snr.png`](../../output/plots/test/cer_vs_snr.png) |
| WER degradation | [`wer_degradation.png`](../../output/plots/test/wer_degradation.png), [`model_rank_by_condition.csv`](../../output/results/test/model_rank_by_condition.csv) |
| Noise categories | [`summary_by_model_noise_category.csv`](../../output/results/test/summary_by_model_noise_category.csv), [`wer_heatmap_noise_category.png`](../../output/plots/test/wer_heatmap_noise_category.png), [`noise_category_ranking.csv`](../../output/results/test/analysis/noise_category_ranking.csv) |
| Error types | [`error_types.csv`](../../output/results/test/analysis/error_types.csv), [`error_types.png`](../../output/plots/test/error_types.png), [`examples.csv`](../../output/results/test/analysis/examples.csv) |
| Paired differences, speakers | [`pairwise_differences.csv`](../../output/results/test/analysis/pairwise_differences.csv), [`by_speaker.csv`](../../output/results/test/analysis/by_speaker.csv) |
| Throughput (Tesla T4) | [`rtfx.csv`](../../output/results/test/rtfx.csv) |
| Latency (laptop) | [`output/results/latency/`](../../output/results/latency/README.md) (`python -m src.latency_benchmark`) |
| Research-question answers | [`report/results_analysis.md`](../results_analysis.md) |
| Whisper checkpoint choice | [`report/whisper_model_selection.md`](../whisper_model_selection.md) |

## Notes

- Laptop latency and T4 RTFx come from different hardware and are not directly comparable.
- None of the three models streams; latency is measured per independent chunk.
