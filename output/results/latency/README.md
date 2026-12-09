# Latency benchmark (laptop)

`latency_nvidia-geforce-rtx-3050-laptop-gpu.csv` gives the time to transcribe one short chunk of speech at batch 1,
per model, chunk length and device. `latency_nvidia-geforce-rtx-3050-laptop-gpu.json` records the setup (software
versions, CPU threads, code commit). Produced by `python -m src.latency_benchmark`.

**This is laptop hardware, not comparable to the T4 RTFx** in `output/results/test/rtfx.csv`: GPU NVIDIA GeForce
RTX 3050 Laptop (4 GB, shared with the display), CPU AMD64 Family 25 Model 68 (AuthenticAMD), 8 PyTorch threads,
Windows 11, PyTorch 2.11 (CUDA 12.6), transformers 5.23.0. The T4 numbers are batch throughput over the whole test
set; these are single-chunk latencies.

## Method

- Audio: chunks of 1, 2, 4 and 8 s cut at seeded random offsets from 20 distinct clean **validation** utterances per
  length (fixed seed 42). The test split is not used.
- Each call is `model.transcribe([chunk])`, batch 1, timed end to end (feature extraction, model, decoding) with
  `time.perf_counter` and `torch.cuda.synchronize` before and after. 3 warm-up calls per model, device and chunk
  length are not counted.
- Precision as in `config.yaml`: Whisper float16 on CUDA, Wav2Vec2 and the custom model float32. Greedy decoding.
- Devices: all three models on the GPU; the custom model and Wav2Vec2 also on CPU. Whisper Large-v3 is not run on CPU.
- An out-of-memory error would be recorded as `status = OOM`; none occurred.

## Columns

`model, device, device_name, dtype, chunk_sec, status, n` (timed calls), `mean_ms, median_ms, p95_ms` (latency per
call in milliseconds), `rtf` (mean latency / chunk duration; below 1 is faster than real time).

## Results (mean latency in ms, RTF in brackets)

| Model | Device | 1 s | 2 s | 4 s | 8 s |
|---|---|---|---|---|---|
| CNN-BiLSTM-CTC | GPU | 21 (0.021) | 33 (0.017) | 61 (0.015) | 110 (0.014) |
| CNN-BiLSTM-CTC | CPU | 29 (0.029) | 51 (0.026) | 94 (0.024) | 161 (0.020) |
| Wav2Vec2 XLSR | GPU | 59 (0.059) | 75 (0.038) | 125 (0.031) | 260 (0.033) |
| Wav2Vec2 XLSR | CPU | 344 (0.344) | 419 (0.209) | 686 (0.172) | 1,436 (0.179) |
| Whisper Large-v3 | GPU | 3,346 (3.35) | 8,385 (4.19) | 13,002 (3.25) | 15,528 (1.94) |

## Caveats

- **None of the models streams.** The BiLSTM is bidirectional and Whisper is an encoder-decoder over the whole input,
  so both need the complete chunk before they produce output; Wav2Vec2 is used the same way. Every chunk is
  transcribed independently, without context from earlier chunks.
- **Whisper pads every input to 30 s** internally, so its encoder cost is the same for a 1 s and an 8 s chunk; the
  differences come from decoding (number of generated tokens) and memory behaviour.
- **Whisper on this GPU is not representative.** Its float16 weights (about 3.1 GB) barely fit next to the display's
  memory use on the 4 GB card. Latency is far above what the encoder cost suggests and varies strongly between calls
  (p95 up to 1.7x the median). The likely cause is the Windows driver moving memory to shared system RAM instead of
  raising an out-of-memory error; this was not measured. Short chunks may also make Whisper generate long, repeated
  output, which adds decoding time. Treat the Whisper rows as "does not run in real time on a 4 GB laptop GPU",
  not as a precise latency.
- Other programs ran on the laptop at the same time; numbers are indicative, measured once.
