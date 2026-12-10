// Runs in the audio thread: resamples the microphone to 16 kHz mono and posts ~100 ms chunks.
class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.pos = 0;            // fractional read position in the input stream
    this.carry = 0;          // last sample of the previous block (for interpolation)
    this.out = new Float32Array(1600);
    this.n = 0;
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    // linear interpolation between samples; x = -1 refers to the carried sample
    while (this.pos < ch.length - 1) {
      const i = Math.floor(this.pos);
      const f = this.pos - i;
      const a = i < 0 ? this.carry : ch[i];
      const b = ch[i + 1];
      this.out[this.n++] = a + (b - a) * f;
      if (this.n === this.out.length) {
        this.port.postMessage(this.out.slice(0));
        this.n = 0;
      }
      this.pos += this.ratio;
    }
    this.pos -= ch.length;
    this.carry = ch[ch.length - 1];
    return true;
  }
}

registerProcessor('capture-processor', CaptureProcessor);
