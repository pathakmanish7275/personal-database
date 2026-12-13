// Audio-thread halves of a voice call: microphone → PCM, and PCM → speaker.

// Posts the microphone as mono Int16 blocks of about 20 ms, at the context's rate.
class MicCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.block = new Int16Array(Math.round(sampleRate / 50));
    this.n = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      const v = Math.max(-1, Math.min(1, ch[i]));
      this.block[this.n++] = v < 0 ? v * 0x8000 : v * 0x7fff;
      if (this.n === this.block.length) {
        const out = this.block.slice();
        this.port.postMessage(out.buffer, [out.buffer]);
        this.n = 0;
      }
    }
    return true;
  }
}

// Plays Int16 blocks in order. Waits for a small cushion before starting, so
// uneven arrival does not crackle; 'clear' drops what is left on interruption.
class SpeechPlayer extends AudioWorkletProcessor {
  constructor() {
    super();
    this.reset();
    this.port.onmessage = (e) => {
      if (e.data === 'clear') { this.reset(); return; }
      const block = new Int16Array(e.data);
      this.queue.push(block);
      this.queued += block.length;
      this.idle = 0;
    };
  }
  reset() {
    this.queue = []; this.pos = 0; this.queued = 0;
    this.playing = false; this.idle = 0;
  }
  process(_inputs, outputs) {
    const out = outputs[0][0];
    if (!this.playing) {
      // Also start when nothing more is coming, so a very short clip still plays.
      this.idle += out.length;
      if (this.queued > sampleRate * 0.12 || (this.queued && this.idle > sampleRate * 0.2)) {
        this.playing = true;
      } else {
        return true;
      }
    }
    for (let i = 0; i < out.length; i++) {
      const head = this.queue[0];
      if (!head) { this.playing = false; this.idle = 0; break; }
      out[i] = head[this.pos++] / 0x8000;
      this.queued--;
      if (this.pos === head.length) { this.queue.shift(); this.pos = 0; }
    }
    return true;
  }
}

registerProcessor('mic-capture', MicCapture);
registerProcessor('speech-player', SpeechPlayer);
