# Audio frequency visualizer

A Next.js app that shows the frequencies in an uploaded music file (MP3, WAV, OGG, M4A, FLAC, AAC) or in live microphone input.

- **Whole track** – the entire file is decoded and analysed up front (STFT in the browser), then drawn as a full-length spectrogram with a playhead; click to seek.
- **Frequencies in this track** – average and loudest level of every frequency across the file, with the most prominent tones listed (Hz + note name).
- **Live spectrum** – real-time bars that keep a faded "history" of the loudest level each frequency has reached.
- **Live spectrogram** – scrolling view for microphone input.

Colours follow pitch: red for bass through green for mids to blue/violet for treble.

## Run

```bash
npm install
npm run dev
```

Open http://localhost:3000. Microphone access needs `localhost` or HTTPS.

## Code

- `components/visualizer/FrequencyVisualizer.tsx` – UI, Web Audio graph, canvas rendering
- `components/visualizer/analyze.ts` – FFT and whole-file analysis
- `components/visualizer/visualizer.module.css` – styles
