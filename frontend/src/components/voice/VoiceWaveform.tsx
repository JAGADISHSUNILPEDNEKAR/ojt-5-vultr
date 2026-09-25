import { useEffect, useRef } from "react";

interface VoiceWaveformProps {
  /** Audio to visualise; null draws a resting line. */
  stream: MediaStream | null;
  /** Bar color. */
  color: string;
}

const BARS = 28;

type AudioContextCtor = typeof AudioContext;

function audioContextCtor(): AudioContextCtor | null {
  if (typeof window === "undefined") return null;
  const w = window as unknown as { AudioContext?: AudioContextCtor; webkitAudioContext?: AudioContextCtor };
  return w.AudioContext ?? w.webkitAudioContext ?? null;
}

/**
 * Level bars from an AnalyserNode. Runs only while mounted with a stream, on
 * its own small canvas, so it never touches the MRI canvases or React state.
 */
export function VoiceWaveform({ stream, color }: VoiceWaveformProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;

    const draw = (levels: ArrayLike<number> | null) => {
      const { width, height } = canvas;
      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = color;
      const gap = 3;
      const barWidth = (width - gap * (BARS - 1)) / BARS;
      for (let i = 0; i < BARS; i++) {
        const level = levels ? (levels[i] ?? 0) / 255 : 0;
        const h = Math.max(2, level * height);
        ctx.fillRect(i * (barWidth + gap), (height - h) / 2, barWidth, h);
      }
    };

    const Ctor = audioContextCtor();
    if (!stream || !Ctor || stream.getAudioTracks().length === 0) {
      draw(null);
      return;
    }

    const audio = new Ctor();
    const source = audio.createMediaStreamSource(stream);
    const analyser = audio.createAnalyser();
    analyser.fftSize = 64;
    analyser.smoothingTimeConstant = 0.7;
    source.connect(analyser);
    const bins = new Uint8Array(analyser.frequencyBinCount);
    let frame = 0;
    const tick = () => {
      analyser.getByteFrequencyData(bins);
      draw(bins);
      frame = requestAnimationFrame(tick);
    };
    tick();

    return () => {
      cancelAnimationFrame(frame);
      source.disconnect();
      void audio.close();
    };
  }, [stream, color]);

  return <canvas ref={canvasRef} width={224} height={28} className="h-7 w-full" aria-hidden="true" />;
}
