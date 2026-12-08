"""Measure phonation quality offline from a recorded session's WAV."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from audio_capture import RATE


WINDOW = 1200  # 25 ms at 48 kHz
HOP = 480  # 10 ms at 48 kHz
FULL_SCALE = 2**23


def db(power):
    return float(10 * np.log10(max(float(power), 1e-12)))


def read_audio(path):
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                           "-show_streams", "-of", "json", str(path)], capture_output=True, check=True)
    stream, = json.loads(probe.stdout)["streams"]
    if (stream["codec_name"], int(stream["sample_rate"]), stream["channels"]) != ("pcm_s24le", RATE, 1):
        raise ValueError("Expected a 48 kHz, 24-bit mono PCM WAV")
    data = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0",
                           "-c:a", "pcm_s32le", "-f", "s32le", "-"], capture_output=True, check=True)
    return np.frombuffer(data.stdout, dtype="<i4") >> 8


def voiced_frames(frames):
    """Return voicing via window-corrected autocorrelation at 60–400 Hz."""
    window = np.hamming(WINDOW)
    lags = np.arange(RATE // 400, RATE // 60 + 1)
    window_correlation = np.correlate(window, window, mode="full")[WINDOW - 1:]
    correction = window_correlation[0] / window_correlation[lags]
    weighted = (frames - frames.mean(axis=1, keepdims=True)) * window
    spectrum = np.fft.rfft(weighted, n=2 * WINDOW)
    correlation = np.fft.irfft(abs(spectrum) ** 2, n=2 * WINDOW)
    normalized = (correlation[:, lags] * correction) / np.maximum(correlation[:, :1], 1e-20)
    # Require an actual local maximum, rather than a rising edge at a search boundary.
    left = correlation[:, lags - 1] / window_correlation[lags - 1]
    right = correlation[:, lags + 1] / window_correlation[lags + 1]
    center = correlation[:, lags] / window_correlation[lags]
    peaks = (center > left) & (center >= right)
    return np.any(peaks & (normalized > 0.45), axis=1)


def assess(samples, cue, quiet=None, ambient_dba=None, expected_phonations=2):
    if samples.size < WINDOW:
        raise ValueError("Recording is too short for analysis")
    clipped = float(np.mean((samples == -FULL_SCALE) | (samples == FULL_SCALE - 1)))
    signal = samples.astype(np.float64) / FULL_SCALE
    signal -= signal.mean()  # DC removal for measurements only
    frames = np.lib.stride_tricks.sliding_window_view(signal, WINDOW)[::HOP]
    powers = np.mean(frames ** 2, axis=1)
    times = np.arange(len(frames)) * HOP / RATE
    flags, rejects = [], []
    if clipped > 0.001:
        rejects.append("clipped_fraction_above_0.1_percent")
    if ambient_dba is None:
        flags.append("ambient_dba_unmeasured")
    elif ambient_dba >= 45:
        flags.append("ambient_at_or_above_45_dba")
    report = {"clipped_fraction": clipped, "ambient_dba": ambient_dba, "cue_seconds": cue}
    if cue is None:
        rejects.append("missing_phonation_cue")
    else:
        quiet_mask = ((times >= quiet[0]) & (times + WINDOW / RATE <= quiet[1])
                      if quiet else times >= cue + 8)
        if quiet_mask.sum() < 50:
            flags.append("insufficient_quiet_reference")
        else:
            # An explicit quiet interval takes precedence. Otherwise estimate from the
            # lowest-energy frames in the tail, away from the cue and first phonation.
            noise = float(np.median(powers[quiet_mask]) if quiet else np.percentile(powers[quiet_mask], 20))
            report.update(noise_floor_dbfs=db(noise), noise_reference="specified" if quiet else "estimated_tail")
            if db(noise) >= -60:
                flags.append("noise_floor_at_or_above_minus_60_dbfs")
            active = (times >= cue) & (powers >= max(10 * noise, 1e-12))
            indices = np.flatnonzero(active)
            report["energy_onset_latency_seconds"] = float(times[indices[0]] - cue) if indices.size else None
            voiced = np.zeros(len(frames), dtype=bool)
            for start in range(0, len(indices), 128):
                batch = indices[start:start + 128]
                voiced[batch] = voiced_frames(frames[batch])
            bounds = np.flatnonzero(np.diff(np.r_[False, voiced, False]))
            runs = [(int(start), int(end)) for start, end in bounds.reshape(-1, 2)]
            steady = [(start, end) for start, end in runs if (end - start - 1) * HOP + WINDOW >= 2.5 * RATE]
            report["longest_voiced_seconds"] = max(
                ((end - start - 1) * HOP / RATE + WINDOW / RATE for start, end in runs), default=0)
            if not steady:
                rejects.append("steady_voicing_under_2.5_seconds")
            elif len(steady) < expected_phonations:
                flags.append("fewer_steady_phonations_than_expected")
            if runs:
                report["first_voiced_latency_seconds"] = float(times[runs[0][0]] - cue)
            if steady:
                start, end = steady[0]
                latency = float(times[start] - cue)
                report["first_steady_phonation_latency_seconds"] = latency
                if latency > 3:
                    flags.append("phonation_latency_above_3_seconds")
                intervals = [(a * HOP, (b - 1) * HOP + WINDOW) for a, b in steady]
                phonation = np.concatenate([signal[a:b] for a, b in intervals])
                power = float(np.mean(phonation ** 2))
                peak = db(np.max(abs(phonation)) ** 2)
                rms = db(power)
                snr = db(max(power - noise, 0)) - db(noise)
                gaps = [(next_start - end) / RATE for (_, end), (next_start, _) in zip(intervals, intervals[1:])]
                report.update(phonation_peak_dbfs=peak, phonation_rms_dbfs=rms,
                              estimated_snr_db=snr, phonation_count=len(steady), gap_seconds=gaps)
                if not -6 <= peak <= -3:
                    flags.append("peak_outside_target")
                if rms < -40:
                    flags.append("phonation_rms_below_minus_40_dbfs")
                elif not -30 <= rms <= -18:
                    flags.append("phonation_rms_outside_acceptance_range")
                if snr < 15:
                    rejects.append("snr_below_15_db")
                elif snr < 20:
                    flags.append("snr_below_20_db")
                elif snr < 30:
                    flags.append("snr_below_30_db_target")
                if any(not 1 <= gap <= 2 for gap in gaps):
                    flags.append("phonation_gap_outside_1_to_2_seconds")
    report.update(status="reject" if rejects else "review" if flags else "accept",
                  flags=flags, rejection_reasons=rejects)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="Directory containing audio.wav and session.json")
    parser.add_argument("--quiet", type=float, nargs=2, metavar=("START", "END"),
                        help="Known quiet interval in WAV seconds")
    parser.add_argument("--ambient-dba", type=float, help="Calibrated ambient sound level")
    parser.add_argument("--expected-phonations", type=int, default=2, help="Number requested by the cue")
    args = parser.parse_args()
    if args.expected_phonations < 1:
        parser.error("--expected-phonations must be positive")
    if args.quiet and not 0 <= args.quiet[0] < args.quiet[1]:
        parser.error("--quiet needs an increasing, nonnegative interval")
    metadata = json.loads((args.session / "session.json").read_text())
    cue = next((event["seconds"] for event in metadata["events"]
                if event["event"] == "phonation_prompt_finished"), None)
    if cue is not None:
        cue = max(0, cue - (metadata.get("audio_start_offset_seconds") or 0))
    report = assess(read_audio(args.session / "audio.wav"), cue, args.quiet, args.ambient_dba, args.expected_phonations)
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (args.session / "audio_quality.json").write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
