# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import librosa
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib import font_manager
from matplotlib.gridspec import GridSpec
from matplotlib.widgets import Slider
import numpy as np
import sounddevice as sd
import soundfile as sf


PARTS = [
    ("mahosngas", "U", "最高音 / 約 3 人", "#f95738"),
    ("macini", "E", "次高音 / 1 人", "#ee964b"),
    ("lamaindo", "E", "中音 / 約 3 人", "#f4d35e"),
    ("mabonbon", "O", "低音 / 約 3 人", "#7ccba2"),
]

# 這裡不是西方 SATB 分部，而是用 Pasibutbut 四個聲部的相對高低，
# 在混音中推估每一部目前最明顯的人聲頻率位置。
VOICE_RANGES = {
    "mahosngas": (430, 1050),
    "macini": (300, 760),
    "lamaindo": (170, 520),
    "mabonbon": (85, 310),
}

COLORS = {
    "bg": "#10120f",
    "panel": "#191b16",
    "panel_alt": "#202216",
    "ink": "#f7f1dc",
    "muted": "#c9c0a4",
    "gold": "#d8c35f",
    "jade": "#7ccba2",
    "red": "#ff5c5c",
    "grid": "#3c422f",
}


def configure_chinese_font(preferred_font: str | None = None) -> str | None:
    """Pick a CJK font so Matplotlib can render Chinese text on Windows/macOS/Linux."""
    candidates = [
        preferred_font,
        "Microsoft JhengHei",
        "Microsoft YaHei",
        "Noto Sans CJK TC",
        "Noto Sans TC",
        "PingFang TC",
        "SimHei",
        "Arial Unicode MS",
    ]
    available = {font.name for font in font_manager.fontManager.ttflist}
    chosen = next((name for name in candidates if name and name in available), None)
    if chosen:
        plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return chosen


class PlayerState:
    def __init__(self, audio: np.ndarray, sr: int):
        self.audio = audio
        self.sr = sr
        self.stream: sd.OutputStream | None = None
        self.playing = False
        self.start_clock = 0.0
        self.offset = 0.0
        self._cursor = 0

    @property
    def duration(self) -> float:
        return len(self.audio) / self.sr

    def current_time(self) -> float:
        if not self.playing:
            return self.offset
        return min(self.duration, self.offset + (time.perf_counter() - self.start_clock))

    def play(self) -> None:
        if self.playing:
            return
        if self.offset >= self.duration:
            self.offset = 0.0
        self._cursor = int(self.offset * self.sr)
        self.stream = sd.OutputStream(samplerate=self.sr, channels=1, callback=self._callback)
        self.stream.start()
        self.start_clock = time.perf_counter()
        self.playing = True

    def pause(self) -> None:
        if not self.playing:
            return
        self.offset = self.current_time()
        self.playing = False
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def toggle(self) -> None:
        if self.playing:
            self.pause()
        else:
            self.play()

    def seek(self, seconds: float) -> None:
        was_playing = self.playing
        self.pause()
        self.offset = max(0.0, min(self.duration, seconds))
        if was_playing:
            self.play()

    def close(self) -> None:
        self.pause()

    def _callback(self, outdata, frames, _time_info, status):
        if status:
            print(status)
        end = self._cursor + frames
        chunk = self.audio[self._cursor:end]
        if len(chunk) < frames:
            outdata[: len(chunk), 0] = chunk
            outdata[len(chunk) :, 0] = 0
            raise sd.CallbackStop()
        outdata[:, 0] = chunk
        self._cursor = end


def load_audio(audio_path: Path, sr: int) -> np.ndarray:
    audio, file_sr = sf.read(audio_path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if file_sr != sr:
        audio = librosa.resample(audio, orig_sr=file_sr, target_sr=sr)
    peak = max(float(np.max(np.abs(audio))), 1e-9)
    return (audio / peak * 0.9).astype(np.float32)


def build_log_spectrogram(audio: np.ndarray, sr: int, fmin: float, fmax: float, bins: int):
    n_fft = 2048
    hop_length = 512
    spec = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)) ** 2
    spec_db = librosa.power_to_db(spec, ref=np.max)
    fft_freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    freqs = np.geomspace(fmin, fmax, bins)
    log_spec = np.vstack(
        [np.interp(freqs, fft_freqs, spec_db[:, frame]) for frame in range(spec_db.shape[1])]
    ).T
    return log_spec, freqs


def format_time(seconds: float) -> str:
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def normalize_column(column: np.ndarray) -> np.ndarray:
    return np.clip((column + 70) / 70, 0, 1)


def peak_layers(energy: np.ndarray, freqs: np.ndarray, count: int = 8) -> list[tuple[float, float]]:
    candidates = []
    for i in range(1, len(energy) - 1):
        if energy[i] < 0.23:
            continue
        if energy[i] >= energy[i - 1] and energy[i] >= energy[i + 1]:
            candidates.append((float(freqs[i]), float(energy[i])))
    candidates.sort(key=lambda item: item[1], reverse=True)
    selected = []
    for freq, value in candidates:
        too_close = any(abs(1200 * np.log2(freq / chosen_freq)) < 130 for chosen_freq, _ in selected)
        if not too_close:
            selected.append((freq, value))
        if len(selected) >= count:
            break
    return sorted(selected, key=lambda item: item[0])


def estimate_voice_frequency(energy: np.ndarray, freqs: np.ndarray, low_hz: float, high_hz: float) -> float:
    mask = (freqs >= low_hz) & (freqs <= high_hz)
    if not np.any(mask):
        return float("nan")

    band_energy = energy[mask]
    band_freqs = freqs[mask]
    if float(np.max(band_energy)) < 0.18:
        return float("nan")

    peak_index = int(np.argmax(band_energy))
    left = max(0, peak_index - 2)
    right = min(len(band_energy), peak_index + 3)
    local_energy = band_energy[left:right] ** 2
    local_freqs = band_freqs[left:right]
    return float(np.sum(local_freqs * local_energy) / (np.sum(local_energy) + 1e-9))


def build_voice_tracks(spec_db: np.ndarray, freqs: np.ndarray) -> dict[str, np.ndarray]:
    tracks = {name: np.full(spec_db.shape[1], np.nan, dtype=float) for name, *_ in PARTS}
    for frame in range(spec_db.shape[1]):
        energy = normalize_column(spec_db[:, frame])
        for name, *_ in PARTS:
            low_hz, high_hz = VOICE_RANGES[name]
            tracks[name][frame] = estimate_voice_frequency(energy, freqs, low_hz, high_hz)
    return tracks


def maslin_score(layers: list[tuple[float, float]]) -> float:
    if len(layers) < 2:
        return 0.0
    best = 999.0
    for i in range(len(layers)):
        for j in range(i + 1, len(layers)):
            cents = abs(1200 * np.log2(layers[j][0] / layers[i][0]))
            best = min(best, abs(cents - 700))
    return max(0.0, 1.0 - best / 220)


def describe_overtone(overtone: float, low: float) -> str:
    if overtone > low * 0.95:
        return "明顯"
    if overtone > low * 0.72:
        return "正在形成"
    return "尚未突出"


def describe_rebuild(trend: str, maslin: float) -> str:
    if maslin > 0.62:
        return "重建趨穩"
    if trend == "rising":
        return "向上推進"
    if trend == "falling":
        return "破壞後回落"
    return "穩定維持"


def interpret_state(low: float, overtone: float, maslin: float, trend: str) -> dict[str, str]:
    if overtone > low * 0.95 and maslin > 0.55:
        return {
            "state": "圓滿聲響靠近",
            "see": "基音區和泛音區同時穩定發亮。",
            "meaning": "聲音可能正在靠近 maslin，也就是講者說的圓滿音響。",
            "listen": "請聽整團聲音有沒有變得更合、更亮、更穩。",
            "color": COLORS["gold"],
        }
    if overtone > low * 0.72:
        return {
            "state": "八部聽感浮現",
            "see": "500Hz 以上出現多條明亮橫線。",
            "meaning": "這不是多出很多人，而是自然泛音被強化後形成的聽覺效果。",
            "listen": "請聽上方像光一樣浮出的高頻聲響。",
            "color": "#f4a7ff",
        }
    if trend == "rising":
        return {
            "state": "聲音往上靠近",
            "see": "主要能量線往較高頻率移動。",
            "meaning": "這對應 Pasibutbut 由低漸升，以及破壞後再重建的進行。",
            "listen": "請聽大家不是唱旋律，而是一起把聲響往上推。",
            "color": "#ee964b",
        }
    if low > 0.34:
        return {
            "state": "四部基音穩住",
            "see": "500Hz 以下的基音區比較厚、比較穩。",
            "meaning": "這是四部聲部互相靠近與對齊的基礎。",
            "listen": "請聽低音與中音如何撐住整個聲響。",
            "color": COLORS["jade"],
        }
    return {
        "state": "聲響正在蓄積",
        "see": "能量還在進入或轉換，線條不一定清楚。",
        "meaning": "這時先不要找旋律，可以先感覺呼吸、厚度和進入方式。",
        "listen": "請聽聲音如何從鬆散慢慢聚成一團。",
        "color": COLORS["muted"],
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Pasibutbut dynamic cultural dashboard.")
    parser.add_argument("audio", help="Input audio path")
    parser.add_argument("--sr", type=int, default=16000)
    parser.add_argument("--fmin", type=float, default=70)
    parser.add_argument("--fmax", type=float, default=3000)
    parser.add_argument("--bins", type=int, default=128)
    parser.add_argument("--window", type=float, default=14)
    parser.add_argument("--font", default=None, help="Chinese font name, for example: Microsoft JhengHei")
    args = parser.parse_args()

    chosen_font = configure_chinese_font(args.font)
    if chosen_font:
        print(f"Chinese font: {chosen_font}")
    else:
        print("Warning: no CJK font found. If Chinese shows as squares, try --font \"Microsoft JhengHei\".")

    audio_path = Path(args.audio).expanduser().resolve()
    audio = load_audio(audio_path, args.sr)
    player = PlayerState(audio, args.sr)
    spec_db, freqs = build_log_spectrogram(audio, args.sr, args.fmin, args.fmax, args.bins)
    duration = player.duration
    frame_times = np.linspace(0, duration, spec_db.shape[1])
    voice_tracks = build_voice_tracks(spec_db, freqs)

    fig = plt.figure(figsize=(15, 8), dpi=115, facecolor=COLORS["bg"])
    fig.canvas.manager.set_window_title(f"Pasibutbut 聲響儀表板 - {audio_path.name}")
    fig.subplots_adjust(bottom=0.14)
    gs = GridSpec(2, 2, width_ratios=[4.4, 1.55], height_ratios=[1, 0.38], figure=fig)
    ax_spec = fig.add_subplot(gs[:, 0])
    ax_panel = fig.add_subplot(gs[0, 1])
    ax_parts = fig.add_subplot(gs[1, 1])
    ax_spec.set_facecolor("#050605")
    ax_panel.set_facecolor(COLORS["panel"])
    ax_parts.set_facecolor(COLORS["panel_alt"])

    image = ax_spec.imshow(
        spec_db,
        origin="lower",
        aspect="auto",
        extent=[0, duration, args.fmin, args.fmax],
        cmap="magma",
        vmin=-70,
        vmax=0,
        interpolation="nearest",
    )
    colorbar = fig.colorbar(image, ax=ax_spec, fraction=0.025, pad=0.015)
    colorbar.set_label("能量", color=COLORS["ink"])
    colorbar.ax.yaxis.set_tick_params(color=COLORS["muted"])
    plt.setp(colorbar.ax.get_yticklabels(), color=COLORS["muted"])
    colorbar.outline.set_edgecolor(COLORS["grid"])
    ax_spec.set_yscale("log")
    ax_spec.set_ylim(args.fmin, args.fmax)
    ax_spec.set_xlabel("時間（秒）", color=COLORS["ink"])
    ax_spec.set_ylabel("頻率（Hz）", color=COLORS["ink"])
    ax_spec.set_title(f"{audio_path.name}　空白鍵：播放/暫停　左右鍵：跳轉", color=COLORS["ink"], pad=10)
    ax_spec.set_yticks([80, 110, 220, 330, 500, 880, 1760, 2640])
    ax_spec.get_yaxis().set_major_formatter(plt.ScalarFormatter())
    ax_spec.axhspan(args.fmin, 500, color="#7ccba2", alpha=0.055)
    ax_spec.axhspan(700, args.fmax, color="#f4a7ff", alpha=0.045)
    ax_spec.axhline(330, color=COLORS["red"], linewidth=1.4)
    ax_spec.axhline(500, color=COLORS["jade"], linewidth=1.4)
    ax_spec.text(duration * 0.992, 330, "基準線", color=COLORS["red"], ha="right", va="bottom", fontsize=10)
    ax_spec.text(duration * 0.992, 500, "500Hz", color=COLORS["jade"], ha="right", va="bottom", fontsize=10)
    ax_spec.text(duration * 0.985, 120, "基音區", color=COLORS["jade"], ha="right", va="center", fontsize=10)
    ax_spec.text(duration * 0.985, 980, "泛音區", color="#f4a7ff", ha="right", va="center", fontsize=10)
    ax_spec.grid(True, color=COLORS["grid"], alpha=0.5, linewidth=0.7)
    ax_spec.tick_params(colors=COLORS["muted"])
    for spine in ax_spec.spines.values():
        spine.set_color(COLORS["grid"])
    playhead = ax_spec.axvline(0, color="white", linewidth=2.2)
    voice_lines = {}
    voice_dots = {}
    voice_labels = {}
    for name, vowel, _role, color in PARTS:
        (line,) = ax_spec.plot([], [], color=color, linewidth=2.0, alpha=0.9)
        (dot,) = ax_spec.plot([], [], marker="o", markersize=7, color=color, markeredgecolor=COLORS["ink"], markeredgewidth=0.7)
        label = ax_spec.text(0, 0, f"{name} {vowel}", color=color, fontsize=9, fontweight="bold", va="center")
        voice_lines[name] = line
        voice_dots[name] = dot
        voice_labels[name] = label

    ax_panel.axis("off")
    title_text = ax_panel.text(0, 1.0, "Pasibutbut 聲響儀表板", color=COLORS["gold"], fontsize=15, fontweight="bold", va="top")
    time_text = ax_panel.text(0, 0.92, "0:00 暫停", color=COLORS["ink"], fontsize=13, fontweight="bold", va="top")
    state_text = ax_panel.text(0, 0.82, "", color=COLORS["gold"], fontsize=18, fontweight="bold", va="top", wrap=True)
    see_text = ax_panel.text(0, 0.70, "", color=COLORS["ink"], fontsize=11, va="top", wrap=True)
    meaning_text = ax_panel.text(0, 0.58, "", color=COLORS["ink"], fontsize=11, va="top", wrap=True)
    guide_text = ax_panel.text(0, 0.44, "", color=COLORS["ink"], fontsize=11, va="top", wrap=True)
    metric_texts = {
        "overtone": ax_panel.text(0, 0.30, "", color=COLORS["muted"], fontsize=10, va="top"),
        "maslin": ax_panel.text(0, 0.23, "", color=COLORS["muted"], fontsize=10, va="top"),
        "cycle": ax_panel.text(0, 0.16, "", color=COLORS["muted"], fontsize=10, va="top"),
        "mashal": ax_panel.text(0, 0.09, "", color=COLORS["muted"], fontsize=10, va="top"),
    }

    ax_parts.axis("off")
    ax_parts.text(0.02, 1.02, "四部聲部與母音", color=COLORS["gold"], fontsize=12, fontweight="bold", va="bottom")
    part_readouts = {}
    for index, (name, vowel, role, color) in enumerate(PARTS):
        y = 0.85 - index * 0.22
        ax_parts.text(0.02, y, name, color=color, fontsize=11, fontweight="bold", va="center")
        ax_parts.text(0.52, y, f"{vowel} / {role}", color=COLORS["ink"], fontsize=10, va="center")
        part_readouts[name] = ax_parts.text(0.98, y, "-- Hz", color=color, fontsize=10, ha="right", va="center")
    ax_parts.text(0.02, -0.02, "四部基音 + 自然泛音 → 八部聽感", color=COLORS["muted"], fontsize=10, va="bottom")

    slider_ax = fig.add_axes([0.11, 0.055, 0.64, 0.028])
    time_slider = Slider(slider_ax, "Time", 0, duration, valinit=0, color="#7ccba2")
    time_slider.label.set_text("時間")
    time_slider.label.set_color(COLORS["ink"])
    time_slider.valtext.set_color(COLORS["ink"])
    slider_ax.set_facecolor(COLORS["panel"])
    is_dragging = {"value": False}
    previous_centroid = {"value": None}

    if args.window > 0:
        ax_spec.set_xlim(0, min(duration, args.window))
    else:
        ax_spec.set_xlim(0, duration)

    def update(_frame):
        current = player.current_time()
        frame = int(np.clip((current / duration) * spec_db.shape[1], 0, spec_db.shape[1] - 1))
        energy = normalize_column(spec_db[:, frame])
        low = float(np.mean(energy[(freqs >= 80) & (freqs <= 500)]))
        overtone = float(np.mean(energy[(freqs >= 700) & (freqs <= 2200)]))
        centroid = float(np.sum(freqs * energy) / (np.sum(energy) + 1e-9))
        layers = peak_layers(energy, freqs, count=8)
        maslin = maslin_score(layers)

        trend = "stable"
        if previous_centroid["value"] is not None:
            delta = centroid - previous_centroid["value"]
            if delta > 18:
                trend = "rising"
            elif delta < -18:
                trend = "falling"
        previous_centroid["value"] = centroid

        step = min(6, max(1, int((current / duration) * 6) + 1))
        phase = "I" if current / duration < 0.22 else "II" if current / duration < 0.68 else "III" if current / duration < 0.84 else "IV"
        overtone_label = describe_overtone(overtone, low)
        state = interpret_state(low, overtone, maslin, trend)

        if not is_dragging["value"]:
            time_slider.set_val(current)
        playhead.set_xdata([current, current])
        time_text.set_text(f"{format_time(current)} {'播放中' if player.playing else '暫停'}")
        state_text.set_text(state["state"])
        state_text.set_color(state["color"])
        see_text.set_text(f"看見：{state['see']}")
        meaning_text.set_text(f"理解：{state['meaning']}")
        guide_text.set_text(f"聽法：{state['listen']}")
        metric_texts["overtone"].set_text(f"八部聽感 / 泛音幻象：{overtone_label}（{overtone * 100:4.0f}%）")
        metric_texts["maslin"].set_text(f"maslin 圓滿感：{maslin * 100:4.0f}%")
        metric_texts["cycle"].set_text(f"四階段複音模式：Phase {phase} / 第 {step} 次循環")
        metric_texts["mashal"].set_text("mashal：請留意第 5 次尾聲的結束提示" if step == 5 else "mashal：尚未到提示位置")

        if args.window > 0:
            left = max(0, current - args.window * 0.35)
            right = min(duration, left + args.window)
            if right - left < args.window:
                left = max(0, right - args.window)
            ax_spec.set_xlim(left, right)
        else:
            left = 0
            right = duration
            ax_spec.set_xlim(0, duration)

        visible = (frame_times >= left) & (frame_times <= right)
        for name, vowel, _role, _color in PARTS:
            track = voice_tracks[name]
            voice_lines[name].set_data(frame_times[visible], track[visible])
            current_freq = track[frame]
            if np.isfinite(current_freq):
                voice_dots[name].set_data([current], [current_freq])
                label_x = min(right - 0.15, current + max(0.15, (right - left) * 0.018))
                voice_labels[name].set_position((label_x, current_freq))
                voice_labels[name].set_text(f"{name} {vowel}")
                voice_labels[name].set_visible(True)
                part_readouts[name].set_text(f"{current_freq:4.0f} Hz")
            else:
                voice_dots[name].set_data([], [])
                voice_labels[name].set_visible(False)
                part_readouts[name].set_text("-- Hz")

        return [
            playhead,
            time_text,
            state_text,
            see_text,
            meaning_text,
            guide_text,
            *metric_texts.values(),
            *voice_lines.values(),
            *voice_dots.values(),
            *voice_labels.values(),
            *part_readouts.values(),
        ]

    def on_key(event):
        if event.key == " ":
            player.toggle()
        elif event.key == "right":
            player.seek(player.current_time() + 5)
        elif event.key == "left":
            player.seek(player.current_time() - 5)

    def on_slider_change(value):
        if is_dragging["value"]:
            player.seek(float(value))

    def on_mouse_press(event):
        if event.inaxes == slider_ax:
            is_dragging["value"] = True

    def on_mouse_release(_event):
        if is_dragging["value"]:
            is_dragging["value"] = False
            player.seek(float(time_slider.val))

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("button_press_event", on_mouse_press)
    fig.canvas.mpl_connect("button_release_event", on_mouse_release)
    fig.canvas.mpl_connect("close_event", lambda _event: player.close())
    time_slider.on_changed(on_slider_change)

    animation = FuncAnimation(fig, update, interval=80, blit=False, cache_frame_data=False)
    fig._pasibutbut_dashboard_animation = animation
    player.play()
    plt.show()
    player.close()


if __name__ == "__main__":
    main()
