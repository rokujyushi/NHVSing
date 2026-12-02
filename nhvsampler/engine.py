"""resampler の合成本体。モデルの管理(遅延読み込み・切り替え)と 1 ノート分の合成を行う。

1 ノートの流れ:
  1. どのモデルを使うか決める(Hm フラグ > 音源フォルダの nhvsampler.yaml > config の default_model)
  2. 原音からモデルの MelSpec で mel と F0 を取る(キャッシュあり。g フラグはここで効く)
  3. 出力の各フレームが原音のどの時刻にあたるかを決め(子音は velocity で伸縮、残りは伸ばすかループ)、
     mel をフレーム間で線形補間して並べ直す
  4. 音高 = ノートの音高 + ピッチベンド + t フラグ + modulation × 原音の揺れ
  5. ボコーダーで合成 → 音量・P(ピーク正規化)→ 出力サンプルレートへ変換して書き出す

フラグ:
  g   フォルマントシフト(100 で 1 半音、正で低く太い声)     t   音高の微調整(cent)
  P   ピーク正規化の強さ 0–100(既定は config の P)            G   キャッシュを作り直す
  He  伸ばしきれない分をループ(往復)で埋める(既定は伸縮)  Hm  モデル番号(config の models の順、0 始まり)
"""
import os
import threading

import librosa
import numpy as np
import soundfile as sf
import yaml

from .backends import load_vocoder
from .features import get_features
from .utau import ResampleArgs

EDGE_FRAMES = 8             # 出力の前後に余分に合成して切り落とすフレーム数(端の不自然さを避ける)
VOICEBANK_CONFIG = 'nhvsampler.yaml'


class Engine:
    def __init__(self, config_path: str):
        self.config_path = os.path.abspath(config_path)
        self.base = os.path.dirname(self.config_path)
        with open(self.config_path, encoding='utf-8') as f:
            self.cfg = yaml.safe_load(f) or {}
        self.entries = {m['name']: m for m in self.cfg.get('models', [])}
        self.order = [m['name'] for m in self.cfg.get('models', [])]
        if not self.order:
            raise ValueError(f'{config_path}: models が空です')
        self.default_model = self.cfg.get('default_model') or self.order[0]
        if self.default_model not in self.entries:
            raise ValueError(f'default_model {self.default_model} が models にありません')
        self.device = self.cfg.get('device', 'cpu')
        self.threads = int(self.cfg.get('threads', 0))
        cd = self.cfg.get('cache_dir')
        self.cache_dir = os.path.normpath(os.path.join(self.base, cd)) if cd else None
        self.out_sr = int(self.cfg.get('output_sample_rate', 44100))
        self.f0_method = self.cfg.get('f0_extractor', 'harvest')
        self.f0_range = tuple(self.cfg.get('f0_range', [50.0, 1100.0]))
        self.default_flags = {k: float(v) for k, v in (self.cfg.get('default_flags') or {}).items()}
        self.max_loaded = int(self.cfg.get('max_loaded_models', 0))   # 0 = 無制限
        self._models: dict = {}
        self._models_lock = threading.Lock()
        if self.threads:
            try:
                import torch
                torch.set_num_threads(self.threads)
            except ImportError:
                pass

    # ── モデル管理 ──────────────────────────────────────────────────────────────
    def get_model(self, name: str):
        with self._models_lock:
            if name in self._models:
                voc = self._models.pop(name)
                self._models[name] = voc             # 最近使った順に並べ直す
                return voc
            if name not in self.entries:
                raise KeyError(f'モデル {name} は config にありません(あるもの: {", ".join(self.order)})')
            if self.max_loaded and len(self._models) >= self.max_loaded:
                self._models.pop(next(iter(self._models)))   # いちばん古いものを解放
            voc = load_vocoder(self.entries[name], self.base, self.device, self.threads)
            self._models[name] = voc
            print(f'[nhvsampler] loaded {name} ({voc.format}, {voc.sample_rate} Hz / hop {voc.hop_size}, '
                  f'{voc.spec.style} mel {voc.spec.num_mels}, log{voc.spec.log_base})', flush=True)
            return voc

    def set_default(self, name: str):
        if name not in self.entries:
            raise KeyError(f'モデル {name} は config にありません')
        self.default_model = name

    def list_models(self):
        return [{'index': i, 'name': n, 'loaded': n in self._models, 'default': n == self.default_model,
                 'format': self.entries[n].get('format', 'auto')} for i, n in enumerate(self.order)]

    def pick_model(self, args: ResampleArgs) -> str:
        if 'Hm' in args.flags:
            i = int(args.flags['Hm'])
            if not 0 <= i < len(self.order):
                raise IndexError(f'Hm{i}: モデル番号は 0–{len(self.order) - 1}')
            return self.order[i]
        vb = find_voicebank_config(args.in_file)
        if vb and vb.get('model'):
            return vb['model']
        return self.default_model

    # ── 合成 ────────────────────────────────────────────────────────────────────
    def resample(self, args: ResampleArgs) -> dict:
        flags = {**self.default_flags, **args.flags}
        name = self.pick_model(args)
        voc = self.get_model(name)
        spec = voc.spec
        fps = spec.sample_rate / spec.hop_size

        mel, f0_src = get_features(args.in_file, spec, formant_shift=flags.get('g', 0.0) / 100.0,
                                   f0_method=self.f0_method, f0_range=self.f0_range,
                                   cache_dir=self.cache_dir, force='G' in flags)
        n_src = len(mel)
        src_ms = n_src / fps * 1000.0
        out_ms = max(args.length, 0.0)
        n_out = int(round(out_ms / 1000.0 * self.out_sr))
        if n_out == 0 or n_src == 0:
            write_wav(args.out_file, np.zeros(n_out, np.float32), self.out_sr)
            return {'model': name, 'samples': n_out}

        # 出力フレーム k(前後に EDGE_FRAMES の余白)→ 原音の時刻[ms]
        n_frames = int(np.ceil(out_ms / 1000.0 * fps)) + 2 * EDGE_FRAMES
        t_out = (np.arange(n_frames) - EDGE_FRAMES) / fps * 1000.0
        t_src = map_time(t_out, args, src_ms, loop='He' in flags)
        pos = np.clip(t_src / 1000.0 * fps, 0, n_src - 1)
        mel_out = interp_frames(mel, pos)

        # 音高
        midi = pitch_curve(t_out, args, flags.get('t', 0.0))
        if args.modulation:
            midi = midi + args.modulation / 100.0 * source_deviation(f0_src, pos)
        f0_out = (440.0 * 2.0 ** ((midi - 69.0) / 12.0)).astype(np.float32)
        uv_out = None
        if voc.use_uv and self.f0_method != 'none':
            uv_out = (f0_src[np.round(pos).astype(int)] <= 0).astype(np.float32)

        with voc.lock:                              # 同じモデルへの同時推論は順番に
            wav = voc.infer(mel_out, f0_out, uv_out)
        start = EDGE_FRAMES * spec.hop_size
        wav = wav[start:start + int(np.ceil(out_ms / 1000.0 * spec.sample_rate))]

        wav = wav * (args.volume / 100.0)
        wav = peak_normalize(wav, flags.get('P', 0.0))
        if spec.sample_rate != self.out_sr:
            wav = librosa.resample(wav, orig_sr=spec.sample_rate, target_sr=self.out_sr)
        wav = np.pad(wav, (0, max(0, n_out - len(wav))))[:n_out]
        write_wav(args.out_file, wav, self.out_sr)
        return {'model': name, 'samples': n_out}


# ── 時間・音高の計算 ────────────────────────────────────────────────────────────────
def map_time(t_out: np.ndarray, a: ResampleArgs, src_ms: float, loop: bool = False) -> np.ndarray:
    """出力の時刻[ms] → 原音の時刻[ms]。子音部は velocity で伸縮、残り(母音部)は足りなければ
    伸ばす(loop=True なら往復ループ)、余るなら等速のまま末尾を使わない。"""
    start = min(max(a.offset, 0.0), src_ms)
    end = start - a.cutoff if a.cutoff < 0 else src_ms - a.cutoff
    end = min(max(end, start), src_ms)
    cons = min(max(a.consonant, 0.0), end - start)
    rate = 2.0 ** (1.0 - a.velocity / 100.0)        # 出力側の子音の長さ = cons × rate
    out_cons = cons * rate
    rem_src = end - (start + cons)
    rem_out = max(a.length - out_cons, 0.0)

    t = np.asarray(t_out, dtype=np.float64)
    src = np.empty_like(t)
    head = t < out_cons
    src[head] = start + t[head] / rate
    u = np.maximum(t[~head] - out_cons, 0.0)
    if rem_src <= 0:
        src[~head] = start + cons
    elif rem_out > rem_src and loop:
        ph = np.mod(u, 2.0 * rem_src)
        src[~head] = start + cons + np.where(ph < rem_src, ph, 2.0 * rem_src - ph)
    elif rem_out > rem_src:
        src[~head] = start + cons + u * (rem_src / rem_out)
    else:
        src[~head] = start + cons + u
    return np.clip(src, start, end)


def pitch_curve(t_out: np.ndarray, a: ResampleArgs, cents: float = 0.0) -> np.ndarray:
    """各フレームの音高[MIDI]。ピッチベンドは出力の先頭から 4 分音符の 1/96 ごとの点。"""
    midi = np.full(len(t_out), a.pitch + cents / 100.0, dtype=np.float64)
    if a.pitchbend:
        pb = np.asarray(a.pitchbend, dtype=np.float64)
        t_pb = np.arange(len(pb)) * (60000.0 / (96.0 * a.tempo))
        midi += np.interp(t_out, t_pb, pb) / 100.0
    return midi


def source_deviation(f0_src: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """原音の音高の揺れ[半音](有声部の中央値からの差、無声部は補間)を出力フレームへ。"""
    voiced = f0_src > 0
    if voiced.sum() < 2:
        return np.zeros(len(pos))
    idx = np.arange(len(f0_src))
    semi = 12.0 * np.log2(np.where(voiced, f0_src, 1.0) / 440.0)
    semi = np.interp(idx, idx[voiced], semi[voiced])
    semi -= np.median(semi[voiced])
    return np.interp(pos, idx, semi)


def interp_frames(x: np.ndarray, pos: np.ndarray) -> np.ndarray:
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, len(x) - 1)
    w = (pos - i0)[:, None].astype(np.float32)
    return (x[i0] * (1.0 - w) + x[i1] * w).astype(np.float32)


def peak_normalize(wav: np.ndarray, strength: float, target_db: float = -6.0) -> np.ndarray:
    """strength(0–100)の割合でピークを target_db へ寄せる(0 で何もしない)。"""
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if strength <= 0 or peak < 1e-4:
        return wav
    gain = (10.0 ** (target_db / 20.0) / peak) ** (min(strength, 100.0) / 100.0)
    return wav * gain


def write_wav(path: str, wav: np.ndarray, sr: int):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    sf.write(path, np.clip(wav, -1.0, 1.0), sr, subtype='PCM_16')


def find_voicebank_config(in_file: str, max_up: int = 3) -> dict | None:
    """原音のフォルダから上へ(character.txt のあるフォルダまで、最大 max_up 階層)nhvsampler.yaml を探す。"""
    d = os.path.dirname(os.path.abspath(in_file))
    for _ in range(max_up + 1):
        p = os.path.join(d, VOICEBANK_CONFIG)
        if os.path.exists(p):
            with open(p, encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        if os.path.exists(os.path.join(d, 'character.txt')):
            return None
        parent = os.path.dirname(d)
        if parent == d:
            return None
        d = parent
    return None
