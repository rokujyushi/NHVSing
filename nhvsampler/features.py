"""原音 wav → (mel, F0)。mel の計算はボコーダーごとの MelSpec に従い、結果は npz にキャッシュする。

mel の流儀は 2 つ:
  diffsinger : center=False、左右を (win-hop)//2 だけ reflect pad(nvSTFT / pc-nsf-hifigan と同じ)。
               log の底は e(新しい音源)か 10(古い DiffSinger 音源)、下限 1e-5。
  nnsvs      : librosa.stft center=True(reflect)。log10、下限 eps(parallel_wavegan の logmelfilterbank)。
どちらも librosa の mel フィルタ(既定 slaney)。preprocess.py / preprocess_nnsvs.py と同じ計算。

g フラグ(フォルマントシフト)は DiffSinger の keyshift と同じ方法で入れる: n_fft と窓長を
2^(-g/1200) 倍にして STFT を取り、元の bin 数に切り詰めて元の mel フィルタに通す。g>0 でフォルマントが下がる。
"""
import hashlib
import os
from dataclasses import dataclass, asdict

import librosa
import numpy as np
import soundfile as sf

CACHE_VERSION = 1


@dataclass(frozen=True)
class MelSpec:
    style: str              # 'diffsinger' | 'nnsvs'
    sample_rate: int
    hop_size: int
    fft_size: int
    win_size: int
    num_mels: int
    fmin: float
    fmax: float
    log_base: str = 'e'     # 'e' | '10'
    eps: float = 1e-5
    htk: bool = False       # mel_scale: htk

    def __post_init__(self):
        assert self.style in ('diffsinger', 'nnsvs'), self.style
        assert self.log_base in ('e', '10'), self.log_base

    def key(self) -> str:
        """キャッシュのファイル名に使う短いハッシュ(同じ仕様のモデルはキャッシュを共有する)。"""
        s = repr(sorted(asdict(self).items()))
        return hashlib.sha1(s.encode()).hexdigest()[:10]


def _mel_basis(spec: MelSpec, _cache={}):
    k = (spec.sample_rate, spec.fft_size, spec.num_mels, spec.fmin, spec.fmax, spec.htk)
    if k not in _cache:
        _cache[k] = librosa.filters.mel(sr=spec.sample_rate, n_fft=spec.fft_size, n_mels=spec.num_mels,
                                        fmin=spec.fmin, fmax=spec.fmax, htk=spec.htk)
    return _cache[k]


def wav_to_mel(y: np.ndarray, spec: MelSpec, formant_shift: float = 0.0) -> np.ndarray:
    """y: モデルの sample_rate の波形 → mel [T, num_mels]。formant_shift は半音(正でフォルマントが下がる)。"""
    factor = 2.0 ** (-formant_shift / 12.0)
    n_fft = int(round(spec.fft_size * factor))
    win = int(round(spec.win_size * factor))
    hop = spec.hop_size
    y = y.astype(np.float64)
    if spec.style == 'diffsinger':
        pad_l = (win - hop) // 2
        pad_r = max((win - hop + 1) // 2, win - len(y) - pad_l)
        if len(y) <= max(pad_l, pad_r):         # reflect pad は信号より長く取れない
            y = np.pad(y, (0, max(pad_l, pad_r) + 1 - len(y)))
        yp = np.pad(y, (pad_l, pad_r), mode='reflect')
        stft = librosa.stft(yp, n_fft=n_fft, hop_length=hop, win_length=win, window='hann', center=False)
    else:
        stft = librosa.stft(y, n_fft=n_fft, hop_length=hop, win_length=win, window='hann', pad_mode='reflect')
    mag = np.abs(stft)
    n_bins = spec.fft_size // 2 + 1
    if mag.shape[0] < n_bins:
        mag = np.pad(mag, ((0, n_bins - mag.shape[0]), (0, 0)))
    mag = mag[:n_bins]
    if win != spec.win_size:
        mag = mag * (spec.win_size / win)       # 窓が長いほど振幅が大きくなる分を戻す
    mel = _mel_basis(spec) @ mag
    mel = np.maximum(spec.eps, mel)
    mel = np.log10(mel) if spec.log_base == '10' else np.log(mel)
    return mel.T.astype(np.float32)


def extract_f0(y: np.ndarray, sr: int, hop: int, n_frames: int, method: str = 'harvest',
               f0_min: float = 50.0, f0_max: float = 1100.0) -> np.ndarray:
    """F0[Hz](0=無声)を mel と同じフレーム数で返す。method: harvest / dio / none。"""
    if method == 'none':
        return np.zeros(n_frames, dtype=np.float32)
    import pyworld
    x = y.astype(np.float64)
    period = 1000.0 * hop / sr
    if method == 'harvest':
        f0, t = pyworld.harvest(x, sr, f0_floor=f0_min, f0_ceil=f0_max, frame_period=period)
    elif method == 'dio':
        f0, t = pyworld.dio(x, sr, f0_floor=f0_min, f0_ceil=f0_max, frame_period=period)
        f0 = pyworld.stonemask(x, f0, t, sr)
    else:
        raise ValueError(f'unknown f0 extractor: {method}')
    f0 = np.asarray(f0, dtype=np.float32)
    if len(f0) < n_frames:
        f0 = np.pad(f0, (0, n_frames - len(f0)))
    return f0[:n_frames]


def load_wav(path: str, sr: int) -> np.ndarray:
    y, fs = sf.read(path, dtype='float32', always_2d=True)
    y = y.mean(axis=1)
    if fs != sr:
        y = librosa.resample(y, orig_sr=fs, target_sr=sr)
    return y.astype(np.float32)


def _cache_path(wav_path: str, tag: str, cache_dir: str | None) -> str:
    if cache_dir:
        h = hashlib.sha1(os.path.abspath(wav_path).encode('utf-8')).hexdigest()[:12]
        stem = os.path.splitext(os.path.basename(wav_path))[0]
        return os.path.join(cache_dir, f'{stem}_{h}_{tag}.nhvs.npz')
    return os.path.splitext(wav_path)[0] + f'_{tag}.nhvs.npz'


def get_features(wav_path: str, spec: MelSpec, formant_shift: float = 0.0, f0_method: str = 'harvest',
                 f0_range=(50.0, 1100.0), cache_dir: str | None = None, force: bool = False):
    """(mel[T,C], f0[T]) を返す。キャッシュは原音の更新時刻とサイズが変わったら作り直す。"""
    st = os.stat(wav_path)
    stamp = np.array([st.st_mtime_ns, st.st_size, CACHE_VERSION], dtype=np.int64)
    g_tag = f'_g{formant_shift:+.2f}' if formant_shift else ''
    tag = f'{spec.key()}{g_tag}_{f0_method}'
    path = _cache_path(wav_path, tag, cache_dir)
    if not force and os.path.exists(path):
        try:
            with np.load(path) as z:
                if np.array_equal(z['stamp'], stamp):
                    return z['mel'], z['f0']
        except Exception:
            pass                                # 壊れたキャッシュは作り直す
    y = load_wav(wav_path, spec.sample_rate)
    mel = wav_to_mel(y, spec, formant_shift)
    f0 = extract_f0(y, spec.sample_rate, spec.hop_size, len(mel), f0_method, *f0_range)
    try:
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        tmp = path + '.tmp.npz'
        np.savez(tmp, mel=mel, f0=f0, stamp=stamp)
        os.replace(tmp, path)                   # 並列に呼ばれても半端なファイルを読ませない
    except OSError:
        pass                                    # 書けない場所なら毎回計算する
    return mel, f0
