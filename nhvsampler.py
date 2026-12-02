"""NHVSampler — UTAU 向けのニューラルボコーダー resampler(hifisampler と同じ「常駐サーバー + 軽いクライアント」)。

原音 wav から mel を取り、UTAU の指定どおりに時間伸縮と音高付けをしてボコーダーで作り直す。サーバーが
モデルを読み込んだまま待つので、ノートごとにモデルを読み直さない。ボコーダーは nhvsampler_config.yaml に
並べたものから選ぶ(ノートごとのフラグ Hm、音源ごとの nhvsampler.yaml、サーバーの既定の順に優先)。

    python nhvsampler.py server               常駐サーバー(--config で設定ファイルを変える)
    python nhvsampler.py <in> <out> ...       UTAU から呼ぶ側。引数をサーバーへ送る(つながらなければ起動する)
    python nhvsampler.py use <model>          サーバーの既定モデルを切り替える(models で一覧)
    python nhvsampler.py run <in> <out> ...   サーバーなしで 1 回だけ合成(確認用。毎回モデルを読む)

クライアントとして動くときは標準ライブラリしか読まない(numpy / torch などはサーバー側だけ)。
UTAU の resampler 欄には exe が要るので、クライアントを exe にする:
    pyinstaller --onefile --exclude-module numpy --exclude-module torch --exclude-module librosa \\
                --exclude-module yaml --exclude-module onnxruntime nhvsampler.py
exe の隣に nhvsampler_config.yaml を置き、その python: にサーバーを動かす Python を書く。

読めるボコーダーの形式:
  diffsinger : vocoder.yaml + *.onnx(OpenUtau / DiffSinger のボコーダーパッケージ。pc-nsf-hifigan など)
  nnsvs      : vocoder_model.yaml + vocoder_model.pth(nnsvs の packed model。export_nnsvs.py の出力)
  nhvsing    : 学習スナップショット(*.pth)+ 学習 config(config_v3_2.yaml など)
  onnx       : export.py の NHVSing ONNX 単体(mel の仕様は config か mel で与える)

resampler の引数(時間は ms):
  <in> <out> <音名> <velocity> <flags> <offset> <length> <consonant> <cutoff> <volume> <modulation> <!tempo> <pitchbend>
フラグ:
  g   フォルマントシフト(100 で 1 半音、正で低く太い声)     t   音高の微調整(cent)
  P   ピーク正規化の強さ 0–100(既定は config の P)            G   キャッシュを作り直す
  He  伸ばしきれない分をループ(往復)で埋める(既定は伸縮)  Hm  モデル番号(config の models の順、0 始まり)
"""
import hashlib
import importlib
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from dataclasses import dataclass, field, asdict

FROZEN = getattr(sys, 'frozen', False)
HERE = os.path.dirname(os.path.abspath(sys.executable if FROZEN else __file__))
CONFIG_NAME = 'nhvsampler_config.yaml'
VOICEBANK_CONFIG = 'nhvsampler.yaml'
CACHE_VERSION = 1
EDGE_FRAMES = 8             # 出力の前後に余分に合成して切り落とすフレーム数(端の不自然さを避ける)

np = librosa = sf = yaml = None


def load_deps():
    """サーバー側で使う重いライブラリを読む(クライアントでは読まない)。"""
    global np, librosa, sf, yaml
    if np is None:
        import numpy as np, librosa, soundfile as sf, yaml   # noqa: E401
        globals().update(np=np, librosa=librosa, sf=sf, yaml=yaml)


def default_config():
    return os.environ.get('NHVSAMPLER_CONFIG', os.path.join(HERE, CONFIG_NAME))


# ════════════════════════════════════════════════════════════════════════════════════════
#  UTAU の引数
# ════════════════════════════════════════════════════════════════════════════════════════
_B64_IDX = {c: i for i, c in enumerate('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/')}
_NOTES = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}


def note_to_midi(s: str) -> float:
    """'A4' → 69、'C#4' → 61、'Db4' → 61。"""
    m = re.fullmatch(r'([A-Ga-g])([#b]?)(-?\d+)', s.strip())
    if not m:
        raise ValueError(f'音名を読めません: {s!r}')
    n = _NOTES[m.group(1).upper()] + {'#': 1, 'b': -1, '': 0}[m.group(2)]
    return float((int(m.group(3)) + 1) * 12 + n)


def decode_pitchbend(s: str) -> list:
    """2 文字 1 点(12bit 符号付き、cent)の base64。'#n#' は直前の値を n 回繰り返す。"""
    out = []
    for i, part in enumerate(s.split('#')):
        if i % 2 == 1:
            if part and out:
                out.extend([out[-1]] * int(part))
            continue
        for j in range(0, len(part) - 1, 2):
            v = _B64_IDX[part[j]] * 64 + _B64_IDX[part[j + 1]]
            out.append(v - 4096 if v >= 2048 else v)
    return out


def parse_flags(s: str) -> dict:
    """'g-5t10P86He' → {'g': -5, 't': 10, 'P': 86, 'He': 0}。
    フラグ名は H + 1 文字(He / Hm、hifisampler と同じ流儀)か英字 1 文字、値は省略可(省略時 0)。"""
    return {m.group(1): float(m.group(2)) if m.group(2) else 0.0
            for m in re.finditer(r'(H[A-Za-z]|[A-Za-z])([+-]?\d+(?:\.\d+)?)?', s or '')}


@dataclass
class ResampleArgs:
    in_file: str
    out_file: str
    pitch: float                    # MIDI ノート番号
    velocity: float = 100.0         # 子音速度(100 で等倍、200 で子音が半分の長さ)
    flags: dict = field(default_factory=dict)
    offset: float = 0.0
    length: float = 0.0
    consonant: float = 0.0
    cutoff: float = 0.0             # 負なら offset からの長さ、正なら末尾から削る量
    volume: float = 100.0
    modulation: float = 0.0
    tempo: float = 120.0
    pitchbend: list = field(default_factory=list)   # 4 分音符の 1/96 ごとの cent

    @classmethod
    def from_argv(cls, argv):
        if len(argv) < 2:
            raise ValueError('usage: <in> <out> <pitch> <velocity> <flags> <offset> <length> <consonant> '
                             '<cutoff> <volume> <modulation> <tempo> <pitchbend>')
        a = list(argv) + [''] * (13 - len(argv))
        num = lambda s, d: float(s) if s not in ('', None) else d
        return cls(in_file=a[0], out_file=a[1], pitch=note_to_midi(a[2]) if a[2] else 60.0,
                   velocity=num(a[3], 100.0), flags=parse_flags(a[4]), offset=num(a[5], 0.0),
                   length=num(a[6], 0.0), consonant=num(a[7], 0.0), cutoff=num(a[8], 0.0),
                   volume=num(a[9], 100.0), modulation=num(a[10], 0.0),
                   tempo=num(a[11].lstrip('!'), 120.0), pitchbend=decode_pitchbend(a[12]) if a[12] else [])


# ════════════════════════════════════════════════════════════════════════════════════════
#  特徴量(原音 → mel, F0)
#  diffsinger : center=False、左右を (win-hop)//2 reflect pad(nvSTFT / pc-nsf-hifigan)。log の底 e か 10、下限 1e-5
#  nnsvs      : librosa.stft center=True(reflect)。log10、下限 eps(parallel_wavegan の logmelfilterbank)
#  どちらも preprocess.py / preprocess_nnsvs.py と同じ計算。g フラグは DiffSinger の keyshift と同じ方法:
#  n_fft と窓長を 2^(-shift/12) 倍にして STFT を取り、元の bin 数に切り詰めて元の mel フィルタに通す。
# ════════════════════════════════════════════════════════════════════════════════════════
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
    htk: bool = False

    def __post_init__(self):
        assert self.style in ('diffsinger', 'nnsvs'), self.style
        assert self.log_base in ('e', '10'), self.log_base

    def key(self) -> str:
        """キャッシュのファイル名に使う短いハッシュ(同じ仕様のモデルはキャッシュを共有する)。"""
        return hashlib.sha1(repr(sorted(asdict(self).items())).encode()).hexdigest()[:10]


_mel_bases = {}


def wav_to_mel(y, spec: MelSpec, formant_shift: float = 0.0):
    """y: モデルの sample_rate の波形 → mel [T, num_mels]。formant_shift は半音(正でフォルマントが下がる)。"""
    factor = 2.0 ** (-formant_shift / 12.0)
    n_fft, win, hop = int(round(spec.fft_size * factor)), int(round(spec.win_size * factor)), spec.hop_size
    y = y.astype(np.float64)
    if spec.style == 'diffsinger':
        pad_l = (win - hop) // 2
        pad_r = max((win - hop + 1) // 2, win - len(y) - pad_l)
        if len(y) <= max(pad_l, pad_r):         # reflect pad は信号より長く取れない
            y = np.pad(y, (0, max(pad_l, pad_r) + 1 - len(y)))
        stft = librosa.stft(np.pad(y, (pad_l, pad_r), mode='reflect'), n_fft=n_fft, hop_length=hop,
                            win_length=win, window='hann', center=False)
    else:
        stft = librosa.stft(y, n_fft=n_fft, hop_length=hop, win_length=win, window='hann', pad_mode='reflect')
    mag = np.abs(stft)
    n_bins = spec.fft_size // 2 + 1
    mag = np.pad(mag, ((0, max(0, n_bins - mag.shape[0])), (0, 0)))[:n_bins]
    if win != spec.win_size:
        mag = mag * (spec.win_size / win)       # 窓が長いほど振幅が大きくなる分を戻す
    k = (spec.sample_rate, spec.fft_size, spec.num_mels, spec.fmin, spec.fmax, spec.htk)
    if k not in _mel_bases:
        _mel_bases[k] = librosa.filters.mel(sr=spec.sample_rate, n_fft=spec.fft_size, n_mels=spec.num_mels,
                                            fmin=spec.fmin, fmax=spec.fmax, htk=spec.htk)
    mel = np.maximum(spec.eps, _mel_bases[k] @ mag)
    return (np.log10(mel) if spec.log_base == '10' else np.log(mel)).T.astype(np.float32)


def extract_f0(y, sr, hop, n_frames, method='harvest', f0_min=50.0, f0_max=1100.0):
    """F0[Hz](0=無声)を mel と同じフレーム数で。method: harvest / dio / none。"""
    if method == 'none':
        return np.zeros(n_frames, dtype=np.float32)
    import pyworld
    x, period = y.astype(np.float64), 1000.0 * hop / sr
    if method == 'harvest':
        f0, _ = pyworld.harvest(x, sr, f0_floor=f0_min, f0_ceil=f0_max, frame_period=period)
    elif method == 'dio':
        f0, t = pyworld.dio(x, sr, f0_floor=f0_min, f0_ceil=f0_max, frame_period=period)
        f0 = pyworld.stonemask(x, f0, t, sr)
    else:
        raise ValueError(f'unknown f0 extractor: {method}')
    f0 = np.asarray(f0, dtype=np.float32)
    return np.pad(f0, (0, max(0, n_frames - len(f0))))[:n_frames]


def load_wav(path, sr):
    y, fs = sf.read(path, dtype='float32', always_2d=True)
    y = y.mean(axis=1)
    return (librosa.resample(y, orig_sr=fs, target_sr=sr) if fs != sr else y).astype(np.float32)


def get_features(wav_path, spec: MelSpec, formant_shift=0.0, f0_method='harvest', f0_range=(50.0, 1100.0),
                 cache_dir=None, force=False):
    """(mel[T,C], f0[T]) を返す。キャッシュ(npz)は原音の更新時刻とサイズが変わったら作り直す。"""
    st = os.stat(wav_path)
    stamp = np.array([st.st_mtime_ns, st.st_size, CACHE_VERSION], dtype=np.int64)
    tag = f"{spec.key()}{f'_g{formant_shift:+.2f}' if formant_shift else ''}_{f0_method}"
    if cache_dir:
        h = hashlib.sha1(os.path.abspath(wav_path).encode('utf-8')).hexdigest()[:12]
        path = os.path.join(cache_dir, f'{os.path.splitext(os.path.basename(wav_path))[0]}_{h}_{tag}.nhvs.npz')
    else:
        path = os.path.splitext(wav_path)[0] + f'_{tag}.nhvs.npz'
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
        tmp = f'{path}.{threading.get_ident()}.tmp.npz'
        np.savez(tmp, mel=mel, f0=f0, stamp=stamp)
        os.replace(tmp, path)                   # 並列に呼ばれても半端なファイルを読ませない
    except OSError:
        pass                                    # 書けない場所なら毎回計算する
    return mel, f0


# ════════════════════════════════════════════════════════════════════════════════════════
#  ボコーダー。どれも infer(mel[T,C], f0[T] 連続F0[Hz], uv[T] 1=無声) → wav[N] の同じ口で呼ぶ
# ════════════════════════════════════════════════════════════════════════════════════════
class Vocoder:
    name: str
    format: str
    spec: MelSpec
    use_uv = False          # True なら無声フラグを使う

    @property
    def sample_rate(self):
        return self.spec.sample_rate

    @property
    def hop_size(self):
        return self.spec.hop_size


class OnnxVocoder(Vocoder):
    """入力で呼び方を決める:
      mel [B,T,C] + f0 [B,T]           … OpenUtau の契約(pc-nsf-hifigan、export_openutau.py)
      mel [B,T,C] + f0 [B,1,T] + uv    … export.py の NHVSing ONNX
    出力は先頭(waveform)を使う。"""

    def __init__(self, name, onnx_path, spec, device='cpu', threads=0, mel_scale=1.0):
        import onnxruntime as ort
        self.name, self.spec, self.mel_scale = name, spec, float(mel_scale)
        opt = ort.SessionOptions()
        if threads:
            opt.intra_op_num_threads = int(threads)
        avail = ort.get_available_providers()
        want = {'cuda': ['CUDAExecutionProvider'], 'dml': ['DmlExecutionProvider']}.get(device, [])
        self.sess = ort.InferenceSession(onnx_path, opt,
                                         providers=[p for p in want if p in avail] + ['CPUExecutionProvider'])
        inputs = {i.name: i for i in self.sess.get_inputs()}
        assert 'mel' in inputs and 'f0' in inputs, f'{onnx_path}: 入力に mel / f0 がありません({list(inputs)})'
        self.f0_3d = len(inputs['f0'].shape) == 3
        self.use_uv = 'uv' in inputs
        self.out_name = self.sess.get_outputs()[0].name

    def infer(self, mel, f0, uv=None):
        T = len(f0)
        feeds = {'mel': (mel[None] * self.mel_scale).astype(np.float32),
                 'f0': f0.astype(np.float32).reshape((1, 1, T) if self.f0_3d else (1, T))}
        if self.use_uv:
            feeds['uv'] = (np.zeros(T) if uv is None else uv).astype(np.float32).reshape(1, 1, T)
        return self.sess.run([self.out_name], feeds)[0].reshape(-1).astype(np.float32)


class TorchVocoder(Vocoder):
    """NHVSing の生成器(forward(mel[B,T,C], cf0[B,1,T], uv[B,1,T]) → wav[B,N])を torch で回す。"""
    use_uv = True

    def __init__(self, name, model, spec, device='cpu'):
        import torch
        self.torch, self.name, self.spec = torch, name, spec
        self.device = torch.device('cpu' if device == 'dml' else device)
        self.model = model.to(self.device).eval()

    def infer(self, mel, f0, uv=None):
        torch, T = self.torch, len(f0)
        with torch.no_grad():
            m = torch.as_tensor(mel, dtype=torch.float32, device=self.device).unsqueeze(0)
            c = torch.as_tensor(f0, dtype=torch.float32, device=self.device).reshape(1, 1, T)
            u = torch.zeros_like(c) if uv is None else torch.as_tensor(uv, dtype=torch.float32,
                                                                       device=self.device).reshape(1, 1, T)
            return self.model(m, c, u).reshape(-1).float().cpu().numpy()


def _load_yaml(path):
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def spec_from_train_config(cfg) -> MelSpec:
    """学習 config の preprocess から。V3X(ltv_filter.use_v3x)は hop512 の mel を受けるので hop を 2 倍にする。"""
    p = cfg['preprocess']
    style = p.get('mel_format', 'diffsinger')
    assert style in ('diffsinger', 'nnsvs'), f'mel_format {style} は未対応'
    hop = int(p['hop_size']) * (2 if cfg.get('model', {}).get('ltv_filter', {}).get('use_v3x') else 1)
    return MelSpec(style=style, sample_rate=int(p['sample_rate']), hop_size=hop, fft_size=int(p['fft_size']),
                   win_size=int(p.get('win_size', p['fft_size'])), num_mels=int(p['mel_dim']),
                   fmin=float(p['mel_min']), fmax=float(p['mel_max']), log_base='10' if style == 'nnsvs' else 'e',
                   eps=float(p.get('mel_eps', 1e-10)) if style == 'nnsvs' else 1e-5)


def load_diffsinger(e, device, threads):
    """OpenUtau のボコーダーパッケージ。vocoder.yaml の mel_base の既定は OpenUtau と同じ '10'。"""
    vy = _load_yaml(os.path.join(e['path'], 'vocoder.yaml'))
    spec = MelSpec(style='diffsinger', sample_rate=int(vy['sample_rate']), hop_size=int(vy['hop_size']),
                   fft_size=int(vy.get('fft_size', 2048)), win_size=int(vy.get('win_size', 2048)),
                   num_mels=int(vy.get('num_mel_bins', 128)), fmin=float(vy.get('mel_fmin', 40)),
                   fmax=float(vy.get('mel_fmax', 16000)), log_base=str(vy.get('mel_base', '10')),
                   htk=str(vy.get('mel_scale', 'slaney')) == 'htk')
    return OnnxVocoder(e['name'], os.path.join(e['path'], vy['model']), spec, device, threads)


def load_onnx(e, device, threads):
    if 'mel' in e:                              # config に直接書いた仕様
        m = e['mel']
        spec = MelSpec(style=m.get('style', 'diffsinger'), sample_rate=int(m['sample_rate']),
                       hop_size=int(m['hop_size']), fft_size=int(m['fft_size']),
                       win_size=int(m.get('win_size', m['fft_size'])), num_mels=int(m['num_mels']),
                       fmin=float(m['fmin']), fmax=float(m['fmax']), log_base=str(m.get('log_base', 'e')),
                       eps=float(m.get('eps', 1e-5)), htk=bool(m.get('htk', False)))
    elif 'config' in e:
        spec = spec_from_train_config(_load_yaml(e['config']))
    else:
        raise ValueError(f"{e['name']}: onnx 形式は mel か config で mel の仕様を指定してください")
    return OnnxVocoder(e['name'], e['path'], spec, device, threads, e.get('mel_scale', 1.0))


def load_nnsvs(e, device, threads):
    """nnsvs の packed model(mel は data.mel の仕様)。生成器は NHVSing(nhvsing.*)のみ:
    parallel_wavegan / uSFGAN は入力の正規化や呼び方が違うため。"""
    import torch
    cfg = _load_yaml(os.path.join(e['path'], 'vocoder_model.yaml'))
    gen = dict(cfg['generator'])
    target = gen.pop('_target_')
    if not target.startswith('nhvsing.'):
        raise NotImplementedError(f'{target}: nnsvs 形式は NHVSing の生成器(nhvsing.*)だけ読めます')
    m = cfg['data']['mel']
    spec = MelSpec(style='nnsvs', sample_rate=int(cfg['data']['sample_rate']), hop_size=int(m['hop_size']),
                   fft_size=int(m['fft_size']), win_size=int(m.get('win_length', m['fft_size'])),
                   num_mels=int(m['num_mels']), fmin=float(m['fmin']), fmax=float(m['fmax']),
                   log_base='10' if int(m.get('log_base', 10)) == 10 else 'e', eps=float(m.get('eps', 1e-10)))
    mod, _, cls = target.rpartition('.')
    model = getattr(importlib.import_module(mod), cls)(**gen)        # hydra の instantiate と同じ
    ck = torch.load(os.path.join(e['path'], 'vocoder_model.pth'), map_location='cpu', weights_only=True)
    model.load_state_dict(ck['model']['generator'])
    return TorchVocoder(e['name'], model, spec, device)


def load_nhvsing(e, device, threads):
    from nhvsing.nhv_vocoder import NHVVocoder
    voc = NHVVocoder(e['ckpt'], e['config'], device='cpu' if device == 'dml' else device)
    return TorchVocoder(e['name'], voc.model, spec_from_train_config(_load_yaml(e['config'])), voc.device.type)


LOADERS = {'diffsinger': load_diffsinger, 'nnsvs': load_nnsvs, 'onnx': load_onnx, 'nhvsing': load_nhvsing}


def load_vocoder(entry, base, device='cpu', threads=0) -> Vocoder:
    """config の 1 件から。format を省くと path から判定する。相対パスは config の場所から。"""
    e = dict(entry)
    for k in ('path', 'ckpt', 'config'):
        if e.get(k):
            e[k] = os.path.normpath(os.path.join(base, os.path.expanduser(e[k])))
    fmt, p = e.get('format'), e.get('path')
    if not fmt:
        if p and os.path.exists(os.path.join(p, 'vocoder.yaml')):
            fmt = 'diffsinger'
        elif p and os.path.exists(os.path.join(p, 'vocoder_model.yaml')):
            fmt = 'nnsvs'
        elif p and p.lower().endswith('.onnx'):
            fmt = 'onnx'
        elif e.get('ckpt') and e.get('config'):
            fmt = 'nhvsing'
        else:
            raise ValueError(f"{e['name']}: 形式が分かりません(format を指定してください)")
    if fmt not in LOADERS:
        raise ValueError(f"{e['name']}: 未対応の形式 {fmt}(対応: {', '.join(LOADERS)})")
    voc = LOADERS[fmt](e, e.get('device', device), threads)
    voc.format = fmt
    if 'use_uv' in e:
        voc.use_uv = bool(e['use_uv']) and voc.use_uv
    voc.lock = threading.Lock()
    return voc


# ════════════════════════════════════════════════════════════════════════════════════════
#  合成本体
# ════════════════════════════════════════════════════════════════════════════════════════
def map_time(t_out, a: ResampleArgs, src_ms, loop=False):
    """出力の時刻[ms] → 原音の時刻[ms]。子音部は velocity で伸縮、母音部は足りなければ伸ばす
    (loop=True なら往復ループ)、余るなら等速のまま末尾を使わない。"""
    start = min(max(a.offset, 0.0), src_ms)
    end = min(max(start - a.cutoff if a.cutoff < 0 else src_ms - a.cutoff, start), src_ms)
    cons = min(max(a.consonant, 0.0), end - start)
    rate = 2.0 ** (1.0 - a.velocity / 100.0)        # 出力側の子音の長さ = cons × rate
    out_cons = cons * rate
    rem_src, rem_out = end - (start + cons), max(a.length - out_cons, 0.0)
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


def pitch_curve(t_out, a: ResampleArgs, cents=0.0):
    """各フレームの音高[MIDI]。ピッチベンドは出力の先頭から 4 分音符の 1/96 ごとの点。"""
    midi = np.full(len(t_out), a.pitch + cents / 100.0, dtype=np.float64)
    if a.pitchbend:
        pb = np.asarray(a.pitchbend, dtype=np.float64)
        midi += np.interp(t_out, np.arange(len(pb)) * (60000.0 / (96.0 * a.tempo)), pb) / 100.0
    return midi


def source_deviation(f0_src, pos):
    """原音の音高の揺れ[半音](有声部の中央値からの差、無声部は補間)を出力フレームへ。"""
    voiced = f0_src > 0
    if voiced.sum() < 2:
        return np.zeros(len(pos))
    idx = np.arange(len(f0_src))
    semi = np.interp(idx, idx[voiced], 12.0 * np.log2(f0_src[voiced] / 440.0))
    return np.interp(pos, idx, semi - np.median(semi[voiced]))


def interp_frames(x, pos):
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, len(x) - 1)
    w = (pos - i0)[:, None].astype(np.float32)
    return (x[i0] * (1.0 - w) + x[i1] * w).astype(np.float32)


def peak_normalize(wav, strength, target_db=-6.0):
    """strength(0–100)の割合でピークを target_db へ寄せる(0 で何もしない)。"""
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if strength <= 0 or peak < 1e-4:
        return wav
    return wav * (10.0 ** (target_db / 20.0) / peak) ** (min(strength, 100.0) / 100.0)


def write_wav(path, wav, sr):
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, np.clip(wav, -1.0, 1.0), sr, subtype='PCM_16')


def find_voicebank_config(in_file, max_up=3):
    """原音のフォルダから上へ(character.txt のあるフォルダまで、最大 max_up 階層)nhvsampler.yaml を探す。"""
    d = os.path.dirname(os.path.abspath(in_file))
    for _ in range(max_up + 1):
        p = os.path.join(d, VOICEBANK_CONFIG)
        if os.path.exists(p):
            return _load_yaml(p) or {}
        parent = os.path.dirname(d)
        if os.path.exists(os.path.join(d, 'character.txt')) or parent == d:
            return None
        d = parent
    return None


class Engine:
    """モデルの管理(遅延読み込み・切り替え)と 1 ノート分の合成。"""

    def __init__(self, config_path):
        load_deps()
        self.config_path = os.path.abspath(config_path)
        self.base = os.path.dirname(self.config_path)
        self.cfg = _load_yaml(self.config_path) or {}
        self.entries = {m['name']: m for m in self.cfg.get('models') or []}
        self.order = [m['name'] for m in self.cfg.get('models') or []]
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
        self._models = {}
        self._models_lock = threading.Lock()
        if self.base not in sys.path:
            sys.path.insert(0, self.base)           # nhvsing パッケージ(リポジトリ直下)を import できるように
        if self.threads:
            try:
                import torch
                torch.set_num_threads(self.threads)
            except ImportError:
                pass

    def get_model(self, name):
        with self._models_lock:
            if name in self._models:
                self._models[name] = self._models.pop(name)    # 最近使った順に並べ直す
                return self._models[name]
            if name not in self.entries:
                raise KeyError(f'モデル {name} は config にありません(あるもの: {", ".join(self.order)})')
            if self.max_loaded and len(self._models) >= self.max_loaded:
                self._models.pop(next(iter(self._models)))    # いちばん古いものを解放
            voc = load_vocoder(self.entries[name], self.base, self.device, self.threads)
            self._models[name] = voc
            s = voc.spec
            print(f'[nhvsampler] loaded {name} ({voc.format}, {s.sample_rate} Hz / hop {s.hop_size}, '
                  f'{s.style} mel {s.num_mels}, log{s.log_base})', flush=True)
            return voc

    def set_default(self, name):
        if name not in self.entries:
            raise KeyError(f'モデル {name} は config にありません(あるもの: {", ".join(self.order)})')
        self.default_model = name

    def list_models(self):
        return [{'index': i, 'name': n, 'loaded': n in self._models, 'default': n == self.default_model}
                for i, n in enumerate(self.order)]

    def pick_model(self, args):
        if 'Hm' in args.flags:
            i = int(args.flags['Hm'])
            if not 0 <= i < len(self.order):
                raise IndexError(f'Hm{i}: モデル番号は 0–{len(self.order) - 1}')
            return self.order[i]
        vb = find_voicebank_config(args.in_file)
        return vb['model'] if vb and vb.get('model') else self.default_model

    def resample(self, args: ResampleArgs):
        """1 ノート: 特徴量 → 時間の対応付けと mel の並べ直し → 音高 → 合成 → 音量・正規化 → 書き出し。"""
        flags = {**self.default_flags, **args.flags}
        name = self.pick_model(args)
        voc = self.get_model(name)
        spec = voc.spec
        fps = spec.sample_rate / spec.hop_size
        mel, f0_src = get_features(args.in_file, spec, formant_shift=flags.get('g', 0.0) / 100.0,
                                   f0_method=self.f0_method, f0_range=self.f0_range,
                                   cache_dir=self.cache_dir, force='G' in flags)
        n_src, out_ms = len(mel), max(args.length, 0.0)
        n_out = int(round(out_ms / 1000.0 * self.out_sr))
        if n_out == 0 or n_src == 0:
            write_wav(args.out_file, np.zeros(n_out, np.float32), self.out_sr)
            return {'model': name, 'samples': n_out}

        # 出力フレーム k(前後に EDGE_FRAMES の余白)→ 原音の時刻 → 原音のフレーム位置
        n_frames = int(np.ceil(out_ms / 1000.0 * fps)) + 2 * EDGE_FRAMES
        t_out = (np.arange(n_frames) - EDGE_FRAMES) / fps * 1000.0
        pos = np.clip(map_time(t_out, args, n_src / fps * 1000.0, loop='He' in flags) / 1000.0 * fps, 0, n_src - 1)
        mel_out = interp_frames(mel, pos)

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
        wav = peak_normalize(wav * (args.volume / 100.0), flags.get('P', 0.0))
        if spec.sample_rate != self.out_sr:
            wav = librosa.resample(wav, orig_sr=spec.sample_rate, target_sr=self.out_sr)
        write_wav(args.out_file, np.pad(wav, (0, max(0, n_out - len(wav))))[:n_out], self.out_sr)
        return {'model': name, 'samples': n_out}


# ════════════════════════════════════════════════════════════════════════════════════════
#  サーバー
#    POST /resample {"args": [...]}(空白区切りの文字列でも可)/ GET /models / POST /default {"model": ...}
#    POST /load {"model": ...} / GET /health
# ════════════════════════════════════════════════════════════════════════════════════════
def serve(config_path, host=None, port=None):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    engine = Engine(config_path)
    host = host or engine.cfg.get('host', '127.0.0.1')
    port = port or int(engine.cfg.get('port', 8573))
    sem = threading.Semaphore(max(1, int(engine.cfg.get('max_workers', 2))))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass                                    # 1 ノートごとのアクセスログは出さない

        def _send(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == '/health':
                return self._send(200, {'ok': True})
            if self.path == '/models':
                return self._send(200, {'models': engine.list_models()})
            self._send(404, {'error': 'not found'})

        def do_POST(self):
            try:
                n = int(self.headers.get('Content-Length', 0))
                raw = self.rfile.read(n).decode('utf-8') if n else ''
                if self.path in ('/resample', '/'):
                    if raw.lstrip().startswith('{'):
                        argv = json.loads(raw)['args']
                    else:                           # hifisampler と同じ空白区切り
                        argv = [s.strip('"') for s in shlex.split(raw, posix=False)]
                    args = ResampleArgs.from_argv(argv)
                    with sem:
                        res = engine.resample(args)
                    print(f'[nhvsampler] {res["model"]}: {os.path.basename(args.in_file)} -> '
                          f'{os.path.basename(args.out_file)}', flush=True)
                    return self._send(200, res)
                data = json.loads(raw or '{}')
                if self.path == '/default':
                    engine.set_default(data['model'])
                    return self._send(200, {'default': engine.default_model})
                if self.path == '/load':
                    engine.get_model(data['model'])
                    return self._send(200, {'loaded': data['model']})
                self._send(404, {'error': 'not found'})
            except Exception as e:
                traceback.print_exc()
                self._send(500, {'error': f'{type(e).__name__}: {e}'})

    # 先にポートを取る: クライアントが同時に何個もサーバーを起動しても、2 個目以降はここで失敗して
    # モデルを読まずに終わる
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    if engine.cfg.get('preload', True):
        engine.get_model(engine.default_model)
    print(f'[nhvsampler] listening on http://{host}:{port}  models: {", ".join(engine.order)}  '
          f'default: {engine.default_model}', flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


# ════════════════════════════════════════════════════════════════════════════════════════
#  クライアント(標準ライブラリのみ。yaml も読まないので host / port / python は行単位で拾う)
# ════════════════════════════════════════════════════════════════════════════════════════
def client_settings(config_path):
    s = {'host': '127.0.0.1', 'port': '8573', 'python': '', 'timeout': '600'}
    try:
        with open(config_path, encoding='utf-8') as f:
            for line in f:
                m = re.match(r'(host|port|python|timeout):\s*([^#\s]+)', line)
                if m:
                    s[m.group(1)] = m.group(2).strip('\'"')
    except OSError:
        pass
    url = os.environ.get('NHVSAMPLER_URL') or f"http://{s['host']}:{s['port']}"
    if FROZEN:                                      # exe にしたときは config の python でこのスクリプトを動かす
        py = s['python'] or 'python'
        cmd = [py, os.path.join(HERE, 'nhvsampler.py')]
    else:
        cmd = [s['python'] or sys.executable, os.path.abspath(__file__)]
    return url.rstrip('/'), cmd + ['server', '--config', config_path], float(s['timeout'])


def _request(url, data=None, timeout=5.0):
    body = None if data is None else json.dumps(data).encode('utf-8')
    req = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))


def _alive(url):
    try:
        return bool(_request(url + '/health', timeout=2).get('ok'))
    except (urllib.error.URLError, OSError, ValueError):
        return False


def ensure_server(url, cmd, wait=120.0):
    if _alive(url):
        return True
    kw = {'cwd': HERE}
    if os.name == 'nt':
        kw['creationflags'] = subprocess.CREATE_NEW_CONSOLE    # ログが見える別ウィンドウで
    else:
        kw['start_new_session'] = True
    subprocess.Popen(cmd, **kw)
    t0 = time.time()
    while time.time() - t0 < wait:
        if _alive(url):
            return True
        time.sleep(0.5)
    return False


def client(argv, config_path):
    url, cmd, timeout = client_settings(config_path)
    if not ensure_server(url, cmd):
        print(f'nhvsampler: サーバー({url})に接続できません', file=sys.stderr)
        return 1
    try:
        if argv[0] == 'models':
            for m in _request(url + '/models')['models']:
                print(f"{m['index']:2d} {'*' if m['default'] else ' '} {m['name']}{'  (loaded)' if m['loaded'] else ''}")
        elif argv[0] == 'use':
            print('default:', _request(url + '/default', {'model': argv[1]}, timeout=timeout)['default'])
            _request(url + '/load', {'model': argv[1]}, timeout=timeout)
        else:
            _request(url + '/resample', {'args': argv}, timeout=timeout)
        return 0
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read().decode('utf-8')).get('error')
        except Exception:
            msg = str(e)
        print(f'nhvsampler: {msg}', file=sys.stderr)
        return 1
    except (urllib.error.URLError, OSError) as e:
        print(f'nhvsampler: {e}', file=sys.stderr)
        return 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    config = default_config()
    if '--config' in argv:
        i = argv.index('--config')
        config = os.path.abspath(argv[i + 1])
        del argv[i:i + 2]
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0
    if argv[0] == 'server':
        serve(config)
        return 0
    if argv[0] == 'run':
        print(Engine(config).resample(ResampleArgs.from_argv(argv[1:])))
        return 0
    if argv[0] in ('models', 'use') or len(argv) >= 2:
        return client(argv, config)
    print(__doc__)
    return 1


if __name__ == '__main__':
    sys.exit(main())
