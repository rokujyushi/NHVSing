"""ボコーダーのバックエンド。どれも mel[T,C] + F0[T] → 波形 の同じ口(Vocoder.infer)で呼べる。

config.yaml のモデル 1 件(entry)から load_vocoder が形式を決めて読む。format を書かなければ path から推定する:
  path がディレクトリで vocoder.yaml がある       → diffsinger
  path がディレクトリで vocoder_model.yaml がある → nnsvs
  path が .onnx                                   → onnx
  ckpt + config がある                            → nhvsing
"""
import importlib
import os
import threading

import numpy as np
import yaml

from .features import MelSpec


class Vocoder:
    """spec: 入力 mel の仕様。sample_rate / hop_size は spec と同じ。"""
    name: str
    spec: MelSpec
    use_uv: bool = False    # True なら infer に無声フラグを渡すと使う

    @property
    def sample_rate(self) -> int:
        return self.spec.sample_rate

    @property
    def hop_size(self) -> int:
        return self.spec.hop_size

    def infer(self, mel: np.ndarray, f0: np.ndarray, uv: np.ndarray | None = None) -> np.ndarray:
        """mel:[T,C] / f0:[T] 連続F0[Hz](すべて >0)/ uv:[T] 1=無声 → wav[N] float32。"""
        raise NotImplementedError


# ── ONNX(DiffSinger / OpenUtau パッケージ、export.py の NHVSing ONNX)──────────────────
def _ort_providers(device: str):
    import onnxruntime as ort
    avail = ort.get_available_providers()
    want = {'cuda': ['CUDAExecutionProvider'], 'dml': ['DmlExecutionProvider']}.get(device, [])
    return [p for p in want if p in avail] + ['CPUExecutionProvider']


class OnnxVocoder(Vocoder):
    """入力名で呼び方を決める:
      mel [B,T,C] + f0 [B,T]            … OpenUtau の契約(pc-nsf-hifigan、export_openutau.py)
      mel [B,T,C] + f0 [B,1,T] + uv     … export.py の NHVSing ONNX
    出力は先頭(waveform)を使う。"""

    def __init__(self, name, onnx_path, spec: MelSpec, device='cpu', threads=0, mel_scale=1.0):
        import onnxruntime as ort
        self.name, self.spec = name, spec
        opt = ort.SessionOptions()
        if threads:
            opt.intra_op_num_threads = int(threads)
        self.sess = ort.InferenceSession(onnx_path, opt, providers=_ort_providers(device))
        self.inputs = {i.name: i for i in self.sess.get_inputs()}
        assert 'mel' in self.inputs and 'f0' in self.inputs, \
            f'{onnx_path}: 入力に mel / f0 がありません({list(self.inputs)})'
        self.f0_3d = len(self.inputs['f0'].shape) == 3
        self.use_uv = 'uv' in self.inputs
        self.mel_scale = float(mel_scale)
        self.out_name = self.sess.get_outputs()[0].name

    def infer(self, mel, f0, uv=None):
        T = len(f0)
        feeds = {'mel': (mel[None] * self.mel_scale).astype(np.float32)}
        f = f0.astype(np.float32).reshape(1, 1, T) if self.f0_3d else f0.astype(np.float32).reshape(1, T)
        feeds['f0'] = f
        if self.use_uv:
            u = np.zeros(T, np.float32) if uv is None else uv.astype(np.float32)
            feeds['uv'] = u.reshape(1, 1, T)
        wav = self.sess.run([self.out_name], feeds)[0]
        return wav.reshape(-1).astype(np.float32)


def load_diffsinger(entry, base, device, threads):
    """OpenUtau のボコーダーパッケージ(vocoder.yaml の name / model / sample_rate / hop_size / win_size /
    fft_size / num_mel_bins / mel_fmin / mel_fmax / mel_base / mel_scale)。mel_base の既定は OpenUtau と同じ '10'。"""
    d = entry['path']
    with open(os.path.join(d, 'vocoder.yaml'), encoding='utf-8') as f:
        vy = yaml.safe_load(f)
    spec = MelSpec(style='diffsinger', sample_rate=int(vy['sample_rate']), hop_size=int(vy['hop_size']),
                   fft_size=int(vy.get('fft_size', 2048)), win_size=int(vy.get('win_size', 2048)),
                   num_mels=int(vy.get('num_mel_bins', 128)), fmin=float(vy.get('mel_fmin', 40)),
                   fmax=float(vy.get('mel_fmax', 16000)), log_base=str(vy.get('mel_base', '10')),
                   eps=1e-5, htk=str(vy.get('mel_scale', 'slaney')) == 'htk')
    return OnnxVocoder(entry['name'], os.path.join(d, vy['model']), spec, device, threads)


def spec_from_train_config(cfg: dict) -> MelSpec:
    """学習 config(config_v3_2.yaml / config_nnsvs_48k.yaml など)の preprocess から MelSpec を作る。
    V3X(ltv_filter.use_v3x)は hop512 の mel を受けるので hop を 2 倍にする。"""
    p = cfg['preprocess']
    style = p.get('mel_format', 'diffsinger')
    assert style in ('diffsinger', 'nnsvs'), f'mel_format {style} は未対応'
    hop = int(p['hop_size'])
    if cfg.get('model', {}).get('ltv_filter', {}).get('use_v3x', False):
        hop *= 2
    return MelSpec(style=style, sample_rate=int(p['sample_rate']), hop_size=hop,
                   fft_size=int(p['fft_size']), win_size=int(p.get('win_size', p['fft_size'])),
                   num_mels=int(p['mel_dim']), fmin=float(p['mel_min']), fmax=float(p['mel_max']),
                   log_base='10' if style == 'nnsvs' else 'e',
                   eps=float(p.get('mel_eps', 1e-10)) if style == 'nnsvs' else 1e-5)


def spec_from_dict(m: dict) -> MelSpec:
    """config.yaml に直接書いた mel の仕様。"""
    return MelSpec(style=m.get('style', 'diffsinger'), sample_rate=int(m['sample_rate']),
                   hop_size=int(m['hop_size']), fft_size=int(m['fft_size']),
                   win_size=int(m.get('win_size', m['fft_size'])), num_mels=int(m['num_mels']),
                   fmin=float(m['fmin']), fmax=float(m['fmax']), log_base=str(m.get('log_base', 'e')),
                   eps=float(m.get('eps', 1e-5)), htk=bool(m.get('htk', False)))


def _load_yaml(path):
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def load_onnx(entry, base, device, threads):
    if 'mel' in entry:
        spec = spec_from_dict(entry['mel'])
    elif 'config' in entry:
        spec = spec_from_train_config(_load_yaml(entry['config']))
    else:
        raise ValueError(f"{entry['name']}: onnx 形式は mel か config で mel の仕様を指定してください")
    return OnnxVocoder(entry['name'], entry['path'], spec, device, threads, entry.get('mel_scale', 1.0))


# ── PyTorch(nnsvs packed model / NHVSing 学習スナップショット)──────────────────────────
class TorchVocoder(Vocoder):
    """NHVSing の生成器(forward(mel[B,T,C], cf0[B,1,T], uv[B,1,T]) → wav[B,N])を torch で回す。"""
    use_uv = True

    def __init__(self, name, model, spec: MelSpec, device='cpu'):
        import torch
        self.torch = torch
        self.name, self.spec = name, spec
        self.device = torch.device(device if device != 'dml' else 'cpu')
        self.model = model.to(self.device).eval()

    def infer(self, mel, f0, uv=None):
        torch = self.torch
        T = len(f0)
        with torch.no_grad():
            m = torch.as_tensor(mel, dtype=torch.float32, device=self.device).unsqueeze(0)
            c = torch.as_tensor(f0, dtype=torch.float32, device=self.device).reshape(1, 1, T)
            u = (torch.zeros_like(c) if uv is None
                 else torch.as_tensor(uv, dtype=torch.float32, device=self.device).reshape(1, 1, T))
            wav = self.model(m, c, u)
        return wav.reshape(-1).float().cpu().numpy()


def _instantiate(node: dict):
    """hydra.utils.instantiate の最小版(_target_ のクラスを残りのキーで作る)。"""
    node = dict(node)
    mod, _, cls = node.pop('_target_').rpartition('.')
    return getattr(importlib.import_module(mod), cls)(**node)


def load_nnsvs(entry, base, device, threads):
    """nnsvs の packed model のボコーダー(vocoder_model.yaml + vocoder_model.pth)。
    mel は data.mel の仕様(log_base 10 / center=True)で取る。生成器は NHVSing(nhvsing.*)のみ対応:
    parallel_wavegan / uSFGAN の生成器は入力の正規化や呼び方が違うため。"""
    import torch
    d = entry['path']
    cfg = _load_yaml(os.path.join(d, 'vocoder_model.yaml'))
    target = cfg['generator']['_target_']
    if not target.startswith('nhvsing.'):
        raise NotImplementedError(f'{target}: nnsvs 形式は NHVSing の生成器(nhvsing.*)だけ読めます')
    m = cfg['data']['mel']
    spec = MelSpec(style='nnsvs', sample_rate=int(cfg['data']['sample_rate']), hop_size=int(m['hop_size']),
                   fft_size=int(m['fft_size']), win_size=int(m.get('win_length', m['fft_size'])),
                   num_mels=int(m['num_mels']), fmin=float(m['fmin']), fmax=float(m['fmax']),
                   log_base='10' if int(m.get('log_base', 10)) == 10 else 'e', eps=float(m.get('eps', 1e-10)))
    model = _instantiate(cfg['generator'])
    ck = torch.load(os.path.join(d, 'vocoder_model.pth'), map_location='cpu', weights_only=True)
    model.load_state_dict(ck['model']['generator'])
    return TorchVocoder(entry['name'], model, spec, device)


def load_nhvsing(entry, base, device, threads):
    """学習スナップショット + 学習 config。mel の仕様は config の preprocess(mel_format)に従う。"""
    from nhvsing.nhv_vocoder import NHVVocoder
    cfg = _load_yaml(entry['config'])
    voc = NHVVocoder(entry['ckpt'], entry['config'], device='cpu' if device == 'dml' else device)
    return TorchVocoder(entry['name'], voc.model, spec_from_train_config(cfg), voc.device.type)


LOADERS = {'diffsinger': load_diffsinger, 'nnsvs': load_nnsvs, 'onnx': load_onnx, 'nhvsing': load_nhvsing}


def detect_format(entry) -> str:
    if entry.get('format'):
        return entry['format']
    p = entry.get('path')
    if p and os.path.isdir(p):
        if os.path.exists(os.path.join(p, 'vocoder.yaml')):
            return 'diffsinger'
        if os.path.exists(os.path.join(p, 'vocoder_model.yaml')):
            return 'nnsvs'
    if p and p.lower().endswith('.onnx'):
        return 'onnx'
    if entry.get('ckpt') and entry.get('config'):
        return 'nhvsing'
    raise ValueError(f"{entry.get('name')}: 形式が分かりません(format を指定してください)")


def resolve_paths(entry: dict, base: str) -> dict:
    """path / ckpt / config を config.yaml の場所からの相対パスとして解決する。"""
    e = dict(entry)
    for k in ('path', 'ckpt', 'config'):
        if e.get(k):
            e[k] = os.path.normpath(os.path.join(base, os.path.expanduser(e[k])))
    return e


def load_vocoder(entry: dict, base: str, device='cpu', threads=0) -> Vocoder:
    e = resolve_paths(entry, base)
    fmt = detect_format(e)
    if fmt not in LOADERS:
        raise ValueError(f"{e['name']}: 未対応の形式 {fmt}(対応: {', '.join(LOADERS)})")
    voc = LOADERS[fmt](e, base, e.get('device', device), threads)
    voc.format = fmt
    if 'use_uv' in e:
        voc.use_uv = bool(e['use_uv']) and voc.use_uv
    voc.lock = threading.Lock()
    return voc
