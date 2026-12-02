"""nnsvs の packed-model ボコーダー(export_nnsvs.py の出力)に ONNX を足す(NHVSampler 用)。

NHVSampler(nhvsampler-rs)は Python / torch なしで動くので、vocoder_model.pth をそのままは読めない。
同じフォルダに vocoder_model.onnx を書き出しておくと、NHVSampler はフォルダを nnsvs 形式として読む
(mel の仕様は vocoder_model.yaml の data.mel)。ENUNU 側は .onnx を見ないので、置いたままで構わない。

ONNX の入出力は export.py の NHVSing ONNX と同じ: mel [B,T,C] / f0 [B,1,T] / uv [B,1,T] →
waveform / harmonic / noise。書き出したあと、noise を切った同じグラフを onnxruntime で回して torch と照合する。

Usage:
    python export_nnsvs_onnx.py exported_models/nnsvs48k
"""
import os, sys, argparse, importlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# torch.onnx のログは絵文字を含み、日本語 Windows のコンソール(cp932)では print で落ちる
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, 'reconfigure'):
        _s.reconfigure(errors='replace')
import numpy as np
import torch
import yaml

from export import FullVocoderV3, _export


def build(cfg, sd, noise_on):
    gen = dict(cfg['generator'])
    mod, _, cls = gen.pop('_target_').rpartition('.')
    model = getattr(importlib.import_module(mod), cls)(**gen)
    model.load_state_dict(sd)                     # export_nnsvs.py の .pth は weight norm を外してある
    model.eval()
    full = FullVocoderV3(gen['vocoder_cfg'], gen['ltv_filter_cfg'], noise_on=noise_on)
    core = {k.replace('convs_onnx.', '', 1): v for k, v in model.state_dict().items() if k.startswith('convs_onnx.')}
    missing, unexpected = full.nn_core.load_state_dict(core, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    return model, full.eval()


def main():
    ap = argparse.ArgumentParser(description='nnsvs packed-model vocoder → vocoder_model.onnx')
    ap.add_argument('dir', help='vocoder_model.yaml / vocoder_model.pth のあるフォルダ')
    args = ap.parse_args()

    with open(os.path.join(args.dir, 'vocoder_model.yaml'), encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    target = cfg['generator']['_target_']
    assert target in ('nhvsing.model.NHVSingV3',), f'{target}: NHVSingV3 だけ書き出せます'
    sd = torch.load(os.path.join(args.dir, 'vocoder_model.pth'), map_location='cpu', weights_only=True)
    sd = sd['model']['generator']
    model, full = build(cfg, sd, noise_on=True)
    _, det = build(cfg, sd, noise_on=False)

    vc = cfg['generator']['vocoder_cfg']
    T, C = 200, int(vc['in_channels'])
    g = torch.Generator().manual_seed(0)
    mel = torch.randn(1, T, C, generator=g) - 4.0
    f0 = torch.rand(1, 1, T, generator=g) * 300 + 120
    uv = torch.zeros(1, 1, T)
    uv[..., 150:] = 1.0

    out = os.path.join(args.dir, 'vocoder_model.onnx')
    tmp = os.path.join(args.dir, '_verify_det.onnx')
    _export(full, (mel, f0, uv), out)
    _export(det, (mel, f0, uv), tmp)

    import onnxruntime as ort
    feeds = {'mel': mel.numpy(), 'f0': f0.numpy(), 'uv': uv.numpy()}
    y_ort = ort.InferenceSession(tmp, providers=['CPUExecutionProvider']).run(['waveform'], feeds)[0].reshape(-1)
    with torch.no_grad():
        y_det = det(mel, f0, uv)[0].reshape(-1).numpy()
        # 生成器そのもの(torch の本来の経路)とも harmonic を比べる
        y_model = model(mel, f0, uv, noise_std=0.0).reshape(-1).numpy()
    for p in (tmp, tmp + '.data'):
        if os.path.exists(p):
            os.remove(p)
    d_ort = float(np.abs(y_ort - y_det).max())
    d_model = float(np.abs(y_ort - y_model).max())
    wav = ort.InferenceSession(out, providers=['CPUExecutionProvider']).run(['waveform'], feeds)[0]
    assert wav.size == T * int(vc['hop_size']) and np.isfinite(wav).all(), wav.shape
    assert d_ort < 1e-4, f'ONNX と torch(ONNX 部品)の出力が合いません: {d_ort:.3g}'
    print(f'wrote {out} ({os.path.getsize(out) / 2 ** 20:.1f} MB)  onnx-vs-torch(det) = {d_ort:.2e}  '
          f'onnx-vs-generator(noise off) = {d_model:.2e}')


if __name__ == '__main__':
    main()
