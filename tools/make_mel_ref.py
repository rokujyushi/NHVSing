"""nhvsampler-rs の mel が学習時の前処理(librosa)と一致するかを確かめる参照データを作る。

    python tools/make_mel_ref.py <wav> <out_dir>
    set NHV_MEL_REF=<out_dir> && cargo test --release -- --ignored librosa_parity   (nhvsampler-rs で)

diffsinger: preprocess.make_mel_fn(config_v3_2.yaml)/ nnsvs: preprocess_nnsvs.logmelfilterbank(config_nnsvs_48k.yaml)。
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import librosa
import numpy as np
import yaml

from preprocess import make_mel_fn
from preprocess_nnsvs import logmelfilterbank

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    wav, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    p = yaml.safe_load(open(os.path.join(ROOT, 'config_v3_2.yaml'), encoding='utf-8'))['preprocess']
    y = librosa.load(wav, sr=p['sample_rate'], mono=True, duration=4.0)[0].astype(np.float32)
    mel = make_mel_fn(p)(y).T                                   # [T, C]
    y.tofile(os.path.join(out, 'diffsinger_wav.f32'))
    mel.astype(np.float32).tofile(os.path.join(out, 'diffsinger_mel.f32'))

    p = yaml.safe_load(open(os.path.join(ROOT, 'config_nnsvs_48k.yaml'), encoding='utf-8'))['preprocess']
    y = librosa.load(wav, sr=p['sample_rate'], mono=True, duration=4.0)[0].astype(np.float32)
    mel = logmelfilterbank(y.astype(np.float64), p['sample_rate'], p['fft_size'], p['hop_size'], p['win_size'],
                           p['mel_dim'], p['mel_min'], p['mel_max'], p['mel_eps'])
    y.tofile(os.path.join(out, 'nnsvs_wav.f32'))
    mel.astype(np.float32).tofile(os.path.join(out, 'nnsvs_mel.f32'))
    print('wrote', out)


if __name__ == '__main__':
    main()
