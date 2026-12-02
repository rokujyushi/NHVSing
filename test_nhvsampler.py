"""nhvsampler の確認。

  1. UTAU 引数(音名・ピッチベンド・フラグ)の解釈
  2. 時間の対応(子音の velocity 伸縮、母音の伸長 / ループ / 等速)
  3. mel が学習時の前処理(preprocess.py / preprocess_nnsvs.py)と一致すること
  4. config.yaml の各モデルで 1 ノート合成し、長さ・有限値・音高が合うこと

    python test_nhvsampler.py [--wav wav/sample_wav/ground_truth_kiritan.wav] [--models nhv_v3_2 nnsvs48k]
"""
import argparse
import os
import sys
import tempfile

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nhvsampler.engine import Engine, map_time
from nhvsampler.features import MelSpec, load_wav, wav_to_mel
from nhvsampler.utau import ResampleArgs, decode_pitchbend, note_to_midi, parse_flags

HERE = os.path.dirname(os.path.abspath(__file__))


def test_parse():
    assert note_to_midi('A4') == 69 and note_to_midi('C4') == 60 and note_to_midi('C#4') == 61
    assert note_to_midi('Db4') == 61 and note_to_midi('B-1') == 11
    # 'AA' = 0、'//' = 4095 → -1、'#3#' で直前を 3 回繰り返す
    assert decode_pitchbend('AA//#3#AB') == [0, -1, -1, -1, -1, 1]
    assert decode_pitchbend('') == []
    assert parse_flags('g-5t10P86HeGHm2') == {'g': -5, 't': 10, 'P': 86, 'He': 0, 'G': 0, 'Hm': 2}
    a = ResampleArgs.from_argv(['in.wav', 'out.wav', 'D#5', '150', 'g10', '20', '500', '80', '-300',
                                '90', '30', '!140', 'AB#2#'])
    assert a.pitch == 75 and a.velocity == 150 and a.flags == {'g': 10} and a.cutoff == -300
    assert a.tempo == 140 and a.pitchbend == [1, 1, 1]
    print('parse: OK')


def test_map_time():
    base = dict(in_file='', out_file='', pitch=60, offset=100, consonant=50, cutoff=-300)
    # 子音 50 ms(velocity 100 → 等倍)、残り 250 ms を 950 ms に伸ばす
    a = ResampleArgs(**base, velocity=100, length=1000)
    s = map_time(np.array([0, 25, 50, 525, 1000.]), a, 2000)
    assert np.allclose(s, [100, 125, 150, 275, 400]), s
    # velocity 200 → 子音は半分の 25 ms
    a = ResampleArgs(**base, velocity=200, length=1000)
    assert np.allclose(map_time(np.array([0, 25.]), a, 2000), [100, 150])
    # 足りる長さなら等速
    a = ResampleArgs(**base, velocity=100, length=200)
    assert np.allclose(map_time(np.array([50, 200.]), a, 2000), [150, 300])
    # ループ(往復): 母音 250 ms を 1 往復した先
    a = ResampleArgs(**base, velocity=100, length=1000)
    assert np.allclose(map_time(np.array([50 + 250, 50 + 400, 50 + 500.]), a, 2000, loop=True), [400, 250, 150])
    # cutoff 正 = 末尾から
    a = ResampleArgs(**{**base, 'cutoff': 500}, velocity=100, length=2000)
    assert np.isclose(map_time(np.array([2000.]), a, 2000)[0], 1500)
    print('map_time: OK')


def test_mel_parity(wav):
    import yaml
    from preprocess import make_mel_fn
    from nhvsampler.backends import spec_from_train_config
    cfg = yaml.safe_load(open(os.path.join(HERE, 'config_v3_2.yaml'), encoding='utf-8'))
    spec = spec_from_train_config(cfg)
    y = load_wav(wav, spec.sample_rate)[:44100 * 3]
    ref = make_mel_fn(cfg['preprocess'])(y).T
    got = wav_to_mel(y, spec)
    d1 = float(np.abs(ref - got).max())
    assert ref.shape == got.shape and d1 < 1e-4, (ref.shape, got.shape, d1)

    try:
        from preprocess_nnsvs import logmelfilterbank
    except ImportError as e:                    # scipy / pyworld がない環境
        print(f'mel parity: diffsinger OK ({d1:.1e}); nnsvs skipped ({e})')
        return
    cfg = yaml.safe_load(open(os.path.join(HERE, 'config_nnsvs_48k.yaml'), encoding='utf-8'))
    spec = spec_from_train_config(cfg)
    p = cfg['preprocess']
    y = load_wav(wav, spec.sample_rate)[:48000 * 3].astype(np.float64)
    ref = logmelfilterbank(y, p['sample_rate'], p['fft_size'], p['hop_size'], p['win_size'], p['mel_dim'],
                           p['mel_min'], p['mel_max'], p['mel_eps'])
    got = wav_to_mel(y, spec)
    d2 = float(np.abs(ref - got).max())
    assert ref.shape == got.shape and d2 < 1e-4, (ref.shape, got.shape, d2)
    print(f'mel parity: diffsinger {d1:.1e} / nnsvs {d2:.1e}: OK')


def test_formant_shift(wav):
    spec = MelSpec('diffsinger', 44100, 256, 2048, 2048, 128, 40.0, 16000.0)
    y = load_wav(wav, 44100)[:44100 * 2]
    m0, mu, md = wav_to_mel(y, spec), wav_to_mel(y, spec, -3.0), wav_to_mel(y, spec, 3.0)
    assert m0.shape == mu.shape == md.shape
    centroid = lambda m: float((np.exp(m).mean(0) * np.arange(m.shape[1])).sum() / np.exp(m).mean(0).sum())
    c0, cu, cd = centroid(m0), centroid(mu), centroid(md)
    assert cd < c0 < cu, (cd, c0, cu)            # g>0(正のシフト)でスペクトルの重心が下がる
    print(f'formant shift: centroid bins {cd:.1f} < {c0:.1f} < {cu:.1f}: OK')


def f0_of(y, sr):
    import pyworld
    f0, _ = pyworld.harvest(y.astype(np.float64), sr, f0_floor=60, f0_ceil=1100, frame_period=10)
    return f0[f0 > 0]


def test_models(wav, names, config):
    eng = Engine(config)
    names = names or eng.order
    tmp = tempfile.mkdtemp()
    src_f0 = np.median(f0_of(load_wav(wav, 44100)[:44100 * 3], 44100))
    for name in names:
        try:
            eng.get_model(name)
        except (FileNotFoundError, ImportError) as e:
            print(f'model {name}: skipped ({type(e).__name__}: {e})')
            continue
        out = os.path.join(tmp, f'{name}.wav')
        # 原音 0.3 s から、子音 100 ms・母音 700 ms を 1500 ms に伸ばして A4 で。先頭約 100 ms はベンドで +100 cent
        pb = 'Bk' * 20 + 'AA' * 40             # 'Bk' = 100 cent
        idx = eng.order.index(name)
        argv = [wav, out, 'A4', '100', f'Hm{idx}', '300', '1500', '100', '-800', '100', '0', '!120', pb]
        res = eng.resample(ResampleArgs.from_argv(argv))
        y, sr = sf.read(out)
        assert sr == eng.out_sr and len(y) == round(1.5 * sr), (sr, len(y))
        assert np.isfinite(y).all() and np.abs(y).max() > 1e-3
        f0 = f0_of(y[int(0.9 * sr):int(1.4 * sr)], sr)   # ベンドのない後半
        cents = 1200 * np.log2(np.median(f0) / 440.0)
        assert abs(cents) < 30, f'{name}: 音高が A4 から {cents:.0f} cent ずれています'
        print(f'model {name} ({eng.get_model(name).format}): {len(y)} samples, '
              f'A4 {cents:+.1f} cent (src median {src_f0:.0f} Hz): OK  -> {out}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wav', default=os.path.join(HERE, 'wav', 'sample_wav', 'ground_truth_kiritan.wav'))
    ap.add_argument('--config', default=os.path.join(HERE, 'nhvsampler', 'config.yaml'))
    ap.add_argument('--models', nargs='*', default=None)
    a = ap.parse_args()
    test_parse()
    test_map_time()
    test_mel_parity(a.wav)
    test_formant_shift(a.wav)
    # キャッシュを原音の隣に作らないよう一時フォルダへコピーして使う
    tmp_wav = os.path.join(tempfile.mkdtemp(), 'src.wav')
    y, sr = sf.read(a.wav)
    sf.write(tmp_wav, y, sr)
    test_models(tmp_wav, a.models, a.config)
    print('all OK')


if __name__ == '__main__':
    main()
