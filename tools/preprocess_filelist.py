"""Preprocess from a file list instead of one directory (several singers, held-out test files).

    python tools/preprocess_filelist.py --list files.tsv --out dataset/glottal --config config_glottal.yaml

files.tsv: one line per wav, tab separated:   split <TAB> singer <TAB> path
    split  = train | test
    singer = short id, becomes the prefix of the segment ids ("<singer>#<stem>_<idx>"), so
             equal file names from different folders do not collide.

Output (same features as preprocess.py: ln-mel, RMVPE F0 with jump cleaning, RMS-normalised wav):
    <out>/train/shard-XXXX.npz    keys '<sid>|f0', '<sid>|log_melspc', '<sid>|wav'
    <out>/test/<sid>.npz          keys 'f0', 'log_melspc', 'wav'  (train_v3.py reads test files one
                                  segment per npz); at most --test_segs_per_file segments per file,
                                  the rest of a test file is left out of training as well.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import librosa
import numpy as np
import soundfile as sf
import yaml
from tqdm import tqdm

from preprocess import SILENT_MEL_MAX, active_rms, clean_jumps, make_mel_fn, rmvpe_f0
from tools.cut_by_phrases import build_segments, detect_regions
from tools.f0.algorithms.rmvpe import RMVPEPitchAlgorithm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--list', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--config', default='config_glottal.yaml')
    ap.add_argument('--segs_per_shard', type=int, default=200)
    ap.add_argument('--test_segs_per_file', type=int, default=2)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding='utf-8'))['preprocess']
    sr, hop = cfg['sample_rate'], cfg['hop_size']
    min_frames, cw = cfg['data_filtering']['min_frames'], cfg['cut_wavs']
    wav_to_mel = make_mel_fn(cfg)
    algo = RMVPEPitchAlgorithm(sample_rate=sr, hop_size=hop, fmin=cfg['f0_min'], fmax=cfg['f0_max'])
    thr = algo._get_default_threshold()

    with open(args.list, encoding='utf-8') as f:
        rows = [line.rstrip('\n').split('\t') for line in f if line.strip()]
    train_dir, test_dir = os.path.join(args.out, 'train'), os.path.join(args.out, 'test')
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    shard, shard_i, seen = {}, 0, set()
    stats = {}                                   # singer -> [train segs, train seconds, test segs, skipped]

    def flush():
        nonlocal shard, shard_i
        if shard:
            np.savez_compressed(os.path.join(train_dir, f'shard-{shard_i:04d}.npz'), **shard)
            shard, shard_i = {}, shard_i + 1

    for split, singer, path in tqdm(rows):
        st = stats.setdefault(singer, [0, 0.0, 0, 0])
        try:
            y, sr0 = sf.read(path)
        except Exception as e:
            print(f'\nunreadable, skipped: {path} ({e})')
            continue
        if y.ndim > 1:
            y = y.mean(1)
        y = y.astype(np.float32)
        if sr0 != sr:
            y = librosa.resample(y.astype(np.float64), orig_sr=sr0, target_sr=sr).astype(np.float32)
        regions = detect_regions(y, sr, silence_thresh_db=cw['silence_thresh'], min_silence_dur=cw['min_silence_dur'])
        segs = build_segments(regions, sr, max_dur=cw['max_dur'], long_silence=cw['long_silence'],
                              pad=cw['pad'], total_samples=len(y))
        stem = os.path.splitext(os.path.basename(path))[0]
        n_test = 0
        for idx, (s, e) in enumerate(segs):
            if split == 'test' and n_test >= args.test_segs_per_file:
                break
            yseg = y[s:e].copy()
            rms = active_rms(yseg.astype(np.float64))
            if rms > 1e-4:
                yseg = yseg * (cfg['target_rms'] / rms)
            yseg = np.clip(yseg, -1.0, 1.0).astype(np.float32)
            mel = wav_to_mel(yseg)                                           # [n_mels, T]
            if mel.shape[1] < min_frames or mel.max() < SILENT_MEL_MAX:
                st[3] += 1
                continue
            f0 = clean_jumps(rmvpe_f0(algo, thr, yseg, mel.shape[1]))
            n = min(mel.shape[1], len(f0))
            if n < min_frames:
                st[3] += 1
                continue
            wav = yseg[:n * hop]
            if len(wav) < n * hop:
                wav = np.pad(wav, (0, n * hop - len(wav)))
            sid = f'{singer}#{stem}_{idx:04d}'
            while sid in seen:                                               # same stem twice for one singer
                sid += 'x'
            seen.add(sid)
            item = {'f0': f0[:n].astype(np.float32), 'log_melspc': mel[:, :n].T.astype(np.float32),
                    'wav': wav.astype(np.float32)}
            if split == 'test':
                np.savez_compressed(os.path.join(test_dir, sid + '.npz'), **item)
                n_test += 1
                st[2] += 1
            else:
                for k, v in item.items():
                    shard[f'{sid}|{k}'] = v
                st[0] += 1
                st[1] += n * hop / sr
                if len(shard) // 3 >= args.segs_per_shard:
                    flush()
    flush()

    print(f'\n{"singer":<12}{"train segs":>11}{"train h":>9}{"test segs":>10}{"skipped":>9}')
    for singer, (a, sec, b, c) in sorted(stats.items()):
        print(f'{singer:<12}{a:>11}{sec / 3600:>9.2f}{b:>10}{c:>9}')
    tot = [sum(v[i] for v in stats.values()) for i in range(4)]
    print(f'{"total":<12}{tot[0]:>11}{tot[1] / 3600:>9.2f}{tot[2]:>10}{tot[3]:>9}')


if __name__ == '__main__':
    main()
