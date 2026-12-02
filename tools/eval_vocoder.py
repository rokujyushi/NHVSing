"""Fixed evaluation for the vocoders in this repo (NHVSingV3 / NHVGlottal) on held-out segments.

    python tools/eval_vocoder.py --test_dir dataset/glottal/test --out eval.json \
        --model v3_2:config_v3_2.yaml:exported_models/v3_2/nhv_v3_2.pth \
        --model glottal450:config_glottal.yaml:snapshots_glottal/000450epoch.pth

Four groups of numbers, each averaged over the test segments (one npz per segment: f0, log_melspc, wav).

1. Copy synthesis (every model)
   msstft       multi-resolution STFT distance, FFT 512/1024/2048, 75 % overlap: mean |mag| L1 + mean
                |log mag| L1 (the definition of SawSing / GOLF; values depend on rate and level, so
                they only compare models evaluated here)
   mcd          distance of the mel cepstra (DCT of the 128-band log-mel, coefficients 1-24), dB
   f0_cent      mean absolute F0 error in cents, harvest on the input and on the output
   vuv_f1       F1 of the voiced decision of harvest on the output against harvest on the input
   level        output minus input level over the voiced frames, dB (signed), and the same below
                and above 600 Hz; band_abs is the mean absolute difference over 8 bands
2. Decomposition (every model)
   noise share of the voiced spectrum per band, model minus reference in dB, signed and absolute.
   The reference is WORLD's D4C aperiodicity of the input: sum(sp * ap^2) / sum(sp).
3. Control (models with analyze / synthesize)
   formant      spectral-envelope shift reached for +-2 / +-4 semitones (cross-correlation of the
                cepstrally smoothed log spectrum on a log-frequency axis), and its absolute error
   rd           change of spectral tilt (2-8 kHz minus 0.1-1 kHz) and of level for log Rd -+0.6
4. Stability: pass several snapshots of one run; the spread across them is printed last.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pyworld as pw
import scipy.fft
import torch
import yaml

from dataset import norm_interp_f0
from nhvsing.model import select_model_class

BANDS = [40, 150, 300, 600, 1000, 2000, 4000, 8000, 16000]          # level bands
AP_BANDS = [300, 1000, 2000, 4000, 8000, 16000]                     # decomposition bands
NF = 2048


def db(x):
    return 10.0 * np.log10(np.maximum(x, 1e-12))


def power_spec(y, hop):
    y = torch.as_tensor(y, dtype=torch.float32)
    return torch.stft(y, NF, hop, window=torch.hann_window(NF), return_complex=True).abs().pow(2).numpy()   # [F, T+1]


def band_power(p, sel, freqs, edges):
    """Mean power of the selected frames, summed inside each band."""
    m = p[:, : len(sel)][:, sel[: p.shape[1]]].mean(1)
    return np.array([m[(freqs >= a) & (freqs < b)].sum() for a, b in zip(edges[:-1], edges[1:])])


def msstft(x, y):
    x, y = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32)
    total = 0.0
    for n in (512, 1024, 2048):
        w = torch.hann_window(n)
        a = torch.stft(x, n, n // 4, window=w, return_complex=True).abs()
        b = torch.stft(y, n, n // 4, window=w, return_complex=True).abs()
        total += (a - b).abs().mean().item() + (torch.log(a + 1e-5) - torch.log(b + 1e-5)).abs().mean().item()
    return total / 3.0


def mel_cepstral_distance(mel_x, mel_y, sel):
    """mel_*: [T, D] natural-log mel. DCT coefficients 1..24, the usual MCD formula."""
    cx = scipy.fft.dct(mel_x, type=2, norm='ortho', axis=1)[:, 1:25]
    cy = scipy.fft.dct(mel_y, type=2, norm='ortho', axis=1)[:, 1:25]
    d = (10.0 / np.log(10.0)) * np.sqrt(2.0 * ((cx - cy) ** 2).sum(1))
    return float(d[sel].mean())


def harvest(y, sr, hop, pcfg, n):
    f0, t = pw.harvest(y.astype(np.float64), sr, f0_floor=pcfg['f0_min'], f0_ceil=pcfg['f0_max'],
                       frame_period=hop / sr * 1000.0)
    return f0[:n], t[:n]


LOGF = np.geomspace(300.0, 5000.0, 800)
ST_PER_STEP = 12 * np.log2(5000.0 / 300.0) / 799


def envelope(y, sel, hop):
    """Cepstrally smoothed mean log spectrum (dB) of the selected frames."""
    y = torch.as_tensor(y, dtype=torch.float32)
    fr = y.unfold(0, NF, hop)
    n = min(len(fr), len(sel))
    s = torch.fft.rfft(fr[:n][torch.as_tensor(sel[:n])] * torch.hann_window(NF)).abs().clamp(min=1e-7).log()
    c = torch.fft.irfft(s, n=NF)
    c[:, 60:-59] = 0                                   # quefrency < 1.4 ms: the envelope without the harmonics
    return (torch.fft.rfft(c, n=NF).real.mean(0) * 8.686).numpy()


def envelope_shift(env_a, env_b, freqs):
    """Semitones by which env_b is env_a moved up."""
    a, b = np.interp(LOGF, freqs, env_a), np.interp(LOGF, freqs, env_b)
    k = np.ones(301) / 301
    a, b = (a - np.convolve(a, k, 'same'))[150:-150], (b - np.convolve(b, k, 'same'))[150:-150]
    lags = range(-140, 141)
    c = [np.corrcoef(a[max(0, -j): len(a) - max(0, j)], b[max(0, j): len(b) - max(0, -j)])[0, 1] for j in lags]
    return lags[int(np.argmax(c))] * ST_PER_STEP


def tilt(p, sel, freqs):
    m = p[:, : len(sel)][:, sel[: p.shape[1]]].mean(1)
    return db(m[(freqs >= 2000) & (freqs < 8000)].mean()) - db(m[(freqs >= 100) & (freqs < 1000)].mean())


def load_model(cfg_path, ckpt, device):
    cfg = yaml.safe_load(open(cfg_path, encoding='utf-8'))
    vc, lc = cfg['model']['vocoder'], cfg['model']['ltv_filter']
    model = select_model_class(vc, lc)(vc, lc).to(device).eval()
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state['model'] if isinstance(state, dict) and 'model' in state else state)
    return model, cfg


def reference(path, pcfg):
    """Everything that depends only on the input segment."""
    d = np.load(path)
    sr, hop = pcfg['sample_rate'], pcfg['hop_size']
    mel, wav = d['log_melspc'].astype(np.float32), d['wav'].astype(np.float32)
    n = mel.shape[0]
    wav = wav[: n * hop]
    f0_interp, uv = norm_interp_f0(d['f0'].astype(np.float32).copy())
    loud = mel.max(1) > -6.0
    voiced = (uv == 0) & loud
    f0h, t = harvest(wav, sr, hop, pcfg, n)
    x64 = wav.astype(np.float64)
    f0h_full, t_full = pw.harvest(x64, sr, f0_floor=pcfg['f0_min'], f0_ceil=pcfg['f0_max'], frame_period=hop / sr * 1000.0)
    sp = pw.cheaptrick(x64, f0h_full, t_full, sr)[:n]                    # [T, F] power
    ap = pw.d4c(x64, f0h_full, t_full, sr)[:n]                           # [T, F] amplitude ratio
    fw = np.arange(sp.shape[1]) * sr / (2 * (sp.shape[1] - 1))
    sel_ap = voiced[: len(sp)] & (f0h[: len(sp)] > 0)                    # voiced for both extractors
    ref_share = np.array([(sp * ap ** 2)[sel_ap][:, (fw >= a) & (fw < b)].sum() / max(sp[sel_ap][:, (fw >= a) & (fw < b)].sum(), 1e-20)
                          for a, b in zip(AP_BANDS[:-1], AP_BANDS[1:])]) if sel_ap.sum() >= 10 else None
    return {'name': os.path.basename(path)[:-4], 'mel': mel, 'wav': wav, 'f0': f0_interp, 'uv': uv.astype(np.float32),
            'loud': loud, 'voiced': voiced, 'f0h': f0h, 'sel_ap': sel_ap, 'ref_share': ref_share,
            'p': power_spec(wav, hop)}


def evaluate(model, cfg, refs, device, mel_fn):
    pcfg = cfg['preprocess']
    sr, hop = pcfg['sample_rate'], pcfg['hop_size']
    freqs = np.arange(NF // 2 + 1) * sr / NF
    can_edit = hasattr(model, 'analyze')
    if can_edit:
        from glottal_edit_demo import shift_formants
    rows = []
    for r in refs:
        n = len(r['f0'])
        mel = torch.from_numpy(r['mel']).unsqueeze(0).to(device)
        f0 = torch.from_numpy(np.asarray(r['f0'], dtype=np.float32)).reshape(1, 1, n).to(device)
        uv = torch.from_numpy(r['uv']).reshape(1, 1, n).to(device)
        voiced, loud = r['voiced'], r['loud']
        row = {'name': r['name'], 'singer': r['name'].split('#')[0]}
        with torch.no_grad():
            torch.manual_seed(0)
            if can_edit:
                params = model.analyze(mel)
                y, h, z = model.synthesize(params, f0, uv)
            else:
                y, h, z = model._forward_impl(mel, f0, uv)
        y, h, z = y[0].cpu().numpy(), h.reshape(-1).cpu().numpy(), z.reshape(-1).cpu().numpy()
        x = r['wav']

        # 1. copy synthesis
        row['msstft'] = msstft(x, y)
        mel_y = mel_fn(y).T
        m = min(len(mel_y), n)
        row['mcd'] = mel_cepstral_distance(r['mel'][:m], mel_y[:m], loud[:m])
        f0y, _ = harvest(y, sr, hop, pcfg, n)
        k = min(len(f0y), len(r['f0h']))
        a, b = r['f0h'][:k] > 0, f0y[:k] > 0
        both = a & b & loud[:k]
        row['f0_cent'] = float(np.abs(1200 * np.log2(f0y[:k][both] / r['f0h'][:k][both])).mean()) if both.sum() else float('nan')
        tp, fp, fn = (a & b & loud[:k]).sum(), (~a & b & loud[:k]).sum(), (a & ~b & loud[:k]).sum()
        row['vuv_f1'] = float(2 * tp / max(2 * tp + fp + fn, 1))
        p_y = power_spec(y, hop)
        if voiced.sum() >= 10:
            bx, by = band_power(r['p'], voiced, freqs, BANDS), band_power(p_y, voiced, freqs, BANDS)
            row['level'] = float(db(by.sum()) - db(bx.sum()))
            row['level_lo'] = float(db(by[:3].sum()) - db(bx[:3].sum()))
            row['level_hi'] = float(db(by[3:].sum()) - db(bx[3:].sum()))
            row['band_abs'] = float(np.abs(db(by) - db(bx)).mean())

        # 2. decomposition against D4C
        if r['ref_share'] is not None:
            ph, pn = band_power(power_spec(h, hop), r['sel_ap'], freqs, AP_BANDS), band_power(power_spec(z, hop), r['sel_ap'], freqs, AP_BANDS)
            diff = db(pn / np.maximum(ph + pn, 1e-20)) - db(r['ref_share'])
            for (lo, hi), v, ref in zip(zip(AP_BANDS[:-1], AP_BANDS[1:]), diff, r['ref_share']):
                row[f'noise_{lo}-{hi}'] = float(v)
                row[f'refnoise_{lo}-{hi}'] = float(db(ref))
            row['noise_abs'] = float(np.abs(diff[:4]).mean())               # 0.3-8 kHz

        # 3. control
        if can_edit and voiced.sum() >= 30:
            env0, tilt0, lev0 = envelope(y, voiced, hop), tilt(p_y, voiced, freqs), db(band_power(p_y, voiced, freqs, BANDS).sum())
            with torch.no_grad():
                errs = []
                for st in (-4.0, -2.0, 2.0, 4.0):
                    torch.manual_seed(0)
                    y1 = model.synthesize(shift_formants(model, params, st), f0, uv)[0][0].cpu().numpy()
                    got = envelope_shift(env0, envelope(y1, voiced, hop), freqs)
                    row[f'formant_{st:+.0f}'] = float(got)
                    errs.append(abs(got - st))
                row['formant_abs_err'] = float(np.mean(errs))
                for label, d_rd in (('tense', -0.6), ('breathy', 0.6)):
                    torch.manual_seed(0)
                    q = {**params, 'log_rd': (params['log_rd'] + d_rd).clamp(model.log_rd_min, model.log_rd_max)}
                    p1 = power_spec(model.synthesize(q, f0, uv)[0][0].cpu().numpy(), hop)
                    row[f'rd_{label}_tilt'] = float(tilt(p1, voiced, freqs) - tilt0)
                    row[f'rd_{label}_level'] = float(db(band_power(p1, voiced, freqs, BANDS).sum()) - lev0)
                row['rd_median'] = float(params['log_rd'][0, 0][torch.as_tensor(voiced).to(device)].exp().median())
        rows.append(row)
    return rows


def summarise(rows):
    keys = [k for k in rows[0] if k not in ('name', 'singer')]
    for r in rows:
        keys += [k for k in r if k not in keys and k not in ('name', 'singer')]
    return {k: float(np.nanmean([r[k] for r in rows if k in r])) for k in keys if any(k in r for r in rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--test_dir', required=True)
    ap.add_argument('--model', action='append', required=True, help='label:config.yaml:checkpoint (repeat)')
    ap.add_argument('--out', default=None, help='json with the per-segment rows')
    ap.add_argument('--stability', default=None, help='prefix of the labels whose spread is reported (default: all with edit support)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    from preprocess import make_mel_fn
    specs = [m.split(':', 2) for m in args.model]
    first_cfg = yaml.safe_load(open(specs[0][1], encoding='utf-8'))
    paths = sorted(glob.glob(os.path.join(args.test_dir, '*.npz')))
    print(f'{len(paths)} segments; computing the references (harvest, D4C) ...', flush=True)
    refs = [reference(p, first_cfg['preprocess']) for p in paths]
    mel_fn = make_mel_fn(first_cfg['preprocess'])

    results, summaries = {}, {}
    for label, cfg_path, ckpt in specs:
        model, cfg = load_model(cfg_path, ckpt, args.device)
        assert cfg['preprocess'] == first_cfg['preprocess'], f'{label}: preprocess settings differ from the first model'
        results[label] = evaluate(model, cfg, refs, args.device, mel_fn)
        summaries[label] = summarise(results[label])
        print('done', label, flush=True)
        del model

    labels = [s[0] for s in specs]
    keys = []
    for lab in labels:
        keys += [k for k in summaries[lab] if k not in keys]
    w = max(12, max(len(l) for l in labels) + 2)
    print('\n' + f'{"metric":22s}' + ''.join(f'{l:>{w}s}' for l in labels))
    for k in keys:
        print(f'{k:22s}' + ''.join(f'{summaries[l][k]:{w}.3f}' if k in summaries[l] else ' ' * (w - 1) + '-' for l in labels))

    group = [l for l in labels if (l.startswith(args.stability) if args.stability else 'rd_median' in summaries[l])]
    if len(group) >= 3:
        print(f'\nspread over {len(group)} snapshots ({group[0]} .. {group[-1]}): mean, min, max')
        for k in keys:
            v = [summaries[l][k] for l in group if k in summaries[l]]
            if v and not k.startswith('refnoise'):
                print(f'{k:22s}{np.mean(v):10.3f}{np.min(v):10.3f}{np.max(v):10.3f}')
    if args.out:
        json.dump({'summary': summaries, 'segments': results}, open(args.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print('wrote', args.out)


if __name__ == '__main__':
    main()
