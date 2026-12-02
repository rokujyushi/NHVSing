"""Listening demo for NHVGlottal: analyse a wav, edit the parameters, write the results.

    python tools/glottal_edit_demo.py <in.wav> --snapshot <ckpt.pth> [--config config_glottal.yaml]
                                      [--out out_dir] [--morph_to <other.wav>]

Writes into the output directory:
    copy.wav            analysis -> synthesis with nothing changed
    rd_tense.wav        Rd lowered  (pressed, brighter)
    rd_breathy.wav      Rd raised   (lax, the fundamental dominates)
    formant_up.wav      tract resonances moved up by 2 semitones, pitch unchanged
    formant_down.wav    ... down by 2 semitones
    harmonic_only.wav / noise_only.wav
    morph.wav           (--morph_to) tract / Rd / gain / noise glide from <in.wav> to <other.wav>
                        over the length of <in.wav>, at the pitch of <in.wav>

F0 comes from pyworld harvest so the demo needs no extra download.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import librosa
import numpy as np
import soundfile as sf
import torch
import yaml

from dataset import norm_interp_f0
from nhvsing.glottal import reflection_to_lpc, warp_allpole, warp_cepstrum, warp_envelope_cepstrum
from nhvsing.model import select_model_class
from preprocess import make_mel_fn, active_rms


def load_features(path, pcfg):
    """wav -> (mel [1, T, D], f0 [1, 1, T] interpolated, uv [1, 1, T]) as the trainer feeds them."""
    import pyworld as pw
    sr, hop = pcfg['sample_rate'], pcfg['hop_size']
    y, sr0 = sf.read(path)
    if y.ndim > 1:
        y = y.mean(1)
    if sr0 != sr:
        y = librosa.resample(y.astype(np.float64), orig_sr=sr0, target_sr=sr)
    rms = active_rms(y.astype(np.float64))
    if rms > 1e-4:
        y = y * (pcfg['target_rms'] / rms)
    y = np.clip(y, -1.0, 1.0).astype(np.float32)
    mel = make_mel_fn(pcfg)(y)                                           # [D, T]
    f0, _ = pw.harvest(y.astype(np.float64), sr, f0_floor=pcfg['f0_min'], f0_ceil=pcfg['f0_max'],
                       frame_period=hop / sr * 1000.0)
    n = min(mel.shape[1], len(f0))
    f0_interp, uv = norm_interp_f0(f0[:n].astype(np.float32))
    as_row = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32)).reshape(1, 1, n)
    return torch.from_numpy(mel[:, :n].T.copy()).unsqueeze(0), as_row(f0_interp), as_row(uv)


def shift_formants(model, params: dict, semitones: float) -> dict:
    """Move the resonances by `semitones`; pitch and source are untouched.

    The noise filter is moved by the same ratio: part of the voiced spectrum (most of it above
    1 kHz for low voices at the pre-GAN stage) is produced by the noise branch.
    """
    ratio = 2.0 ** (semitones / 12.0)
    if 'lpc' not in params:                       # tract_param: cepstrum_minphase
        return {**params, 'tract_cep': warp_envelope_cepstrum(params['tract_cep'], ratio),
                'ccep_noise': warp_cepstrum(params['ccep_noise'], ratio)}
    lpc, d_gain = warp_allpole(params['lpc'], ratio, model.tract_gamma)
    return {**params, 'lpc': lpc, 'log_gain': params['log_gain'] + d_gain,
            'ccep_noise': warp_cepstrum(params['ccep_noise'], ratio)}


def resample_frames(x: torch.Tensor, n: int, time_dim: int) -> torch.Tensor:
    """Linear resampling of a per-frame parameter track to n frames."""
    x = x.transpose(time_dim, -1)
    y = torch.nn.functional.interpolate(x.reshape(-1, 1, x.size(-1)), size=n, mode='linear',
                                        align_corners=True).reshape(*x.shape[:-1], n)
    return y.transpose(time_dim, -1)


def morph(model, a: dict, b: dict) -> dict:
    """Glide from parameter set a to b. The tract is mixed as log area ratios (always stable)."""
    n = a['refl'].size(1)
    w = torch.linspace(0.0, 1.0, n, device=a['refl'].device)
    w_tc, w_ct = w.view(1, n, 1), w.view(1, 1, n)
    b = {'refl': resample_frames(b['refl'], n, 1), 'log_gain': resample_frames(b['log_gain'], n, 1),
         'ccep_noise': resample_frames(b['ccep_noise'], n, 1), 'log_rd': resample_frames(b['log_rd'], n, 2)}
    lar = torch.atanh(a['refl'] / model.refl_limit) * (1 - w_tc) + torch.atanh(b['refl'] / model.refl_limit) * w_tc
    refl = torch.tanh(lar) * model.refl_limit
    return {
        'log_rd':     a['log_rd'] * (1 - w_ct) + b['log_rd'] * w_ct,
        'log_gain':   a['log_gain'] * (1 - w_tc) + b['log_gain'] * w_tc,
        'refl':       refl,
        'lpc':        reflection_to_lpc(refl),
        'ccep_noise': a['ccep_noise'] * (1 - w_tc) + b['ccep_noise'] * w_tc,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('wav')
    ap.add_argument('--snapshot', required=True)
    ap.add_argument('--config', default='config_glottal.yaml')
    ap.add_argument('--out', default='glottal_demo')
    ap.add_argument('--morph_to', default=None)
    ap.add_argument('--rd_shift', type=float, default=0.6, help='shift of log Rd for the tense / breathy files')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding='utf-8'))
    vc, lc = cfg['model']['vocoder'], cfg['model']['ltv_filter']
    model = select_model_class(vc, lc)(vc, lc).to(args.device).eval()
    snap = torch.load(args.snapshot, map_location=args.device)
    model.load_state_dict(snap['model'] if isinstance(snap, dict) and 'model' in snap else snap)

    sr = cfg['preprocess']['sample_rate']
    mel, f0, uv = (t.to(args.device) for t in load_features(args.wav, cfg['preprocess']))
    os.makedirs(args.out, exist_ok=True)

    def write(name, params, **kw):
        y, _, _ = model.synthesize(params, f0, uv, **kw)
        y = y[0].cpu().numpy()
        peak = float(np.abs(y).max())
        if peak > 0.98:                           # an edit can raise the level; scale instead of clipping
            y = y * (0.98 / peak)
        sf.write(os.path.join(args.out, name + '.wav'), y, sr)
        print('wrote', name + '.wav' + (f'  (scaled by {0.98 / peak:.2f} to avoid clipping)' if peak > 0.98 else ''))

    with torch.no_grad():
        p = model.analyze(mel)
        voiced = uv[0, 0] < 0.5
        if voiced.any():
            print(f"Rd over the voiced frames: median {p['log_rd'][0, 0][voiced].exp().median():.2f}, "
                  f"range {p['log_rd'][0, 0][voiced].exp().min():.2f}-{p['log_rd'][0, 0][voiced].exp().max():.2f}")
        write('copy', p)
        write('harmonic_only', p, noise_gain=0.0)
        write('noise_only', p, harmonic_gain=0.0)
        clamp = lambda v: v.clamp(model.log_rd_min, model.log_rd_max)
        write('rd_tense', {**p, 'log_rd': clamp(p['log_rd'] - args.rd_shift)})
        write('rd_breathy', {**p, 'log_rd': clamp(p['log_rd'] + args.rd_shift)})
        write('formant_up', shift_formants(model, p, 2.0))
        write('formant_down', shift_formants(model, p, -2.0))
        if args.morph_to:
            mel_b, _, _ = (t.to(args.device) for t in load_features(args.morph_to, cfg['preprocess']))
            write('morph', morph(model, p, model.analyze(mel_b)))


if __name__ == '__main__':
    main()
