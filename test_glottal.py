"""Checks for the glottal source / vocal-tract DSP and the NHVGlottal model.

    python test_glottal.py        (or: pytest test_glottal.py)
"""
import math

import numpy as np
import torch
import yaml

from nhvsing.glottal import (lf_harmonics, lf_period, build_lf_table, generate_glottal_source,
                             reflection_to_lpc, lpc_to_reflection, allpole_to_imp,
                             hann_ltv_fir_causal, warp_allpole, warp_cepstrum)
from nhvsing.model import NHVSingV3, NHVGlottal, select_model_class

SR = 44100.0


def _cfg(path):
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def test_lf_pulse_shape():
    """Zero net flow, excitation peak at te, and H1-H2 rising monotonically with Rd."""
    h1h2 = []
    for rd in (0.3, 0.5, 0.8, 1.2, 2.0, 2.7):
        wave, te = lf_period(rd, 16384)
        assert abs(wave.mean()) < 1e-6
        assert abs(wave.argmin() / 16384 - te) < 0.02
        c = np.abs(lf_harmonics(rd, 200))
        assert abs(np.mean(c ** 2) - 1.0) < 1e-9
        h1h2.append(20 * math.log10(c[0] / c[1]))
    assert all(b > a for a, b in zip(h1h2, h1h2[1:])), h1h2


def test_source_matches_reference():
    """At an Rd node and constant F0 the source equals the direct harmonic sum."""
    n_rd, lo, hi = 33, math.log(0.3), math.log(2.7)
    re, im = build_lf_table(200, n_rd, 0.3, 2.7)
    f0, n = 220.5, 4096                                    # 200 samples per period
    f0_t = torch.full((1, 1, n), f0)
    for node in (0, 16, 32):
        log_rd = lo + (hi - lo) * node / (n_rd - 1)
        src = generate_glottal_source(f0_t, torch.full((1, 1, n), log_rd), torch.from_numpy(re).float(),
                                      torch.from_numpy(im).float(), SR, lo, hi)[0, 0].numpy()
        theta = 2 * math.pi * f0 / SR * np.arange(1, n + 1)             # phase after the cumsum
        k = np.arange(1, 201)[:, None]
        mask = 1.0 / (1.0 + np.exp(np.minimum(k * f0 - SR / 2, 50.0)))                  # the soft Nyquist mask
        c = (re[node] + 1j * im[node])[:, None]
        ref = np.sum(np.real(c * np.exp(1j * k * theta)) * mask, axis=0) * 0.01
        assert np.max(np.abs(src - ref)) < 2e-4 * np.max(np.abs(ref)), node


def test_source_gradient_reaches_rd():
    re, im = build_lf_table(200, 33, 0.3, 2.7)
    log_rd = torch.full((2, 1, 2048), 0.1, requires_grad=True)
    src = generate_glottal_source(torch.full((2, 1, 2048), 300.0), log_rd, torch.from_numpy(re).float(),
                                  torch.from_numpy(im).float(), SR, math.log(0.3), math.log(2.7))
    src.pow(2).sum().backward()
    assert torch.isfinite(log_rd.grad).all() and log_rd.grad.abs().sum() > 0


def test_reflection_roundtrip_and_stability():
    torch.manual_seed(0)
    refl = torch.tanh(torch.randn(3, 5, 44)) * 0.999
    lpc = reflection_to_lpc(refl.double())
    # the step-down recursion divides by (1 - k^2) 44 times, so check it on moderate values
    mild = torch.tanh(torch.randn(3, 5, 44) * 0.3).double()
    assert torch.allclose(lpc_to_reflection(reflection_to_lpc(mild)), mild, atol=1e-9)
    # extreme coefficients put poles within 1e-15 of the unit circle, below what np.roots resolves,
    # so allow rounding here and check the strict bound on the filter the model uses (z / gamma)
    a = lpc[0, 0].numpy()
    assert np.abs(np.roots(a)).max() < 1.0 + 1e-9
    assert np.abs(np.roots(a * 0.997 ** np.arange(45))).max() < 0.997 + 1e-9


def test_allpole_impulse_response():
    """allpole_to_imp equals running the recursive filter on an impulse."""
    from scipy.signal import lfilter
    torch.manual_seed(1)
    refl = torch.tanh(torch.randn(44) * 0.7) * 0.999
    lpc = reflection_to_lpc(refl.double())
    gamma, n = 0.997, 2048
    imp = allpole_to_imp(lpc, torch.tensor([0.5], dtype=torch.float64), n, gamma).numpy()
    a = lpc.numpy() * gamma ** np.arange(45)
    x = np.zeros(8 * n); x[0] = 0.5
    full = lfilter([1.0], a, x)
    ref = full.reshape(8, n).sum(0)                       # the frequency sampling wraps the tail
    assert np.max(np.abs(imp - ref)) < 1e-6 * np.max(np.abs(ref))
    tail = np.max(np.abs(full[n:])) / np.max(np.abs(full))
    assert tail < 10 ** (-40 / 20), tail                  # what is left after the buffer


def test_allpole_stacked_poles_stay_finite():
    """Saturated reflection coefficients stack the poles; float32 input must still give a bounded response."""
    floor, n = 1e-4, 2048
    for sign in (1.0, -1.0):
        for scale in (0.9, 0.97, 0.999):
            lpc = reflection_to_lpc(torch.full((44,), sign * scale))
            imp = allpole_to_imp(lpc, torch.ones(1), n, 0.997, floor)
            assert torch.isfinite(imp).all(), (sign, scale)
            assert torch.fft.rfft(imp.double()).abs().max() <= 1.0 / (2 * floor) * 1.001
    torch.manual_seed(5)
    lpc = reflection_to_lpc(torch.tanh(torch.randn(2000, 44) * 2.0) * 0.999)
    assert torch.isfinite(allpole_to_imp(lpc, torch.ones(2000, 1), n, 0.997, floor)).all()


def test_causal_ltv_fir_constant_filter():
    """With the same filter in every frame the Hann WOLA is a plain convolution."""
    torch.manual_seed(2)
    hop, n_frame, taps = 256, 12, 2048
    x = torch.randn(1, 1, hop * n_frame, dtype=torch.float64)
    h = torch.randn(taps, dtype=torch.float64) * torch.exp(-torch.arange(taps) / 200.0)
    y = hann_ltv_fir_causal(x, h.expand(1, n_frame, taps), hop)
    ref = torch.nn.functional.conv1d(torch.nn.functional.pad(x, [taps - 1, 0]), h.flip(0).view(1, 1, -1))
    assert y.shape == x.shape
    # the last hop only has half a window (as in dsp.hann_ltv_fir); before it the windows sum to one
    assert torch.max(torch.abs(y[..., :-hop] - ref[..., :-hop])) < 1e-9


def test_warp_allpole():
    """ratio 1 gives the filter back; ratio r moves a resonance from f to r * f at the same level."""
    torch.manual_seed(4)
    gamma = 0.997
    lpc = reflection_to_lpc(torch.tanh(torch.randn(6, 44) * 0.6).double() * 0.999)
    same, d_gain = warp_allpole(lpc, 1.0, gamma)
    assert torch.allclose(same, lpc, atol=1e-6) and d_gain.abs().max() < 1e-6

    # one resonance at 1 kHz
    w0, radius = 2 * math.pi * 1000.0 / SR, 0.99
    one = torch.zeros(45, dtype=torch.float64)
    one[0], one[1], one[2] = 1.0, -2 * radius * math.cos(w0), radius ** 2
    ratio = 2.0 ** (3.0 / 12.0)
    moved, d_gain = warp_allpole(one, ratio, 1.0, n_fft=16384)
    resp = lambda a, g: g / torch.fft.rfft(a, n=16384).abs()
    before, after = resp(one, 1.0), resp(moved, torch.exp(d_gain))
    hz = lambda i: i * SR / 16384
    assert abs(hz(after.argmax().item()) / hz(before.argmax().item()) - ratio) < 0.01
    assert abs(20 * math.log10(after.max().item() / before.max().item())) < 0.5


def test_warp_cepstrum():
    """ratio 1 gives the cepstrum back; ratio r moves a bump of the log spectrum from f to r * f."""
    from nhvsing.dsp import complex_cepstrum_to_fft
    torch.manual_seed(6)
    ccep = torch.randn(3, 256, dtype=torch.float64) * 0.05
    assert torch.allclose(warp_cepstrum(ccep, 1.0), ccep, atol=1e-9)

    n_fft, f0 = 4096, 1500.0
    hz = torch.arange(n_fft // 2 + 1, dtype=torch.float64) * SR / n_fft
    bump = 2.0 * torch.exp(-0.5 * ((hz - f0) / 150.0) ** 2)                 # log-magnitude bump
    full = torch.fft.irfft(bump, n=n_fft)
    one = torch.cat([full[:128], full[-128:]])                              # 256-point cepstrum
    ratio = 2.0 ** (4.0 / 12.0)
    peak = lambda c: hz[complex_cepstrum_to_fft(c, n_fft)[1][: n_fft // 2 + 1].argmax()].item()
    assert abs(peak(one) - f0) < 15.0
    assert abs(peak(warp_cepstrum(one, ratio)) / f0 - ratio) < 0.01


def test_voiced_noise_penalty():
    """Zero while the noise stays under the limit, the excess in dB above it, unvoiced frames ignored."""
    from nhvsing.glottal import voiced_noise_penalty
    torch.manual_seed(7)
    hop, n_frame = 256, 40
    harm = torch.randn(2, hop * n_frame)                                    # white: same level in every band
    noise = torch.randn(2, hop * n_frame, requires_grad=True)
    uv, valid = torch.zeros(2, n_frame), torch.ones(2, n_frame)
    pen = lambda g, u=uv: voiced_noise_penalty(harm, noise * g, u, valid, hop, SR)
    assert pen(10 ** (-20 / 20)).item() < 0.05                              # 20 dB under: inside both limits
    loud = pen(10 ** (10 / 20))                                             # 10 dB over: 16 dB / 10 dB excess
    assert 10.0 < loud.item() < 16.5
    loud.backward()
    assert noise.grad.abs().sum() > 0
    assert pen(10.0, torch.ones(2, n_frame)).item() == 0.0                  # nothing voiced


def test_cepstrum_tract():
    """Envelope cepstrum -> all-pole / minimum-phase filter: both reproduce the envelope."""
    from nhvsing.glottal import (cepstrum_to_allpole, cepstrum_to_log_envelope,
                                 cepstrum_to_minphase_imp, warp_envelope_cepstrum)
    torch.manual_seed(8)
    n_fft = 2048
    cep = torch.randn(3, 64, dtype=torch.float64) * 0.4 / torch.arange(64).clamp(min=1) ** 1.5   # a smooth envelope
    w = torch.arange(n_fft // 2 + 1, dtype=torch.float64) * (2 * math.pi / n_fft)
    target = cep[:, :1] + 2.0 * (cep[:, 1:, None] * torch.cos(torch.arange(1, 64)[:, None] * w)).sum(1)
    assert (cepstrum_to_log_envelope(cep, n_fft) - target).abs().max() < 1e-9

    # all-pole fit: close to the envelope (peaks better than valleys), and minimum phase
    lpc, log_gain = cepstrum_to_allpole(cep, 44, n_fft=n_fft)
    fit = log_gain - torch.log(torch.fft.rfft(lpc.double(), n=n_fft).abs())
    assert (fit - target).abs().mean() < 0.03 and (fit - target).abs().max() < 0.3, (fit - target).abs().max()
    assert np.abs(np.roots(lpc[0].numpy())).max() < 1.0

    # minimum-phase filter: exact magnitude, causal (nothing wraps into the end of the buffer)
    imp = cepstrum_to_minphase_imp(cep, torch.ones(3, 1, dtype=torch.float64), n_fft)
    assert (torch.log(torch.fft.rfft(imp).abs()) - target).abs().max() < 1e-6
    assert imp[:, n_fft // 2:].abs().max() < 1e-6 * imp.abs().max()
    ref = torch.fft.irfft(torch.exp(log_gain.double()) / torch.fft.rfft(lpc.double(), n=n_fft), n=n_fft)
    assert (imp - ref).abs().max() < 0.1 * ref.abs().max()                    # the two filters agree

    assert torch.allclose(warp_envelope_cepstrum(cep, 1.0), cep, atol=1e-6)
    cep.requires_grad_(True)
    lpc, log_gain = cepstrum_to_allpole(cep, 12)
    (lpc.sum() + log_gain.sum()).backward()
    assert torch.isfinite(cep.grad).all() and cep.grad.abs().sum() > 0


def test_tract_param_variants_run():
    """Each tract_param builds, synthesises finite audio and passes gradients to its head."""
    cfg = yaml.safe_load(open('config_glottal.yaml', encoding='utf-8'))
    vc = cfg['model']['vocoder']
    for mode in ('cepstrum_allpole', 'cepstrum_minphase'):
        lc = {**cfg['model']['ltv_filter'], 'tract_param': mode}
        model = NHVGlottal(vc, lc)
        mel, f0, uv = _batch(2, 24, 'cpu')
        y = model(mel, f0, uv)
        assert torch.isfinite(y).all() and y.shape == (2, 24 * 256), (mode, y.shape)
        y.pow(2).mean().backward()
        g = model.convs_onnx.head_tract.weight.grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, mode


def _batch(n_batch, n_frame, device):
    mel = torch.randn(n_batch, n_frame, 128, device=device) * 2.0 - 5.0
    f0 = torch.full((n_batch, 1, n_frame), 300.0, device=device)
    f0[:, :, : n_frame // 4] = 0.0
    uv = (f0 == 0).float()
    f0 = torch.where(f0 == 0, torch.full_like(f0, 300.0), f0)          # interpolated F0, as in training
    return mel, f0, uv


def test_model_matches_v3_interface():
    """Same call, same output shape as V3; finite output; every head gets a gradient."""
    cfg = _cfg('config_glottal.yaml')['model']
    assert select_model_class(cfg['vocoder'], cfg['ltv_filter']) is NHVGlottal
    assert issubclass(NHVGlottal, NHVSingV3)                            # train_v3.py keys on this
    torch.manual_seed(3)
    model = NHVGlottal(cfg['vocoder'], cfg['ltv_filter']).train()
    v3cfg = _cfg('config_v3_2.yaml')['model']
    v3 = NHVSingV3(v3cfg['vocoder'], v3cfg['ltv_filter']).train()
    mel, f0, uv = _batch(2, 64, 'cpu')

    y, harm, noise = model.forward_train(mel, f0, uv)
    assert y.shape == v3(mel, f0, uv).shape == (2, 64 * 256)
    assert torch.isfinite(y).all()
    assert harm[:, :, : 16 * 256 - 256].abs().max() == 0               # gated where unvoiced
    y.pow(2).mean().backward()
    for name in ('head_tract', 'head_rd', 'head_gain', 'head_noise'):
        g = getattr(model.convs_onnx, name).weight_g if hasattr(getattr(model.convs_onnx, name), 'weight_g') \
            else getattr(model.convs_onnx, name).weight.grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, name
    assert not any(k.startswith('lf_') for k in model.state_dict())

    # analysis -> synthesis is the same computation as forward
    model.eval()
    with torch.no_grad():
        a = model(mel, f0, uv, noise_std=0.0)
        b, _, _ = model.synthesize(model.analyze(mel), f0, uv, noise_std=0.0)
    assert torch.equal(a, b)


def test_v3_checkpoint_warm_start_names():
    """The trunk and noise head line up with a V3 state_dict."""
    cfg = _cfg('config_glottal.yaml')['model']
    v3cfg = _cfg('config_v3_2.yaml')['model']
    model = NHVGlottal(cfg['vocoder'], cfg['ltv_filter'])
    v3 = NHVSingV3(v3cfg['vocoder'], v3cfg['ltv_filter'])
    missing, unexpected = model.load_state_dict(v3.state_dict(), strict=False)
    assert all('head_harm' in k or 'quef_norm_harm' in k for k in unexpected), unexpected
    assert all(any(h in k for h in ('head_tract', 'head_rd', 'head_gain')) for k in missing), missing


def report_training_step_cost():
    """Not a test: time and peak memory of one forward + backward at the config's batch size."""
    if not torch.cuda.is_available():
        print('no CUDA: skipped'); return
    import time
    for path, cls in (('config_v3_2.yaml', NHVSingV3), ('config_glottal.yaml', NHVGlottal)):
        cfg = _cfg(path)
        m = cfg['model']
        model = cls(m['vocoder'], m['ltv_filter']).cuda().train()
        n_batch = cfg['training']['batch_size']
        mel, f0, uv = _batch(n_batch, 71, 'cuda')          # 71 frames = longest pitch-augmented crop
        for i in range(3):
            torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
            y = model(mel, f0, uv)
            y.pow(2).mean().backward()
            torch.cuda.synchronize()
        print(f'{cls.__name__}: batch {n_batch}, {time.time() - t:.2f} s/step (generator only), '
              f'peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB')
        del model, y
        torch.cuda.empty_cache()


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok  ', name)
    # Opt-in: the V3 row needs ~24.5 GB of GPU memory at its batch size; on a smaller card
    # the driver spills into system RAM.
    import sys
    if '--cost' in sys.argv:
        report_training_step_cost()
