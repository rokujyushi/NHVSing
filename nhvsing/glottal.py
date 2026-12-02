"""Glottal source + vocal-tract filter DSP for NHVGlottal.

The V3 generator drives one black-box time-varying filter with a flat 200-harmonic pulse.
Here the voiced branch is split into two parts that can be edited separately:

  source : an LF-model glottal pulse whose shape is set by one parameter Rd
           (low Rd = pressed / tense, high Rd = lax / breathy)
  tract  : an all-pole filter given as reflection coefficients (always stable)

Both stay inside the existing additive-harmonic + frame-wise LTV-FIR machinery, so there
is no sample-wise IIR recursion (which would block the ONNX export).

References (re-implemented from the papers, no code taken):
  G. Fant, "The LF-model revisited. Transformations and frequency domain analysis",
    STL-QPSR 36(2-3), 1995  (Rd -> Ra/Rk/Rg)
  C.-Y. Yu and G. Fazekas, "Singing Voice Synthesis Using Differentiable LPC and
    Glottal-Flow-Inspired Wavetables", ISMIR 2023  (GOLF: Rd range, frame-wise LPC)
"""
import math
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import pad

from .dsp import frame_signal, _framewise_corr_ola


# ── LF model (numpy, runs once at model construction) ─────────────────────────────

def _bisect(fn, lo: float, hi: float, n_iter: int = 200) -> float:
    f_lo = fn(lo)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        f_mid = fn(mid)
        if (f_mid > 0) == (f_lo > 0):
            lo, f_lo = mid, f_mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def lf_timing(rd: float) -> Tuple[float, float, float]:
    """Rd -> (tp, te, ta) for a period of length 1 (Fant 1995)."""
    rap = (-1.0 + 4.8 * rd) / 100.0
    rkp = (22.4 + 11.8 * rd) / 100.0
    rgp = 0.25 * rkp / (0.11 * rd / (0.5 + 1.2 * rkp) - rap)
    tp = 1.0 / (2.0 * rgp)
    te = tp * (1.0 + rkp)
    return tp, te, rap


def lf_period(rd: float, n: int) -> Tuple[np.ndarray, float]:
    """One period of the LF glottal-flow derivative, sampled at n points, with Ee = 1.

    Returns (waveform [n], te). The main excitation (the negative peak) is at t = te.
    """
    tp, te, ta = lf_timing(rd)
    wg = math.pi / tp
    tb = 1.0 - te
    # return phase: eps * ta = 1 - exp(-eps * tb)
    eps = _bisect(lambda e: e * ta - 1.0 + math.exp(-e * tb), 1e-6 + 1.0 / tb * 1e-3, 1.0 / ta + 1e3)
    if eps * ta < 1e-9:                       # degenerate bracket: fall back to the fixed point
        eps = 1.0 / ta
    ret_area = -(1.0 / (eps * ta)) * ((1.0 - math.exp(-eps * tb)) / eps - tb * math.exp(-eps * tb))

    def balance(alpha: float) -> float:
        e0 = -1.0 / (math.exp(alpha * te) * math.sin(wg * te))
        open_area = e0 * (math.exp(alpha * te) * (alpha * math.sin(wg * te) - wg * math.cos(wg * te))
                          + wg) / (alpha * alpha + wg * wg)
        return open_area + ret_area

    # the net flow over a period must be zero; find the growth rate alpha that balances it
    grid = np.linspace(-200.0, 400.0, 6001)
    vals = np.array([balance(a) for a in grid])
    idx = np.where(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]
    if len(idx) == 0:
        raise ValueError(f"LF model: no area-balanced solution for Rd={rd}")
    alpha = _bisect(balance, float(grid[idx[0]]), float(grid[idx[0] + 1]))
    e0 = -1.0 / (math.exp(alpha * te) * math.sin(wg * te))

    t = np.arange(n, dtype=np.float64) / n
    open_phase = e0 * np.exp(alpha * t) * np.sin(wg * t)
    ret_phase = -(1.0 / (eps * ta)) * (np.exp(-eps * (t - te)) - math.exp(-eps * tb))
    return np.where(t <= te, open_phase, ret_phase), te


def lf_harmonics(rd: float, n_harmonic: int, n_period: int = 16384) -> np.ndarray:
    """Complex harmonic amplitudes c_k (k = 1..n_harmonic) of the LF pulse for one Rd.

    x(theta) = Re sum_k c_k exp(j k theta), with the excitation instant te at theta = 0
    (the same place as the peak of the flat pulse train it replaces). Scaled to unit
    mean power over the harmonics, so changing Rd changes the timbre, not the level.
    """
    wave, te = lf_period(rd, n_period)
    spec = np.fft.rfft(wave)[1:n_harmonic + 1] * (2.0 / n_period)
    k = np.arange(1, n_harmonic + 1)
    spec = spec * np.exp(2j * math.pi * k * te)            # move te to phase 0
    return spec / math.sqrt(np.mean(np.abs(spec) ** 2))


def build_lf_table(n_harmonic: int, n_rd: int, rd_min: float,
                   rd_max: float) -> Tuple[np.ndarray, np.ndarray]:
    """LF harmonics at n_rd log-spaced Rd nodes: (re [n_rd, H], im [n_rd, H]).

    The synthesiser cross-fades the two neighbouring nodes (a wavetable cross-fade, as in
    GOLF). It builds one band-limited pulse signal per node without a graph and mixes two
    of them per sample, so the backward pass holds [batch, 1, n_sample] tensors instead of a
    [batch, n_harmonic, n_sample] map per coefficient.
    """
    rds = np.exp(np.linspace(math.log(rd_min), math.log(rd_max), n_rd))
    table = np.stack([lf_harmonics(float(r), n_harmonic) for r in rds])        # [K, H] complex
    return table.real, table.imag


# ── source ─────────────────────────────────────────────────────────────────────────

def glottal_node_signals(f0_t: Tensor, table_re: Tensor, table_im: Tensor,
                         sampling_rate: float, start_phase: Optional[Tensor] = None,
                         harm_chunk: int = 20, time_block: int = 32768) -> Tensor:
    """Band-limited pulse train of every Rd node, following f0. No gradient (f0 is an input).

    f0_t: [B, 1, n] Hz per sample.  Returns [B, n_rd, n].
    Phase accumulation matches dsp.generate_impulse_train (float64 cumsum, wrapped to one
    cycle before the float32 cos), including the soft Nyquist mask per harmonic.
    """
    n_harmonic = table_re.size(1)
    n_sample = f0_t.size(-1)
    with torch.no_grad():
        phase = f0_t.double().cumsum(dim=-1)
        outs: List[Tensor] = []
        s = 0
        while s < n_sample:
            e = min(n_sample, s + time_block)
            f0_blk = f0_t[:, :, s:e]
            acc = torch.zeros(f0_t.size(0), table_re.size(0), e - s,
                              dtype=f0_t.dtype, device=f0_t.device)
            k = 0
            while k < n_harmonic:
                ke = min(n_harmonic, k + harm_chunk)
                fm = torch.arange(float(k + 1), float(ke + 1), device=f0_t.device,
                                  dtype=f0_t.dtype).reshape(1, ke - k, 1)
                weight = torch.sigmoid(-(fm * f0_blk - sampling_rate / 2.0))
                cycles = phase[:, :, s:e] * (fm.double() / sampling_rate)
                if start_phase is not None:
                    cycles = cycles + fm.double() * start_phase.double()
                ang = ((cycles - torch.floor(cycles)) * (2.0 * math.pi)).to(f0_t.dtype)
                acc = acc + torch.einsum('kh,bhn->bkn', table_re[:, k:ke], torch.cos(ang) * weight)
                acc = acc - torch.einsum('kh,bhn->bkn', table_im[:, k:ke], torch.sin(ang) * weight)
                k = ke
            outs.append(acc)
            s = e
        return outs[0] if len(outs) == 1 else torch.cat(outs, dim=-1)


def generate_glottal_source(f0_t: Tensor, log_rd_t: Tensor, table_re: Tensor, table_im: Tensor,
                            sampling_rate: float, log_rd_min: float, log_rd_max: float,
                            start_phase: Optional[Tensor] = None) -> Tensor:
    """LF glottal pulse train. f0_t, log_rd_t: [B, 1, n] -> [B, 1, n].

    The gradient reaches log_rd_t through the cross-fade position between two Rd nodes.
    Same 0.01 scale as the flat pulse train of V3.
    """
    nodes = glottal_node_signals(f0_t, table_re, table_im, sampling_rate, start_phase)
    n_rd = table_re.size(0)
    pos = (log_rd_t - log_rd_min) / (log_rd_max - log_rd_min) * (n_rd - 1)
    pos = pos.clamp(0.0, float(n_rd - 1))                                # [B, 1, n]
    i0 = pos.detach().floor().clamp(max=n_rd - 2).long()
    frac = pos - i0.to(pos.dtype)
    lo = torch.gather(nodes, 1, i0)
    hi = torch.gather(nodes, 1, i0 + 1)
    return (lo + (hi - lo) * frac) * 0.01


# ── vocal tract ────────────────────────────────────────────────────────────────────

def reflection_to_lpc(refl: Tensor) -> Tensor:
    """Step-up recursion. refl: [..., M] with |k| < 1 -> A(z) coefficients [..., M + 1], a_0 = 1."""
    a = torch.ones_like(refl[..., :1])
    for m in range(refl.size(-1)):
        k = refl[..., m:m + 1]
        zero = torch.zeros_like(k)
        a = torch.cat([a, zero], dim=-1) + k * torch.cat([zero, a.flip(-1)], dim=-1)
    return a


def lpc_to_reflection(lpc: Tensor) -> Tensor:
    """Step-down recursion (inverse of reflection_to_lpc). For editing tools, not training."""
    a = lpc / lpc[..., :1]
    ks = []
    for m in range(lpc.size(-1) - 1, 0, -1):
        k = a[..., m:m + 1]
        ks.append(k)
        a = (a[..., :m] - k * a[..., 1:m + 1].flip(-1)) / (1.0 - k * k).clamp(min=1e-9)
    return torch.cat(ks[::-1], dim=-1)


def allpole_to_imp(lpc: Tensor, gain: Tensor, fft_size: int, gamma: float, floor: float = 0.0) -> Tensor:
    """Causal impulse response of gain / A(z / gamma), sampled over fft_size points.

    lpc: [..., M + 1], gain: [..., 1].  Returns [..., fft_size], time 0 at index 0.
    gamma < 1 pulls every pole inside radius gamma (a bandwidth floor of
    -ln(gamma) * sr / pi Hz), so the response has decayed by gamma ** fft_size at the end
    of the buffer and the frequency sampling cannot wrap a long tail back to the start.

    Several poles at one frequency multiply: |A| can come down to (1 - gamma) ** order, far
    below what float32 resolves (A is a sum of terms of size ~|lpc|), so A is evaluated in
    float64. floor > 0 additionally bounds the peak gain to 1 / (2 * floor) by using
    conj(A) / (|A|^2 + floor^2) instead of 1 / A; resonances lower than 1 / (10 * floor)
    are unchanged to within 1 %.
    """
    order = lpc.size(-1) - 1
    a = lpc.double()
    decay = gamma ** torch.arange(order + 1, dtype=a.dtype, device=a.device)
    a_spec = torch.fft.rfft(a * decay, n=fft_size, dim=-1)
    if floor > 0:
        inv = a_spec.conj() / (a_spec.real ** 2 + a_spec.imag ** 2 + floor ** 2)
    else:
        inv = 1.0 / a_spec
    return torch.fft.irfft(gain.double() * inv, n=fft_size, dim=-1).to(lpc.dtype)


def hann_ltv_fir_causal(x: Tensor, filters: Tensor, frame_size: int,
                        frame_block: int = 0) -> Tensor:
    """dsp.hann_ltv_fir for causal filters (time 0 at index 0, no fftshift).

    The cepstral filters of V3 are stored time-wrapped, so only half of their buffer is
    causal. An all-pole response is purely causal and rings for a long time; keeping it
    unwrapped uses the whole buffer for the decay.
    x: [B, 1, n_sample], filters: [B, n_frame, filter_size] -> [B, 1, n_sample]
    """
    ws = frame_size * 2
    window = torch.hann_window(ws, periodic=True, dtype=x.dtype, device=x.device)
    n_sample = x.size(-1)
    wl = ws // 2
    wr = ws - wl - 1
    padded = pad(x, [wl, wr])
    framed = frame_signal(padded, ws, frame_size).transpose(-1, -2) * window
    y = _framewise_corr_ola(framed, filters, frame_size, "fft", frame_block)
    return y[..., wl: n_sample + wl]


# ── editing helpers (not used in training) ─────────────────────────────────────────

def levinson(r: Tensor, order: int) -> Tuple[Tensor, Tensor]:
    """Levinson-Durbin. r: [..., >= order + 1] autocorrelation -> (A(z) [..., order + 1], error [..., 1])."""
    a = torch.ones_like(r[..., :1])
    err = r[..., :1].clone()
    for m in range(1, order + 1):
        acc = torch.sum(a * r[..., 1:m + 1].flip(-1), dim=-1, keepdim=True)
        k = -acc / err.clamp(min=1e-30)
        zero = torch.zeros_like(k)
        a = torch.cat([a, zero], dim=-1) + k * torch.cat([zero, a.flip(-1)], dim=-1)
        err = err * (1.0 - k * k)
    return a, err


def warp_allpole(lpc: Tensor, ratio: float, gamma: float, n_fft: int = 4096) -> Tuple[Tensor, Tensor]:
    """Move the resonances of an all-pole filter along the frequency axis (formant shift).

    The envelope 1 / |A(z / gamma)|^2 is read at frequency / ratio (ratio > 1 moves formants
    up; above the old Nyquist the last value is held) and an all-pole filter of the same order
    is refitted to it. Moving the poles themselves is not usable: poles near Nyquist pile up.

    lpc: [..., M + 1].  Returns (lpc' [..., M + 1], log-gain change [..., 1]); lpc' is given
    in the same convention as the input, i.e. before the synthesiser applies gamma.
    """
    order = lpc.size(-1) - 1
    decay = gamma ** torch.arange(order + 1, dtype=torch.float64, device=lpc.device)
    spec = torch.fft.rfft(lpc.double() * decay, n=n_fft, dim=-1)
    log_power = -torch.log(spec.real ** 2 + spec.imag ** 2)                 # [..., n_fft / 2 + 1]
    n_bin = log_power.size(-1)
    pos = (torch.arange(n_bin, dtype=torch.float64, device=lpc.device) / ratio).clamp(max=n_bin - 1)
    i0 = pos.floor().clamp(max=n_bin - 2).long()
    frac = pos - i0.to(pos.dtype)
    warped = log_power[..., i0] * (1.0 - frac) + log_power[..., i0 + 1] * frac
    autocorr = torch.fft.irfft(torch.exp(warped), n=n_fft, dim=-1)
    new_lpc, err = levinson(autocorr, order)
    return (new_lpc / decay).to(lpc.dtype), (0.5 * torch.log(err.clamp(min=1e-30))).to(lpc.dtype)


def warp_cepstrum(ccep: Tensor, ratio: float, n_fft: int = 4096) -> Tensor:
    """warp_allpole for a filter given as a complex cepstrum (the noise branch).

    The log spectrum (log magnitude and phase) is read at frequency / ratio and turned back
    into a cepstrum of the same size, in the layout of dsp.fftpad (positive quefrencies first,
    negative ones last). Without this a formant shift only moves the voiced part.
    ccep: [..., C] -> [..., C]
    """
    size = ccep.size(-1)
    n_pos = size - size // 2
    c = ccep.double()
    padded = torch.cat([c[..., :n_pos], c.new_zeros(*c.shape[:-1], n_fft - size), c[..., n_pos:]], dim=-1)
    log_spec = torch.fft.rfft(padded, dim=-1)                                # real: log |X|, imag: arg X
    n_bin = log_spec.size(-1)
    pos = (torch.arange(n_bin, dtype=torch.float64, device=ccep.device) / ratio).clamp(max=n_bin - 1)
    i0 = pos.floor().clamp(max=n_bin - 2).long()
    frac = pos - i0.to(pos.dtype)
    warped = log_spec[..., i0] * (1.0 - frac) + log_spec[..., i0 + 1] * frac
    out = torch.fft.irfft(warped, n=n_fft, dim=-1)
    return torch.cat([out[..., :n_pos], out[..., n_fft - size // 2:]], dim=-1).to(ccep.dtype)


def voiced_noise_penalty(sig_harm: Tensor, sig_noise: Tensor, uv: Tensor, valid: Tensor, hop: int,
                         fs: float, bands=((300.0, 4000.0, 6.0), (4000.0, 8000.0, 0.0)),
                         n_fft: int = 1024, eps: float = 1e-9) -> Tensor:
    """Penalty for the noise branch carrying the voiced spectrum.

    The spectral losses cannot tell harmonics from noise where the harmonics are not resolved
    (high bands of low voices), and the noise filter is the easier fit, so the voiced highs end
    up in the noise branch. Each (lo Hz, hi Hz, margin dB) range is cut into half-octave bands;
    in a voiced frame the noise level of a band may not exceed the harmonic level minus the
    margin. The excess, in dB, is averaged over the voiced frames and bands.

    The harmonic level is a fixed reference (no gradient): the penalty lowers the noise and the
    reconstruction losses then make the voiced branch fill the gap.

    sig_harm, sig_noise: [B, n] waveforms    uv: [B, T] 1 = unvoiced    valid: [B, T] 1 = not padding
    """
    win = torch.hann_window(n_fft, device=sig_harm.device)
    power = lambda x: torch.stft(x.float(), n_fft, hop, window=win, return_complex=True).abs().pow(2)
    p_h, p_n = power(sig_harm).detach(), power(sig_noise)                     # [B, F, T']
    n = min(p_h.size(-1), uv.size(-1))
    voiced = ((uv[:, :n] < 0.5) & (valid[:, :n] > 0.5)).float()
    # leave the first and last frame of every voiced stretch to the consonant next to it
    voiced = -torch.nn.functional.max_pool1d(-voiced.unsqueeze(1), 3, 1, 1).squeeze(1)

    hz = torch.arange(p_h.size(1), device=p_h.device) * (fs / n_fft)
    total = sig_harm.new_zeros(())
    count = 0
    for lo, hi, margin in bands:
        n_sub = max(1, round(2.0 * math.log2(hi / lo)))
        edges = [lo * (hi / lo) ** (i / n_sub) for i in range(n_sub + 1)]
        for a, b in zip(edges[:-1], edges[1:]):
            sel = (hz >= a) & (hz < b)
            e_h = p_h[:, sel, :n].mean(1)
            e_n = p_n[:, sel, :n].mean(1)
            excess = torch.relu(10.0 * torch.log10((e_n + eps) / (e_h + eps)) + margin)
            total = total + (excess * voiced).sum()
            count += 1
    return total / (voiced.sum() * count).clamp(min=1.0)


# ── tract filter given as the cepstrum of its log-magnitude envelope ───────────────
# The network output is then close to linear in the log spectrum it has to match (as in V3),
# instead of reflection coefficients, each of which reshapes the whole spectrum.

def cepstrum_to_log_envelope(cep: Tensor, n_fft: int) -> Tensor:
    """cep [..., K] (c0, c1, ...) -> log |H| on n_fft / 2 + 1 bins: c0 + 2 * sum c_n cos(n w)."""
    k = cep.size(-1)
    c = cep.double()
    even = torch.cat([c, c.new_zeros(*c.shape[:-1], n_fft - 2 * k + 1), c[..., 1:].flip(-1)], dim=-1)
    return torch.fft.rfft(even, dim=-1).real


def cepstrum_to_allpole(cep: Tensor, order: int, n_fft: int = 1024, max_log: float = 10.0) -> Tuple[Tensor, Tensor]:
    """All-pole fit (autocorrelation method) to the envelope exp(2 * log|H|).

    Returns (A(z) [..., order + 1], log gain [..., 1]) with |gain / A| ~ |H|. The fit is minimum
    phase by construction, so no limit on the coefficients is needed; the synthesiser still
    applies its gamma (a bandwidth floor) to A.
    """
    log_mag = cepstrum_to_log_envelope(cep, n_fft).clamp(-max_log, max_log)
    power = torch.exp(2.0 * log_mag)
    autocorr = torch.fft.irfft(power, n=n_fft, dim=-1)[..., : order + 1]
    autocorr = torch.cat([autocorr[..., :1] * (1.0 + 1e-9), autocorr[..., 1:]], dim=-1)
    lpc, err = levinson(autocorr, order)
    return lpc.to(cep.dtype), (0.5 * torch.log(err.clamp(min=1e-30))).to(cep.dtype)


def cepstrum_to_minphase_imp(cep: Tensor, gain: Tensor, fft_size: int, max_log: float = 10.0) -> Tensor:
    """Causal impulse response of the minimum-phase filter with log-magnitude envelope `cep`.

    Same layout as allpole_to_imp (time 0 at index 0). cep: [..., K], gain: [..., 1].
    """
    k = cep.size(-1)
    c = cep.double()
    causal = torch.cat([c[..., :1], 2.0 * c[..., 1:], c.new_zeros(*c.shape[:-1], fft_size - k)], dim=-1)
    log_h = torch.fft.rfft(causal, dim=-1)
    h = torch.exp(torch.complex(log_h.real.clamp(-max_log, max_log), log_h.imag))
    return torch.fft.irfft(gain.double() * h, n=fft_size, dim=-1).to(cep.dtype)


def warp_envelope_cepstrum(cep: Tensor, ratio: float, n_fft: int = 4096) -> Tensor:
    """warp_allpole for a tract given as an envelope cepstrum: the log envelope is read at
    frequency / ratio and turned back into a cepstrum of the same size."""
    log_mag = cepstrum_to_log_envelope(cep, n_fft)
    n_bin = log_mag.size(-1)
    pos = (torch.arange(n_bin, dtype=torch.float64, device=cep.device) / ratio).clamp(max=n_bin - 1)
    i0 = pos.floor().clamp(max=n_bin - 2).long()
    frac = pos - i0.to(pos.dtype)
    warped = log_mag[..., i0] * (1.0 - frac) + log_mag[..., i0 + 1] * frac
    return torch.fft.irfft(warped, n=n_fft, dim=-1)[..., : cep.size(-1)].to(cep.dtype)
