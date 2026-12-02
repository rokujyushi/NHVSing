//! 信号処理: wav の入出力、リサンプル、STFT、mel(librosa と同じ計算)、F0(YIN)。
//!
//! mel の流儀は 2 つ(どちらも学習時の preprocess.py / preprocess_nnsvs.py と同じ計算):
//!   diffsinger : center=False、左右を (win-hop)/2 だけ reflect pad(nvSTFT / pc-nsf-hifigan)。log の底 e か 10、下限 1e-5
//!   nnsvs      : center=True(reflect)。log10、下限 eps(parallel_wavegan の logmelfilterbank)
//! mel フィルタは librosa.filters.mel(既定 slaney スケール + slaney 正規化)と同じ。
//! g フラグ(フォルマントシフト)は DiffSinger の keyshift と同じ方法: n_fft と窓長を 2^(-shift/12) 倍にして
//! STFT を取り、元の bin 数に切り詰めて元の mel フィルタに通す。正のシフトでフォルマントが下がる。

use realfft::RealFftPlanner;
use std::f64::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MelStyle {
    DiffSinger,
    Nnsvs,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MelSpec {
    pub style: MelStyle,
    pub sample_rate: u32,
    pub hop_size: usize,
    pub fft_size: usize,
    pub win_size: usize,
    pub num_mels: usize,
    pub fmin: f64,
    pub fmax: f64,
    pub log10: bool,
    pub eps: f64,
    pub htk: bool,
}

impl MelSpec {
    /// キャッシュのファイル名に使う短いハッシュ(同じ仕様のモデルはキャッシュを共有する)。FNV-1a で安定。
    pub fn key(&self) -> String {
        short_hash(&format!("{self:?}"))
    }

    pub fn fps(&self) -> f64 {
        self.sample_rate as f64 / self.hop_size as f64
    }
}

/// 文字列の短いハッシュ(FNV-1a、12 桁)。Rust のバージョンが変わっても同じ値になる。
pub fn short_hash(s: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{:012x}", h & 0xffff_ffff_ffff)
}

// ── wav ─────────────────────────────────────────────────────────────────────────────
/// バイト列の 64bit ハッシュ(FNV-1a)。原音のキャッシュを中身で見分けるのに使う。
pub fn fnv64(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// メモリ上の wav を読む。
pub fn read_wav_bytes(b: &[u8]) -> Result<(Vec<f32>, u32), String> {
    read_wav_from(hound::WavReader::new(std::io::Cursor::new(b)).map_err(|e| format!("wav: {e}"))?, "wav")
}

/// wav を読んでモノラルの f32(±1)にする。
pub fn read_wav(path: &str) -> Result<(Vec<f32>, u32), String> {
    read_wav_from(hound::WavReader::open(path).map_err(|e| format!("{path}: {e}"))?, path)
}

fn read_wav_from<R: std::io::Read>(mut r: hound::WavReader<R>, path: &str) -> Result<(Vec<f32>, u32), String> {
    let spec = r.spec();
    let ch = spec.channels.max(1) as usize;
    let inter: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>(),
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>().map(|s| s.map(|v| v as f32 * scale)).collect::<Result<_, _>>()
        }
    }
    .map_err(|e| format!("{path}: {e}"))?;
    let mono = inter.chunks(ch).map(|c| c.iter().sum::<f32>() / ch as f32).collect();
    Ok((mono, spec.sample_rate))
}

pub fn write_wav16(path: &str, x: &[f32], sr: u32) -> Result<(), String> {
    if let Some(d) = std::path::Path::new(path).parent() {
        if !d.as_os_str().is_empty() {
            std::fs::create_dir_all(d).map_err(|e| format!("{path}: {e}"))?;
        }
    }
    let spec = hound::WavSpec { channels: 1, sample_rate: sr, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut w = hound::WavWriter::create(path, spec).map_err(|e| format!("{path}: {e}"))?;
    for &v in x {
        w.write_sample((v.clamp(-1.0, 1.0) * 32767.0).round() as i16).map_err(|e| e.to_string())?;
    }
    w.finalize().map_err(|e| e.to_string())
}

// ── リサンプル(窓付き sinc。Blackman 窓、片側 32 零交差)──────────────────────────────
// 比が整数比 L/M(L = to/gcd)なら係数は L 通りしかないので、位相ごとに前計算して使い回す。
fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn sinc_tap(d: f64, cutoff: f64, half: f64) -> f64 {
    if d.abs() >= half {
        return 0.0;
    }
    let u = d / half; // -1..1
    let w = 0.42 + 0.5 * (PI * u).cos() + 0.08 * (2.0 * PI * u).cos();
    let a = PI * cutoff * d;
    cutoff * w * if a.abs() < 1e-12 { 1.0 } else { a.sin() / a }
}

pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || x.is_empty() {
        return x.to_vec();
    }
    let g = gcd(from as u64, to as u64);
    let (l, m) = (to as u64 / g, from as u64 / g); // 出力 n の入力位置 = n*m/l
    let ratio = to as f64 / from as f64;
    let cutoff = ratio.min(1.0) * 0.97; // 折り返しを避けるため新しいナイキストの少し手前で切る
    let half = 32.0 / cutoff; // 入力サンプル単位の片側の幅
    let k = half.ceil() as i64; // 片側のタップ数
    let n_out = (x.len() as f64 * ratio).round() as usize;
    let n = x.len() as i64;
    // table[p][j]: 位相 p(入力位置の小数部 = p/l)で、入力 base-k+1+j に掛ける係数
    let table: Vec<Vec<f64>> = (0..l)
        .map(|p| (0..2 * k).map(|j| sinc_tap(p as f64 / l as f64 + (k - 1 - j) as f64, cutoff, half)).collect())
        .collect();
    (0..n_out as u64)
        .map(|i| {
            let (base, p) = ((i * m / l) as i64, (i * m % l) as usize);
            let taps = &table[p];
            let first = base - k + 1;
            let (j0, j1) = ((-first).max(0) as usize, (n - first).clamp(0, 2 * k) as usize);
            let mut acc = 0.0f64;
            for j in j0..j1 {
                acc += x[(first + j as i64) as usize] as f64 * taps[j];
            }
            acc as f32
        })
        .collect()
}

// ── STFT / mel ──────────────────────────────────────────────────────────────────────
fn reflect(i: isize, n: isize) -> usize {
    if n == 1 {
        return 0;
    }
    let p = 2 * (n - 1);
    let m = i.rem_euclid(p);
    (if m >= n { p - m } else { m }) as usize
}

/// |STFT| を [frames][n_fft/2+1] で返す。窓は周期 Hann(長さ win)を n_fft の中央に置く(librosa と同じ)。
/// pad_l / pad_r は reflect pad の量で、その後は center=False と同じく先頭から hop ずつ切り出す。
fn stft_mag(y: &[f64], n_fft: usize, hop: usize, win: usize, pad_l: usize, pad_r: usize) -> Vec<Vec<f64>> {
    let n = y.len() as isize;
    let total = y.len() + pad_l + pad_r;
    if total < n_fft {
        return Vec::new();
    }
    let padded: Vec<f64> = (0..total).map(|i| y[reflect(i as isize - pad_l as isize, n)]).collect();
    let mut window = vec![0.0f64; n_fft];
    let off = (n_fft - win.min(n_fft)) / 2;
    for i in 0..win.min(n_fft) {
        window[off + i] = 0.5 - 0.5 * (2.0 * PI * i as f64 / win as f64).cos();
    }
    let fft = RealFftPlanner::<f64>::new().plan_fft_forward(n_fft);
    let mut inp = fft.make_input_vec();
    let mut out = fft.make_output_vec();
    let frames = 1 + (total - n_fft) / hop;
    (0..frames)
        .map(|f| {
            let s = f * hop;
            for i in 0..n_fft {
                inp[i] = padded[s + i] * window[i];
            }
            fft.process(&mut inp, &mut out).expect("fft");
            out.iter().map(|c| c.norm()).collect()
        })
        .collect()
}

fn hz_to_mel(f: f64, htk: bool) -> f64 {
    if htk {
        return 2595.0 * (1.0 + f / 700.0).log10();
    }
    let (f_sp, min_log_hz, min_log_mel, logstep) = (200.0 / 3.0, 1000.0, 15.0, 6.4f64.ln() / 27.0);
    if f >= min_log_hz { min_log_mel + (f / min_log_hz).ln() / logstep } else { f / f_sp }
}

fn mel_to_hz(m: f64, htk: bool) -> f64 {
    if htk {
        return 700.0 * (10f64.powf(m / 2595.0) - 1.0);
    }
    let (f_sp, min_log_hz, min_log_mel, logstep) = (200.0 / 3.0, 1000.0, 15.0, 6.4f64.ln() / 27.0);
    if m >= min_log_mel { min_log_hz * (logstep * (m - min_log_mel)).exp() } else { f_sp * m }
}

/// 各 mel ビンの中心周波数[Hz](mel_filterbank の三角の頂点)。
pub fn mel_center_freqs(spec: &MelSpec) -> Vec<f64> {
    let (mmin, mmax) = (hz_to_mel(spec.fmin, spec.htk), hz_to_mel(spec.fmax, spec.htk));
    (1..=spec.num_mels)
        .map(|i| mel_to_hz(mmin + (mmax - mmin) * i as f64 / (spec.num_mels + 1) as f64, spec.htk))
        .collect()
}

/// librosa.filters.mel(norm='slaney')。[num_mels][n_fft/2+1]。
pub fn mel_filterbank(sr: u32, n_fft: usize, n_mels: usize, fmin: f64, fmax: f64, htk: bool) -> Vec<Vec<f64>> {
    let n_bins = n_fft / 2 + 1;
    let fft_f: Vec<f64> = (0..n_bins).map(|k| k as f64 * sr as f64 / n_fft as f64).collect();
    let (mmin, mmax) = (hz_to_mel(fmin, htk), hz_to_mel(fmax, htk));
    let mel_f: Vec<f64> = (0..n_mels + 2)
        .map(|i| mel_to_hz(mmin + (mmax - mmin) * i as f64 / (n_mels + 1) as f64, htk))
        .collect();
    (0..n_mels)
        .map(|i| {
            let (d0, d1) = (mel_f[i + 1] - mel_f[i], mel_f[i + 2] - mel_f[i + 1]);
            let enorm = 2.0 / (mel_f[i + 2] - mel_f[i]);
            fft_f
                .iter()
                .map(|&f| {
                    let lower = (f - mel_f[i]) / d0;
                    let upper = (mel_f[i + 2] - f) / d1;
                    lower.min(upper).max(0.0) * enorm
                })
                .collect()
        })
        .collect()
}

/// y: モデルの sample_rate の波形 → mel(行優先 [T][num_mels] を平らにしたもの)とフレーム数。
pub fn wav_to_mel(y: &[f32], spec: &MelSpec, formant_shift: f64) -> (Vec<f32>, usize) {
    let factor = 2f64.powf(-formant_shift / 12.0);
    let n_fft = (spec.fft_size as f64 * factor).round() as usize;
    let win = (spec.win_size as f64 * factor).round() as usize;
    let hop = spec.hop_size;
    let mut y: Vec<f64> = y.iter().map(|&v| v as f64).collect();
    let (pad_l, pad_r) = match spec.style {
        MelStyle::DiffSinger => {
            let pl = (win - hop) / 2;
            let pr = ((win - hop + 1) / 2).max((win as isize - y.len() as isize - pl as isize).max(0) as usize);
            (pl, pr)
        }
        MelStyle::Nnsvs => (n_fft / 2, n_fft / 2),
    };
    if y.len() <= pad_l.max(pad_r) {
        y.resize(pad_l.max(pad_r) + 1, 0.0); // reflect pad は信号より長く取れない
    }
    let mut mag = stft_mag(&y, n_fft, hop, win, pad_l, pad_r);
    let n_bins = spec.fft_size / 2 + 1;
    let gain = spec.win_size as f64 / win as f64; // 窓が長いほど振幅が大きくなる分を戻す
    // 各フィルタの 0 でない区間だけを掛ける(三角フィルタなので大半が 0)
    let fb: Vec<(usize, Vec<f64>)> = mel_filterbank(spec.sample_rate, spec.fft_size, spec.num_mels, spec.fmin, spec.fmax, spec.htk)
        .into_iter()
        .map(|w| {
            let lo = w.iter().position(|&v| v > 0.0).unwrap_or(0);
            let hi = w.iter().rposition(|&v| v > 0.0).map_or(lo, |i| i + 1);
            (lo, w[lo..hi].to_vec())
        })
        .collect();
    let t = mag.len();
    let mut mel = Vec::with_capacity(t * spec.num_mels);
    for frame in mag.iter_mut() {
        frame.resize(n_bins, 0.0);
        for (lo, w) in &fb {
            let v: f64 = w.iter().zip(&frame[*lo..]).map(|(w, m)| w * m).sum::<f64>() * gain;
            let v = v.max(spec.eps);
            mel.push(if spec.log10 { v.log10() } else { v.ln() } as f32);
        }
    }
    (mel, t)
}

// ── F0(YIN)。無声判定と modulation にだけ使うので 16 kHz / 10 ms で取ってからフレームに合わせる ──
pub fn extract_f0(y: &[f32], sr: u32, hop: usize, n_frames: usize, f0_min: f64, f0_max: f64) -> Vec<f32> {
    const SR: u32 = 16000;
    const HOP: usize = 160;
    const THRESH: f64 = 0.15;
    const VOICED_MAX: f64 = 0.4;
    let x = resample(y, sr, SR);
    let tau_min = (SR as f64 / f0_max).floor().max(2.0) as usize;
    let tau_max = (SR as f64 / f0_min).ceil() as usize;
    // 窓 25 ms。長いと、音高が速くすべる所(ノートのつなぎ)で周期が崩れて無声になる
    let w = tau_max.max(400);
    let half = (w + tau_max) / 2;
    let n_yin = x.len() / HOP + 1;
    let mut f0_yin = vec![0.0f64; n_yin];
    let mut silent = vec![false; n_yin];
    let mut d = vec![0.0f64; tau_max + 2];
    let mut frame = vec![0.0f64; w + tau_max + 2];
    // 窓が端からはみ出すフレームは、窓を内側へずらして測る。ゼロを詰めると周期が崩れて無声になり、
    // wavtool でノートの切り出しの両端(各 30 ms)が無声 = 雑音だけになってしまう
    let s_max = x.len() as isize - frame.len() as isize;
    for (j, out) in f0_yin.iter_mut().enumerate() {
        let mut s = (j * HOP) as isize - half as isize; // フレーム j の中心が j*10ms
        if s_max >= 0 {
            s = s.clamp(0, s_max);
        }
        for (i, v) in frame.iter_mut().enumerate() {
            let k = s + i as isize;
            *v = if k < 0 || k as usize >= x.len() { 0.0 } else { x[k as usize] as f64 };
        }
        let energy: f64 = frame[..w].iter().map(|v| v * v).sum::<f64>() / w as f64;
        if energy < 1e-7 {
            silent[j] = true;
            continue;
        }
        for tau in 1..=tau_max + 1 {
            d[tau] = frame[..w].iter().zip(&frame[tau..tau + w]).map(|(a, b)| (a - b) * (a - b)).sum();
        }
        // 累積平均で正規化した差分関数
        let mut cum = 0.0;
        let mut dn = vec![1.0f64; tau_max + 2];
        for tau in 1..=tau_max + 1 {
            cum += d[tau];
            dn[tau] = if cum > 0.0 { d[tau] * tau as f64 / cum } else { 1.0 };
        }
        // THRESH を下回る最初の谷。なければ最も深い谷が VOICED_MAX 未満なら有声とする
        // (音高がすべる所は周期が崩れて谷が浅くなる。THRESH だけだと有声の声を無声にしてしまう)
        let first = (tau_min..=tau_max).find(|&t| dn[t] < THRESH).map(|mut t| {
            while t < tau_max && dn[t + 1] < dn[t] {
                t += 1;
            }
            t
        });
        let best = first.or_else(|| {
            let t = (tau_min..=tau_max).min_by(|&a, &b| dn[a].total_cmp(&dn[b]))?;
            (dn[t] < VOICED_MAX).then_some(t)
        });
        if let Some(tau) = best {
            let (a, b, c) = (dn[tau - 1], dn[tau], dn[tau + 1]);
            let den = a - 2.0 * b + c;
            let shift = if den.abs() > 1e-12 { 0.5 * (a - c) / den } else { 0.0 };
            *out = SR as f64 / (tau as f64 + shift.clamp(-1.0, 1.0));
        }
    }
    fill_short_gaps(&mut f0_yin, &silent, 2);
    // モデルのフレーム(k*hop/sr 秒)へ最近傍で
    (0..n_frames)
        .map(|k| {
            let j = ((k * hop) as f64 / sr as f64 * 100.0).round() as usize;
            f0_yin.get(j).copied().unwrap_or(0.0) as f32
        })
        .collect()
}

/// 有声にはさまれた max_len フレーム以下の無声(無音は除く)を、前後の f0 から対数で補間して埋める。
/// 速い音高の変化で 1〜2 フレームだけ周期が取れないことがある。本物の無声子音はもっと長い
fn fill_short_gaps(f0: &mut [f64], silent: &[bool], max_len: usize) {
    let mut i = 1;
    while i < f0.len() {
        if f0[i] > 0.0 || f0[i - 1] <= 0.0 {
            i += 1;
            continue;
        }
        let end = (i..f0.len()).find(|&k| f0[k] > 0.0);
        match end {
            Some(e) if e - i <= max_len && !silent[i..e].iter().any(|&s| s) => {
                let (a, b) = (f0[i - 1].ln(), f0[e].ln());
                for k in i..e {
                    f0[k] = (a + (b - a) * (k + 1 - i) as f64 / (e + 1 - i) as f64).exp();
                }
                i = e;
            }
            Some(e) => i = e,
            None => break,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(f: f64, sr: u32, secs: f64) -> Vec<f32> {
        (0..(sr as f64 * secs) as usize).map(|i| (0.5 * (2.0 * PI * f * i as f64 / sr as f64).sin()) as f32).collect()
    }

    #[test]
    fn yin_finds_pitch() {
        let y = sine(220.0, 44100, 1.0);
        let f0 = extract_f0(&y, 44100, 256, 150, 50.0, 1100.0);
        let mid = &f0[20..130];
        assert!(mid.iter().all(|&v| (v - 220.0).abs() < 2.0), "{:?}", &mid[..5]);
        let silent = extract_f0(&vec![0.0; 44100], 44100, 256, 100, 50.0, 1100.0);
        assert!(silent.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn yin_voiced_through_glides_and_edges() {
        // 200 Hz → 170 Hz を 20 ms で下がる倍音つきの声(ノートのつなぎ)。短い切り出しの両端も有声のまま
        let sr = 44100;
        let n = (sr as f64 * 0.15) as usize;
        let mut ph = 0.0f64;
        let y: Vec<f32> = (0..n).map(|i| {
            let t = i as f64 / sr as f64;
            let f = if t < 0.06 { 200.0 } else if t < 0.08 { 200.0 - 1500.0 * (t - 0.06) } else { 170.0 };
            ph += 2.0 * std::f64::consts::PI * f / sr as f64;
            (0.3 * ph.sin() + 0.15 * (2.0 * ph).sin() + 0.08 * (3.0 * ph).sin()) as f32
        }).collect();
        let t = n / 256;
        let f0 = extract_f0(&y, sr, 256, t, 50.0, 1100.0);
        assert!(f0.iter().all(|&v| v > 150.0 && v < 220.0), "{f0:?}");
        // 雑音は無声のまま
        let mut rng = 12345u32;
        let noise: Vec<f32> = (0..sr).map(|_| {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (rng >> 8) as f32 / (1u32 << 24) as f32 * 0.4 - 0.2
        }).collect();
        let f0 = extract_f0(&noise, sr, 256, 150, 50.0, 1100.0);
        let voiced = f0.iter().filter(|&&v| v > 0.0).count();
        assert!(voiced < 8, "雑音の有声フレーム {voiced}/150");
    }

    #[test]
    fn resample_keeps_tone() {
        let y = sine(1000.0, 48000, 0.5);
        let z = resample(&y, 48000, 44100);
        assert_eq!(z.len(), 22050);
        let want = sine(1000.0, 44100, 0.5);
        let err = z[2000..20000].iter().zip(&want[2000..20000]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err < 2e-3, "{err}");
    }

    #[test]
    fn mel_frame_counts() {
        let y = vec![0.1f32; 44100];
        let ds = MelSpec { style: MelStyle::DiffSinger, sample_rate: 44100, hop_size: 256, fft_size: 2048, win_size: 2048,
                           num_mels: 128, fmin: 40.0, fmax: 16000.0, log10: false, eps: 1e-5, htk: false };
        assert_eq!(wav_to_mel(&y, &ds, 0.0).1, 44100 / 256); // (N + pad - win)/hop + 1
        let nn = MelSpec { style: MelStyle::Nnsvs, sample_rate: 48000, hop_size: 240, fft_size: 1024, win_size: 960,
                           num_mels: 80, fmin: 30.0, fmax: 24000.0, log10: true, eps: 1e-10, htk: false };
        assert_eq!(wav_to_mel(&vec![0.1f32; 48000], &nn, 0.0).1, 48000 / 240 + 1);
    }
}

/// librosa(学習時の前処理)との一致確認。参照は tools/make_mel_ref.py が作る(NHV_MEL_REF にそのフォルダ)。
#[cfg(test)]
mod parity {
    use super::*;

    fn read_f32(p: &std::path::Path) -> Vec<f32> {
        std::fs::read(p).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    }

    #[test]
    #[ignore]
    fn librosa_parity() {
        let dir = std::path::PathBuf::from(std::env::var("NHV_MEL_REF").expect("NHV_MEL_REF"));
        let ds = MelSpec { style: MelStyle::DiffSinger, sample_rate: 44100, hop_size: 256, fft_size: 2048, win_size: 2048,
                           num_mels: 128, fmin: 40.0, fmax: 16000.0, log10: false, eps: 1e-5, htk: false };
        let nn = MelSpec { style: MelStyle::Nnsvs, sample_rate: 48000, hop_size: 240, fft_size: 1024, win_size: 960,
                           num_mels: 80, fmin: 30.0, fmax: 24000.0, log10: true, eps: 1e-10, htk: false };
        for (tag, spec) in [("diffsinger", ds), ("nnsvs", nn)] {
            let y = read_f32(&dir.join(format!("{tag}_wav.f32")));
            let want = read_f32(&dir.join(format!("{tag}_mel.f32")));
            let (got, t) = wav_to_mel(&y, &spec, 0.0);
            assert_eq!(got.len(), want.len(), "{tag}: frames {t}");
            let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!("{tag}: {t} frames, max|diff| = {err:.2e}");
            assert!(err < 1e-3, "{tag}: {err}");
        }
    }
}
