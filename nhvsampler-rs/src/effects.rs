//! 声を加工するフラグ。合成の前(mel / F0)と後(波形)に差し込む。
//!
//! | フラグ | 範囲(既定)          | 効果                                                         | 効くモデル |
//! |--------|----------------------|--------------------------------------------------------------|------------|
//! | Hn     | 0–500(100)          | 息の量。雑音成分の量(%)                                     | 倍音/雑音を別に出す ONNX(NHVSing) |
//! | Hh     | 0–200(100)          | 声の芯。倍音成分の量(%)。0 でささやき声                     | 同上 |
//! | Hs     | -100–100(0)         | テンション。1 kHz を軸に ±6 dB/oct まで mel を傾ける         | 全モデル |
//! | Hr     | 0–100(0)            | がなり。音高(最大 25 cent)と音量(最大 2 dB)の細かい揺らぎ | 全モデル |
//! | Hu     | 0–100(0)            | うなり。半分の音高で振幅変調して下の倍音を足す               | 全モデル |
//! | Ha     | 0–100(0)            | ピッチベンドで上がった分だけ音量を上げる(100 で 2 dB/半音)  | 全モデル |
//! | Hl     | Hz(0 = なし)        | ローカット(2 次 Butterworth、ゼロ位相)                     | 全モデル |
//! | Hc     | Hz(0 = なし)        | ハイカット(同上)                                           | 全モデル |

use crate::dsp::{self, MelSpec};
use std::f64::consts::PI;

/// 再現できる乱数(xorshift64*)。同じノートは何度合成しても同じ揺らぎになる。
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next_f64(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
    /// 標準正規分布(Box–Muller)
    pub fn normal(&mut self) -> f64 {
        let u = self.next_f64().max(1e-12);
        (-2.0 * u.ln()).sqrt() * (2.0 * PI * self.next_f64()).cos()
    }
}

/// フレームごとの値 v[k] を、サンプル n(フレーム k が n = k*hop から始まる)へ線形補間する。
pub fn frame_value(v: &[f64], n: usize, hop: usize) -> f64 {
    let x = n as f64 / hop as f64;
    let i = x.floor() as usize;
    if i + 1 >= v.len() {
        return *v.last().unwrap_or(&0.0);
    }
    let w = x - i as f64;
    v[i] * (1.0 - w) + v[i + 1] * w
}

/// Hs: mel を 1 kHz を軸に傾ける。無音に近いビン(下限から 3 nepers 以内)ほど弱くかけ、無音部のノイズを持ち上げない。
pub fn tension(mel: &mut [f32], spec: &MelSpec, amount: f64) {
    if amount == 0.0 {
        return;
    }
    let db_per_oct = amount.clamp(-100.0, 100.0) / 100.0 * 6.0;
    let to_log = if spec.log10 { 1.0 / 20.0 } else { 10f64.ln() / 20.0 }; // dB → mel の対数の単位
    let floor = if spec.log10 { spec.eps.log10() } else { spec.eps.ln() };
    let span = if spec.log10 { 3.0 / 10f64.ln() } else { 3.0 };
    let tilt: Vec<f64> = dsp::mel_center_freqs(spec).iter()
        .map(|&f| db_per_oct * (f.max(20.0) / 1000.0).log2() * to_log)
        .collect();
    for frame in mel.chunks_mut(spec.num_mels) {
        for (v, t) in frame.iter_mut().zip(&tilt) {
            let w = ((*v as f64 - floor) / span).clamp(0.0, 1.0);
            *v = (*v as f64 + t * w).max(floor) as f32;
        }
    }
}

/// Hr の音高側: フレームごとの揺らぎ(2 フレームで平滑化)を F0 にかける。
pub fn jitter(f0: &mut [f32], amount: f64, rng: &mut Rng) {
    if amount <= 0.0 {
        return;
    }
    let sd = amount.min(100.0) / 100.0 * 25.0; // cent
    let mut prev = 0.0;
    for v in f0.iter_mut() {
        let r = rng.normal() * sd;
        let c = 0.5 * (r + prev);
        prev = r;
        *v *= 2f64.powf(c / 1200.0) as f32;
    }
}

/// Hr の音量側: フレームごとの音量の倍率(揺らぎ)。
pub fn shimmer_gains(n_frames: usize, amount: f64, rng: &mut Rng) -> Vec<f64> {
    let sd = amount.clamp(0.0, 100.0) / 100.0 * 2.0; // dB
    (0..n_frames).map(|_| 10f64.powf(rng.normal() * sd / 20.0)).collect()
}

/// Hr の音量側: 波形にかける。
pub fn shimmer(wav: &mut [f32], hop: usize, amount: f64, rng: &mut Rng) {
    if amount <= 0.0 {
        return;
    }
    let g = shimmer_gains(wav.len() / hop + 2, amount, rng);
    for (n, v) in wav.iter_mut().enumerate() {
        *v *= frame_value(&g, n, hop) as f32;
    }
}

/// Ha: フレームごとの音量の倍率。bend[k] はフレーム k の音高がノートの音高から何半音上か。
pub fn pitch_follow_gains(bend: &[f64], amount: f64) -> Vec<f64> {
    let k = amount.clamp(0.0, 100.0) / 100.0 * 2.0; // dB / 半音
    bend.iter().map(|&b| 10f64.powf((k * b).clamp(-12.0, 12.0) / 20.0)).collect()
}

/// Hl / Hc を周波数 f[Hz] の振幅倍率で(filter の前後 2 回がけ = 2 次 Butterworth の |H|² と同じ)。
pub fn filter_response(f: f64, cutoff: f64, highpass: bool) -> f64 {
    if cutoff <= 0.0 {
        return 1.0;
    }
    let r = if highpass { cutoff / f.max(1.0) } else { f / cutoff };
    1.0 / (1.0 + r.powi(4))
}

/// mel にフレームごとの倍率 frame[k] とビンごとの倍率 bin[j] をかける(対数に足す。0 倍は下限)。
/// 波形を作らずに音量系の効果をかけるため(バイパスモード)。
pub fn apply_mel_gain(mel: &mut [f32], spec: &MelSpec, frame: &[f64], bin: &[f64]) {
    let floor = if spec.log10 { spec.eps.log10() } else { spec.eps.ln() };
    let to_log = |g: f64| if g <= 0.0 { f64::NEG_INFINITY } else if spec.log10 { g.log10() } else { g.ln() };
    let bin_log: Vec<f64> = bin.iter().map(|&g| to_log(g)).collect();
    for (k, row) in mel.chunks_mut(spec.num_mels).enumerate() {
        let fl = to_log(frame.get(k).copied().unwrap_or(1.0));
        for (v, b) in row.iter_mut().zip(&bin_log) {
            *v = (*v as f64 + fl + b).max(floor) as f32;
        }
    }
}

/// Hu: 半分の音高の位相で振幅変調する(f0 ± f0/2 に側帯が立ち、下の倍音が聞こえる)。f0 はフレームごと[Hz]。
pub fn undertone(wav: &mut [f32], f0: &[f32], hop: usize, sr: u32, amount: f64) {
    if amount <= 0.0 {
        return;
    }
    undertone_frames(wav, f0, &vec![amount as f32; f0.len()], hop, sr);
}

/// Hu をフレームごとの強さ amounts[k](0–100)でかける(nhvwavtool がノートごとの値でかけるため)。
pub fn undertone_frames(wav: &mut [f32], f0: &[f32], amounts: &[f32], hop: usize, sr: u32) {
    if amounts.iter().all(|&a| a <= 0.0) {
        return;
    }
    let f: Vec<f64> = f0.iter().map(|&v| v as f64).collect();
    let d: Vec<f64> = amounts.iter().map(|&a| (a as f64).clamp(0.0, 100.0) / 100.0 * 0.8).collect();
    let mut phase = 0.0f64;
    for (n, v) in wav.iter_mut().enumerate() {
        phase += PI * frame_value(&f, n, hop) / sr as f64; // 2π × (f0/2) / sr
        if phase > 2.0 * PI {
            phase -= 2.0 * PI;
        }
        let depth = frame_value(&d, n, hop);
        *v *= ((1.0 + depth * phase.cos()) / (1.0 + depth)) as f32;
    }
}

/// Ha: bend[k] はフレーム k の音高がノートの音高から何半音上か。上がった分だけ音量を上げる(±12 dB まで)。
pub fn pitch_follow(wav: &mut [f32], bend: &[f64], hop: usize, amount: f64) {
    if amount <= 0.0 {
        return;
    }
    let g = pitch_follow_gains(bend, amount);
    for (n, v) in wav.iter_mut().enumerate() {
        *v *= frame_value(&g, n, hop) as f32;
    }
}

/// Hl / Hc: 2 次 Butterworth(RBJ の biquad)を前後 2 回かけてゼロ位相にする。
pub fn filter(wav: &mut [f32], sr: u32, cutoff: f64, highpass: bool) {
    let nyq = sr as f64 / 2.0;
    if cutoff <= 0.0 || cutoff >= nyq * 0.99 {
        return;
    }
    let w0 = 2.0 * PI * cutoff / sr as f64;
    let (cw, alpha) = (w0.cos(), w0.sin() / (2.0 * std::f64::consts::FRAC_1_SQRT_2));
    let (b0, b1, b2) = if highpass {
        ((1.0 + cw) / 2.0, -(1.0 + cw), (1.0 + cw) / 2.0)
    } else {
        ((1.0 - cw) / 2.0, 1.0 - cw, (1.0 - cw) / 2.0)
    };
    let (a0, a1, a2) = (1.0 + alpha, -2.0 * cw, 1.0 - alpha);
    let c = [b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0];
    let run = |x: &mut dyn Iterator<Item = &mut f32>| {
        let (mut x1, mut x2, mut y1, mut y2) = (0.0f64, 0.0, 0.0, 0.0);
        for v in x {
            let x0 = *v as f64;
            let y0 = c[0] * x0 + c[1] * x1 + c[2] * x2 - c[3] * y1 - c[4] * y2;
            (x2, x1, y2, y1) = (x1, x0, y1, y0);
            *v = y0 as f32;
        }
    };
    run(&mut wav.iter_mut());
    run(&mut wav.iter_mut().rev());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::MelStyle;

    fn rms(x: &[f32]) -> f64 {
        (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt()
    }

    fn sine(f: f64, sr: u32, n: usize) -> Vec<f32> {
        (0..n).map(|i| (2.0 * PI * f * i as f64 / sr as f64).sin() as f32 * 0.5).collect()
    }

    #[test]
    fn filters() {
        let sr = 44100;
        let mut low = sine(100.0, sr, 44100);
        filter(&mut low, sr, 1000.0, true);
        assert!(rms(&low[4000..40000]) < 0.36 * 0.02, "{}", rms(&low[4000..40000])); // 100 Hz は -40 dB 付近まで落ちる
        let mut high = sine(8000.0, sr, 44100);
        filter(&mut high, sr, 1000.0, false);
        assert!(rms(&high[4000..40000]) < 0.36 * 0.001);
        let mut pass = sine(5000.0, sr, 44100);
        filter(&mut pass, sr, 500.0, true);
        assert!((rms(&pass[4000..40000]) / (0.5 / 2f64.sqrt()) - 1.0).abs() < 0.01);
    }

    #[test]
    fn tension_tilts_and_keeps_silence() {
        let spec = MelSpec { style: MelStyle::DiffSinger, sample_rate: 44100, hop_size: 256, fft_size: 2048, win_size: 2048,
                             num_mels: 128, fmin: 40.0, fmax: 16000.0, log10: false, eps: 1e-5, htk: false };
        let floor = (1e-5f64).ln() as f32;
        let mut mel = vec![-2.0f32; 128];
        mel.extend(vec![floor; 128]);
        tension(&mut mel, &spec, 100.0);
        assert!(mel[127] > -2.0 && mel[0] < -2.0); // 高域が上がり低域が下がる
        assert!(mel[128..].iter().all(|&v| v == floor)); // 無音はそのまま
    }

    #[test]
    fn undertone_adds_half_pitch() {
        let (sr, hop) = (44100u32, 256usize);
        let mut x = sine(440.0, sr, 44100);
        let f0 = vec![440.0f32; 44100 / hop + 2];
        undertone(&mut x, &f0, hop, sr, 100.0);
        // 220 Hz と 660 Hz(= 440 ± 220)の成分が立つ
        let mag = |f: f64| {
            let (mut re, mut im) = (0.0, 0.0);
            for (i, v) in x.iter().enumerate() {
                let p = 2.0 * PI * f * i as f64 / sr as f64;
                re += *v as f64 * p.cos();
                im += *v as f64 * p.sin();
            }
            (re * re + im * im).sqrt()
        };
        assert!(mag(660.0) > 0.2 * mag(440.0));
        assert!(mag(300.0) < 0.01 * mag(440.0));
    }
}
