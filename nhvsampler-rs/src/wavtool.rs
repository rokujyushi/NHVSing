//! nhvwavtool: UTAU の wavtool(ノートの wav を 1 本につなぐ)。波形をそのまま足し合わせる代わりに、
//! 各ノートの波形を mel に変換してから mel の上でつなぎ、ボコーダーで合成し直す。
//!
//! ```text
//! nhvwavtool <out> <in> <offset> <length> <p1> <p2> <p3> <v1> <v2> <v3> <v4> [<ovr> <p4> <p5> <v5>]
//! ```
//! length は `480@120+10.5`(tick@tempo±ms)。エンベロープの点は (p1,v1) (p1+p2,v2) [(p1+p2+p5,v5)]
//! (len-p4-p3,v3) (len-p4,v4)、その外側は 0。ovr だけ前のノートの終わりに重ねる。休符(in がない、または
//! エンベロープが 2 つだけ)は無音を足す。出力は UTAU の流儀どおり <out>.whd(ヘッダ)と <out>.dat(PCM)に書き、
//! UTAU が最後に 2 つを連結する。
//!
//! UTAU はノートごとに呼ぶので、最後のノートがいつかは分からない。毎回、今のノートとその手前 CONTEXT_MS
//! だけを合成し直して .dat の末尾を書き換える(つなぎ目は短いクロスフェード)。つなぐための mel と音高は
//! 末尾 TAIL_SECONDS 秒ぶんだけ <out>.nhvw に残す。
//!
//! 音高: NHVSampler の resampler が出力の隣に書く <wav>.nhvf0 があればそれを使う(正確)。なければ
//! wav から YIN で取る。

use crate::dsp;
use crate::effects;
use crate::engine::Engine;
use crate::vocoder::Ctx;
use std::fs::OpenOptions;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Mutex;

const CONTEXT_MS: f64 = 100.0; // 合成し直すとき、つなぎ目の手前に取る文脈(ボコーダーの端の影響を避ける)
const XFADE_MS: f64 = 15.0; // 書き換えの始まりのクロスフェード(位相をそろえてから)
const TAIL_SECONDS: f64 = 4.0; // 次のノートとつなぐために残す mel の長さ
const UNVOICED_WINS: f32 = 4.0; // 重なりで無声を採るのに要るエネルギー比(6 dB)
const STATE_MAGIC: &[u8; 8] = b"NHVW0003";
const SIDECAR_MAGIC: &[u8; 8] = b"NHVF0001";

static LOCK: Mutex<()> = Mutex::new(()); // UTAU は順番に呼ぶが、念のため 1 つずつ処理する

// ── 引数 ───────────────────────────────────────────────────────────────────────────
#[derive(Debug, Clone)]
pub struct WavtoolArgs {
    pub out_file: String,
    pub in_file: String,
    pub offset: f64,     // ms。in の先頭から読み飛ばす長さ
    pub length: f64,     // ms
    pub env: Vec<f64>,   // p1 p2 p3 v1 v2 v3 v4 [ovr p4 p5 v5]
}

/// `480@120+10.5` → 480 tick(4 分音符 = 480)をテンポ 120 で + 10.5 ms。数値だけなら ms。
pub fn parse_length(s: &str) -> Result<f64, String> {
    let err = || format!("長さを読めません: {s:?}");
    let s = s.trim();
    let Some((ticks, rest)) = s.split_once('@') else {
        return s.parse().map_err(|_| err());
    };
    let ticks: f64 = ticks.parse().map_err(|_| err())?;
    let cut = rest.char_indices().skip(1).find(|(_, c)| *c == '+' || *c == '-').map(|(i, _)| i).unwrap_or(rest.len());
    let tempo: f64 = rest[..cut].parse().map_err(|_| err())?;
    let adj: f64 = if cut < rest.len() { rest[cut..].trim_start_matches('+').parse().map_err(|_| err())? } else { 0.0 };
    if tempo <= 0.0 {
        return Err(err());
    }
    Ok(ticks * 60000.0 / (480.0 * tempo) + adj)
}

impl WavtoolArgs {
    pub fn from_argv(argv: &[String]) -> Result<Self, String> {
        if argv.len() < 4 {
            return Err("usage: <out> <in> <offset> <length> <p1> <p2> <p3> <v1> <v2> <v3> <v4> [<ovr> <p4> <p5> <v5>]".into());
        }
        let env = argv[4..].iter().map(|s| s.trim().parse::<f64>().map_err(|_| format!("エンベロープが数値ではありません: {s:?}")))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            out_file: argv[0].clone(),
            in_file: argv[1].clone(),
            offset: argv[2].trim().parse().map_err(|_| format!("offset が数値ではありません: {:?}", argv[2]))?,
            length: parse_length(&argv[3])?.max(0.0),
            env,
        })
    }

    fn e(&self, i: usize) -> f64 {
        self.env.get(i).copied().unwrap_or(0.0)
    }

    pub fn overlap(&self) -> f64 {
        self.e(7)
    }

    /// 休符: in がない、またはエンベロープが p1 p2 だけ
    pub fn is_rest(&self) -> bool {
        self.env.len() < 7 || !Path::new(&self.in_file).is_file()
    }

    /// エンベロープの折れ線 [(ms, 倍率)]。時刻順。
    pub fn envelope(&self) -> Vec<(f64, f64)> {
        let len = self.length;
        let (p1, p2, p3, p4, p5) = (self.e(0), self.e(1), self.e(2), self.e(8), self.e(9));
        let mut pts = vec![(p1, self.e(3)), (p1 + p2, self.e(4))];
        if self.env.len() >= 11 && p5 > 0.0 {
            pts.push((p1 + p2 + p5, self.e(10)));
        }
        pts.push((len - p4 - p3, self.e(5)));
        pts.push((len - p4, self.e(6)));
        let mut pts: Vec<(f64, f64)> = pts.into_iter().map(|(t, v)| (t.clamp(0.0, len), v / 100.0)).collect();
        pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap()); // 安定ソート: 同じ時刻は指定順
        pts
    }
}

/// 折れ線の t[ms] の値。最初の点より前・最後の点より後は 0(点がちょうど端にあればその値)。
pub fn envelope_at(pts: &[(f64, f64)], t: f64) -> f64 {
    let (Some(first), Some(last)) = (pts.first(), pts.last()) else { return 1.0 };
    if t < first.0 || t > last.0 {
        return 0.0;
    }
    for w in pts.windows(2) {
        let ((t0, v0), (t1, v1)) = (w[0], w[1]);
        if t >= t0 && t <= t1 {
            return if t1 > t0 { v0 + (v1 - v0) * (t - t0) / (t1 - t0) } else { v1 };
        }
    }
    last.1
}

// ── resampler が書く音高(<wav>.nhvf0)──────────────────────────────────────────────
pub struct F0Sidecar {
    pub frame_ms: f64,  // フレーム間隔。フレーム k は wav の先頭から k*frame_ms
    pub n_samples: u64, // 対応する wav のサンプル数(取り違え防止)
    pub f0: Vec<f32>,   // Hz(無声部も連続)
    pub uv: Vec<f32>,   // 1 = 無声
}

impl F0Sidecar {
    fn path(wav: &str) -> String {
        format!("{wav}.nhvf0")
    }

    pub fn write(&self, wav: &str) -> std::io::Result<()> {
        let mut b = Vec::with_capacity(32 + 8 * self.f0.len());
        b.extend_from_slice(SIDECAR_MAGIC);
        b.extend_from_slice(&self.frame_ms.to_le_bytes());
        b.extend_from_slice(&self.n_samples.to_le_bytes());
        b.extend_from_slice(&(self.f0.len() as u64).to_le_bytes());
        for v in self.f0.iter().chain(&self.uv) {
            b.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(Self::path(wav), b)
    }

    /// wav のサンプル数が合い、wav より古くないものだけ使う(別の resampler が上書きした wav と取り違えない)。
    pub fn read(wav: &str, n_samples: u64) -> Option<Self> {
        let p = Self::path(wav);
        let (ms, mw) = (std::fs::metadata(&p).ok()?.modified().ok()?, std::fs::metadata(wav).ok()?.modified().ok()?);
        if ms + std::time::Duration::from_secs(2) < mw {
            return None;
        }
        let b = std::fs::read(&p).ok()?;
        if b.len() < 32 || &b[..8] != SIDECAR_MAGIC {
            return None;
        }
        let u = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        let frame_ms = f64::from_le_bytes(b[8..16].try_into().unwrap());
        let (ns, n) = (u(16), u(24) as usize);
        let fl: Vec<f32> = b[32..].chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
        if ns != n_samples || fl.len() != 2 * n || n == 0 || frame_ms <= 0.0 {
            return None;
        }
        Some(Self { frame_ms, n_samples: ns, f0: fl[..n].to_vec(), uv: fl[n..].to_vec() })
    }

    /// 時刻 t[ms] の (f0, uv)。範囲外は端の値。
    fn at(&self, t: f64) -> (f32, f32) {
        let x = (t / self.frame_ms).max(0.0);
        let i = (x.floor() as usize).min(self.f0.len() - 1);
        let j = (i + 1).min(self.f0.len() - 1);
        let w = (x - i as f64).clamp(0.0, 1.0) as f32;
        let uv = if w < 0.5 { self.uv[i] } else { self.uv[j] };
        (self.f0[i] * (1.0 - w) + self.f0[j] * w, uv)
    }
}

// ── バイパスモードで resampler が書く mel(<wav>.nhvmel)──────────────────────────
const MEL_MAGIC: &[u8; 8] = b"NHVM0003";

/// 波形がないとかけられないフラグ。nhvwavtool が合成するときにかける。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaveFx {
    pub harm: f32,  // Hh / 100(倍音成分の倍率)
    pub noise: f32, // Hn / 100(雑音成分の倍率)
    pub under: f32, // Hu(0–100)
    pub peak: f32,  // P(0–100)。ノートごとのピーク正規化
}

impl WaveFx {
    pub const NONE: WaveFx = WaveFx { harm: 1.0, noise: 1.0, under: 0.0, peak: 0.0 };
}

/// フレーム k は wav の先頭から k*frame_ms。mel はモデルの MelSpec(key が一致するときだけ使う)。
pub struct MelSidecar {
    pub key: String,
    pub frame_ms: f64,
    pub n_samples: u64, // 対応する wav のサンプル数(取り違え防止)
    pub c: usize,
    pub fx: WaveFx,
    pub mel: Vec<f32>, // [T][c]
    pub f0: Vec<f32>,
    pub uv: Vec<f32>,
}

impl MelSidecar {
    fn path(wav: &str) -> String {
        format!("{wav}.nhvmel")
    }

    pub fn write(&self, wav: &str) -> std::io::Result<()> {
        let t = self.f0.len();
        let mut b = Vec::with_capacity(64 + 4 * (self.mel.len() + 2 * t));
        b.extend_from_slice(MEL_MAGIC);
        b.extend_from_slice(&(self.key.len() as u32).to_le_bytes());
        b.extend_from_slice(self.key.as_bytes());
        b.extend_from_slice(&self.frame_ms.to_le_bytes());
        for v in [self.n_samples, self.c as u64, t as u64] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for v in [self.fx.harm, self.fx.noise, self.fx.under, self.fx.peak] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.mel.iter().chain(&self.f0).chain(&self.uv) {
            b.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(Self::path(wav), b)
    }

    /// wav と対応が取れる(サンプル数が一致し、wav より古くない)ものだけ返す。
    pub fn read(wav: &str, n_samples: u64) -> Option<Self> {
        let p = Self::path(wav);
        let (ms, mw) = (std::fs::metadata(&p).ok()?.modified().ok()?, std::fs::metadata(wav).ok()?.modified().ok()?);
        if ms + std::time::Duration::from_secs(2) < mw {
            return None;
        }
        let b = std::fs::read(&p).ok()?;
        if b.len() < 12 || &b[..8] != MEL_MAGIC {
            return None;
        }
        let mut p = 8;
        let mut take = |n: usize| -> Option<&[u8]> {
            let s = b.get(p..p + n)?;
            p += n;
            Some(s)
        };
        let kl = u32::from_le_bytes(take(4)?.try_into().ok()?) as usize;
        let key = String::from_utf8(take(kl)?.to_vec()).ok()?;
        let frame_ms = f64::from_le_bytes(take(8)?.try_into().ok()?);
        let ns = u64::from_le_bytes(take(8)?.try_into().ok()?);
        let c = u64::from_le_bytes(take(8)?.try_into().ok()?) as usize;
        let t = u64::from_le_bytes(take(8)?.try_into().ok()?) as usize;
        let fx: Vec<f32> = take(16)?.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
        let fl: Vec<f32> = take(4 * t * (c + 2))?.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
        if ns != n_samples || t == 0 || frame_ms <= 0.0 {
            return None;
        }
        Some(Self { key, frame_ms, n_samples: ns, c, fx: WaveFx { harm: fx[0], noise: fx[1], under: fx[2], peak: fx[3] },
                    mel: fl[..t * c].to_vec(), f0: fl[t * c..t * c + t].to_vec(), uv: fl[t * c + t..].to_vec() })
    }

    /// 時刻 t[ms] の (mel 1 フレーム, f0, uv)。mel と f0 は線形補間、uv は近い方。範囲外は端の値。
    fn at(&self, t: f64) -> (Vec<f32>, f32, f32) {
        let n = self.f0.len();
        let x = (t / self.frame_ms).max(0.0);
        let i = (x.floor() as usize).min(n - 1);
        let j = (i + 1).min(n - 1);
        let w = (x - i as f64).clamp(0.0, 1.0) as f32;
        let row = |k: usize| &self.mel[k * self.c..(k + 1) * self.c];
        let mel = row(i).iter().zip(row(j)).map(|(a, b)| a * (1.0 - w) + b * w).collect();
        (mel, self.f0[i] * (1.0 - w) + self.f0[j] * w, if w < 0.5 { self.uv[i] } else { self.uv[j] })
    }
}

/// wav のサンプル数だけ読む(ヘッダーのみ)。
fn wav_len(path: &str) -> Option<u64> {
    hound::WavReader::open(path).ok().map(|r| r.duration() as u64)
}

// ── つなぐための状態(<out>.nhvw)─────────────────────────────────────────────────
struct State {
    key: String,     // モデルの mel の仕様(変わったら使わない)
    total_ms: f64,   // ここまでに書いた長さ
    tail_start: usize, // 残している mel の先頭のフレーム番号(曲の先頭から)
    c: usize,
    mel: Vec<f32>, // [tail][c]
    f0: Vec<f32>,  // Hz、0 = 不明
    uv: Vec<f32>,
    fx: Vec<WaveFx>, // フレームごとの、波形にかけるフラグ(そのフレームで音の大きいノートのもの)
    gain: Vec<f32>,  // フレームごとの音量の倍率(P。ノートを合成したときに決めて、次の書き換えでも同じ値を使う)
}

impl State {
    fn new(key: String, c: usize, total_ms: f64, tail_start: usize) -> Self {
        Self { key, total_ms, tail_start, c, mel: Vec::new(), f0: Vec::new(), uv: Vec::new(), fx: Vec::new(), gain: Vec::new() }
    }

    fn len(&self) -> usize {
        self.f0.len()
    }

    fn end(&self) -> usize {
        self.tail_start + self.len()
    }

    /// フレーム end まで無音で伸ばす
    fn extend_to(&mut self, end: usize, floor: f32) {
        while self.end() < end {
            self.mel.extend(std::iter::repeat(floor).take(self.c));
            self.f0.push(0.0);
            self.uv.push(1.0);
            self.fx.push(WaveFx::NONE);
            self.gain.push(1.0);
        }
    }

    fn trim(&mut self, keep: usize) {
        if self.len() > keep {
            let drop = self.len() - keep;
            self.mel.drain(..drop * self.c);
            self.f0.drain(..drop);
            self.uv.drain(..drop);
            self.fx.drain(..drop);
            self.gain.drain(..drop);
            self.tail_start += drop;
        }
    }

    fn load(path: &str) -> Option<Self> {
        let b = std::fs::read(path).ok()?;
        if b.len() < 16 || &b[..8] != STATE_MAGIC {
            return None;
        }
        let mut p = 8;
        let mut take = |n: usize| -> Option<&[u8]> {
            let s = b.get(p..p + n)?;
            p += n;
            Some(s)
        };
        let kl = u32::from_le_bytes(take(4)?.try_into().ok()?) as usize;
        let key = String::from_utf8(take(kl)?.to_vec()).ok()?;
        let total_ms = f64::from_le_bytes(take(8)?.try_into().ok()?);
        let tail_start = u64::from_le_bytes(take(8)?.try_into().ok()?) as usize;
        let c = u64::from_le_bytes(take(8)?.try_into().ok()?) as usize;
        let n = u64::from_le_bytes(take(8)?.try_into().ok()?) as usize;
        let fl: Vec<f32> = take(4 * n * (c + 7))?.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
        let (mel, rest) = fl.split_at(n * c);
        let col = |k: usize| rest[k * n..(k + 1) * n].to_vec();
        let fx = (0..n).map(|i| WaveFx { harm: rest[2 * n + i], noise: rest[3 * n + i], under: rest[4 * n + i], peak: rest[5 * n + i] })
            .collect();
        Some(Self { key, total_ms, tail_start, c, mel: mel.to_vec(), f0: col(0), uv: col(1), fx, gain: col(6) })
    }

    fn save(&self, path: &str) -> std::io::Result<()> {
        let mut b = Vec::with_capacity(64 + 4 * (self.mel.len() + 2 * self.len()));
        b.extend_from_slice(STATE_MAGIC);
        b.extend_from_slice(&(self.key.len() as u32).to_le_bytes());
        b.extend_from_slice(self.key.as_bytes());
        b.extend_from_slice(&self.total_ms.to_le_bytes());
        for v in [self.tail_start as u64, self.c as u64, self.len() as u64] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        let harm: Vec<f32> = self.fx.iter().map(|x| x.harm).collect();
        let noise: Vec<f32> = self.fx.iter().map(|x| x.noise).collect();
        let under: Vec<f32> = self.fx.iter().map(|x| x.under).collect();
        let peak: Vec<f32> = self.fx.iter().map(|x| x.peak).collect();
        for v in self.mel.iter().chain(&self.f0).chain(&self.uv).chain(&harm).chain(&noise).chain(&under).chain(&peak)
            .chain(&self.gain) {
            b.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(path, b)
    }
}

// ── 出力(<out>.whd + <out>.dat)──────────────────────────────────────────────────
fn write_header(path: &str, sr: u32, data_bytes: u64) -> std::io::Result<()> {
    let d = data_bytes.min(u32::MAX as u64 - 36) as u32;
    let mut h = Vec::with_capacity(44);
    h.extend_from_slice(b"RIFF");
    h.extend_from_slice(&(36 + d).to_le_bytes());
    h.extend_from_slice(b"WAVEfmt ");
    h.extend_from_slice(&16u32.to_le_bytes());
    h.extend_from_slice(&1u16.to_le_bytes()); // PCM
    h.extend_from_slice(&1u16.to_le_bytes()); // mono
    h.extend_from_slice(&sr.to_le_bytes());
    h.extend_from_slice(&(sr * 2).to_le_bytes());
    h.extend_from_slice(&2u16.to_le_bytes());
    h.extend_from_slice(&16u16.to_le_bytes());
    h.extend_from_slice(b"data");
    h.extend_from_slice(&d.to_le_bytes());
    std::fs::write(path, h)
}

fn to_i16(v: f32) -> [u8; 2] {
    ((v.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()
}

/// .dat を start サンプル目から new で置き換え、長さを total サンプルにする。書き換えの始まりは
/// 元の内容からクロスフェードする。
fn splice_dat(path: &str, start: u64, new: &[f32], total: u64, xfade: usize) -> std::io::Result<()> {
    let mut f = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path)?;
    let old_len = f.metadata()?.len() / 2;
    let n_old = (old_len.saturating_sub(start) as usize).min(xfade).min(new.len());
    let mut old = vec![0u8; n_old * 2];
    if n_old > 0 {
        f.seek(SeekFrom::Start(start * 2))?;
        f.read_exact(&mut old)?;
    }
    let mut out = Vec::with_capacity(new.len() * 2);
    for (i, &v) in new.iter().enumerate() {
        let v = if i < n_old {
            let o = i16::from_le_bytes([old[2 * i], old[2 * i + 1]]) as f32 / 32767.0;
            let w = (i as f32 + 0.5) / xfade as f32;
            o * (1.0 - w) + v * w
        } else {
            v
        };
        out.extend_from_slice(&to_i16(v));
    }
    f.seek(SeekFrom::Start(start * 2))?;
    f.write_all(&out)?;
    f.set_len(total * 2)
}

/// .dat の start サンプル目から最大 n サンプル。
fn read_dat(path: &str, start: u64, n: usize) -> std::io::Result<Vec<f32>> {
    let mut f = std::fs::File::open(path)?;
    let len = (f.metadata()?.len() / 2).saturating_sub(start) as usize;
    let mut b = vec![0u8; n.min(len) * 2];
    f.seek(SeekFrom::Start(start * 2))?;
    f.read_exact(&mut b)?;
    Ok(b.chunks_exact(2).map(|x| i16::from_le_bytes([x[0], x[1]]) as f32 / 32767.0).collect())
}

/// old と new[at + lag ..] の相関が最大になる lag(-max..=max)。
fn best_lag(old: &[f32], new: &[f32], at: isize, max: isize) -> isize {
    let score = |lag: isize| {
        let (mut xy, mut yy) = (0.0f64, 0.0f64);
        for (i, &x) in old.iter().enumerate() {
            let j = at + lag + i as isize;
            let y = if j < 0 { 0.0 } else { new.get(j as usize).copied().unwrap_or(0.0) } as f64;
            xy += x as f64 * y;
            yy += y * y;
        }
        if yy > 0.0 { xy / yy.sqrt() } else { f64::MIN }
    };
    (-max..=max).max_by(|&a, &b| score(a).total_cmp(&score(b))).unwrap_or(0)
}

// ── 本体 ───────────────────────────────────────────────────────────────────────────
impl Engine {
    /// 1 ノートぶんを <out>.whd / <out>.dat へつなぐ。ログ用の短い説明を返す。
    pub fn wavtool(&self, a: &WavtoolArgs) -> Result<String, String> {
        let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let name = self.cfg.wavtool_model.clone().unwrap_or_else(|| self.default_model());
        let voc = self.get_model(&name)?;
        let spec = &voc.spec;
        let (sr_m, hop, c) = (spec.sample_rate, spec.hop_size, spec.num_mels);
        let fps = spec.fps();
        let out_sr = self.cfg.output_sample_rate;
        let floor = (if spec.log10 { spec.eps.log10() } else { spec.eps.ln() }) as f32;
        let to_lin = |x: f32| if spec.log10 { 10f32.powf(x) } else { x.exp() };
        let to_log = |x: f32| {
            let x = x.max(spec.eps as f32);
            (if spec.log10 { x.log10() } else { x.ln() }).max(floor)
        };
        let ctx = (CONTEXT_MS / 1000.0 * fps).ceil() as usize;
        let frame_of = |ms: f64| (ms / 1000.0 * fps).round().max(0.0) as usize;
        let sample_of = |ms: f64| (ms / 1000.0 * out_sr as f64).round().max(0.0) as u64;
        let out_sample_of_frame = |f: usize| ((f * hop) as f64 * out_sr as f64 / sr_m as f64).round() as u64;

        let (whd, dat, stp) = (format!("{}.whd", a.out_file), format!("{}.dat", a.out_file), format!("{}.nhvw", a.out_file));
        let key = spec.key();
        let mut st = if !Path::new(&whd).exists() {
            // 新しい書き出し(UTAU は最後に .whd / .dat を消す)
            let _ = std::fs::remove_file(&dat);
            State::new(key.clone(), c, 0.0, 0)
        } else {
            match State::load(&stp).filter(|s| s.key == key && s.c == c) {
                Some(s) => s,
                None => {
                    // 別の wavtool が書いた続き: 長さだけ引き継ぐ(前のノートとの重なりは mel では混ぜられない)
                    let n = std::fs::metadata(&dat).map(|m| m.len() / 2).unwrap_or(0);
                    let ms = n as f64 * 1000.0 / out_sr as f64;
                    State::new(key.clone(), c, ms, frame_of(ms))
                }
            }
        };
        let old_samples = std::fs::metadata(&dat).map(|m| m.len() / 2).unwrap_or(0);

        let note_start = (st.total_ms - a.overlap()).max(0.0);
        let new_total = st.total_ms.max(note_start + a.length);
        let new_samples = sample_of(new_total);
        let end_frame = (new_total / 1000.0 * fps).ceil() as usize;

        if a.is_rest() {
            st.extend_to(end_frame, floor);
            let zeros = vec![0.0f32; new_samples.saturating_sub(old_samples) as usize];
            splice_dat(&dat, old_samples, &zeros, new_samples.max(old_samples), 0).ctx(&dat)?;
            return self.finish(st, new_total, &whd, &dat, &stp, fps, "rest");
        }

        let env = a.envelope();
        // ノートはフレームの境目(fa)から置く。開始点までの端数(lead)は先頭に無音を足してサンプル単位で合わせる
        let fa = (note_start / 1000.0 * fps).floor() as usize;
        let lead_ms = note_start - fa as f64 * 1000.0 / fps;
        let lead = (lead_ms / 1000.0 * sr_m as f64).round() as usize;
        let n = (a.length / 1000.0 * sr_m as f64).round() as usize;
        let side = wav_len(&a.in_file).and_then(|len| MelSidecar::read(&a.in_file, len)).filter(|m| m.key == key && m.c == c);
        let note_fx = side.as_ref().map_or(WaveFx::NONE, |m| m.fx);
        // mel_n のフレーム 0 が置かれる位置 = fa - pre(wav から作るときは前に pre フレームぶん無音を足す)
        let (mel_n, t_n, f0_n, uv_n, pre, how) = if let Some(ms) = side {
            // バイパスモード: resampler が書いた mel をそのまま使う(wav は無音)。エンベロープは mel の対数に足す
            let t_n = (lead + n) / hop + usize::from(spec.style == dsp::MelStyle::Nnsvs);
            let (mut mel, mut f0, mut uv) = (Vec::with_capacity(t_n * c), Vec::with_capacity(t_n), Vec::with_capacity(t_n));
            for k in 0..t_n {
                let t = k as f64 * 1000.0 / fps - lead_ms; // ノートの開始点からの時刻
                let (row, f, u) = ms.at(a.offset + t);
                let g = envelope_at(&env, t) as f32;
                mel.extend(row.into_iter().map(|v| if g > 0.0 { (to_lin(v) * g).max(0.0) } else { 0.0 }).map(to_log));
                f0.push(f);
                uv.push(u);
            }
            (mel, t_n, f0, uv, 0, "mel")
        } else {
            // ノートの波形: offset から length ぶん、エンベロープをかけてから mel に
            let (y, sr_in) = dsp::read_wav(&a.in_file)?;
            let n_in = y.len() as u64;
            let y = dsp::resample(&y, sr_in, sr_m);
            let s0 = (a.offset / 1000.0 * sr_m as f64).round().max(0.0) as usize;
            let raw: Vec<f32> = (0..n).map(|i| y.get(s0 + i).copied().unwrap_or(0.0)).collect();
            // ノートは無音の中に置かれた音として mel にする。前後に窓の半分以上の無音を足さないと、
            // mel の端の反射パディングがノートの頭と末尾を折り返して重ね、子音が伸びたり強まったりする
            let pre = (spec.fft_size.max(spec.win_size) / 2).div_ceil(hop);
            let seg: Vec<f32> = std::iter::repeat(0.0).take(lead + pre * hop)
                .chain(raw.iter().enumerate().map(|(i, v)| v * envelope_at(&env, i as f64 * 1000.0 / sr_m as f64) as f32))
                .chain(std::iter::repeat(0.0).take(pre * hop))
                .collect();
            let (mel_n, t_n) = dsp::wav_to_mel(&seg, spec, 0.0);
            // 音高: resampler の書いた .nhvf0 があればそれ、なければ YIN(切り出しの時刻で取り、前の無音ぶんずらす)
            let t_of = |k: usize| (k as f64 - pre as f64) * 1000.0 / fps - lead_ms;
            let (f0_n, uv_n): (Vec<f32>, Vec<f32>) = match F0Sidecar::read(&a.in_file, n_in) {
                Some(sc) => (0..t_n).map(|k| sc.at(a.offset + t_of(k))).unzip(),
                None => {
                    let f = dsp::extract_f0(&raw, sr_m, hop, t_n, self.cfg.f0_range[0], self.cfg.f0_range[1]);
                    let f: Vec<f32> = (0..t_n).map(|k| f[((t_of(k) * fps / 1000.0).round().max(0.0) as usize).min(t_n - 1)]).collect();
                    let u = f.iter().map(|&v| if v > 0.0 { 0.0 } else { 1.0 }).collect();
                    (f, u)
                }
            };
            (mel_n, t_n, f0_n, uv_n, pre, "wav")
        };

        // mel の上で重ねる。sum: パワーで足す(別々に鳴る音の和の期待値。振幅で足すと重なりが最大 3 dB 膨らむ)。
        // morph: 各フレームのスペクトルの形(対数)と音高を、エネルギーの比 w で前の音から次の音へ補間し、
        // 大きさだけパワーの和にする。重なりの間も 1 つの声として移っていく
        let morph = self.cfg.wavtool_blend == crate::vocoder::Blend::Morph;
        let log_raw = |x: f32| if spec.log10 { x.log10() } else { x.ln() };
        st.extend_to((fa + t_n).saturating_sub(pre), floor);
        let mut owned = Vec::new(); // このノートが主になったフレーム(P の測り先)
        for k in 0..t_n {
            let Some(g) = (fa + k).checked_sub(pre) else { continue };
            let Some(i) = g.checked_sub(st.tail_start) else { continue };
            let (old, new) = (&mut st.mel[i * c..(i + 1) * c], &mel_n[k * c..(k + 1) * c]);
            let e_old: f32 = old.iter().map(|&x| to_lin(x)).sum();
            let e_new: f32 = new.iter().map(|&x| to_lin(x)).sum();
            let w = if e_old + e_new > 0.0 { e_new / (e_old + e_new) } else { 1.0 };
            if morph && e_old > 0.0 && e_new > 0.0 {
                let (lo, ln) = (log_raw(e_old), log_raw(e_new));
                let level = log_raw((e_old * e_old + e_new * e_new).sqrt());
                for (o, &n) in old.iter_mut().zip(new) {
                    *o = ((1.0 - w) * (*o - lo) + w * (n - ln) + level).max(floor);
                }
            } else {
                for (o, &n) in old.iter_mut().zip(new) {
                    let (x, y) = (to_lin(*o), to_lin(n));
                    *o = to_log((x * x + y * y).sqrt()).max(floor);
                }
            }
            // 有声/無声が分かれるときは有声を優先する。無声を採るのは無声の側が UNVOICED_WINS 倍より強いときだけ。
            // エネルギーで単純に決めると、次のノートの頭の子音が少し勝っただけで、まだ鳴っている前の母音まで
            // 無声(雑音だけ)で作り直されて音が抜ける
            let old_voiced = st.f0[i] > 0.0 && st.uv[i] < 0.5;
            let new_voiced = f0_n[k] > 0.0 && uv_n[k] < 0.5;
            if morph && old_voiced && new_voiced {
                // 音高も対数で補間する(ポルタメントになる)。フラグは主になった方
                st.f0[i] = ((1.0 - w) * st.f0[i].ln() + w * f0_n[k].ln()).exp();
                if w >= 0.5 {
                    st.fx[i] = note_fx;
                    owned.push(g);
                }
                continue;
            }
            let take = match (old_voiced, new_voiced) {
                (false, true) => e_new * UNVOICED_WINS >= e_old,
                (true, false) => e_new >= e_old * UNVOICED_WINS,
                _ => e_new >= e_old || st.f0[i] <= 0.0,
            };
            if take {
                st.f0[i] = f0_n[k];
                st.uv[i] = uv_n[k];
                st.fx[i] = note_fx;
                owned.push(g);
            }
        }

        // 合成し直す範囲: つなぎ目の 2 文脈ぶん手前から、書く長さの 1 文脈ぶん先まで
        let s_begin = fa.saturating_sub(2 * ctx).max(st.tail_start);
        let s_end = (end_frame + ctx).min(st.end());
        if s_end > s_begin {
            let (i0, i1) = (s_begin - st.tail_start, s_end - st.tail_start);
            let f0c = continuous_f0(&st.f0[i0..i1], &st.uv[i0..i1]);
            let uv = &st.uv[i0..i1];
            // resampler から渡されたフラグ(Hn / Hh / Hu)をフレームごとにかける
            let fx = &st.fx[i0..i1];
            let mix = voc.has_components() && fx.iter().any(|x| x.harm != 1.0 || x.noise != 1.0);
            let synth = voc.infer(&st.mel[i0 * c..i1 * c], &f0c, voc.use_uv.then_some(uv), mix)?;
            let mut wav = match synth.components {
                Some((h, nz)) if mix => {
                    let gh: Vec<f64> = fx.iter().map(|x| x.harm as f64).collect();
                    let gn: Vec<f64> = fx.iter().map(|x| x.noise as f64).collect();
                    h.iter().zip(&nz).enumerate()
                        .map(|(s, (h, n))| {
                            let (a, b) = (effects::frame_value(&gh, s, hop), effects::frame_value(&gn, s, hop));
                            (h * a as f32 + n * b as f32).clamp(-1.0, 1.0)
                        })
                        .collect()
                }
                _ => synth.wav,
            };
            let under: Vec<f32> = fx.iter().map(|x| x.under).collect();
            effects::undertone_frames(&mut wav, &f0c, &under, hop, sr_m);
            // P: このノートが主のフレームのピークから倍率を決める(前のノートの倍率は状態に残した値のまま)
            if note_fx.peak > 0.0 {
                let peak = owned.iter().filter(|&&g| g >= s_begin && g < s_end)
                    .flat_map(|&g| wav.iter().skip((g - s_begin) * hop).take(hop))
                    .fold(0.0f32, |m, v| m.max(v.abs())) as f64;
                if peak > 1e-4 {
                    let g = ((10f64.powf(-6.0 / 20.0) / peak).powf(note_fx.peak.min(100.0) as f64 / 100.0)) as f32;
                    for &f in &owned {
                        if let Some(x) = f.checked_sub(st.tail_start).and_then(|i| st.gain.get_mut(i)) {
                            *x = g;
                        }
                    }
                }
            }
            let gains: Vec<f64> = st.gain[i0..i1].iter().map(|&g| g as f64).collect();
            for (s, v) in wav.iter_mut().enumerate() {
                *v *= effects::frame_value(&gains, s, hop) as f32;
            }
            let wav_o = dsp::resample(&wav, sr_m, out_sr);
            let o0 = out_sample_of_frame(s_begin);
            // 書き換えは合成範囲の 1 文脈ぶん内側から(左端はボコーダーの端の影響がある)
            let r = fa.saturating_sub(ctx).max(s_begin);
            let ro = out_sample_of_frame(r).min(old_samples).max(o0);
            // 書き換える点で、新しい合成を最大半周期ずらして前の合成と位相をそろえる。合成し直すと倍音の位相が
            // 変わるので、そのままクロスフェードすると打ち消し合って音が揺れる(つなぎ目が分かる)
            let k = r - s_begin;
            let voiced = uv.get(k).is_some_and(|&u| u < 0.5) && f0c.get(k).is_some_and(|&f| f > 0.0);
            let lag = if voiced && ro < old_samples {
                let half = ((out_sr as f64 / f0c[k] as f64) / 2.0).ceil().min(0.01 * out_sr as f64) as isize;
                let old = read_dat(&dat, ro, (0.02 * out_sr as f64) as usize).ctx(&dat)?;
                best_lag(&old, &wav_o, (ro - o0) as isize, half)
            } else {
                0
            };
            let new: Vec<f32> = (ro..new_samples.max(ro))
                .map(|s| {
                    let j = (s - o0) as isize + lag;
                    if j < 0 { 0.0 } else { wav_o.get(j as usize).copied().unwrap_or(0.0) }
                })
                .collect();
            let xf = (XFADE_MS / 1000.0 * out_sr as f64).round() as usize;
            splice_dat(&dat, ro, &new, new_samples.max(ro), xf).ctx(&dat)?;
        } else {
            splice_dat(&dat, old_samples, &[], new_samples.max(old_samples), 0).ctx(&dat)?;
        }
        self.finish(st, new_total, &whd, &dat, &stp, fps, &format!("{name}, from {how}"))
    }

    #[allow(clippy::too_many_arguments)]
    fn finish(&self, mut st: State, total_ms: f64, whd: &str, dat: &str, stp: &str, fps: f64, what: &str) -> Result<String, String> {
        st.total_ms = total_ms;
        st.trim((TAIL_SECONDS * fps).ceil() as usize);
        let bytes = std::fs::metadata(dat).map(|m| m.len()).unwrap_or(0);
        write_header(whd, self.cfg.output_sample_rate, bytes).ctx(whd)?;
        st.save(stp).ctx(stp)?;
        Ok(format!("{what}, {:.0} ms", total_ms))
    }
}

/// 無声部(uv=1 または f0<=0)の f0 を前後の有声から線形補間する。有声がなければ 220 Hz。
fn continuous_f0(f0: &[f32], uv: &[f32]) -> Vec<f32> {
    let voiced: Vec<usize> = (0..f0.len()).filter(|&i| f0[i] > 0.0 && uv[i] < 0.5).collect();
    let known: Vec<usize> = if voiced.is_empty() { (0..f0.len()).filter(|&i| f0[i] > 0.0).collect() } else { voiced };
    if known.is_empty() {
        return vec![220.0; f0.len()];
    }
    (0..f0.len())
        .map(|i| {
            let k = known.partition_point(|&j| j <= i);
            if k == 0 {
                f0[known[0]]
            } else if k == known.len() {
                f0[known[k - 1]]
            } else if known[k - 1] == i {
                f0[i]
            } else {
                let (a, b) = (known[k - 1], known[k]);
                let w = (i - a) as f32 / (b - a) as f32;
                f0[a] * (1.0 - w) + f0[b] * w
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(env: &[f64], len: f64) -> WavtoolArgs {
        WavtoolArgs { out_file: String::new(), in_file: String::new(), offset: 0.0, length: len, env: env.to_vec() }
    }

    #[test]
    fn lengths() {
        assert_eq!(parse_length("480@120+0").unwrap(), 500.0);
        assert_eq!(parse_length("480@120+10.5").unwrap(), 510.5);
        assert_eq!(parse_length("240@120-20").unwrap(), 230.0);
        assert_eq!(parse_length("960@60").unwrap(), 2000.0);
        assert_eq!(parse_length("123.5").unwrap(), 123.5);
        assert!(parse_length("x@120").is_err());
    }

    #[test]
    fn envelope_shape() {
        // 標準の 0 5 35 0 100 100 0: 5 ms で立ち上がり、最後の 35 ms で消える
        let a = args(&[0.0, 5.0, 35.0, 0.0, 100.0, 100.0, 0.0, 10.0], 500.0);
        let e = a.envelope();
        assert_eq!(envelope_at(&e, 0.0), 0.0);
        assert!((envelope_at(&e, 2.5) - 0.5).abs() < 1e-9);
        assert_eq!(envelope_at(&e, 100.0), 1.0);
        assert!((envelope_at(&e, 500.0 - 17.5) - 0.5).abs() < 1e-9);
        assert_eq!(envelope_at(&e, 500.0), 0.0);
        assert_eq!(a.overlap(), 10.0);
        // p5 / v5 の点
        let a = args(&[0.0, 10.0, 10.0, 100.0, 100.0, 100.0, 100.0, 0.0, 0.0, 50.0, 30.0], 200.0);
        assert!((envelope_at(&a.envelope(), 60.0) - 0.3).abs() < 1e-9);
        // 休符
        assert!(args(&[0.0, 0.0], 500.0).is_rest());
    }

    #[test]
    fn f0_fill() {
        let f = continuous_f0(&[0.0, 200.0, 0.0, 0.0, 400.0, 0.0], &[1.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
        assert_eq!(f[0], 200.0);
        assert!((f[2] - 266.66666).abs() < 1e-3);
        assert_eq!(f[5], 400.0);
        assert_eq!(continuous_f0(&[0.0; 3], &[1.0; 3]), vec![220.0; 3]);
    }

    #[test]
    fn lag_aligns_phase() {
        // 200 Hz(周期 220.5 サンプル)。新しい合成が 37 サンプル進んでいれば、37 ずらせば重なる
        let wave = |d: f64| (0..4000).map(move |i| ((i as f64 + d) * 2.0 * std::f64::consts::PI * 200.0 / 44100.0).sin() as f32);
        let old: Vec<f32> = wave(0.0).skip(1000).take(882).collect();
        let new: Vec<f32> = wave(-37.0).collect();
        assert_eq!(best_lag(&old, &new, 1000, 111), 37);
    }
}
