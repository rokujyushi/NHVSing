//! 合成本体。モデルの管理(遅延読み込み・切り替え)と 1 ノート分の合成。
//!
//! 1 ノートの流れ:
//!   1. モデルを決める(フラグ Hm > 音源フォルダの nhvsampler.yaml > サーバーの既定)
//!   2. 原音からモデルの MelSpec で mel と F0 を取る(キャッシュあり。g フラグはここで効く)
//!   3. 出力の各フレームが原音のどの時刻にあたるかを決め(子音は velocity で伸縮、残りは伸ばすかループ)、
//!      mel をフレーム間で線形補間して並べ直す
//!   4. 音高 = ノートの音高 + ピッチベンド + t フラグ + modulation × 原音の揺れ
//!   5. ボコーダーで合成 → 音量・P(ピーク正規化)→ 出力サンプルレートへ変換して書き出す

use crate::dsp::{self, MelSpec};
use crate::effects;
use crate::utau::ResampleArgs;
use crate::vocoder::{Config, Ctx, Vocoder};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const EDGE_FRAMES: usize = 8; // 出力の前後に余分に合成して切り落とすフレーム数(端の不自然さを避ける)
const VOICEBANK_CONFIG: &str = "nhvsampler.yaml";
const CACHE_MAGIC: &[u8; 8] = b"NHVSMEL1";

pub struct Engine {
    pub cfg: Config,
    base: PathBuf,
    cache_dir: PathBuf,
    default_model: Mutex<String>,
    models: Mutex<Vec<Arc<Vocoder>>>, // 最近使った順(末尾が最新)
}

impl Engine {
    pub fn new(config_path: &Path) -> Result<Self, String> {
        let cfg = Config::load(config_path)?;
        let base = config_path.parent().map(Path::to_path_buf).unwrap_or_default();
        let default = cfg.default_model.clone().unwrap_or_else(|| cfg.models[0].name.clone());
        if !cfg.models.iter().any(|m| m.name == default) {
            return Err(format!("default_model {default} が models にありません"));
        }
        for d in std::iter::once(&cfg.device).chain(cfg.models.iter().filter_map(|m| m.device.as_ref())) {
            if d != "cpu" && d != "dml" {
                return Err(format!("device: {d} は未対応です(cpu / dml)"));
            }
        }
        // 既定は設定ファイルの隣の cache フォルダ
        let cache_dir = base.join(cfg.cache_dir.as_deref().unwrap_or("cache"));
        Ok(Self { cfg, base, cache_dir, default_model: Mutex::new(default), models: Mutex::new(Vec::new()) })
    }

    pub fn default_model(&self) -> String {
        self.default_model.lock().unwrap().clone()
    }

    pub fn set_default(&self, name: &str) -> Result<(), String> {
        self.check_name(name)?;
        *self.default_model.lock().unwrap() = name.to_string();
        Ok(())
    }

    fn check_name(&self, name: &str) -> Result<(), String> {
        if self.cfg.models.iter().any(|m| m.name == name) {
            Ok(())
        } else {
            let names: Vec<_> = self.cfg.models.iter().map(|m| m.name.as_str()).collect();
            Err(format!("モデル {name} は config にありません(あるもの: {})", names.join(", ")))
        }
    }

    pub fn get_model(&self, name: &str) -> Result<Arc<Vocoder>, String> {
        let mut models = self.models.lock().unwrap();
        if let Some(i) = models.iter().position(|m| m.name == name) {
            let m = models.remove(i);
            models.push(m.clone());
            return Ok(m);
        }
        self.check_name(name)?;
        let entry = self.cfg.models.iter().find(|m| m.name == name).unwrap();
        if self.cfg.max_loaded_models > 0 && models.len() >= self.cfg.max_loaded_models {
            models.remove(0); // いちばん古いものを解放
        }
        // cpu は同時に合成するノート数(max_workers)だけ、GPU は gpu_workers だけセッションを持てるようにする
        let dml = entry.device.as_deref().unwrap_or(&self.cfg.device) == "dml";
        let (pool, gpu) = if dml { (self.cfg.gpu_workers, Some(self.cfg.gpu_device_id)) } else { (self.cfg.max_workers, None) };
        let mut v = Vocoder::load(entry, &self.base, self.cfg.threads, pool, gpu)?;
        if v.is_dml() {
            if let Err(err) = v.probe() {
                println!("[nhvsampler] {name}: DirectML で推論できないので cpu で動かします({})",
                         err.lines().next().unwrap_or(""));
                v = Vocoder::load(entry, &self.base, self.cfg.threads, self.cfg.max_workers, None)?;
            }
        }
        let v = Arc::new(v);
        let s = &v.spec;
        println!("[nhvsampler] loaded {} ({}, {}, {} Hz / hop {}, {:?} mel {}, log{})", v.name, v.format, v.device(),
                 s.sample_rate, s.hop_size, s.style, s.num_mels, if s.log10 { "10" } else { "e" });
        models.push(v.clone());
        Ok(v)
    }

    pub fn list_models(&self) -> Vec<(usize, String, bool, bool)> {
        let loaded: Vec<String> = self.models.lock().unwrap().iter().map(|m| m.name.clone()).collect();
        let def = self.default_model();
        self.cfg.models.iter().enumerate()
            .map(|(i, m)| (i, m.name.clone(), loaded.contains(&m.name), m.name == def))
            .collect()
    }

    fn pick_model(&self, a: &ResampleArgs) -> Result<String, String> {
        if let Some(&i) = a.flags.get("Hm") {
            let i = i as usize;
            return self.cfg.models.get(i).map(|m| m.name.clone())
                .ok_or_else(|| format!("Hm{i}: モデル番号は 0–{}", self.cfg.models.len() - 1));
        }
        if let Some(m) = find_voicebank_model(Path::new(&a.in_file)) {
            return Ok(m);
        }
        Ok(self.default_model())
    }

    /// 1 ノート分を合成して out_file に書く。使ったモデル名を返す。
    pub fn resample(&self, a: &ResampleArgs) -> Result<String, String> {
        let src = std::fs::read(&a.in_file).ctx(&a.in_file)?;
        self.resample_with(a, &src)
    }

    /// 原音を読み込み済みのバイト列で受ける版。サーバーはリクエストが来たらすぐ原音を読み、それから順番を待つ
    /// (OpenUtau は原音の一時コピーを別のノートの処理が終わると消すので、待っている間に消えることがある)。
    pub fn resample_with(&self, a: &ResampleArgs, src: &[u8]) -> Result<String, String> {
        let prof = Profile::new();
        let mut flags: BTreeMap<String, f64> = self.cfg.default_flags.clone();
        flags.extend(a.flags.clone());
        // バイパスモード: 合成は nhvwavtool がするので、そのモデルの mel の仕様で mel を作って渡すだけにする。
        // 波形がないとかけられないフラグ(Hn / Hh / Hu)は .nhvmel に書いて渡し、nhvwavtool が合成するときにかける
        // フラグ Hb(Hb1 / Hb0)で切り替える。フラグがなければ設定の bypass_resampler。フラグは OpenUtau の
        // キャッシュの見分けに入るので、切り替えても前のモードの出力が使い回されない
        let bypass = flags.get("Hb").map_or(self.cfg.bypass_resampler, |&v| v != 0.0);
        let name = if bypass { self.cfg.wavtool_model.clone().unwrap_or_else(|| self.default_model()) } else { self.pick_model(a)? };
        let voc = self.get_model(&name)?;
        prof.mark("model");
        let spec = &voc.spec;
        let fps = spec.fps();
        let out_sr = self.cfg.output_sample_rate;

        let (mel, n_src, f0_src) = self.features(src, spec, flags.get("g").copied().unwrap_or(0.0) / 100.0,
                                                 flags.contains_key("G"))?;
        prof.mark("features");
        let out_ms = a.length.max(0.0);
        let n_out = (out_ms / 1000.0 * out_sr as f64).round() as usize;
        if n_out == 0 || n_src == 0 {
            dsp::write_wav16(&a.out_file, &vec![0.0; n_out], out_sr)?;
            return Ok(name);
        }

        // 出力フレーム k(前後に EDGE_FRAMES の余白)→ 原音の時刻 → 原音のフレーム位置
        let n_frames = (out_ms / 1000.0 * fps).ceil() as usize + 2 * EDGE_FRAMES;
        let t_out: Vec<f64> = (0..n_frames).map(|k| (k as f64 - EDGE_FRAMES as f64) / fps * 1000.0).collect();
        let src_ms = n_src as f64 / fps * 1000.0;
        let loop_mode = flags.contains_key("He");
        let pos: Vec<f64> = t_out.iter()
            .map(|&t| (map_time(t, a, src_ms, loop_mode) / 1000.0 * fps).clamp(0.0, (n_src - 1) as f64))
            .collect();
        let c = spec.num_mels;
        let mut mel_out = Vec::with_capacity(n_frames * c);
        for &p in &pos {
            let i0 = p.floor() as usize;
            let i1 = (i0 + 1).min(n_src - 1);
            let w = (p - i0 as f64) as f32;
            for j in 0..c {
                mel_out.push(mel[i0 * c + j] * (1.0 - w) + mel[i1 * c + j] * w);
            }
        }

        let flag = |k: &str, d: f64| flags.get(k).copied().unwrap_or(d);
        // 同じノートは何度合成しても同じ揺らぎになるよう、ノートの指定から乱数の種を作る
        let seed = u64::from_str_radix(&dsp::short_hash(&format!("{}|{}|{}|{}|{:?}", a.in_file, a.offset, a.pitch,
                                                                 a.length, a.pitchbend)), 16).unwrap_or(1);
        let mut rng = effects::Rng::new(seed);
        effects::tension(&mut mel_out, spec, flag("Hs", 0.0));

        // 音高
        let cents = flag("t", 0.0);
        let dev = if a.modulation != 0.0 { source_deviation(&f0_src, &pos) } else { vec![0.0; n_frames] };
        let bend: Vec<f64> = t_out.iter().map(|&t| pitch_at(t, a, 0.0) - a.pitch).collect(); // ピッチベンド[半音]
        let mut f0_out: Vec<f32> = bend.iter().zip(&dev)
            .map(|(&b, &d)| {
                let midi = a.pitch + cents / 100.0 + b + a.modulation / 100.0 * d;
                (440.0 * 2f64.powf((midi - 69.0) / 12.0)) as f32
            })
            .collect();
        effects::jitter(&mut f0_out, flag("Hr", 0.0), &mut rng);
        // 無声フラグ(原音の無声部)。ボコーダーが使わなくても、nhvwavtool に渡すために作っておく
        let uv_all: Vec<f32> = if self.cfg.f0_extractor != "none" {
            pos.iter().map(|&p| if f0_src[p.round() as usize] <= 0.0 { 1.0 } else { 0.0 }).collect()
        } else {
            vec![0.0; n_frames]
        };
        let uv: Option<&[f32]> = (voc.use_uv && self.cfg.f0_extractor != "none").then_some(&uv_all[..]);
        let (hop, sr) = (spec.hop_size, spec.sample_rate);
        let mel_side = format!("{}.nhvmel", a.out_file);

        if bypass {
            // 音量系の効果(音量・Hr の揺らぎ・Ha・Hl / Hc)は mel の上でかける。P は nhvwavtool が合成後にかける
            let mut frame_gain = vec![a.volume / 100.0; n_frames];
            if flag("Hr", 0.0) > 0.0 {
                for (g, s) in frame_gain.iter_mut().zip(effects::shimmer_gains(n_frames, flag("Hr", 0.0), &mut rng)) {
                    *g *= s;
                }
            }
            if flag("Ha", 0.0) > 0.0 {
                for (g, s) in frame_gain.iter_mut().zip(effects::pitch_follow_gains(&bend, flag("Ha", 0.0))) {
                    *g *= s;
                }
            }
            let bin_gain: Vec<f64> = dsp::mel_center_freqs(spec).iter()
                .map(|&f| effects::filter_response(f, flag("Hl", 0.0), true) * effects::filter_response(f, flag("Hc", 0.0), false))
                .collect();
            effects::apply_mel_gain(&mut mel_out, spec, &frame_gain, &bin_gain);
            let side = crate::wavtool::MelSidecar {
                key: spec.key(),
                frame_ms: 1000.0 * hop as f64 / sr as f64,
                n_samples: n_out as u64,
                c,
                fx: crate::wavtool::WaveFx {
                    harm: (flag("Hh", 100.0).clamp(0.0, 200.0) / 100.0) as f32,
                    noise: (flag("Hn", 100.0).clamp(0.0, 500.0) / 100.0) as f32,
                    under: flag("Hu", 0.0).clamp(0.0, 100.0) as f32,
                    peak: flag("P", 0.0).clamp(0.0, 100.0) as f32,
                },
                mel: mel_out[EDGE_FRAMES * c..].to_vec(),
                f0: f0_out[EDGE_FRAMES..].to_vec(),
                uv: uv_all[EDGE_FRAMES..].to_vec(),
            };
            side.write(&a.out_file).ctx(&mel_side)?;
            dsp::write_wav16(&a.out_file, &vec![0.0; n_out], out_sr)?; // 長さだけ正しい無音
            prof.mark("bypass");
            prof.print(&name);
            return Ok(format!("{name} (bypass)"));
        }
        let _ = std::fs::remove_file(&mel_side); // 前にバイパスで作った mel が残っていたら使わせない

        // 合成。息の量(Hn)・声の芯(Hh)は倍音成分と雑音成分を混ぜ直して作る
        let (gh, gn) = (flag("Hh", 100.0).clamp(0.0, 200.0) / 100.0, flag("Hn", 100.0).clamp(0.0, 500.0) / 100.0);
        let mix = (gh != 1.0 || gn != 1.0) && voc.has_components();
        prof.mark("prepare");
        let synth = voc.infer(&mel_out, &f0_out, uv, mix)?;
        prof.mark(&format!("infer({} frames)", n_frames));
        let mut wav = match synth.components {
            Some((h, n)) if mix => h.iter().zip(&n).map(|(h, n)| (h * gh as f32 + n * gn as f32).clamp(-1.0, 1.0)).collect(),
            _ => synth.wav,
        };
        effects::undertone(&mut wav, &f0_out, hop, sr, flag("Hu", 0.0));
        effects::shimmer(&mut wav, hop, flag("Hr", 0.0), &mut rng);
        effects::pitch_follow(&mut wav, &bend, hop, flag("Ha", 0.0));
        effects::filter(&mut wav, sr, flag("Hl", 0.0), true);
        effects::filter(&mut wav, sr, flag("Hc", 0.0), false);

        let start = EDGE_FRAMES * hop;
        let want = (out_ms / 1000.0 * sr as f64).ceil() as usize;
        let mut wav: Vec<f32> = wav.iter().skip(start).take(want).map(|v| v * (a.volume / 100.0) as f32).collect();
        peak_normalize(&mut wav, flag("P", 0.0));
        let mut wav = dsp::resample(&wav, spec.sample_rate, out_sr);
        wav.resize(n_out, 0.0);
        dsp::write_wav16(&a.out_file, &wav, out_sr)?;
        if self.cfg.write_f0_sidecar {
            // 出力の先頭(フレーム EDGE_FRAMES)からの音高。書けなくても合成は成功にする
            let side = crate::wavtool::F0Sidecar {
                frame_ms: 1000.0 * hop as f64 / sr as f64,
                n_samples: n_out as u64,
                f0: f0_out[EDGE_FRAMES..].to_vec(),
                uv: uv_all[EDGE_FRAMES..].to_vec(),
            };
            let _ = side.write(&a.out_file);
        }
        prof.mark("post+write");
        prof.print(&name);
        Ok(name)
    }

    /// (mel[T*C], T, f0[T])。キャッシュは原音の中身(バイト列のハッシュ)で見分けて cache_dir にまとめる。
    /// OpenUtau は原音をノートごとに別名の一時ファイルへコピーして渡すので、場所では見分けられない。
    fn features(&self, src: &[u8], spec: &MelSpec, shift: f64, force: bool) -> Result<(Vec<f32>, usize, Vec<f32>), String> {
        let h = dsp::fnv64(src);
        let stamp = [h, src.len() as u64];
        let g = if shift != 0.0 { format!("_g{shift:+.2}") } else { String::new() };
        // f0 の取り方を変えたら末尾の版を上げる(古いキャッシュを使わない)
        let tag = format!("{}{g}_{}2", spec.key(), self.cfg.f0_extractor);
        let path = self.cache_dir.join(format!("{h:016x}_{tag}.nhvs"));
        if !force {
            if let Some(r) = read_cache(&path, stamp, spec.num_mels) {
                return Ok(r);
            }
        }
        let (y, sr) = dsp::read_wav_bytes(src)?;
        let y = dsp::resample(&y, sr, spec.sample_rate);
        let (mel, t) = dsp::wav_to_mel(&y, spec, shift);
        let f0 = match self.cfg.f0_extractor.as_str() {
            "none" => vec![0.0; t],
            "yin" => dsp::extract_f0(&y, spec.sample_rate, spec.hop_size, t, self.cfg.f0_range[0], self.cfg.f0_range[1]),
            o => return Err(format!("f0_extractor {o:?} は未対応です(yin / none)")),
        };
        let _ = std::fs::create_dir_all(&self.cache_dir);
        let _ = write_cache(&path, stamp, &mel, t, &f0); // 書けない場所なら毎回計算する
        Ok((mel, t, f0))
    }
}

/// 環境変数 NHV_PROFILE があるとき、1 ノートの段階ごとの時間をログに出す。
struct Profile {
    on: bool,
    t0: std::time::Instant,
    marks: Mutex<Vec<(String, std::time::Instant)>>,
}

impl Profile {
    fn new() -> Self {
        Self { on: std::env::var_os("NHV_PROFILE").is_some(), t0: std::time::Instant::now(), marks: Mutex::new(Vec::new()) }
    }
    fn mark(&self, what: &str) {
        if self.on {
            self.marks.lock().unwrap().push((what.to_string(), std::time::Instant::now()));
        }
    }
    fn print(&self, name: &str) {
        if !self.on {
            return;
        }
        let mut prev = self.t0;
        let parts: Vec<String> = self.marks.lock().unwrap().iter()
            .map(|(w, t)| {
                let s = format!("{w} {:.1}", (*t - prev).as_secs_f64() * 1000.0);
                prev = *t;
                s
            })
            .collect();
        println!("[profile] {name}: {} ms", parts.join(" / "));
    }
}

// ── キャッシュ(MAGIC, ハッシュ, size, T, C, mel f32 LE, f0 f32 LE)──────────────────────
fn read_cache(path: &Path, stamp: [u64; 2], c: usize) -> Option<(Vec<f32>, usize, Vec<f32>)> {
    let mut b = Vec::new();
    std::fs::File::open(path).ok()?.read_to_end(&mut b).ok()?;
    if b.len() < 40 || &b[..8] != CACHE_MAGIC {
        return None;
    }
    let u = |i: usize| u64::from_le_bytes(b[8 + i * 8..16 + i * 8].try_into().unwrap());
    if [u(0), u(1)] != stamp || u(3) as usize != c {
        return None;
    }
    let t = u(2) as usize;
    let floats: Vec<f32> = b[40..].chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
    if floats.len() != t * c + t {
        return None;
    }
    Some((floats[..t * c].to_vec(), t, floats[t * c..].to_vec()))
}

fn write_cache(path: &Path, stamp: [u64; 2], mel: &[f32], t: usize, f0: &[f32]) -> std::io::Result<()> {
    let c = if t > 0 { mel.len() / t } else { 0 };
    let mut b = Vec::with_capacity(40 + 4 * (mel.len() + f0.len()));
    b.extend_from_slice(CACHE_MAGIC);
    for v in [stamp[0], stamp[1], t as u64, c as u64] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    for v in mel.iter().chain(f0) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    // 並列に呼ばれても半端なファイルを読ませないよう、別名で書いてから置き換える
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let tmp = path.with_extension(format!("{}-{}.tmp", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed)));
    std::fs::File::create(&tmp)?.write_all(&b)?;
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

// ── 時間・音高 ─────────────────────────────────────────────────────────────────────
/// 出力の時刻[ms] → 原音の時刻[ms]。子音部は velocity で伸縮、母音部は足りなければ伸ばす
/// (loop なら往復ループ)、余るなら等速のまま末尾を使わない。
pub fn map_time(t: f64, a: &ResampleArgs, src_ms: f64, looped: bool) -> f64 {
    let start = a.offset.clamp(0.0, src_ms);
    let end = (if a.cutoff < 0.0 { start - a.cutoff } else { src_ms - a.cutoff }).clamp(start, src_ms);
    let cons = a.consonant.clamp(0.0, end - start);
    let rate = 2f64.powf(1.0 - a.velocity / 100.0); // 出力側の子音の長さ = cons × rate
    let out_cons = cons * rate;
    let rem_src = end - (start + cons);
    let rem_out = (a.length - out_cons).max(0.0);
    let s = if t < out_cons {
        start + t / rate
    } else {
        let u = t - out_cons;
        if rem_src <= 0.0 {
            start + cons
        } else if rem_out > rem_src && looped {
            let ph = u.rem_euclid(2.0 * rem_src);
            start + cons + if ph < rem_src { ph } else { 2.0 * rem_src - ph }
        } else if rem_out > rem_src {
            start + cons + u * (rem_src / rem_out)
        } else {
            start + cons + u
        }
    };
    s.clamp(start, end)
}

/// 時刻 t[ms] の音高[MIDI]。ピッチベンドは出力の先頭から 4 分音符の 1/96 ごとの点(範囲外は端の値)。
pub fn pitch_at(t: f64, a: &ResampleArgs, cents: f64) -> f64 {
    let base = a.pitch + cents / 100.0;
    let pb = &a.pitchbend;
    if pb.is_empty() {
        return base;
    }
    let step = 60000.0 / (96.0 * a.tempo);
    let x = (t / step).max(0.0);
    let i = x.floor() as usize;
    let v = if i + 1 >= pb.len() {
        pb[pb.len() - 1] as f64
    } else {
        let w = x - i as f64;
        pb[i] as f64 * (1.0 - w) + pb[i + 1] as f64 * w
    };
    base + v / 100.0
}

/// 原音の音高の揺れ[半音]を出力フレームへ。基準は実際に使う区間(pos の範囲)の有声部の中央値
/// (区間に有声部がほとんどなければファイル全体)。無声部は前後の有声から補間する。
fn source_deviation(f0: &[f32], pos: &[f64]) -> Vec<f64> {
    let voiced: Vec<usize> = (0..f0.len()).filter(|&i| f0[i] > 0.0).collect();
    if voiced.len() < 2 {
        return vec![0.0; pos.len()];
    }
    let semi_at = |i: usize| 12.0 * (f0[i] as f64 / 440.0).log2();
    let mut vals: Vec<f64> = voiced.iter().map(|&i| semi_at(i)).collect();
    let (lo, hi) = pos.iter().fold((f64::MAX, f64::MIN), |(a, b), &p| (a.min(p), b.max(p)));
    let mut used: Vec<f64> = voiced.iter().zip(&vals).filter(|(&i, _)| (i as f64) >= lo && (i as f64) <= hi)
        .map(|(_, &v)| v).collect();
    if used.len() < 2 {
        used = vals.clone();
    }
    used.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = used[used.len() / 2];
    vals.iter_mut().for_each(|v| *v -= med);
    let interp = |x: f64| -> f64 {
        let k = voiced.partition_point(|&i| (i as f64) <= x);
        if k == 0 {
            vals[0]
        } else if k == voiced.len() {
            vals[k - 1]
        } else {
            let (x0, x1) = (voiced[k - 1] as f64, voiced[k] as f64);
            let w = (x - x0) / (x1 - x0);
            vals[k - 1] * (1.0 - w) + vals[k] * w
        }
    };
    pos.iter().map(|&p| interp(p)).collect()
}

/// strength(0–100)の割合でピークを -6 dBFS へ寄せる(0 で何もしない)。
fn peak_normalize(x: &mut [f32], strength: f64) {
    let peak = x.iter().fold(0.0f32, |m, v| m.max(v.abs())) as f64;
    if strength <= 0.0 || peak < 1e-4 {
        return;
    }
    let gain = (10f64.powf(-6.0 / 20.0) / peak).powf(strength.min(100.0) / 100.0) as f32;
    x.iter_mut().for_each(|v| *v *= gain);
}

/// 原音のフォルダから上へ(character.txt のあるフォルダまで、最大 3 階層)nhvsampler.yaml を探し、model: を返す。
fn find_voicebank_model(in_file: &Path) -> Option<String> {
    let abs = std::fs::canonicalize(in_file).unwrap_or(in_file.to_path_buf());
    let mut d = abs.parent()?.to_path_buf();
    for _ in 0..4 {
        let p = d.join(VOICEBANK_CONFIG);
        if p.exists() {
            let v: serde_yaml::Value = serde_yaml::from_str(&std::fs::read_to_string(&p).ok()?).ok()?;
            return v["model"].as_str().map(str::to_string);
        }
        if d.join("character.txt").exists() {
            return None;
        }
        d = d.parent()?.to_path_buf();
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(velocity: f64, length: f64, cutoff: f64) -> ResampleArgs {
        ResampleArgs { in_file: String::new(), out_file: String::new(), pitch: 60.0, velocity, flags: BTreeMap::new(),
                       offset: 100.0, length, consonant: 50.0, cutoff, volume: 100.0, modulation: 0.0, tempo: 120.0,
                       pitchbend: vec![] }
    }

    fn close(a: f64, b: f64) -> bool { (a - b).abs() < 1e-9 }

    #[test]
    fn time_mapping() {
        // 子音 50 ms(velocity 100 → 等倍)、残り 250 ms を 950 ms に伸ばす
        let a = args(100.0, 1000.0, -300.0);
        for (t, s) in [(0.0, 100.0), (25.0, 125.0), (50.0, 150.0), (525.0, 275.0), (1000.0, 400.0)] {
            assert!(close(map_time(t, &a, 2000.0, false), s), "{t} -> {}", map_time(t, &a, 2000.0, false));
        }
        // velocity 200 → 子音は半分の 25 ms
        let a = args(200.0, 1000.0, -300.0);
        assert!(close(map_time(25.0, &a, 2000.0, false), 150.0));
        // 足りる長さなら等速
        let a = args(100.0, 200.0, -300.0);
        assert!(close(map_time(200.0, &a, 2000.0, false), 300.0));
        // 往復ループ
        let a = args(100.0, 1000.0, -300.0);
        for (t, s) in [(300.0, 400.0), (450.0, 250.0), (550.0, 150.0)] {
            assert!(close(map_time(t, &a, 2000.0, true), s));
        }
        // cutoff 正 = 末尾から
        let a = args(100.0, 2000.0, 500.0);
        assert!(close(map_time(2000.0, &a, 2000.0, false), 1500.0));
    }

    #[test]
    fn pitch() {
        let mut a = args(100.0, 1000.0, 0.0);
        a.pitchbend = vec![0, 100, 100];
        let step = 60000.0 / (96.0 * 120.0);
        assert!(close(pitch_at(0.0, &a, 0.0), 60.0));
        assert!(close(pitch_at(step * 0.5, &a, 0.0), 60.5));
        assert!(close(pitch_at(1e6, &a, 50.0), 61.5));
    }
}
