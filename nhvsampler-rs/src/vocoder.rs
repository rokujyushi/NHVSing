//! 設定ファイルとボコーダー(ONNX)の読み込み。どのモデルも infer(mel, f0, uv) → 波形 の同じ口で呼ぶ。
//!
//! 読める形式(format を省くと path から判定する):
//!   diffsinger : vocoder.yaml + *.onnx のフォルダ(OpenUtau / DiffSinger のボコーダーパッケージ。pc-nsf-hifigan など)
//!   nnsvs      : vocoder_model.yaml + vocoder_model.onnx のフォルダ(nnsvs の packed model。.pth は
//!                export_nnsvs_onnx.py で ONNX にしておく)
//!   onnx       : ONNX ファイル単体(export.py の NHVSing ONNX など)。mel の仕様を config に書く
//! ONNX の入力は名前で見分ける: mel [B,T,C] + f0 [B,T](OpenUtau の契約)か、mel + f0 [B,1,T] + uv [B,1,T]
//! (export.py の NHVSing)。出力は先頭を波形として使う。

use crate::dsp::{MelSpec, MelStyle};
use ort::session::{Session, SessionInputValue};
use ort::value::{Tensor, ValueType};
use serde::Deserialize;
use serde_yaml::Value;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex};

pub trait Ctx<T> {
    fn ctx(self, what: &str) -> Result<T, String>;
}
impl<T, E: std::fmt::Display> Ctx<T> for Result<T, E> {
    fn ctx(self, what: &str) -> Result<T, String> {
        self.map_err(|e| format!("{what}: {e}"))
    }
}

// ── 設定ファイル(nhvsampler_config.yaml)─────────────────────────────────────────────
fn d_host() -> String { "127.0.0.1".into() }
fn d_port() -> u16 { 8573 }
fn d_device() -> String { "cpu".into() }
fn d_workers() -> usize { 2 }
fn d_one() -> usize { 1 }
fn d_true() -> bool { true }
fn d_out_sr() -> u32 { 44100 }
fn d_f0() -> String { "yin".into() }
fn d_f0_range() -> [f64; 2] { [50.0, 1100.0] }

#[derive(Debug, Deserialize)]
pub struct Config {
    #[serde(default = "d_host")]
    pub host: String,
    #[serde(default = "d_port")]
    pub port: u16,
    /// cpu / dml(DirectML で GPU。exe の隣に DirectML.dll が要る。使えなければ cpu に戻る)
    #[serde(default = "d_device")]
    pub device: String,
    /// dml で使う GPU の番号(複数の GPU があるとき)
    #[serde(default)]
    pub gpu_device_id: i32,
    /// dml のときの 1 モデルあたりのセッション数(同時に GPU で推論する数)
    #[serde(default = "d_one")]
    pub gpu_workers: usize,
    #[serde(default)]
    pub threads: usize,
    #[serde(default = "d_workers")]
    pub max_workers: usize,
    #[serde(default = "d_true")]
    pub preload: bool,
    #[serde(default)]
    pub max_loaded_models: usize,
    #[serde(default)]
    pub idle_exit_minutes: u64,
    #[serde(default = "d_true")]
    pub server_console: bool,
    #[serde(default = "d_out_sr")]
    pub output_sample_rate: u32,
    #[serde(default = "d_f0")]
    pub f0_extractor: String,
    #[serde(default = "d_f0_range")]
    pub f0_range: [f64; 2],
    #[serde(default)]
    pub cache_dir: Option<String>,
    #[serde(default)]
    pub default_flags: BTreeMap<String, f64>,
    #[serde(default)]
    pub default_model: Option<String>,
    /// resampler が出力 wav の隣に音高(<out>.nhvf0)を書き、nhvwavtool がそれを使う
    #[serde(default = "d_true")]
    pub write_f0_sidecar: bool,
    /// nhvwavtool が使うモデル(省略時は default_model)
    #[serde(default)]
    pub wavtool_model: Option<String>,
    /// バイパスモード: resampler は合成せず、並べ直した mel と音高を <wav>.nhvmel に書き、wav は無音にする。
    /// 合成は nhvwavtool の 1 回だけになる。nhvwavtool 専用(ほかの wavtool では無音になる)
    #[serde(default)]
    pub bypass_resampler: bool,
    /// nhvwavtool が重なったノートを混ぜる方法
    #[serde(default)]
    pub wavtool_blend: Blend,
    #[serde(default)]
    pub models: Vec<ModelEntry>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Blend {
    /// 2 つの音をパワーで足す(波形を重ねたときと同じ。重なりの間は 2 つ鳴る)
    #[default]
    Sum,
    /// スペクトルの形と音高を、エネルギーの比で前の音から次の音へ補間する(1 つの声が移っていく)
    Morph,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelEntry {
    pub name: String,
    #[serde(default)]
    pub format: Option<String>,
    pub path: String,
    #[serde(default)]
    pub mel: Option<MelCfg>,
    #[serde(default)]
    pub use_uv: Option<bool>,
    #[serde(default)]
    pub mel_scale: Option<f32>,
    /// このモデルだけ device を変える(cpu / dml)
    #[serde(default)]
    pub device: Option<String>,
}

/// config に直接書く mel の仕様(onnx 形式用)。
#[derive(Debug, Clone, Deserialize)]
pub struct MelCfg {
    #[serde(default)]
    pub style: Option<String>, // diffsinger / nnsvs
    pub sample_rate: u32,
    pub hop_size: usize,
    pub fft_size: usize,
    #[serde(default)]
    pub win_size: Option<usize>,
    pub num_mels: usize,
    pub fmin: f64,
    pub fmax: f64,
    #[serde(default)]
    pub log_base: Option<String>, // 'e' / '10'
    #[serde(default)]
    pub eps: Option<f64>,
    #[serde(default)]
    pub htk: Option<bool>,
}

impl Config {
    pub fn load(path: &Path) -> Result<Self, String> {
        let s = std::fs::read_to_string(path).ctx(&path.display().to_string())?;
        let c: Config = serde_yaml::from_str(&s).ctx(&path.display().to_string())?;
        if c.models.is_empty() {
            return Err(format!("{}: models が空です", path.display()));
        }
        Ok(c)
    }
}

// ── mel の仕様の読み取り ────────────────────────────────────────────────────────────
fn style_of(s: Option<&str>) -> Result<MelStyle, String> {
    match s.unwrap_or("diffsinger") {
        "diffsinger" => Ok(MelStyle::DiffSinger),
        "nnsvs" => Ok(MelStyle::Nnsvs),
        o => Err(format!("mel の style {o:?} は未対応です(diffsinger / nnsvs)")),
    }
}

fn is_log10(v: Option<&Value>, default10: bool) -> bool {
    match v {
        Some(Value::String(s)) => s == "10",
        Some(Value::Number(n)) => n.as_f64() == Some(10.0),
        _ => default10,
    }
}

fn num(v: &Value, key: &str) -> Option<f64> {
    match &v[key] {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.parse().ok(),
        _ => None,
    }
}

fn need(v: &Value, key: &str, file: &Path) -> Result<f64, String> {
    num(v, key).ok_or_else(|| format!("{}: {key} がありません", file.display()))
}

impl MelCfg {
    fn to_spec(&self) -> Result<MelSpec, String> {
        let style = style_of(self.style.as_deref())?;
        Ok(MelSpec {
            style,
            sample_rate: self.sample_rate,
            hop_size: self.hop_size,
            fft_size: self.fft_size,
            win_size: self.win_size.unwrap_or(self.fft_size),
            num_mels: self.num_mels,
            fmin: self.fmin,
            fmax: self.fmax,
            log10: match self.log_base.as_deref() { Some(b) => b == "10", None => style == MelStyle::Nnsvs },
            eps: self.eps.unwrap_or(if style == MelStyle::Nnsvs { 1e-10 } else { 1e-5 }),
            htk: self.htk.unwrap_or(false),
        })
    }
}

fn read_yaml(p: &Path) -> Result<Value, String> {
    let s = std::fs::read_to_string(p).ctx(&p.display().to_string())?;
    serde_yaml::from_str(&s).ctx(&p.display().to_string())
}

/// OpenUtau のボコーダーパッケージ。mel_base の既定は OpenUtau と同じ '10'。
/// NHVSampler 独自の拡張として mel_style: nnsvs / mel_eps も読む。
fn diffsinger_spec(dir: &Path) -> Result<(MelSpec, PathBuf), String> {
    let f = dir.join("vocoder.yaml");
    let v = read_yaml(&f)?;
    let style = style_of(v["mel_style"].as_str())?;
    let fft = num(&v, "fft_size").unwrap_or(2048.0) as usize;
    let spec = MelSpec {
        style,
        sample_rate: need(&v, "sample_rate", &f)? as u32,
        hop_size: need(&v, "hop_size", &f)? as usize,
        fft_size: fft,
        win_size: num(&v, "win_size").map(|x| x as usize).unwrap_or(fft),
        num_mels: num(&v, "num_mel_bins").unwrap_or(128.0) as usize,
        fmin: num(&v, "mel_fmin").unwrap_or(40.0),
        fmax: num(&v, "mel_fmax").unwrap_or(16000.0),
        log10: is_log10(v.get("mel_base"), true),
        eps: num(&v, "mel_eps").unwrap_or(1e-5),
        htk: v["mel_scale"].as_str() == Some("htk"),
    };
    let model = v["model"].as_str().ok_or_else(|| format!("{}: model がありません", f.display()))?;
    Ok((spec, dir.join(model)))
}

/// nnsvs の packed model。mel は data.mel の仕様(log_base 10 / center=True)。
fn nnsvs_spec(dir: &Path) -> Result<(MelSpec, PathBuf), String> {
    let f = dir.join("vocoder_model.yaml");
    let v = read_yaml(&f)?;
    let m = &v["data"]["mel"];
    if m.is_null() {
        return Err(format!("{}: data.mel がありません(mel を入力にするボコーダーだけ使えます)", f.display()));
    }
    let fft = need(m, "fft_size", &f)? as usize;
    let spec = MelSpec {
        style: MelStyle::Nnsvs,
        sample_rate: need(&v["data"], "sample_rate", &f)? as u32,
        hop_size: need(m, "hop_size", &f)? as usize,
        fft_size: fft,
        win_size: num(m, "win_length").map(|x| x as usize).unwrap_or(fft),
        num_mels: need(m, "num_mels", &f)? as usize,
        fmin: need(m, "fmin", &f)?,
        fmax: need(m, "fmax", &f)?,
        log10: is_log10(m.get("log_base"), true),
        eps: num(m, "eps").unwrap_or(1e-10),
        htk: false,
    };
    let onnx = dir.join("vocoder_model.onnx");
    if !onnx.exists() {
        return Err(format!("{}: vocoder_model.onnx がありません。export_nnsvs_onnx.py で vocoder_model.pth から作ってください",
                           dir.display()));
    }
    Ok((spec, onnx))
}

// ── ボコーダー ─────────────────────────────────────────────────────────────────────
pub struct Vocoder {
    pub name: String,
    pub format: String,
    pub spec: MelSpec,
    pub use_uv: bool,
    /// 推論セッションのプール。1 つのセッションは同時に 1 推論しかできないので、並列に来たノートには
    /// 別のセッションを使う(最大 pool 個。必要になったときに作る)。
    idle: Mutex<Vec<Session>>,
    created: Mutex<usize>,
    freed: Condvar,
    pool: usize,
    onnx: PathBuf,
    threads: usize,
    /// Some(GPU 番号) なら DirectML。読み込みで DirectML が使えなかったら None(cpu)に戻す
    dml: Option<i32>,
    f0_3d: bool,
    has_uv: bool,
    mel_scale: f32,
    /// 倍音成分・雑音成分の出力の位置(NHVSing の ONNX は waveform / harmonic / noise を出す)
    components: Option<(usize, usize)>,
}

/// 合成結果。components は倍音成分と雑音成分(clamp 前。足すと波形になる)。
pub struct Synth {
    pub wav: Vec<f32>,
    pub components: Option<(Vec<f32>, Vec<f32>)>,
}

fn rank(t: &ValueType) -> usize {
    match t {
        ValueType::Tensor { shape, .. } => shape.len(),
        _ => 0,
    }
}

impl Vocoder {
    /// pool: 同時に推論できる数(セッション数)。threads: 1 セッションの推論スレッド数(0 = 自動。pool が 2 以上なら
    /// コア数を pool で割る)。
    /// dml: Some(GPU 番号) なら DirectML で動かす(使えなければ警告を出して cpu)。
    pub fn load(e: &ModelEntry, base: &Path, threads: usize, pool: usize, dml: Option<i32>) -> Result<Self, String> {
        let mut path = base.join(&e.path);
        if !path.exists() {
            return Err(format!("{}: {} がありません", e.name, path.display()));
        }
        let is_onnx = path.is_file() && path.extension().is_some_and(|x| x.eq_ignore_ascii_case("onnx"));
        // パッケージの中の .onnx を直接指されたら、mel の指定がない限りパッケージのフォルダとして読む
        let mut model_file = None;
        if is_onnx && e.mel.is_none() {
            if let Some(dir) = path.parent().filter(|d| d.join("vocoder.yaml").exists() || d.join("vocoder_model.yaml").exists()) {
                model_file = Some(path.clone());
                path = dir.to_path_buf();
            }
        }
        let fmt = match e.format.as_deref() {
            Some(f) => f.to_string(),
            None if path.join("vocoder.yaml").exists() => "diffsinger".into(),
            None if path.join("vocoder_model.yaml").exists() => "nnsvs".into(),
            None if is_onnx => "onnx".into(),
            None => return Err(format!("{}: 形式が分かりません(format を指定してください)", e.name)),
        };
        let (spec, onnx) = match fmt.as_str() {
            "diffsinger" => diffsinger_spec(&path)?,
            "nnsvs" => nnsvs_spec(&path)?,
            "onnx" => {
                let m = e.mel.as_ref().ok_or_else(|| format!(
                    "{}: この ONNX の mel の仕様が分かりません。vocoder.yaml のあるフォルダを path に書くか、mel に仕様を書いてください",
                    e.name))?;
                (m.to_spec()?, path.clone())
            }
            o => return Err(format!("{}: 未対応の形式 {o}(対応: diffsinger / nnsvs / onnx)", e.name)),
        };
        let onnx = model_file.unwrap_or(onnx);
        let pool = pool.max(1);
        let threads = if threads == 0 && pool > 1 && dml.is_none() {
            let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
            (cores / pool).max(1)
        } else {
            threads
        };
        let (session, dml) = match dml {
            Some(id) => match build_session(&onnx, threads, Some(id)) {
                Ok(s) => (s, Some(id)),
                Err(err) => {
                    eprintln!("[nhvsampler] {}: DirectML を使えないので cpu で動かします({err})", e.name);
                    (build_session(&onnx, threads, None)?, None)
                }
            },
            None => (build_session(&onnx, threads, None)?, None),
        };
        let find = |n: &str| session.inputs().iter().find(|o| o.name() == n);
        let (Some(_), Some(f0)) = (find("mel"), find("f0")) else {
            let names: Vec<_> = session.inputs().iter().map(|o| o.name().to_string()).collect();
            return Err(format!("{}: 入力に mel / f0 がありません({names:?})", onnx.display()));
        };
        let f0_3d = rank(f0.dtype()) == 3;
        let has_uv = find("uv").is_some();
        let out_idx = |n: &str| session.outputs().iter().position(|o| o.name() == n);
        let components = out_idx("harmonic").zip(out_idx("noise"));
        Ok(Self {
            name: e.name.clone(),
            format: fmt,
            spec,
            use_uv: has_uv && e.use_uv.unwrap_or(true),
            idle: Mutex::new(vec![session]),
            created: Mutex::new(1),
            freed: Condvar::new(),
            pool,
            onnx,
            threads,
            dml,
            f0_3d,
            has_uv,
            mel_scale: e.mel_scale.unwrap_or(1.0),
            components,
        })
    }

    pub fn has_components(&self) -> bool {
        self.components.is_some()
    }

    pub fn is_dml(&self) -> bool {
        self.dml.is_some()
    }

    /// 短いダミー入力で 1 回推論してみる。DirectML は読み込めても、対応しない演算があると推論で初めて失敗する
    /// (NHVSing の ONNX など)ので、読み込み直後に確かめる。
    pub fn probe(&self) -> Result<(), String> {
        let t = 64;
        let mel = vec![if self.spec.log10 { -2.0f32 } else { -4.0 }; t * self.spec.num_mels];
        let f0 = vec![220.0f32; t];
        let uv = vec![0.0f32; t];
        let out = self.infer(&mel, &f0, Some(&uv), false)?;
        if out.wav.is_empty() || !out.wav.iter().all(|v| v.is_finite()) {
            return Err("出力が空か、有限でない値を含みます".into());
        }
        Ok(())
    }

    /// mel: [T][C] を平らにしたもの / f0: [T] 連続 F0[Hz] / uv: [T] 1=無声 → 波形。
    /// want_components なら倍音成分・雑音成分も返す(出せるモデルのときだけ)。
    pub fn infer(&self, mel: &[f32], f0: &[f32], uv: Option<&[f32]>, want_components: bool) -> Result<Synth, String> {
        let t = f0.len();
        let c = self.spec.num_mels;
        let mel: Vec<f32> = mel.iter().map(|v| v * self.mel_scale).collect();
        let mut inputs: Vec<(Cow<str>, SessionInputValue)> = vec![
            ("mel".into(), Tensor::from_array(([1usize, t, c], mel)).ctx("mel")?.into()),
            if self.f0_3d {
                ("f0".into(), Tensor::from_array(([1usize, 1, t], f0.to_vec())).ctx("f0")?.into())
            } else {
                ("f0".into(), Tensor::from_array(([1usize, t], f0.to_vec())).ctx("f0")?.into())
            },
        ];
        if self.has_uv {
            let u = match (self.use_uv, uv) {
                (true, Some(u)) => u.to_vec(),
                _ => vec![0.0f32; t], // すべて有声 = 無声ゲートなし
            };
            inputs.push(("uv".into(), Tensor::from_array(([1usize, 1, t], u)).ctx("uv")?.into()));
        }
        let mut s = self.acquire()?;
        let result = (|| {
            let out = s.run(inputs).ctx(&format!("{}: 推論", self.name))?;
            let get = |i: usize| out[i].try_extract_tensor::<f32>().map(|(_, v)| v.to_vec()).ctx("出力");
            let components = match self.components {
                Some((h, n)) if want_components => Some((get(h)?, get(n)?)),
                _ => None,
            };
            Ok(Synth { wav: get(0)?, components })
        })();
        self.release(s);
        result
    }

    /// 空いているセッションを取る。なければ pool まで新しく作り、それも超えたら空くのを待つ。
    fn acquire(&self) -> Result<Session, String> {
        let mut idle = self.idle.lock().unwrap();
        loop {
            if let Some(s) = idle.pop() {
                return Ok(s);
            }
            {
                let mut created = self.created.lock().unwrap();
                if *created < self.pool {
                    *created += 1;
                    drop(created);
                    drop(idle);
                    return build_session(&self.onnx, self.threads, self.dml).inspect_err(|_| {
                        *self.created.lock().unwrap() -= 1;
                    });
                }
            }
            idle = self.freed.wait(idle).unwrap();
        }
    }

    fn release(&self, s: Session) {
        self.idle.lock().unwrap().push(s);
        self.freed.notify_one();
    }

    /// 実際に使っている計算資源(ログ用)
    pub fn device(&self) -> String {
        match self.dml {
            Some(id) => format!("dml:{id}"),
            None => "cpu".into(),
        }
    }
}

fn build_session(onnx: &Path, threads: usize, dml: Option<i32>) -> Result<Session, String> {
    let mut b = Session::builder().ctx("onnxruntime")?;
    if threads > 0 {
        b = b.with_intra_threads(threads).ctx("onnxruntime")?;
    }
    #[cfg(not(windows))]
    if dml.is_some() {
        return Err("DirectML は Windows でしか使えません".into());
    }
    #[cfg(windows)]
    if let Some(id) = dml {
        // DirectML はメモリパターンと並列実行に対応しない(ONNX Runtime の要件)。
        // 登録に失敗したら黙って cpu にせず、エラーにして呼び出し側で cpu に切り替える
        b = b.with_memory_pattern(false).ctx("onnxruntime")?
            .with_parallel_execution(false).ctx("onnxruntime")?
            .with_execution_providers([ort::ep::DirectML::default().with_device_id(id).build().error_on_failure()])
            .ctx("DirectML")?;
    }
    b.commit_from_file(onnx).ctx(&onnx.display().to_string())
}
