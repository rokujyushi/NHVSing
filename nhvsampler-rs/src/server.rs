//! 常駐サーバーと、2 つの exe が使うクライアント側の処理。
//!
//! 1 接続 1 リクエスト。どちらも 1 行の JSON:
//!   {"cmd":"resample","args":[...]} / {"cmd":"wavtool","args":[...]} / {"cmd":"models"} /
//!   {"cmd":"use","model":"..."} / {"cmd":"ping"} / {"cmd":"stop"}
//!   → {"ok":true,...} / {"ok":false,"error":"..."}

use crate::engine::Engine;
use crate::utau::ResampleArgs;
use crate::vocoder::Config;
use crate::wavtool::WavtoolArgs;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

pub const CONFIG_NAME: &str = "nhvsampler_config.yaml";
pub const SERVER_EXE: &str = if cfg!(windows) { "nhvsampler.exe" } else { "nhvsampler" };

/// `--config <path>` を取り除いて設定ファイルのパスを返す。既定は環境変数 NHVSAMPLER_CONFIG、exe の隣、
/// OpenUtau の配置(Wavtools\nhvwavtool.exe から見た ..\Resamplers\nhvsampler\)の順。
pub fn take_config_arg(args: &mut Vec<String>) -> PathBuf {
    let mut config = std::env::var_os("NHVSAMPLER_CONFIG").map(PathBuf::from).unwrap_or_else(|| {
        let here = exe_dir().join(CONFIG_NAME);
        let openutau = exe_dir().join("..").join("Resamplers").join("nhvsampler").join(CONFIG_NAME);
        if !here.exists() && openutau.exists() { openutau } else { here }
    });
    if let Some(i) = args.iter().position(|a| a == "--config") {
        if i + 1 < args.len() {
            config = PathBuf::from(&args[i + 1]);
            args.drain(i..i + 2);
        }
    }
    std::fs::canonicalize(&config).map(strip_verbatim).unwrap_or(config)
}

pub fn exe_dir() -> PathBuf {
    let exe = std::env::current_exe().unwrap_or_default();
    exe.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."))
}

/// canonicalize が付ける `\\?\C:\...` の接頭辞を外す(表示とパスの結合を普通の形にする)。UNC はそのまま。
pub fn strip_verbatim(p: PathBuf) -> PathBuf {
    match p.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
        Some(rest) if !rest.starts_with("UNC\\") => PathBuf::from(rest),
        _ => p,
    }
}

/// UTAU は作業フォルダからの相対パスを渡すことがある。サーバーは作業フォルダが違うので、送る前に絶対パスにする。
pub fn absolute(p: &str) -> String {
    if p.is_empty() {
        return String::new();
    }
    std::path::absolute(p).map(|a| a.to_string_lossy().into_owned()).unwrap_or_else(|_| p.to_string())
}

// ── サーバー ───────────────────────────────────────────────────────────────────────
struct Semaphore(Mutex<usize>, Condvar);

impl Semaphore {
    fn acquire(&self) {
        let mut n = self.0.lock().unwrap();
        while *n == 0 {
            n = self.1.wait(n).unwrap();
        }
        *n -= 1;
    }
    fn release(&self) {
        *self.0.lock().unwrap() += 1;
        self.1.notify_one();
    }
}

pub fn serve(config: &Path, attach_console: bool) -> Result<(), String> {
    #[cfg(windows)]
    if attach_console {
        win::attach_console_output();
    }
    #[cfg(not(windows))]
    let _ = attach_console;
    let engine = Arc::new(Engine::new(config)?);
    // 先にポートを取る: クライアントが同時に何個もサーバーを起動しても、2 個目以降はここで失敗して
    // モデルを読まずに終わる
    let addr = format!("{}:{}", engine.cfg.host, engine.cfg.port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("{addr}: {e}"))?;
    if engine.cfg.preload {
        if let Err(e) = engine.get_model(&engine.default_model()) {
            eprintln!("[nhvsampler] {e}");
        }
    }
    let names: Vec<_> = engine.cfg.models.iter().map(|m| m.name.as_str()).collect();
    println!("[nhvsampler] listening on {addr}  config: {}  models: {}  default: {}", config.display(), names.join(", "),
             engine.default_model());

    let sem = Arc::new(Semaphore(Mutex::new(engine.cfg.max_workers.max(1)), Condvar::new()));
    let t0 = Instant::now();
    let last = Arc::new(AtomicU64::new(0)); // 最後にリクエストが終わった時刻(t0 からの秒)
    let active = Arc::new(AtomicUsize::new(0));
    if engine.cfg.idle_exit_minutes > 0 {
        let (last, active, limit) = (last.clone(), active.clone(), engine.cfg.idle_exit_minutes * 60);
        std::thread::spawn(move || loop {
            std::thread::sleep(Duration::from_secs(10));
            if active.load(Ordering::SeqCst) == 0 && t0.elapsed().as_secs() - last.load(Ordering::SeqCst) > limit {
                println!("[nhvsampler] {} 分使われなかったので終了します", limit / 60);
                std::process::exit(0);
            }
        });
    }
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let (engine, sem, last, active) = (engine.clone(), sem.clone(), last.clone(), active.clone());
        active.fetch_add(1, Ordering::SeqCst);
        std::thread::spawn(move || {
            handle(stream, &engine, &sem);
            last.store(t0.elapsed().as_secs(), Ordering::SeqCst);
            active.fetch_sub(1, Ordering::SeqCst);
        });
    }
    Ok(())
}

fn handle(stream: TcpStream, engine: &Engine, sem: &Semaphore) {
    let mut line = String::new();
    if BufReader::new(&stream).read_line(&mut line).is_err() {
        return;
    }
    let res = dispatch(&line, engine, sem);
    let body = match &res {
        Ok(v) => v.clone(),
        Err(e) => {
            eprintln!("[nhvsampler] error: {e}");
            json!({"ok": false, "error": e})
        }
    };
    let mut w = &stream;
    let _ = writeln!(w, "{body}");
    let _ = w.flush();
    if res.as_ref().is_ok_and(|v| v.get("stopping").is_some()) {
        std::process::exit(0);
    }
}

fn base(p: &str) -> String {
    Path::new(p).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

/// パニックしてもサーバーごと落とさない。
fn guarded<T>(f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|_| Err("合成中にパニックしました".into()))
}

fn dispatch(line: &str, engine: &Engine, sem: &Semaphore) -> Result<Value, String> {
    let req: Value = serde_json::from_str(line).map_err(|e| format!("リクエストを読めません: {e}"))?;
    let argv = || -> Result<Vec<String>, String> {
        Ok(req["args"].as_array().ok_or("args がありません")?.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect())
    };
    match req["cmd"].as_str().unwrap_or("") {
        "ping" => Ok(json!({"ok": true})),
        "resample" => {
            let a = ResampleArgs::from_argv(&argv()?)?;
            // 順番を待つ前に原音を読む(OpenUtau は原音の一時コピーを、別のノートが終わると消すことがある)
            let src = std::fs::read(&a.in_file).map_err(|e| format!("{}: {e}", a.in_file))?;
            sem.acquire();
            let t = Instant::now();
            let r = guarded(|| engine.resample_with(&a, &src));
            sem.release();
            let name = r?;
            println!("[nhvsampler] {name}: {} -> {} ({:.0} ms)", base(&a.in_file), base(&a.out_file),
                     t.elapsed().as_secs_f64() * 1000.0);
            Ok(json!({"ok": true, "model": name}))
        }
        "wavtool" => {
            let a = WavtoolArgs::from_argv(&argv()?)?;
            sem.acquire();
            let t = Instant::now();
            let r = guarded(|| engine.wavtool(&a));
            sem.release();
            let msg = r?;
            println!("[nhvwavtool] {} + {} ({msg}, {:.0} ms)", base(&a.out_file), base(&a.in_file),
                     t.elapsed().as_secs_f64() * 1000.0);
            Ok(json!({"ok": true}))
        }
        "models" => {
            let list: Vec<Value> = engine.list_models().into_iter()
                .map(|(i, n, loaded, def)| json!({"index": i, "name": n, "loaded": loaded, "default": def}))
                .collect();
            Ok(json!({"ok": true, "models": list}))
        }
        "use" => {
            let name = req["model"].as_str().ok_or("model がありません")?;
            engine.get_model(name)?; // 読めることを確かめてから切り替える
            engine.set_default(name)?;
            println!("[nhvsampler] default model -> {name}");
            Ok(json!({"ok": true, "default": name}))
        }
        "stop" => Ok(json!({"ok": true, "stopping": true})),
        c => Err(format!("不明なコマンド: {c:?}")),
    }
}

// ── クライアント ───────────────────────────────────────────────────────────────────
fn request(addr: &str, req: &Value, timeout: Duration) -> std::io::Result<Value> {
    let sa = addr.to_socket_addrs()?.next().ok_or_else(|| std::io::Error::other("アドレスを解決できません"))?;
    let stream = TcpStream::connect_timeout(&sa, Duration::from_secs(2))?;
    stream.set_read_timeout(Some(timeout))?;
    let mut w = &stream;
    writeln!(w, "{req}")?;
    w.flush()?;
    let mut line = String::new();
    BufReader::new(&stream).read_line(&mut line)?;
    serde_json::from_str(&line).map_err(std::io::Error::other)
}

fn ping(addr: &str) -> bool {
    request(addr, &json!({"cmd": "ping"}), Duration::from_secs(2)).is_ok_and(|v| v["ok"] == true)
}

/// サーバーにつながらなければ、nhvsampler.exe(設定ファイルと同じフォルダ、なければこの exe と同じフォルダ)を
/// --server で起動して待つ。
fn ensure_server(config: &Path, cfg: &Config, addr: &str) -> Result<(), String> {
    if ping(addr) {
        return Ok(());
    }
    let beside_config = config.parent().map(|d| d.join(SERVER_EXE));
    let exe = match beside_config {
        Some(p) if p.exists() => p,
        _ => exe_dir().join(SERVER_EXE),
    };
    if !exe.exists() {
        return Err(format!("{} がありません(サーバーを起動できません)", exe.display()));
    }
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("--server").arg("--attach-console").arg("--config").arg(config)
        .stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // 呼び出し元(UTAU)のパイプをサーバーに持たせない。持たせると呼び出し元が出力の終わりを待ち続ける
        win::no_inherit_std();
        const CREATE_NEW_CONSOLE: u32 = 0x10;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(if cfg.server_console { CREATE_NEW_CONSOLE } else { CREATE_NO_WINDOW });
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let _ = cfg.server_console; // ログのウィンドウは Windows だけ
        cmd.process_group(0);
    }
    cmd.spawn().map_err(|e| format!("サーバーを起動できません: {e}"))?;
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(180) {
        if ping(addr) {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(300));
    }
    Err(format!("サーバー({addr})に接続できません"))
}

/// サーバーへ 1 リクエスト送る。start ならサーバーがなければ起動する。
pub fn call(config: &Path, req: Value, start: bool) -> Result<Value, String> {
    let cfg = Config::load(config)?;
    let addr = format!("{}:{}", cfg.host, cfg.port);
    if start {
        ensure_server(config, &cfg, &addr)?;
    }
    let v = request(&addr, &req, Duration::from_secs(600)).map_err(|e| format!("{addr}: {e}"))?;
    if v["ok"] == true {
        Ok(v)
    } else {
        Err(v["error"].as_str().unwrap_or("不明なエラー").to_string())
    }
}

#[cfg(windows)]
mod win {
    use std::ffi::c_void;
    type Handle = *mut c_void;
    extern "system" {
        fn GetStdHandle(n: u32) -> Handle;
        fn SetStdHandle(n: u32, h: Handle) -> i32;
        fn SetHandleInformation(h: Handle, mask: u32, flags: u32) -> i32;
        fn CreateFileW(name: *const u16, access: u32, share: u32, sa: *mut c_void, disp: u32, flags: u32, tmpl: Handle) -> Handle;
    }
    const STD_INPUT: u32 = -10i32 as u32;
    const STD_OUTPUT: u32 = -11i32 as u32;
    const STD_ERROR: u32 = -12i32 as u32;

    fn valid(h: Handle) -> bool {
        !h.is_null() && h as isize != -1
    }

    /// 自分の標準入出力を子プロセスへ継承させない。
    pub fn no_inherit_std() {
        for n in [STD_INPUT, STD_OUTPUT, STD_ERROR] {
            unsafe {
                let h = GetStdHandle(n);
                if valid(h) {
                    SetHandleInformation(h, 1 /* HANDLE_FLAG_INHERIT */, 0);
                }
            }
        }
    }

    /// サーバーは標準出力を NUL にして起動されるので、自分のコンソールがあればそこへ出し直す。
    pub fn attach_console_output() {
        let name: Vec<u16> = "CONOUT$\0".encode_utf16().collect();
        unsafe {
            let h = CreateFileW(name.as_ptr(), 0xC000_0000 /* GENERIC_READ|WRITE */, 3, std::ptr::null_mut(),
                                3 /* OPEN_EXISTING */, 0, std::ptr::null_mut());
            if valid(h) {
                SetStdHandle(STD_OUTPUT, h);
                SetStdHandle(STD_ERROR, h);
            }
        }
    }
}
