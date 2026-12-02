//! nhvwavtool.exe — UTAU の wavtool。引数を常駐サーバー(同じフォルダの nhvsampler.exe)へ送るだけ。
//! サーバーがなければ起動する。つなぐ処理は wavtool.rs(ノートの波形を mel に戻してつなぎ、合成し直す)。

use nhvsampler::server::{self, absolute};
use serde_json::json;

const HELP: &str = "\
NHVWavtool — ノートの波形を mel に戻してつなぎ、ボコーダーで合成し直す UTAU 向け wavtool

  nhvwavtool <out> <in> <offset> <length> <p1> <p2> <p3> <v1> <v2> <v3> <v4> [<ovr> <p4> <p5> <v5>]
        UTAU から呼ばれる形。同じフォルダの nhvsampler.exe のサーバーへ送る(なければ起動する)

  --config <path>  設定ファイル(既定: exe の隣の nhvsampler_config.yaml、または環境変数 NHVSAMPLER_CONFIG)
  使うモデルは設定ファイルの wavtool_model(省略時は default_model)。
";

fn main() {
    let mut args: Vec<String> = std::env::args_os().skip(1).map(|s| s.to_string_lossy().into_owned()).collect();
    let config = server::take_config_arg(&mut args);
    if args.len() < 4 {
        print!("{HELP}");
        if !args.is_empty() {
            eprintln!("nhvwavtool: 引数が足りません");
            std::process::exit(1);
        }
        return;
    }
    args[0] = absolute(&args[0]);
    args[1] = absolute(&args[1]);
    if let Err(e) = server::call(&config, json!({"cmd": "wavtool", "args": args}), true) {
        eprintln!("nhvwavtool: {e}");
        std::process::exit(1);
    }
}
