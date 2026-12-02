//! nhvsampler.exe — UTAU / OpenUtau の resampler。常駐サーバーも兼ねる。
//!
//! resampler として呼ばれると、常駐サーバーへ引数を送るだけで終わる(サーバーがなければ自分自身を
//! サーバーとして起動する)。サーバーはモデルを読み込んだまま待つので、ノートごとにモデルを読み直さない。

use nhvsampler::engine::Engine;
use nhvsampler::server::{self, absolute};
use nhvsampler::utau::ResampleArgs;
use serde_json::json;

const HELP: &str = "\
NHVSampler — ニューラルボコーダーで動く UTAU 向け resampler

  nhvsampler <in> <out> <音名> <velocity> <flags> <offset> <length> <consonant> <cutoff> <volume> <modulation> <!tempo> <pitchbend>
        UTAU / OpenUtau から呼ばれる形。常駐サーバーへ送る(なければ起動する)
  nhvsampler models           モデルの一覧(* が既定)
  nhvsampler use <name>       サーバーの既定モデルを切り替える
  nhvsampler stop             サーバーを止める
  nhvsampler run <in> <out> ...   サーバーを使わずに 1 回だけ合成する(確認用)
  nhvsampler --server         サーバーとして動く(普通はクライアントが自動で起動する)

  --config <path>  設定ファイル(既定: exe の隣の nhvsampler_config.yaml、または環境変数 NHVSAMPLER_CONFIG)

フラグ:
  g   フォルマントシフト(100 で 1 半音、正で低く太い声)     t   音高の微調整(cent)
  P   ピーク正規化の強さ 0–100                                 G   キャッシュを作り直す
  He  伸ばしきれない分をループ(往復)で埋める(既定は伸縮)  Hm  モデル番号(config の models の順、0 始まり)

声の加工:
  Hn  息の量 0–500(既定 100)        ┐ 倍音と雑音を別に出すモデル(NHVSing)だけ
  Hh  声の芯 0–200(既定 100、0 でささやき声)┘
  Hs  テンション -100–100(正で張った明るい声、負で柔らかい声)
  Hr  がなり 0–100(音高と音量の細かい揺らぎ)    Hu  うなり 0–100(半分の音高の成分を足す)
  Ha  ピッチベンドで上がった分だけ音量を上げる 0–100(100 で 2 dB/半音)
  Hl  ローカット[Hz]                            Hc  ハイカット[Hz]
";

fn main() {
    let mut args: Vec<String> = std::env::args_os().skip(1).map(|s| s.to_string_lossy().into_owned()).collect();
    let config = server::take_config_arg(&mut args);
    // クライアントが自動で起動したサーバーだけ、自分の(新しい)コンソールへ出力を出し直す
    let attach = args.iter().position(|a| a == "--attach-console").map(|i| args.remove(i)).is_some();
    let r = match args.first().map(String::as_str) {
        None | Some("-h") | Some("--help") => {
            print!("{HELP}");
            Ok(())
        }
        Some("--server") => server::serve(&config, attach),
        Some("run") => Engine::new(&config)
            .and_then(|e| e.resample(&ResampleArgs::from_argv(&args[1..])?))
            .map(|name| println!("{name}: ok")),
        Some("models") => server::call(&config, json!({"cmd": "models"}), true).map(|v| {
            for m in v["models"].as_array().into_iter().flatten() {
                println!("{:2} {} {}{}", m["index"], if m["default"] == true { "*" } else { " " },
                         m["name"].as_str().unwrap_or(""), if m["loaded"] == true { "  (loaded)" } else { "" });
            }
        }),
        Some("use") => match args.get(1) {
            Some(name) => server::call(&config, json!({"cmd": "use", "model": name}), true).map(|_| println!("default: {name}")),
            None => Err("use <name> の name がありません".into()),
        },
        Some("stop") => server::call(&config, json!({"cmd": "stop"}), false).map(|_| println!("stopped")),
        Some(_) if args.len() >= 2 => {
            args[0] = absolute(&args[0]);
            args[1] = absolute(&args[1]);
            server::call(&config, json!({"cmd": "resample", "args": args}), true).map(|_| ())
        }
        Some(_) => {
            print!("{HELP}");
            Err("引数が足りません".into())
        }
    };
    if let Err(e) = r {
        eprintln!("nhvsampler: {e}");
        std::process::exit(1);
    }
}
