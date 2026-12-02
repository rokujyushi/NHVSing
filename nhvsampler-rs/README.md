# NHVSampler

ニューラルボコーダーで動く UTAU / OpenUtau 向けの resampler です。hifisampler と同じ考え方で、原音から mel を取り、UTAU の指定どおりに時間伸縮と音高付けをして、ボコーダーで wav を作り直します。

- **exe 1 つで動きます。** Python は要りません。ONNX Runtime は exe に静的リンクしてあります。配布物は `nhvsampler.exe` と `nhvsampler_config.yaml` の 2 つだけです。
- **モデルを読み込んだまま待ちます。** 最初の呼び出しで exe が自分自身を常駐サーバーとして起動します。2 ノート目以降は引数をサーバーへ渡すだけなので、ノートごとにモデルを読み直しません。
- **モデルを切り替えられます。** 設定ファイルに複数のボコーダーを並べておき、ノートごと（フラグ `Hm`）、音源ごと（`nhvsampler.yaml`）、全体（`nhvsampler use`）の単位で選べます。
- **DiffSinger と nnsvs の両方の形式に対応しています。** mel の計算は学習時の前処理（librosa）と一致します（最大誤差 1e-6）。

## ビルド

```
cd nhvsampler-rs
cargo build --release
```

`target/release/` に `nhvsampler.exe`（resampler と常駐サーバー）と `nhvwavtool.exe`（wavtool）ができます。初回のビルドでは ONNX Runtime の静的ライブラリをダウンロードします。

### macOS / Linux

同じ手順でビルドできます（実行ファイル名は `nhvsampler` / `nhvwavtool`）。GitHub Actions（`.github/workflows/nhvsampler.yml`）で Windows x64 / Linux x64 / macOS arm64 の 3 つをまとめて作れます。

- GPU（DirectML）は Windows だけです。ほかの OS で `device: dml` にしても CPU で動きます。
- 実行権限（`chmod +x`）が要ります。macOS では署名していないので、初回は「システム設定 → プライバシーとセキュリティ」で許可するか、`xattr -d com.apple.quarantine nhvsampler nhvwavtool` を実行してください。
- 常駐サーバーのログ用のウィンドウは出ません（`server_console` は Windows だけ）。ログを見たいときは、先に端末で `./nhvsampler --server` を起動しておいてください。
- Linux ではパスの大文字小文字が区別されます。設定ファイルのモデルのパスを正確に書いてください。
- macOS / Linux の OpenUtau から wavtool（nhvwavtool）を呼べるかは OpenUtau 側の対応によります。resampler としては使えます。

## 使い方

1. `nhvsampler.exe` と `nhvsampler_config.yaml` を同じフォルダに置きます。OpenUtau なら `Resamplers` フォルダに置きます。
2. `nhvsampler_config.yaml` の `models` に、使うボコーダーを書きます（相対パスはこのファイルの場所から）。
3. UTAU / OpenUtau で resampler に `nhvsampler.exe` を指定します。

最初のノートでサーバーのウィンドウが開きます（`server_console: false` にすると開きません）。ログはこのウィンドウに出ます。閉じればサーバーは止まります。

コマンドラインからの操作:

```
nhvsampler models          モデルの一覧(* が既定、loaded は読み込み済み)
nhvsampler use nnsvs48k    既定のモデルを切り替える
nhvsampler stop            サーバーを止める
nhvsampler run <in> <out> <音名> ...   サーバーを使わずに 1 回だけ合成する(確認用)
```

## ボコーダーの入手

ボコーダーのモデルは NHVSampler に含まれません。各配布元からダウンロードして、`nhvsampler_config.yaml` の `models` にパスを書いてください。利用条件は各配布元に従います。

| モデル | 入手先 | 置くもの |
|---|---|---|
| NHVSing V3.2 / V3.2X | [wavtechyukky/NHVSing の exported_models/v3_2](https://github.com/wavtechyukky/NHVSing/tree/main/exported_models/v3_2) | `nhv_v3_2.onnx`（hop 256）/ `nhv_v3_2x.onnx`（hop 512）。設定例は同梱の `nhvsampler_config.yaml` |
| pc-nsf-hifigan | [openvpi/vocoders の Releases](https://github.com/openvpi/vocoders/releases/tag/pc-nsf-hifigan-44.1k-hop512-128bin-2025.02) | `.zip` を展開したフォルダ（`vocoder.yaml` と `.onnx`）。OpenUtau 用の `.oudep` を入れてあれば `OpenUtau\Dependencies\` の下にある同じフォルダを指定できる |
| nnsvs 用 NHVSing（48 kHz） | 未公開 | `export_nnsvs.py` と `export_nnsvs_onnx.py` で作ったフォルダ（`vocoder_model.yaml` と `vocoder_model.onnx`） |

## wavtool（nhvwavtool.exe）

UTAU の wavtool（ノートの wav を 1 本につなぐツール）です。本家 UTAU のほか、OpenUtau でも `Wavtools` フォルダに置いてトラックの wavtool に選べば使えます。

普通の wavtool は波形をそのまま足し合わせますが、nhvwavtool は各ノートの波形を mel に変換し直し、mel の上でつないでから、ボコーダーで合成し直します。

- **使える組み合わせ**：入力は普通の wav なので、どの resampler の出力でもつなげます。
- **音高**：NHVSampler の resampler と組み合わせると、resampler が出力の隣に書く音高（`<wav>.nhvf0`）を使うので、音高が正確です。ほかの resampler の出力なら、波形から YIN で推定します。
- **重なり**：前のノートと重なる部分の混ぜ方を、設定ファイルの `wavtool_blend` で選べます。
  - `sum`（既定）：2 つの音の mel をパワーで足します。波形を重ねるのに近い音です。音高は、エネルギーの大きい方を採ります。
  - `morph`：各フレームのスペクトルの形と音高を、エネルギーの比で前の音から次の音へ補間します。重なりの間も 1 つの声のまま移っていくので、つなぎ目がより目立たなくなります。そのかわり、子音どうしが重なるつなぎでは子音が少しぼやけることがあります。
  - どちらでも、有声と無声が重なるときは有声を優先します（次の子音で前の母音が雑音にならないように）。
- **つなぎ目**：合成し直した部分を書き戻すときは、前の合成と位相がそろう位置（最大半周期ずらす）でクロスフェードします。
- **処理量**：UTAU はノートごとに wavtool を呼ぶので、毎回そのノートとつなぎ目の手前 100 ms だけを合成し直し、出力（`.whd` / `.dat`）の末尾を書き換えます。曲が長くなっても、1 ノートの処理時間は変わりません。
- **使うモデル**：設定ファイルの `wavtool_model` で指定します（省略時は `default_model`）。

### 使い方

1. `nhvwavtool.exe` を `nhvsampler.exe` と同じフォルダに置きます。設定ファイルは共通です。
2. UTAU のプロジェクト設定で、wavtool に `nhvwavtool.exe` を指定します。
3. 処理は `nhvsampler.exe` の常駐サーバーが行います。サーバーが動いていなければ、自動で起動します。

### バイパスモード（フラグ `Hb`）

通常は、resampler で 1 回合成した波形を、nhvwavtool が mel に戻してもう一度合成します。バイパスモードでは resampler は合成せず、並べ直した mel・音高・フラグを `<wav>.nhvmel` に書き、合成は nhvwavtool の 1 回だけになります。

- **切り替え**：フラグ `Hb`（`Hb1` でオン、`Hb0` でオフ）で切り替えます。OpenUtau では表情 `nbyp` で選べるので、nhvwavtool を使うトラックだけオンにしてください。フラグは OpenUtau のキャッシュの見分けに入るので、切り替えてもキャッシュを消す必要はありません。
- **全体の既定**：フラグがないノートは、設定ファイルの `bypass_resampler` に従います。こちらを変えたときは、OpenUtau のキャッシュを消してください（引数が変わらないので、前のモードの出力が使い回されます）。`default_flags` に `Hb` を書いた場合も同じです。

- **速さ**：1 ノートあたり約 140 ms 速くなります（NHVSing V3.2、CPU で計測。3 ノートで 1.42 秒 → 1.00 秒）。
- **フラグ**：音量系のフラグ（音量、`Hr`、`Ha`、`Hl` / `Hc`）は、resampler が mel の上でかけます。波形がないとかけられないフラグ（`Hn` / `Hh` / `Hu` / `P`）は `.nhvmel` で nhvwavtool に渡し、合成するときにかけます。通常モードでは、合成し直すときに `Hu` のうなりがほぼ消えますが、バイパスでははっきり残ります。
- **モデル**：最終的な音は nhvwavtool のモデル（`wavtool_model`）で作るので、resampler もそのモデルの mel の仕様で mel を作ります。ノートごとのモデル選択（`Hm`）は効きません。
- **注意**：バイパス中の resampler の出力 wav は無音です。ほかの wavtool では使えないので、そのトラックの wavtool を変えるときは `Hb` もオフにしてください。

### 注意

- 書き出しフォルダに、つなぐための作業ファイル `<出力名>.nhvw` が残ります。次の書き出しでは使わないので、消して構いません。
- 前のノートの続きを別の wavtool が書いていた場合、そのノートとの重なりは mel では混ぜられず、長さだけを引き継ぎます。

## 対応するボコーダーの形式

| format | 置くもの | mel |
|---|---|---|
| `diffsinger` | `vocoder.yaml` と `*.onnx` のフォルダ（OpenUtau / DiffSinger のボコーダーパッケージ。pc-nsf-hifigan など） | vocoder.yaml の設定に従う。`mel_base` を省くと OpenUtau と同じく `10` |
| `nnsvs` | `vocoder_model.yaml` と `vocoder_model.onnx` のフォルダ（nnsvs の packed model） | `data.mel` の設定に従う（log10、center=True） |
| `onnx` | ONNX ファイル単体（`export.py` の NHVSing ONNX など） | 設定ファイルの `mel:` に書く |

`format` を省くと、パスの中身から判定します。ONNX の入力は名前で見分けます。

- `mel` [B,T,C] と `f0` [B,T] を受けるもの（OpenUtau の契約）
- `mel` と `f0` [B,1,T] と `uv` [B,1,T] を受けるもの（NHVSing）

出力は先頭のテンソルを波形として使います。

nnsvs の `vocoder_model.pth` は torch の重みなので、そのままは読めません。先に ONNX を作ってください（開発側で一度だけ、Python + torch が必要）:

```
python export_nnsvs_onnx.py exported_models/nnsvs48k
```

同じフォルダに `vocoder_model.onnx` ができます。ENUNU 側はこのファイルを見ないので、置いたままで構いません。

### 音源ごとの既定モデル

音源フォルダ（`character.txt` のあるフォルダ、またはその下の原音のフォルダ）に `nhvsampler.yaml` を置きます:

```yaml
model: nnsvs48k
```

## フラグ

| フラグ | 意味 |
|---|---|
| `g` | フォルマントシフト。100 で 1 半音、正で低く太い声（DiffSinger の keyshift と同じ方法） |
| `t` | 音高の微調整（cent） |
| `P` | ピーク正規化の強さ 0–100（既定は設定ファイルの `default_flags`） |
| `G` | 特徴量のキャッシュを作り直す |
| `He` | 伸ばしきれない分を往復ループで埋める（既定は伸縮） |
| `Hm` | モデル番号（設定ファイルの `models` の順、0 始まり） |
| `Hb` | バイパスモード。`Hb` / `Hb1` でオン、`Hb0` でオフ、なければ設定ファイルの `bypass_resampler`（nhvwavtool 専用。下の「バイパスモード」） |

### 声の加工

| フラグ | 範囲（既定） | 効果 | 効くモデル |
|---|---|---|---|
| `Hn` | 0–500（100） | 息の量。雑音成分の量（%） | 倍音と雑音を別に出す ONNX（NHVSing） |
| `Hh` | 0–200（100） | 声の芯。倍音成分の量（%）。0 でささやき声 | 同上 |
| `Hs` | -100–100（0） | テンション。1 kHz を軸に最大 ±6 dB/oct まで mel を傾ける。正で張った明るい声、負で柔らかい声 | 全モデル |
| `Hr` | 0–100（0） | がなり。音高（最大 25 cent）と音量（最大 2 dB）にフレーム単位の揺らぎを加える | 全モデル |
| `Hu` | 0–100（0） | うなり。半分の音高で振幅を揺らし、下の倍音を足す | 全モデル |
| `Ha` | 0–100（0） | ピッチベンドで上がった分だけ音量を上げる（100 で 2 dB/半音、最大 ±12 dB） | 全モデル |
| `Hl` | 周波数 Hz（0 = なし） | ローカット（2 次 Butterworth、ゼロ位相） | 全モデル |
| `Hc` | 周波数 Hz（0 = なし） | ハイカット（同上） | 全モデル |

- `Hn` / `Hh` は、倍音成分と雑音成分を別々に出力するモデル（`harmonic` / `noise` の出力を持つ ONNX）でだけ効きます。それ以外のモデルでは無視します。
- `Hr` の揺らぎは、同じノートなら何度合成しても同じになります。
- 設定ファイルの `default_flags` に書けば、全ノートの既定値にできます。

## キャッシュ

原音から取った mel と F0 は、設定ファイルの隣の `cache` フォルダに `<原音のハッシュ>_<仕様>.nhvs` として保存します（`cache_dir` で場所を変えられます）。

- 原音はファイルの場所ではなく中身で見分けます。OpenUtau は原音をノートごとに別名の一時ファイルへコピーして渡しますが、中身が同じならキャッシュが効きます。
- mel の仕様が同じモデル同士は、キャッシュを共有します。
- 原音を編集すると中身が変わるので、自動で作り直します。
- フォルダごと消しても構いません（次に使うときに作り直します）。

## ライセンス

- NHVSampler 本体: MIT（リポジトリの [LICENSE](../LICENSE)）
- exe に組み込まれている第三者のソフトウェア（Rust のクレート、Rust の標準ライブラリ、ONNX Runtime 1.28.0 とその構成部品）のライセンスは [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) にまとめています。**exe を配布するときは、このファイルも一緒に配布してください。**
- 依存関係や `ort` の版を変えたら、`python tools/make_third_party_notices.py` で作り直します。
- ボコーダーのモデルは exe に含まれません。モデルを一緒に配布する場合は、各モデルの配布元の利用条件に従ってください。

## 参考にしたもの

以下はコードを取り込まず、同じ計算になるように実装しました。

- mel と STFT: [librosa](https://github.com/librosa/librosa)（`librosa.filters.mel` / `librosa.stft`）。学習時の前処理と一致させるため
- mel の取り方: DiffSinger の nvSTFT（center=False、reflect pad）、parallel_wavegan の `logmelfilterbank`（nnsvs）。フォルマントシフトは DiffSinger の keyshift と同じ方法
- F0: A. de Cheveigné and H. Kawahara, "YIN, a fundamental frequency estimator for speech and music," JASA 111(4), 2002
- フィルタ: R. Bristow-Johnson, "Audio EQ Cookbook"（2 次 Butterworth の係数）
- 設計（常駐サーバーと軽いクライアント、フラグの考え方）: hifisampler

## GPU（DirectML）

Windows だけの機能です。設定ファイルの `device: dml` で、DirectML を使って GPU で推論します。NVIDIA / AMD / Intel のどの GPU でも動きます。

- **必要なもの**：`DirectML.dll` を `nhvsampler.exe` の隣に置いてください（ビルドすると `target/release/` にできます。Microsoft の配布物で、利用条件は THIRD_PARTY_NOTICES.txt に載せています）。置かなくても Windows に入っている DirectML で動くことがありますが、版が OS ごとに違うので、同梱をおすすめします。
- **使えないとき**：DLL がない、あるいは GPU で推論できないモデルは、読み込み時に短い入力で試し、自動で CPU に切り替えます。サーバーのログに理由を出します。
- **NHVSing の ONNX について**：DirectML が一部の演算（Reshape）に対応していないため、GPU では動かず、CPU で動きます。
- **モデルごとの指定**：`models` の各項目に `device: cpu` / `device: dml` を書けば、そのモデルだけ切り替えられます。
- **並列数**：`gpu_workers` は、1 モデルあたり同時に GPU で推論する数です。

計測（RTX 5060 Ti、12 コアの CPU）:

| モデル | CPU | GPU（gpu_workers 2） |
|---|---|---|
| pc-nsf-hifigan、1 ノート 2 秒 | 616 ms | 208 ms |
| pc-nsf-hifigan、16 ノート並列 | 2.20 秒 | 0.89 秒 |

GPU の出力は CPU とほぼ同じです（pc-nsf-hifigan で SNR 90 dB）。

## 制限

- CUDA には対応していません（利用者側に CUDA / cuDNN のインストールが必要になるため）。GPU は DirectML で使ってください。
- 原音の F0 は YIN で取ります。用途は無声判定と modulation だけです。音高は UTAU の指定から作るので、F0 の精度は合成音の音高には影響しません。
- nnsvs 形式で読めるのは、mel を入力にするボコーダーだけです。
