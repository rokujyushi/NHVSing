"""NHVSampler — UTAU 向けのニューラルボコーダー resampler(hifisampler と同じ使い方)。

UTAU / OpenUtau が呼ぶ resampler の引数を受け、原音 wav から mel を取り、時間伸縮と
ピッチ付けをしてボコーダーで wav を作り直す。ボコーダーは config.yaml に並べたモデルから選ぶ。

    python -m nhvsampler.server            # 常駐サーバー(モデルを読み込んだまま待つ)
    python -m nhvsampler.client <args...>  # UTAU から呼ぶ側(サーバーへ引数を送るだけ)
    python -m nhvsampler.resampler <args>  # サーバーなしで 1 回だけ合成(確認用)

読めるボコーダーの形式(backends.py):
  diffsinger : vocoder.yaml + *.onnx(OpenUtau / DiffSinger のボコーダーパッケージ。pc-nsf-hifigan など)
  nnsvs      : vocoder_model.yaml + vocoder_model.pth(nnsvs の packed model。export_nnsvs.py の出力)
  nhvsing    : 学習スナップショット(*.pth)+ 学習 config(config_v3_2.yaml など)
  onnx       : export.py の NHVSing ONNX 単体(mel の仕様は config か mel で与える)
"""
