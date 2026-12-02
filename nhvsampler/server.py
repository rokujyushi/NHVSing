"""常駐サーバー。モデルを読み込んだまま、client.py から送られた resampler の引数を合成する。

    python -m nhvsampler.server [--config nhvsampler/config.yaml] [--host 127.0.0.1] [--port 8573]

API(すべて 127.0.0.1 のみで待ち受けるのが既定):
  POST /resample   {"args": [<in>, <out>, <pitch>, ...]}   → 200 {"model": ..., "samples": ...} / 500 {"error": ...}
  POST /           本文がそのまま {"args": [...]} でも、hifisampler と同じ空白区切りの文字列でも受ける
  GET  /models     モデル一覧(番号・読み込み済みか・既定か)
  POST /default    {"model": "<name>"}  既定のモデルを切り替える
  POST /load       {"model": "<name>"}  先に読み込んでおく
  GET  /health     生存確認
"""
import argparse
import json
import os
import shlex
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .engine import Engine
from .utau import ResampleArgs

DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.yaml')


def make_handler(engine: Engine, sem: threading.Semaphore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass                                        # 1 ノートごとのアクセスログは出さない

        def _send(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            n = int(self.headers.get('Content-Length', 0))
            return self.rfile.read(n).decode('utf-8') if n else ''

        def do_GET(self):
            if self.path == '/health':
                return self._send(200, {'ok': True})
            if self.path == '/models':
                return self._send(200, {'models': engine.list_models()})
            self._send(404, {'error': 'not found'})

        def do_POST(self):
            try:
                raw = self._body()
                if self.path in ('/resample', '/'):
                    return self._resample(raw)
                data = json.loads(raw or '{}')
                if self.path == '/default':
                    engine.set_default(data['model'])
                    return self._send(200, {'default': engine.default_model})
                if self.path == '/load':
                    engine.get_model(data['model'])
                    return self._send(200, {'loaded': data['model']})
                self._send(404, {'error': 'not found'})
            except Exception as e:
                traceback.print_exc()
                self._send(500, {'error': f'{type(e).__name__}: {e}'})

        def _resample(self, raw):
            try:
                argv = json.loads(raw)['args'] if raw.lstrip().startswith('{') else shlex.split(raw, posix=False)
                argv = [s[1:-1] if len(s) >= 2 and s[0] == s[-1] == '"' else s for s in argv]
                args = ResampleArgs.from_argv(argv)
                with sem:
                    res = engine.resample(args)
                print(f'[nhvsampler] {res["model"]}: {os.path.basename(args.in_file)} -> '
                      f'{os.path.basename(args.out_file)}', flush=True)
                self._send(200, res)
            except Exception as e:
                traceback.print_exc()
                self._send(500, {'error': f'{type(e).__name__}: {e}'})

    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser(description='NHVSampler server')
    ap.add_argument('--config', default=os.environ.get('NHVSAMPLER_CONFIG', DEFAULT_CONFIG))
    ap.add_argument('--host', default=None)
    ap.add_argument('--port', type=int, default=None)
    ap.add_argument('--preload', action='store_true', help='起動時に既定のモデルを読み込む')
    a = ap.parse_args(argv)

    engine = Engine(a.config)
    host = a.host or engine.cfg.get('host', '127.0.0.1')
    port = a.port or int(engine.cfg.get('port', 8573))
    sem = threading.Semaphore(max(1, int(engine.cfg.get('max_workers', 2))))
    # 先にポートを取る: client が同時に何個もサーバーを起動しても、2 個目以降はここで失敗して
    # モデルを読まずに終わる
    srv = ThreadingHTTPServer((host, port), make_handler(engine, sem))
    srv.daemon_threads = True
    if a.preload or engine.cfg.get('preload', True):
        engine.get_model(engine.default_model)
    print(f'[nhvsampler] listening on http://{host}:{port}  models: {", ".join(engine.order)}  '
          f'default: {engine.default_model}', flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
