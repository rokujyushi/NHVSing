"""UTAU / OpenUtau から resampler として呼ばれる側。引数をサーバーへ送るだけ(標準ライブラリのみ)。

    python -m nhvsampler.client <in> <out> <pitch> <velocity> <flags> ...

サーバーにつながらなければ起動して待つ。設定は同じフォルダ(exe にした場合は exe の隣)の
nhvsampler_client.json か環境変数で変えられる:
  url         / NHVSAMPLER_URL        既定 http://127.0.0.1:8573
  server_cmd  / NHVSAMPLER_SERVER_CMD サーバーの起動コマンド(配列。環境変数は空白区切り)
  cwd                                 起動時の作業フォルダ(既定はこのリポジトリ)
  timeout                             1 ノートの待ち時間の上限[秒](既定 600)
PyInstaller などで exe にすると UTAU の resampler 欄に直接指定できる(server_cmd は必ず設定する)。
"""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(sys.executable if getattr(sys, 'frozen', False) else __file__))
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_settings():
    s = {'url': 'http://127.0.0.1:8573', 'server_cmd': [sys.executable, '-m', 'nhvsampler.server'],
         'cwd': REPO, 'timeout': 600, 'startup_timeout': 120}
    p = os.path.join(HERE, 'nhvsampler_client.json')
    if os.path.exists(p):
        with open(p, encoding='utf-8') as f:
            s.update(json.load(f))
    if os.environ.get('NHVSAMPLER_URL'):
        s['url'] = os.environ['NHVSAMPLER_URL']
    if os.environ.get('NHVSAMPLER_SERVER_CMD'):
        s['server_cmd'] = os.environ['NHVSAMPLER_SERVER_CMD'].split()
    return s


def _alive(url):
    try:
        with urllib.request.urlopen(url + '/health', timeout=2) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


def start_server(s):
    kw = {'cwd': s['cwd']}
    if os.name == 'nt':
        kw['creationflags'] = subprocess.CREATE_NEW_CONSOLE    # ログが見える別ウィンドウで
    else:
        kw['start_new_session'] = True
    subprocess.Popen(s['server_cmd'], **kw)
    t0 = time.time()
    while time.time() - t0 < s['startup_timeout']:
        if _alive(s['url']):
            return True
        time.sleep(0.5)
    return False


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2:
        print(__doc__)
        return 0
    s = load_settings()
    url = s['url'].rstrip('/')
    if not _alive(url) and not start_server(s):
        print(f'nhvsampler: サーバー({url})に接続できません', file=sys.stderr)
        return 1
    req = urllib.request.Request(url + '/resample', data=json.dumps({'args': argv}).encode('utf-8'),
                                 headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=s['timeout']) as r:
            r.read()
        return 0
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read().decode('utf-8')).get('error')
        except Exception:
            msg = str(e)
        print(f'nhvsampler: {msg}', file=sys.stderr)
        return 1
    except (urllib.error.URLError, OSError) as e:
        print(f'nhvsampler: {e}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
