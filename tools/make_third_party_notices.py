"""nhvsampler-rs/THIRD_PARTY_NOTICES.txt を作る(exe に組み込まれる第三者のソフトウェアのライセンス表記)。

  - Rust のクレート: `cargo tree -e normal,no-proc-macro` で exe に入るものだけを選び(ビルド時だけ使う
    proc-macro は除く)、~/.cargo/registry にある各クレートのライセンス本文を載せる。複数ライセンスから選べる
    ものは短い方(MIT、なければ BSL-1.0)を選ぶ。ライセンスファイルを同梱していないクレートは、
    登録情報のライセンスと作者から表記を作る。
  - Rust の標準ライブラリ(exe に静的リンクされる)。
  - ONNX Runtime(ort-sys が静的リンクする版)の LICENSE と ThirdPartyNotices.txt を GitHub から取る。

依存関係を変えたとき・ort を上げたときに作り直す:
    python tools/make_third_party_notices.py [--ort-version 1.28.0]
"""
import argparse
import json
import os
import re
import subprocess
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CRATE_DIR = os.path.join(ROOT, 'nhvsampler-rs')
OUT = os.path.join(CRATE_DIR, 'THIRD_PARTY_NOTICES.txt')
TARGET = 'x86_64-pc-windows-msvc'
RULE = '=' * 100

MIT_BODY = """Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the
following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial
portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO
EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

# 複数から選べるときの優先順(ファイル名の正規表現)
PREFERENCE = [r'LICEN[CS]E[-_.]?MIT', r'LICEN[CS]E[-_.]?BOOST|LICEN[CS]E[-_.]?BSL', r'^LICEN[CS]E(\.(md|txt))?$',
              r'LICEN[CS]E[-_.]?APACHE', r'COPYING', r'UNLICENSE']


def run(*cmd):
    return subprocess.run(cmd, cwd=CRATE_DIR, check=True, capture_output=True, text=True, encoding='utf-8').stdout


def runtime_crates():
    tree = run('cargo', 'tree', '-e', 'normal,no-proc-macro', '--prefix', 'none', '--target', TARGET)
    names = set()
    for line in tree.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1].startswith('v'):
            names.add((parts[0], parts[1][1:]))
    meta = json.loads(run('cargo', 'metadata', '--format-version', '1', '--filter-platform', TARGET))
    root = meta['resolve']['root']
    pkgs = [p for p in meta['packages'] if (p['name'], p['version']) in names and p['id'] != root]
    return sorted(pkgs, key=lambda p: p['name'])


def license_text(p):
    d = os.path.dirname(p['manifest_path'])
    files = [f for f in os.listdir(d) if re.match(r'(?i)^(licen[cs]e|copying|unlicense)', f)]
    for pat in PREFERENCE:
        hit = [f for f in files if re.search(pat, f, re.I)]
        if hit:
            with open(os.path.join(d, sorted(hit)[0]), encoding='utf-8', errors='replace') as fh:
                text = fh.read().strip() + '\n'
            if 'MIT' in hit[0].upper() and 'copyright' not in text.lower() and p.get('authors'):
                text = f"Copyright (c) {', '.join(p['authors'])}\n\n{text}"
            notice = [f for f in os.listdir(d) if re.match(r'(?i)^notice', f)]
            for f in notice:                                # Apache-2.0 の NOTICE は必ず載せる
                with open(os.path.join(d, f), encoding='utf-8', errors='replace') as fh:
                    text += f'\n--- {f} ---\n' + fh.read().strip() + '\n'
            return sorted(hit)[0], text
    # ライセンスファイルがない: 登録情報から MIT の表記を作る
    if 'MIT' in (p.get('license') or ''):
        who = ', '.join(p.get('authors') or []) or f"the {p['name']} authors"
        return 'generated from Cargo.toml', f'MIT License\n\nCopyright (c) {who}\n\n{MIT_BODY}'
    raise SystemExit(f"{p['name']}: ライセンス本文が見つかりません(license = {p.get('license')})")


def fetch(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read().decode('utf-8', errors='replace').replace('\r\n', '\n').strip() + '\n'


def dml_texts(version):
    """DirectML の NuGet パッケージから LICENSE.txt と ThirdPartyNotices.txt を取る(約 200 MB なので一時フォルダに残して使い回す)。"""
    import tempfile
    import zipfile
    pkg = os.path.join(tempfile.gettempdir(), f'microsoft.ai.directml.{version}.nupkg')
    if not os.path.exists(pkg):
        urllib.request.urlretrieve(f'https://www.nuget.org/api/v2/package/Microsoft.AI.DirectML/{version}', pkg)
    with zipfile.ZipFile(pkg) as z:
        read = lambda n: z.read(n).decode('utf-8-sig', errors='replace').replace('\r\n', '\n').strip() + '\n'
        return read('LICENSE.txt'), read('ThirdPartyNotices.txt')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ort-version', default='1.28.0', help='ort-sys が静的リンクする ONNX Runtime の版')
    ap.add_argument('--dml-version', default='1.15.4', help='ort-sys が一緒に取ってくる DirectML.dll の版(ファイルのバージョン)')
    a = ap.parse_args()
    crates = runtime_crates()
    out = [
        'THIRD PARTY SOFTWARE NOTICES — NHVSampler',
        '',
        'nhvsampler.exe includes the third-party software listed below. Their licenses and notices follow.',
        'nhvsampler.exe には以下の第三者のソフトウェアが含まれています。各ライセンスと表記を以下に掲載します。',
        '',
        '  1. Rust crates',
        *[f"       - {p['name']} {p['version']} ({p['license'] or 'see text'})" for p in crates],
        '  2. The Rust standard library (MIT OR Apache-2.0)',
        f'  3. ONNX Runtime {a.ort_version} (MIT) and its third-party components',
        f'  4. DirectML {a.dml_version} (DirectML.dll, Microsoft Software License Terms) — only when distributed for GPU use',
        '',
    ]
    out += [RULE, '1. RUST CRATES', RULE, '']
    for p in crates:
        fname, text = license_text(p)
        repo = p.get('repository') or p.get('homepage') or ''
        out += ['-' * 100, f"{p['name']} {p['version']}", f"License: {p['license'] or 'see below'}  ({fname})",
                *( [f'Source: {repo}'] if repo else [] ), '-' * 100, '', text]
    out += [RULE, '2. THE RUST STANDARD LIBRARY', RULE, '',
            'Source: https://github.com/rust-lang/rust',
            'License: MIT OR Apache-2.0 (MIT chosen)', '',
            'Copyright (c) The Rust Project Contributors', '', MIT_BODY]
    base = f'https://raw.githubusercontent.com/microsoft/onnxruntime/v{a.ort_version}'
    out += [RULE, f'3. ONNX RUNTIME {a.ort_version}', RULE, '', f'Source: https://github.com/microsoft/onnxruntime (v{a.ort_version})', '',
            fetch(f'{base}/LICENSE'), '', '-' * 100, 'ONNX Runtime ThirdPartyNotices.txt', '-' * 100, '',
            fetch(f'{base}/ThirdPartyNotices.txt')]
    lic, notices = dml_texts(a.dml_version)
    out += [RULE, f'4. DIRECTML {a.dml_version} (DirectML.dll)', RULE, '',
            f'Source: https://www.nuget.org/packages/Microsoft.AI.DirectML/{a.dml_version}',
            'DirectML.dll is distributed next to nhvsampler.exe for GPU inference (device: dml).', '',
            lic, '', '-' * 100, 'DirectML ThirdPartyNotices.txt', '-' * 100, '', notices]
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(out))
    print(f'wrote {OUT} ({os.path.getsize(OUT) / 1024:.0f} KB, {len(crates)} crates)')


if __name__ == '__main__':
    main()
