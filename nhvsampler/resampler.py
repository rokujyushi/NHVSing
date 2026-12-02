"""サーバーを使わず 1 回だけ合成する(確認・デバッグ用。毎回モデルを読むので遅い)。

    python -m nhvsampler.resampler <in> <out> <pitch> <velocity> <flags> ... [--config path]
"""
import os
import sys

from .engine import Engine
from .server import DEFAULT_CONFIG
from .utau import ResampleArgs


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    config = os.environ.get('NHVSAMPLER_CONFIG', DEFAULT_CONFIG)
    if '--config' in argv:
        i = argv.index('--config')
        config = argv[i + 1]
        del argv[i:i + 2]
    if len(argv) < 2:
        print(__doc__)
        return 0
    res = Engine(config).resample(ResampleArgs.from_argv(argv))
    print(res)
    return 0


if __name__ == '__main__':
    sys.exit(main())
