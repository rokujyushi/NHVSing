"""UTAU の resampler 引数の解釈。

    resampler.exe <in> <out> <pitch> <velocity> <flags> <offset> <length> <consonant> <cutoff>
                  <volume> <modulation> <tempo> <pitchbend>

offset / length / consonant / cutoff はミリ秒。cutoff が負なら offset からの長さ、正なら末尾から削る量。
velocity は子音速度(100 で等倍、200 で子音が半分の長さ)。volume / modulation は %。
tempo は "!120" の形。pitchbend は 2 文字 1 点(12bit 符号付き、単位 cent)の base64 で、"#n#" は直前の値を
n 回繰り返す。点の間隔は 4 分音符の 1/96。
"""
import re
from dataclasses import dataclass, field

_B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'
_B64_IDX = {c: i for i, c in enumerate(_B64)}
_NOTES = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}


def note_to_midi(s: str) -> float:
    """'A4' → 69、'C#4' → 61、'Db4' → 61。"""
    m = re.fullmatch(r'([A-Ga-g])([#b]?)(-?\d+)', s.strip())
    if not m:
        raise ValueError(f'音名を読めません: {s!r}')
    n = _NOTES[m.group(1).upper()] + {'#': 1, 'b': -1, '': 0}[m.group(2)]
    return float((int(m.group(3)) + 1) * 12 + n)


def decode_pitchbend(s: str) -> list[int]:
    out: list[int] = []
    for i, part in enumerate(s.split('#')):
        if i % 2 == 1:                          # '#' に挟まれた部分は繰り返し回数
            if part and out:
                out.extend([out[-1]] * int(part))
            continue
        for j in range(0, len(part) - 1, 2):
            v = _B64_IDX[part[j]] * 64 + _B64_IDX[part[j + 1]]
            out.append(v - 4096 if v >= 2048 else v)
    return out


def parse_flags(s: str) -> dict[str, float]:
    """'g-5t10P86He' → {'g': -5, 't': 10, 'P': 86, 'He': 0}。
    フラグ名は H + 1 文字(He / Hm、hifisampler と同じ流儀)か英字 1 文字、値は省略可(省略時 0)。"""
    flags: dict[str, float] = {}
    for m in re.finditer(r'(H[A-Za-z]|[A-Za-z])([+-]?\d+(?:\.\d+)?)?', s or ''):
        flags[m.group(1)] = float(m.group(2)) if m.group(2) else 0.0
    return flags


@dataclass
class ResampleArgs:
    in_file: str
    out_file: str
    pitch: float                    # MIDI ノート番号
    velocity: float = 100.0
    flags: dict = field(default_factory=dict)
    offset: float = 0.0
    length: float = 0.0
    consonant: float = 0.0
    cutoff: float = 0.0
    volume: float = 100.0
    modulation: float = 0.0
    tempo: float = 120.0
    pitchbend: list = field(default_factory=list)

    @classmethod
    def from_argv(cls, argv: list[str]) -> 'ResampleArgs':
        if len(argv) < 2:
            raise ValueError('usage: <in> <out> <pitch> <velocity> <flags> <offset> <length> <consonant> '
                             '<cutoff> <volume> <modulation> <tempo> <pitchbend>')
        a = list(argv) + [''] * (13 - len(argv))
        num = lambda s, d: float(s) if s not in ('', None) else d
        tempo = a[11].lstrip('!') if a[11] else ''
        return cls(in_file=a[0], out_file=a[1], pitch=note_to_midi(a[2]) if a[2] else 60.0,
                   velocity=num(a[3], 100.0), flags=parse_flags(a[4]), offset=num(a[5], 0.0),
                   length=num(a[6], 0.0), consonant=num(a[7], 0.0), cutoff=num(a[8], 0.0),
                   volume=num(a[9], 100.0), modulation=num(a[10], 0.0), tempo=num(tempo, 120.0),
                   pitchbend=decode_pitchbend(a[12]) if a[12] else [])
