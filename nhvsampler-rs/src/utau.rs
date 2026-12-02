//! UTAU の resampler 引数の解釈。
//!
//! ```text
//! <in> <out> <音名> <velocity> <flags> <offset> <length> <consonant> <cutoff> <volume> <modulation> <!tempo> <pitchbend>
//! ```
//! offset / length / consonant / cutoff はミリ秒。cutoff が負なら offset からの長さ、正なら末尾から削る量。
//! velocity は子音速度(100 で等倍、200 で子音が半分の長さ)。volume / modulation は %。
//! pitchbend は 2 文字 1 点(12bit 符号付き、単位 cent)の base64 で、`#n#` は直前の値を n 回繰り返す。
//! 点の間隔は 4 分音符の 1/96。

use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct ResampleArgs {
    pub in_file: String,
    pub out_file: String,
    pub pitch: f64, // MIDI ノート番号
    pub velocity: f64,
    pub flags: BTreeMap<String, f64>,
    pub offset: f64,
    pub length: f64,
    pub consonant: f64,
    pub cutoff: f64,
    pub volume: f64,
    pub modulation: f64,
    pub tempo: f64,
    pub pitchbend: Vec<i32>, // cent
}

/// 'A4' → 69、'C#4' → 61、'Db4' → 61。
pub fn note_to_midi(s: &str) -> Result<f64, String> {
    let s = s.trim();
    let mut it = s.chars();
    let base = match it.next().map(|c| c.to_ascii_uppercase()) {
        Some('C') => 0, Some('D') => 2, Some('E') => 4, Some('F') => 5,
        Some('G') => 7, Some('A') => 9, Some('B') => 11,
        _ => return Err(format!("音名を読めません: {s:?}")),
    };
    let rest: String = it.collect();
    let (acc, oct) = if let Some(r) = rest.strip_prefix('#') {
        (1, r)
    } else if let Some(r) = rest.strip_prefix('b') {
        (-1, r)
    } else {
        (0, rest.as_str())
    };
    let oct: i32 = oct.parse().map_err(|_| format!("音名を読めません: {s:?}"))?;
    Ok(((oct + 1) * 12 + base + acc) as f64)
}

fn b64(c: u8) -> Result<i32, String> {
    Ok(match c {
        b'A'..=b'Z' => (c - b'A') as i32,
        b'a'..=b'z' => (c - b'a') as i32 + 26,
        b'0'..=b'9' => (c - b'0') as i32 + 52,
        b'+' => 62,
        b'/' => 63,
        _ => return Err(format!("ピッチベンドの文字が不正です: {:?}", c as char)),
    })
}

pub fn decode_pitchbend(s: &str) -> Result<Vec<i32>, String> {
    let mut out: Vec<i32> = Vec::new();
    for (i, part) in s.split('#').enumerate() {
        if i % 2 == 1 {
            // '#' に挟まれた部分は繰り返し回数
            if !part.is_empty() {
                if let Some(&last) = out.last() {
                    let n: usize = part.parse().map_err(|_| format!("ピッチベンドの繰り返しが不正です: {part:?}"))?;
                    out.extend(std::iter::repeat(last).take(n));
                }
            }
            continue;
        }
        let b = part.as_bytes();
        for j in (0..b.len() / 2 * 2).step_by(2) {
            let v = b64(b[j])? * 64 + b64(b[j + 1])?;
            out.push(if v >= 2048 { v - 4096 } else { v });
        }
    }
    Ok(out)
}

/// 'g-5t10P86He' → {g: -5, t: 10, P: 86, He: 0}。
/// フラグ名は H + 1 文字(He / Hm、hifisampler と同じ流儀)か英字 1 文字、値は省略可(省略時 0)。
pub fn parse_flags(s: &str) -> BTreeMap<String, f64> {
    let b = s.as_bytes();
    let mut flags = BTreeMap::new();
    let mut i = 0;
    while i < b.len() {
        if !b[i].is_ascii_alphabetic() {
            i += 1;
            continue;
        }
        let start = i;
        i += 1;
        if b[start] == b'H' && i < b.len() && b[i].is_ascii_alphabetic() {
            i += 1;
        }
        let name = &s[start..i];
        let vs = i;
        if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
            i += 1;
        }
        while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
            i += 1;
        }
        // 値を省いたら 0。ただしオン/オフのフラグ Hb は省けばオン(Hb = Hb1、Hb0 でオフ)
        let default = if name == "Hb" { 1.0 } else { 0.0 };
        let v = s[vs..i].parse::<f64>().unwrap_or(default);
        flags.insert(name.to_string(), v);
    }
    flags
}

impl ResampleArgs {
    pub fn from_argv(argv: &[String]) -> Result<Self, String> {
        if argv.len() < 2 {
            return Err("usage: <in> <out> <pitch> <velocity> <flags> <offset> <length> <consonant> \
                        <cutoff> <volume> <modulation> <tempo> <pitchbend>".into());
        }
        let a = |i: usize| argv.get(i).map(|s| s.trim()).unwrap_or("");
        let num = |i: usize, d: f64| -> Result<f64, String> {
            let s = a(i).trim_start_matches('!');
            if s.is_empty() { Ok(d) } else { s.parse().map_err(|_| format!("引数 {} が数値ではありません: {s:?}", i + 1)) }
        };
        Ok(Self {
            in_file: argv[0].clone(),
            out_file: argv[1].clone(),
            pitch: if a(2).is_empty() { 60.0 } else { note_to_midi(a(2))? },
            velocity: num(3, 100.0)?,
            flags: parse_flags(a(4)),
            offset: num(5, 0.0)?,
            length: num(6, 0.0)?,
            consonant: num(7, 0.0)?,
            cutoff: num(8, 0.0)?,
            volume: num(9, 100.0)?,
            modulation: num(10, 0.0)?,
            tempo: num(11, 120.0)?,
            pitchbend: if a(12).is_empty() { Vec::new() } else { decode_pitchbend(a(12))? },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notes() {
        assert_eq!(note_to_midi("A4").unwrap(), 69.0);
        assert_eq!(note_to_midi("C4").unwrap(), 60.0);
        assert_eq!(note_to_midi("C#4").unwrap(), 61.0);
        assert_eq!(note_to_midi("Db4").unwrap(), 61.0);
        assert_eq!(note_to_midi("B-1").unwrap(), 11.0);
        assert!(note_to_midi("H4").is_err());
    }

    #[test]
    fn pitchbend() {
        // 'AA' = 0、'//' = 4095 → -1、'#3#' で直前を 3 回繰り返す
        assert_eq!(decode_pitchbend("AA//#3#AB").unwrap(), vec![0, -1, -1, -1, -1, 1]);
        assert_eq!(decode_pitchbend("Bk").unwrap(), vec![100]);
        assert!(decode_pitchbend("").unwrap().is_empty());
    }

    #[test]
    fn flags() {
        let f = parse_flags("g-5t10P86HeGHm2B.5");
        let want: BTreeMap<String, f64> = [("g", -5.0), ("t", 10.0), ("P", 86.0), ("He", 0.0), ("G", 0.0), ("Hm", 2.0), ("B", 0.5)]
            .into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        assert_eq!(f, want);
        assert_eq!(parse_flags("HbP86").get("Hb"), Some(&1.0));
        assert_eq!(parse_flags("Hb0").get("Hb"), Some(&0.0));
    }

    #[test]
    fn argv() {
        let v: Vec<String> = ["in.wav", "out.wav", "D#5", "150", "g10", "20", "500", "80", "-300", "90", "30", "!140", "AB#2#"]
            .iter().map(|s| s.to_string()).collect();
        let a = ResampleArgs::from_argv(&v).unwrap();
        assert_eq!(a.pitch, 75.0);
        assert_eq!(a.velocity, 150.0);
        assert_eq!(a.cutoff, -300.0);
        assert_eq!(a.tempo, 140.0);
        assert_eq!(a.pitchbend, vec![1, 1, 1]);
        assert_eq!(a.flags.get("g"), Some(&10.0));
    }
}
