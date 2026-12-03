use std::{fs, io, path::Path};

pub(crate) const DIM: usize = 256;
const STRIDE: usize = DIM + 16;
pub(crate) type Vec256 = [f32; DIM];
pub(crate) fn unit(v: &mut [f32]) {
    let n = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-10);
    for x in v {
        *x /= n;
    }
}
pub(crate) struct Model {
    bytes: Vec<u8>,
    keys: Vec<u8>,
    ids: Vec<u8>,
    pub(crate) map: Vec<f32>,
    pub(crate) center: Vec<f32>,
}
impl Model {
    pub(crate) fn load(directory: &Path, raw: bool) -> io::Result<Self> {
        let bytes = read(directory, "lex.bin")?;
        let keys = read(directory, "prefix.bin")?;
        let ids = read(directory, "ids.bin")?;
        let read_floats = |file: &str| -> io::Result<Vec<f32>> {
            let bytes = read(directory, file)?;
            if bytes.len() % 4 != 0 {
                return Err(invalid(format!("{file}: incomplete float")));
            }
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect())
        };
        let slots = keys.len() / 8;
        let rows = bytes.len() / STRIDE;
        let invalid_table = keys.len() % 8 != 0
            || !slots.is_power_of_two()
            || ids.len() != slots * 4
            || bytes.len() % STRIDE != 0
            || rows == 0
            || !keys.as_chunks::<8>().0.iter().any(|key| key == &[0; 8])
            || ids
                .as_chunks::<4>()
                .0
                .iter()
                .any(|id| u32::from_le_bytes(*id) as usize > rows);
        if invalid_table {
            return Err(invalid("invalid lexicon or prefix tables"));
        }
        for row in bytes.as_chunks::<STRIDE>().0 {
            let score = f32::from_le_bytes(row[8..12].try_into().unwrap());
            let scale = f32::from_le_bytes(row[12..16].try_into().unwrap());
            if !score.is_finite() || !scale.is_finite() || scale <= 0. {
                return Err(invalid("invalid lexicon score or scale"));
            }
        }
        let (map, center) = if raw {
            (Vec::new(), Vec::new())
        } else {
            let map = read_floats("whiten.bin")?;
            let center = read_floats("center.bin")?;
            if map.len() != DIM * DIM
                || center.len() != DIM
                || map.iter().chain(&center).any(|value| !value.is_finite())
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "metric dimensions",
                ));
            }
            (map, center)
        };
        Ok(Self {
            bytes,
            keys,
            ids,
            map,
            center,
        })
    }
    pub(crate) fn encode(&self, text: &str) -> Vec256 {
        self.encode_with_signal(text).0
    }

    pub(crate) fn encode_with_signal(&self, text: &str) -> (Vec256, bool) {
        let mut chars = Vec::new();
        let mut space = true;
        for c in text.chars().take(6000) {
            if c.is_whitespace() {
                space = true;
                continue;
            }
            let c = if ('\u{ff01}'..='\u{ff5e}').contains(&c) {
                char::from_u32(c as u32 - 0xfee0).unwrap()
            } else {
                c
            };
            if space || c.is_ascii_punctuation() {
                chars.push('▁');
            }
            chars.push(c);
            space = c.is_ascii_punctuation();
        }
        let n = chars.len();
        let mut dp = vec![f32::NEG_INFINITY; n + 1];
        dp[0] = 0.;
        let mut back = vec![(0, None); n + 1];
        for i in 0..n {
            let mut hash = 14695981039346656037u64;
            for (j, &c) in chars[i..].iter().take(24).enumerate() {
                hash = (hash ^ (c as u64)).wrapping_mul(1099511628211);
                let mask = self.keys.len() / 8 - 1;
                let mut slot = (hash as usize) & mask;
                let found = loop {
                    let k =
                        u64::from_le_bytes(self.keys[slot * 8..slot * 8 + 8].try_into().unwrap());
                    if k == hash {
                        break true;
                    }
                    if k == 0 {
                        break false;
                    }
                    slot = (slot + 1) & mask;
                };
                if !found {
                    break;
                }
                let stored =
                    u32::from_le_bytes(self.ids[slot * 4..slot * 4 + 4].try_into().unwrap());
                if stored > 0 {
                    let id = stored as usize - 1;
                    let start = id * STRIDE + 8;
                    let score = dp[i]
                        + f32::from_le_bytes(self.bytes[start..start + 4].try_into().unwrap());
                    let end = i + j + 1;
                    if score > dp[end] {
                        dp[end] = score;
                        back[end] = (i, Some(id));
                    }
                }
            }
            if dp[i] - 40. > dp[i + 1] {
                dp[i + 1] = dp[i] - 40.;
                back[i + 1] = (i, None);
            }
        }
        let mut out = [0.; DIM];
        let mut end = n;
        let mut has_signal = false;
        while end > 0 {
            let (prev, id) = back[end];
            if let Some(id) = id {
                // The tokenizer may recognize only a space marker or punctuation.
                has_signal = has_signal || chars[prev..end].iter().any(|c| c.is_alphanumeric());
                let row = &self.bytes[id * STRIDE..(id + 1) * STRIDE];
                let scale = f32::from_le_bytes(row[12..16].try_into().unwrap());
                for (x, b) in out.iter_mut().zip(&row[16..]) {
                    *x += (*b as i8) as f32 * scale;
                }
            }
            end = prev;
        }
        unit(&mut out);
        if !self.map.is_empty() {
            let mut projected = [0.; DIM];
            for ((w, offset), row) in out
                .iter()
                .zip(&self.center)
                .zip(self.map.as_chunks::<DIM>().0)
            {
                let w = w - offset;
                for (z, k) in projected.iter_mut().zip(row) {
                    *z += w * k;
                }
            }
            unit(&mut projected);
            return (projected, has_signal);
        }
        (out, has_signal)
    }
}

fn read(directory: &Path, name: &str) -> io::Result<Vec<u8>> {
    let path = directory.join(name);
    fs::read(&path)
        .map_err(|error| io::Error::new(error.kind(), format!("{}: {error}", path.display())))
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}
