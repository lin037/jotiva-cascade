use crate::classifier::{folder_name, Request, MAX_FOLDERS};
use crate::model::{unit, Model, Vec256, DIM};
use std::{
    fs,
    io::{self, Read},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

// JOTS2026 snapshots record the projection fingerprint. Cache them per model release.
pub(crate) fn header(model: &Model) -> [u8; 16] {
    let mut h = 14695981039346656037u64;
    for x in model.center.iter().chain(model.map.iter()) {
        h = (h ^ u64::from(x.to_bits())).wrapping_mul(1099511628211);
    }
    let mut bytes = *b"JOTS2026........";
    bytes[8..].copy_from_slice(&h.to_le_bytes());
    bytes
}
pub(crate) fn create_index(model: &Model, r: &Request, path: &Path) -> io::Result<()> {
    if r.folders.len() > MAX_FOLDERS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "too many folders",
        ));
    }
    let mut bytes = header(model).to_vec();
    bytes.extend_from_slice(&(r.folders.len() as u32).to_le_bytes());
    for (i, description) in r.folders.iter().enumerate() {
        let examples = r.support.get(i).map(Vec::as_slice).unwrap_or(&[]);
        let count = examples.len().min(3);
        let name = folder_name(description).to_ascii_lowercase();
        let size = u16::try_from(name.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "directory name too long"))?;
        bytes.extend_from_slice(&size.to_le_bytes());
        bytes.extend_from_slice(name.as_bytes());
        bytes.push(count as u8);
        for text in std::iter::once(description).chain(examples.iter().take(count)) {
            for value in model.encode(text) {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
    static TEMP_ID: AtomicU64 = AtomicU64::new(0);
    let mut temp = path.as_os_str().to_owned();
    temp.push(format!(
        ".{}.{}.tmp",
        std::process::id(),
        TEMP_ID.fetch_add(1, Ordering::Relaxed)
    ));
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)?;
    let result = write_snapshot(file, &bytes).and_then(|()| fs::rename(&temp, path));
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}
fn write_snapshot(mut file: fs::File, bytes: &[u8]) -> io::Result<()> {
    std::io::Write::write_all(&mut file, bytes)
}

pub(crate) struct IndexedFolder {
    pub(crate) name: String,
    pub(crate) desc: Vec256,
    pub(crate) center: Vec256,
    pub(crate) support: Vec<Vec256>,
}
pub(crate) fn load_index(model: &Model, path: &Path) -> io::Result<Vec<IndexedFolder>> {
    let mut file = io::BufReader::new(fs::File::open(path)?);
    let mut mark = [0; 16];
    file.read_exact(&mut mark)?;
    let invalid = || io::Error::new(io::ErrorKind::InvalidData, "invalid folder index");
    if mark != header(model) {
        return Err(invalid());
    }
    let mut len = [0; 4];
    file.read_exact(&mut len)?;
    let len = u32::from_le_bytes(len);
    if len as usize > MAX_FOLDERS {
        return Err(invalid());
    }
    let mut result = Vec::new();
    for _ in 0..len {
        let mut size = [0; 2];
        file.read_exact(&mut size)?;
        let mut name = vec![0; u16::from_le_bytes(size) as usize];
        file.read_exact(&mut name)?;
        let name = String::from_utf8(name).map_err(|_| invalid())?;
        let mut count = [0];
        file.read_exact(&mut count)?;
        if count[0] > 3 {
            return Err(invalid());
        }
        let mut read_vector = || -> io::Result<Vec256> {
            let mut bytes = [0; DIM * 4];
            file.read_exact(&mut bytes)?;
            let mut v = [0.; DIM];
            for (value, b) in v.iter_mut().zip(bytes.as_chunks::<4>().0) {
                let parsed = f32::from_le_bytes(*b);
                if !parsed.is_finite() {
                    return Err(invalid());
                }
                *value = parsed;
            }
            Ok(v)
        };
        let desc = read_vector()?;
        let mut center = [0.; DIM];
        let mut support = Vec::new();
        for _ in 0..count[0] {
            let v = read_vector()?;
            for (a, b) in center.iter_mut().zip(v) {
                *a += b;
            }
            support.push(v);
        }
        unit(&mut center);
        result.push(IndexedFolder {
            name,
            desc,
            center,
            support,
        });
    }
    Ok(result)
}
