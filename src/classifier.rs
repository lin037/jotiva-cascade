use crate::index::{self, IndexedFolder};
use crate::model::{unit, Model, Vec256, DIM};
use serde::Deserialize;
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    fs::File,
    io,
    path::Path,
};

pub(crate) const MAX_FOLDERS: usize = 254;
// A single directory without references has no runner-up score. This absolute
// similarity floor was calibrated separately on Banking77 validation.
const SINGLE_FOLDER_MIN_SIMILARITY: f64 = 0.38;

#[derive(Default, Deserialize)]
pub struct Request {
    pub note: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub folders: Vec<String>,
    /// Excerpts from confirmed reference documents, grouped in the same order as `folders`.
    /// Use an empty group for a folder without references. Only the first three excerpts are used.
    #[serde(default)]
    pub support: Vec<Vec<String>>,
}
#[derive(Deserialize)]
pub(crate) struct Policy {
    rank: [f64; 3],
    gate: [f64; 2],
    threshold: f64,
    one_reference_threshold: Option<f64>,
}
fn dot(x: &Vec256, y: &Vec256) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum::<f32>() as f64
}
fn decision(
    p: &Policy,
    scores: &[[f64; 3]],
    mode: FilingMode,
    mut references: impl Iterator<Item = usize>,
) -> Option<usize> {
    let mut threshold = p.threshold;
    if mode == FilingMode::General {
        match scores {
            [[description, _, _]] if references.next() == Some(0) => {
                return (*description >= SINGLE_FOLDER_MIN_SIMILARITY).then_some(0);
            }
            [_, _, ..] if references.all(|count| count == 1) => {
                threshold = p.one_reference_threshold.unwrap_or(threshold);
            }
            _ => {}
        }
    }
    let mut s: Vec<_> = scores
        .iter()
        .enumerate()
        .map(|(i, f)| (i, p.rank.iter().zip(f).map(|(a, b)| a * b).sum::<f64>()))
        .collect();
    s.sort_by(|a, b| b.1.total_cmp(&a.1));
    s.first().and_then(|(i, top)| {
        let gap = s.get(1).map_or(0., |(_, next)| top - next);
        (top * p.gate[0] + gap * p.gate[1] >= threshold).then_some(*i)
    })
}

// Extract the folder name before a full-width or ASCII colon separator.
pub(crate) fn folder_name(description: &str) -> &str {
    description
        .split(['：', ':'])
        .next()
        .map(str::trim)
        .unwrap_or("")
}

// MDN-style API reference headings conventionally declare the owner before the member.
fn declared_owner(title: &str) -> Option<String> {
    let text = title.trim_start();
    let end = text.find(|c: char| !c.is_ascii_alphanumeric() && c != '_')?;
    let name = &text[..end];
    let tail = text[end..].trim_start();
    if name.len() < 2
        || !name.starts_with(|c: char| c.is_ascii_alphabetic())
        || !tail.starts_with([':', '：', '.'])
    {
        return None;
    }
    Some(name.to_ascii_lowercase())
}
fn tech_words(text: &str) -> HashSet<String> {
    text.chars()
        .take(6000)
        .collect::<String>()
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .collect()
}

/// General filing is the desktop default. Technical mode expects API reference headings.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FilingMode {
    General,
    Technical,
}

impl Policy {
    pub(crate) fn load(directory: &Path, mode: FilingMode) -> io::Result<Self> {
        let path = directory.join(match mode {
            FilingMode::General => "policy.json",
            FilingMode::Technical => "tech-policy.json",
        });
        let file = File::open(&path).map_err(|error| {
            io::Error::new(error.kind(), format!("{}: {error}", path.display()))
        })?;
        serde_json::from_reader(file).map_err(io::Error::other)
    }
}

/// A reusable offline classifier loaded from a runtime model directory.
pub(crate) struct Scorer {
    pub(crate) model: Model,
    pub(crate) mode: FilingMode,
    cache: HashMap<String, Vec256>,
    marker: [u8; 16],
}

/// A folder snapshot that preserves the caller's candidate order.
pub struct FolderIndex {
    marker: [u8; 16],
    folders: Vec<IndexedFolder>,
}

pub(crate) fn query_text(r: &Request) -> Cow<'_, str> {
    if r.title.is_empty() {
        Cow::Borrowed(&r.note)
    } else {
        Cow::Owned(format!("{} {}", r.title, r.note))
    }
}

impl Scorer {
    pub(crate) fn load_encoder(directory: &Path, mode: FilingMode, raw: bool) -> io::Result<Self> {
        let model = Model::load(directory, raw)?;
        let marker = index::header(&model);
        Ok(Self {
            model,
            marker,
            mode,
            cache: HashMap::new(),
        })
    }

    fn technical_match<'a>(
        &self,
        title: &str,
        names: impl Iterator<Item = &'a str>,
    ) -> Option<Option<usize>> {
        if self.mode != FilingMode::Technical {
            return None;
        }
        let owner = declared_owner(title)?;
        let mut matches = names
            .enumerate()
            .filter(|(_, name)| name.eq_ignore_ascii_case(&owner));
        let first = matches.next().map(|(i, _)| i);
        matches.next().is_none().then_some(first)
    }

    pub(crate) fn suggest(&mut self, r: &Request, policy: &Policy) -> io::Result<Option<usize>> {
        Self::validate_candidates(r)?;
        let names = r.folders.iter().map(|description| folder_name(description));
        if let Some(classification) = self.technical_match(&r.title, names) {
            return Ok(classification);
        }
        let (q, has_signal, words) = self.query(r);
        if !has_signal {
            return Ok(None);
        }
        let references = (0..r.folders.len()).map(|index| r.support.get(index).map_or(0, Vec::len));
        Ok(decision(
            policy,
            &self.inline_scores(r, &q, words.as_ref()),
            self.mode,
            references,
        ))
    }

    fn validate_candidates(r: &Request) -> io::Result<()> {
        if r.folders.len() > MAX_FOLDERS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "too many folders",
            ));
        }
        Ok(())
    }

    pub(crate) fn features(&mut self, r: &Request) -> io::Result<Vec<[f64; 3]>> {
        Self::validate_candidates(r)?;
        let (q, _, words) = self.query(r);
        Ok(self.inline_scores(r, &q, words.as_ref()))
    }

    fn query(&self, request: &Request) -> (Vec256, bool, Option<HashSet<String>>) {
        let text = query_text(request);
        let (embedding, has_signal) = self.model.encode_with_signal(&text);
        let words = (self.mode == FilingMode::Technical).then(|| tech_words(&text));
        (embedding, has_signal, words)
    }

    fn inline_scores(
        &mut self,
        r: &Request,
        q: &Vec256,
        words: Option<&HashSet<String>>,
    ) -> Vec<[f64; 3]> {
        if self.cache.len() + r.folders.len() * 4 > 2048 {
            self.cache.clear();
        }
        let mut scores = Vec::new();
        for (i, folder) in r.folders.iter().enumerate() {
            let d = self
                .cache
                .entry(folder.clone())
                .or_insert_with(|| self.model.encode(folder));
            let base = dot(q, d);
            if let Some(words) = words {
                let name = folder_name(folder).to_ascii_lowercase();
                scores.push([base, f64::from(words.contains(&name)), 0.]);
                continue;
            }
            let mut center = [0.; DIM];
            let mut best = None::<f64>;
            if let Some(group) = r.support.get(i) {
                for s in group.iter().take(3) {
                    let v = self
                        .cache
                        .entry(s.clone())
                        .or_insert_with(|| self.model.encode(s));
                    for (a, b) in center.iter_mut().zip(v.iter()) {
                        *a += b;
                    }
                    let sim = dot(q, v);
                    best = Some(best.map_or(sim, |a| a.max(sim)));
                }
            }
            unit(&mut center);
            scores.push([
                base,
                if best.is_some() {
                    dot(q, &center)
                } else {
                    base
                },
                best.unwrap_or(base),
            ]);
        }
        scores
    }

    pub(crate) fn build_index(&self, r: &Request, path: &Path) -> io::Result<()> {
        index::create_index(&self.model, r, path)
    }

    pub(crate) fn open_index(&self, path: &Path) -> io::Result<FolderIndex> {
        Ok(FolderIndex {
            marker: self.marker,
            folders: index::load_index(&self.model, path)?,
        })
    }

    pub(crate) fn suggest_indexed(
        &self,
        index: &FolderIndex,
        r: &Request,
        policy: &Policy,
    ) -> io::Result<Option<usize>> {
        if index.marker != self.marker {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "index projection does not match classifier",
            ));
        }
        if !r.folders.is_empty() || !r.support.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "indexed input accepts note and title only",
            ));
        }
        if let Some(classification) = self.technical_match(
            &r.title,
            index.folders.iter().map(|folder| folder.name.as_str()),
        ) {
            return Ok(classification);
        }
        let (q, has_signal, words) = self.query(r);
        if !has_signal {
            return Ok(None);
        }
        let folders = &index.folders;
        let scores: Vec<_> = folders
            .iter()
            .map(|f| {
                let base = dot(&q, &f.desc);
                if let Some(words) = &words {
                    return [base, f64::from(words.contains(&f.name)), 0.];
                }
                if f.support.is_empty() {
                    return [base; 3];
                }
                let best = f
                    .support
                    .iter()
                    .map(|v| dot(&q, v))
                    .fold(f64::NEG_INFINITY, f64::max);
                [base, dot(&q, &f.center), best]
            })
            .collect();
        Ok(decision(
            policy,
            &scores,
            self.mode,
            folders.iter().map(|folder| folder.support.len()),
        ))
    }
}

/// The loaded encoder and ranking policy for one mode.
pub struct Classifier {
    scorer: Scorer,
    policy: Policy,
}

impl Classifier {
    pub fn load(directory: &Path, mode: FilingMode) -> io::Result<Self> {
        Ok(Self {
            scorer: Scorer::load_encoder(directory, mode, false)?,
            policy: Policy::load(directory, mode)?,
        })
    }

    /// Returns a zero-based index into `request.folders`, or `None` if the model abstains.
    pub fn suggest(&mut self, request: &Request) -> io::Result<Option<usize>> {
        self.scorer.suggest(request, &self.policy)
    }

    pub fn build_index(&self, request: &Request, path: &Path) -> io::Result<()> {
        self.scorer.build_index(request, path)
    }

    pub fn open_index(&self, path: &Path) -> io::Result<FolderIndex> {
        self.scorer.open_index(path)
    }

    pub fn suggest_indexed(
        &self,
        index: &FolderIndex,
        request: &Request,
    ) -> io::Result<Option<usize>> {
        self.scorer.suggest_indexed(index, request, &self.policy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_folder_without_references_requires_an_absolute_match() {
        let policy = Policy {
            rank: [4.1248, 7.9982, 2.9659],
            gate: [0.4684, 0.7653],
            threshold: 4.8256,
            one_reference_threshold: None,
        };
        let choose = |similarity, references| {
            decision(
                &policy,
                &[[similarity; 3]],
                FilingMode::General,
                [references].into_iter(),
            )
        };
        assert_eq!(choose(0.393, 0), Some(0));
        assert_eq!(choose(0.310, 0), None);
        assert_eq!(choose(0.393, 1), None);
    }
}
