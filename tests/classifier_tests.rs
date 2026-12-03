use jotiva_cascade::{Classifier, FilingMode, Request};
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const DIM: usize = 256;

fn hash64(text: &str) -> u64 {
    let mut h = 14695981039346656037u64;
    for c in text.chars() {
        h = (h ^ (c as u64)).wrapping_mul(1099511628211);
    }
    h
}

fn temp_dir(name: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "jotiva-cascade-test-{}-{}-{}",
        name,
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct MiniModel {
    dir: PathBuf,
}

impl MiniModel {
    fn create(name: &str, tokens: &[(&str, f32, usize)], center_shift: f32) -> Self {
        let dir = temp_dir(name);
        let mut lex = Vec::new();
        let mut prefixes: HashMap<u64, u32> = HashMap::new();

        for (idx, (token, score, axis)) in tokens.iter().enumerate() {
            let h = hash64(token);
            lex.extend_from_slice(&h.to_le_bytes());
            lex.extend_from_slice(&score.to_le_bytes());
            lex.extend_from_slice(&1.0f32.to_le_bytes());
            let mut weights = [0i8; DIM];
            weights[*axis % DIM] = 127;
            for b in weights {
                lex.push(b as u8);
            }

            let chars: Vec<char> = token.chars().collect();
            for prefix_len in 1..chars.len() {
                let sub: String = chars[..prefix_len].iter().collect();
                prefixes.entry(hash64(&sub)).or_insert(0);
            }
            prefixes.insert(h, (idx + 1) as u32);
        }

        let slots = (prefixes.len() * 4).next_power_of_two().max(8);
        let mut keys = vec![0u64; slots];
        let mut ids = vec![0u32; slots];
        for (h, token_id) in prefixes {
            let mut slot = (h as usize) & (slots - 1);
            while keys[slot] != 0 {
                slot = (slot + 1) & (slots - 1);
            }
            keys[slot] = h;
            ids[slot] = token_id;
        }

        let mut key_bytes = Vec::with_capacity(slots * 8);
        for k in keys {
            key_bytes.extend_from_slice(&k.to_le_bytes());
        }
        let mut id_bytes = Vec::with_capacity(slots * 4);
        for id in ids {
            id_bytes.extend_from_slice(&id.to_le_bytes());
        }

        let mut center_bytes = Vec::with_capacity(DIM * 4);
        for _ in 0..DIM {
            center_bytes.extend_from_slice(&center_shift.to_le_bytes());
        }

        // Identity whitening matrix
        let mut whiten_bytes = Vec::with_capacity(DIM * DIM * 4);
        for r in 0..DIM {
            for c in 0..DIM {
                let v = if r == c { 1.0f32 } else { 0.0f32 };
                whiten_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }

        fs::write(dir.join("lex.bin"), lex).unwrap();
        fs::write(dir.join("prefix.bin"), key_bytes).unwrap();
        fs::write(dir.join("ids.bin"), id_bytes).unwrap();
        fs::write(dir.join("center.bin"), center_bytes).unwrap();
        fs::write(dir.join("whiten.bin"), whiten_bytes).unwrap();
        fs::write(
            dir.join("policy.json"),
            r#"{"rank":[1.0, 2.0, 1.0],"gate":[1.0, 0.5],"threshold":2.5}"#,
        )
        .unwrap();
        fs::write(
            dir.join("tech-policy.json"),
            r#"{"rank":[2.0, 3.0, 0.0],"gate":[1.0, 0.5],"threshold":2.5}"#,
        )
        .unwrap();

        Self { dir }
    }

    fn path(&self) -> &Path {
        &self.dir
    }
}

impl Drop for MiniModel {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn general_suggest_matches_folder_and_abstains_on_unrelated_or_signal_less_input() {
    let model = MiniModel::create(
        "general",
        &[
            ("▁timeout", -1.0, 0),
            ("▁error", -1.0, 0),
            ("▁meeting", -1.0, 1),
            ("▁agenda", -1.0, 1),
            ("▁volcano", -1.0, 2),
        ],
        0.0,
    );

    let mut classifier = Classifier::load(model.path(), FilingMode::General).unwrap();
    let folders = vec![
        "Meeting: meeting agenda".to_string(),
        "Ops: timeout error".to_string(),
    ];
    let support = vec![
        vec!["meeting".to_string()],
        vec!["timeout error".to_string()],
    ];

    let matched = classifier
        .suggest(&Request {
            note: "timeout error".to_string(),
            title: String::new(),
            folders: folders.clone(),
            support: support.clone(),
        })
        .unwrap();
    assert_eq!(matched, Some(1));

    let unrelated = classifier
        .suggest(&Request {
            note: "volcano".to_string(),
            title: String::new(),
            folders: folders.clone(),
            support: support.clone(),
        })
        .unwrap();
    assert_eq!(unrelated, None);

    // Emoji-only input has no alphanumeric token signal and must abstain.
    let emoji_only = classifier
        .suggest(&Request {
            note: "😀🎉🤔".to_string(),
            title: String::new(),
            folders,
            support,
        })
        .unwrap();
    assert_eq!(emoji_only, None);
}

#[test]
fn indexed_classification_matches_inline_and_validates_projection_fingerprint() {
    let tokens = [
        ("▁timeout", -1.0, 0),
        ("▁meeting", -1.0, 1),
        ("▁volcano", -1.0, 2),
    ];
    let model_a = MiniModel::create("index-a", &tokens, 0.0);
    let model_b = MiniModel::create("index-b", &tokens, 0.25);

    let classifier_a = Classifier::load(model_a.path(), FilingMode::General).unwrap();
    let index_path = model_a.path().join("folders.bin");
    classifier_a
        .build_index(
            &Request {
                note: String::new(),
                title: String::new(),
                folders: vec!["Meeting：meeting".to_string(), "Ops：timeout".to_string()],
                support: vec![vec!["meeting".to_string()], vec!["timeout".to_string()]],
            },
            &index_path,
        )
        .unwrap();

    let index = classifier_a.open_index(&index_path).unwrap();
    let result = classifier_a
        .suggest_indexed(
            &index,
            &Request {
                note: "timeout".to_string(),
                title: String::new(),
                folders: Vec::new(),
                support: Vec::new(),
            },
        )
        .unwrap();
    assert_eq!(result, Some(1));

    // Providing folders on an indexed request must fail.
    let err = classifier_a
        .suggest_indexed(
            &index,
            &Request {
                note: "timeout".to_string(),
                title: String::new(),
                folders: vec!["Ops：timeout".to_string()],
                support: Vec::new(),
            },
        )
        .unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

    // Classifier with a different projection must reject the index.
    let classifier_b = Classifier::load(model_b.path(), FilingMode::General).unwrap();
    assert!(classifier_b.open_index(&index_path).is_err());
    assert!(classifier_b
        .suggest_indexed(
            &index,
            &Request {
                note: "timeout".to_string(),
                ..Request::default()
            }
        )
        .is_err());
}

#[test]
fn technical_mode_parses_declared_owner_with_ascii_and_fullwidth_colons() {
    let model = MiniModel::create("tech", &[("▁audio", -1.0, 0), ("▁media", -1.0, 1)], 0.0);
    let mut classifier = Classifier::load(model.path(), FilingMode::Technical).unwrap();

    // Supports both ASCII ':' and full-width '：' separators in folder descriptions.
    let folders = vec![
        "AudioListener: audio scene listener".to_string(),
        "MediaRecorder：recording media".to_string(),
    ];

    let hit_media = classifier
        .suggest(&Request {
            title: "MediaRecorder: resume()".to_string(),
            note: "resumes recording".to_string(),
            folders: folders.clone(),
            support: Vec::new(),
        })
        .unwrap();
    assert_eq!(hit_media, Some(1));

    let hit_audio = classifier
        .suggest(&Request {
            title: "AudioListener.setPosition()".to_string(),
            note: "updates listener position".to_string(),
            folders: folders.clone(),
            support: Vec::new(),
        })
        .unwrap();
    assert_eq!(hit_audio, Some(0));

    // Declared owner not present in candidate folders -> explicit abstention.
    let missing_owner = classifier
        .suggest(&Request {
            title: "FetchEvent: respondWith()".to_string(),
            note: "intercepts network request".to_string(),
            folders,
            support: Vec::new(),
        })
        .unwrap();
    assert_eq!(missing_owner, None);
}

#[test]
fn rejects_too_many_folders_and_corrupted_model_files() {
    let model = MiniModel::create("limits", &[("▁a", -1.0, 0)], 0.0);
    let mut classifier = Classifier::load(model.path(), FilingMode::General).unwrap();

    let too_many = (0..255).map(|i| format!("Folder{i}：a")).collect();
    let err = classifier
        .suggest(&Request {
            note: "a".to_string(),
            folders: too_many,
            ..Request::default()
        })
        .unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);

    // Corrupt whiten.bin with wrong byte length -> must fail validation on load.
    fs::write(model.path().join("whiten.bin"), [0u8; 12]).unwrap();
    let load_err = Classifier::load(model.path(), FilingMode::General)
        .err()
        .expect("corrupted whiten.bin should fail to load");
    assert_eq!(load_err.kind(), std::io::ErrorKind::InvalidData);
}

#[test]
fn one_reference_threshold_applies_to_uniform_candidate_sets_inline_and_indexed() {
    let model = MiniModel::create(
        "single-reference",
        &[("▁timeout", -1.0, 0), ("▁meeting", -1.0, 1)],
        0.0,
    );
    let file = model.path().join("policy.json");
    let mut policy: serde_json::Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
    policy["threshold"] = serde_json::json!(7.0);
    fs::write(&file, policy.to_string()).unwrap();

    let mut request = Request {
        folders: vec!["timeout".into(), "meeting".into()],
        support: vec![vec!["timeout".into()], vec!["meeting".into()]],
        note: "timeout".into(),
        ..Request::default()
    };
    let mut original = Classifier::load(model.path(), FilingMode::General).unwrap();
    assert_eq!(original.suggest(&request).unwrap(), None);

    policy["one_reference_threshold"] = serde_json::json!(5.0);
    fs::write(&file, policy.to_string()).unwrap();
    let mut calibrated = Classifier::load(model.path(), FilingMode::General).unwrap();
    let index = model.path().join("folders.index");
    let query = Request {
        note: request.note.clone(),
        ..Request::default()
    };
    assert_eq!(calibrated.suggest(&request).unwrap(), Some(0));
    calibrated.build_index(&request, &index).unwrap();
    assert_eq!(
        calibrated
            .suggest_indexed(&calibrated.open_index(&index).unwrap(), &query)
            .unwrap(),
        Some(0)
    );

    request.support[1].clear();
    assert_eq!(calibrated.suggest(&request).unwrap(), None);
    calibrated.build_index(&request, &index).unwrap();
    assert_eq!(
        calibrated
            .suggest_indexed(&calibrated.open_index(&index).unwrap(), &query)
            .unwrap(),
        None
    );
}
