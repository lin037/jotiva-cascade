use crate::classifier::{query_text, FilingMode, Policy, Request, Scorer};
use serde_json::json;
use std::{
    env,
    io::{self, BufRead, Write},
    path::PathBuf,
};

const USAGE: &str = "\
jotiva-cascade - offline document filing suggestions

USAGE:
  jotiva-cascade [--model-dir <DIR>] [COMMAND] [INDEX_PATH]

COMMANDS:
  (default)        Read JSONL requests from stdin and print suggested folder index or null
  tech             Use technical API-reference filing policy (requires tech-policy.json)
  index <PATH>     Read one folder definition JSON line and write a binary folder index
  indexed <PATH>   Classify JSONL {title, note} requests against a saved folder index
  indexed-tech <PATH>
                   Classify JSONL {title, note} requests against a saved index using tech policy
  encode           Print raw 256-d embedding as JSON array per JSONL request
  binary           Write raw 256-d little-endian f32 embeddings to stdout
  features         Print raw 3-feature candidate scores as JSON per request
  metric-features  Print projected 3-feature candidate scores as JSON per request

OPTIONS:
  --model-dir <DIR>  Model directory (default: models/local if present, else .)
  -h, --help         Print this help message
  -V, --version      Print version
";

pub fn run_cli() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1).peekable();
    if let Some(first) = args.peek() {
        if first == "-h" || first == "--help" {
            print!("{USAGE}");
            return Ok(());
        }
        if first == "-V" || first == "--version" {
            println!("{} {}", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
    }
    let directory = if args.next_if(|flag| flag == "--model-dir").is_some() {
        PathBuf::from(args.next().ok_or("--model-dir requires a path")?)
    } else {
        let bundled_layout = PathBuf::from("models/local");
        if bundled_layout.is_dir() {
            bundled_layout
        } else {
            PathBuf::from(".")
        }
    };
    let mode = args
        .next()
        .map(|arg| arg.into_string().map_err(|_| "invalid command"))
        .transpose()?
        .unwrap_or_default();
    if mode == "-h" || mode == "--help" {
        print!("{USAGE}");
        return Ok(());
    }
    if mode == "-V" || mode == "--version" {
        println!("{} {}", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if !matches!(
        mode.as_str(),
        "" | "tech"
            | "index"
            | "indexed"
            | "indexed-tech"
            | "encode"
            | "binary"
            | "features"
            | "metric-features"
    ) {
        return Err(format!("unknown command '{mode}' (run with --help for usage)").into());
    }
    let index_path = PathBuf::from(args.next().unwrap_or_else(|| "folder-index.bin".into()));

    let filing_mode = if matches!(mode.as_str(), "tech" | "indexed-tech") {
        FilingMode::Technical
    } else {
        FilingMode::General
    };
    let raw = !matches!(
        mode.as_str(),
        "" | "metric-features" | "index" | "indexed" | "tech" | "indexed-tech"
    ) || env::var_os("JOT_RAW").is_some();
    let mut scorer = Scorer::load_encoder(&directory, filing_mode, raw)?;

    if mode == "index" {
        let mut line = String::new();
        io::stdin().read_line(&mut line)?;
        scorer.build_index(&serde_json::from_str(&line)?, &index_path)?;
        return Ok(());
    }
    let index = matches!(mode.as_str(), "indexed" | "indexed-tech")
        .then(|| scorer.open_index(&index_path))
        .transpose()?;
    let policy = (mode.is_empty() || index.is_some() || filing_mode == FilingMode::Technical)
        .then(|| Policy::load(&directory, filing_mode))
        .transpose()?;

    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let request: Request = serde_json::from_str(&line?)?;
        let result = match (mode.as_str(), &index, &policy) {
            ("binary", _, _) => {
                for value in scorer.model.encode(&query_text(&request)) {
                    out.write_all(&value.to_le_bytes())?;
                }
                continue;
            }
            ("encode", _, _) => json!(scorer.model.encode(&query_text(&request)).as_slice()),
            (_, Some(index), Some(policy)) => {
                json!(scorer.suggest_indexed(index, &request, policy)?)
            }
            (_, None, Some(policy)) => json!(scorer.suggest(&request, policy)?),
            _ => json!(scorer.features(&request)?),
        };
        writeln!(out, "{result}")?;
        out.flush()?;
    }
    out.flush()?;
    Ok(())
}
