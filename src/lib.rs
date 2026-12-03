//! Offline folder suggestions with model data loaded from a caller-provided directory.

mod classifier;
mod cli;
mod index;
mod model;

pub use classifier::{Classifier, FilingMode, FolderIndex, Request};

#[doc(hidden)]
pub use cli::run_cli;
