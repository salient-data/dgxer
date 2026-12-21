//! The `dgxer` command's library: recipes (named TOML files that hold every choice needed to build, prepare and
//! serve a model), their resolver and lock file, and the commands a recipe turns into.

pub mod lock;
pub mod plan;
pub mod readme;
pub mod recipe;
pub mod settings;
pub mod sha256;
pub mod store;
