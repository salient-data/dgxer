//! `dgx-serve-cuda --check-memory` on a checkpoint that is not of the binary's model. CPU only: the binary exits
//! before any GPU call.

use std::path::Path;
use std::process::Command;

/// The stderr of the binary's `--check-memory` run on `checkpoint`, which must fail. The packed file does not exist.
fn refusal(checkpoint: &Path) -> String {
    refusal_with(checkpoint, &[])
}

/// [`refusal`] with further arguments.
fn refusal_with(checkpoint: &Path, more: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_dgx-serve-cuda"))
        // Muse Glimmer takes no pictures yet, and counts its memory without them too.
        .args(if dgx_shapes::IS_MUSE { &["--check-memory"][..] } else { &["--check-memory", "--vision"] })
        .args(["--packed", "/nowhere/x.dgxw", "--checkpoint"])
        .arg(checkpoint)
        .args(more)
        .env("CUDA_VISIBLE_DEVICES", "")
        .output()
        .unwrap();
    assert!(!out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn check_memory_refuses_another_models_checkpoint_as_a_start_does() {
    let Some(real) = dgx_model::default_checkpoint_dir() else {
        println!("skipped: set DGX_CHECKPOINT to this build's checkpoint");
        return;
    };
    // The checkpoint as it is, linked, but for one size in its config. The folder's name is the revision.
    let top = std::env::temp_dir().join(format!("dgx-check-memory-{}", std::process::id()));
    let other = top.join(real.file_name().unwrap());
    std::fs::create_dir_all(&other).unwrap();
    for entry in std::fs::read_dir(&real).unwrap() {
        let entry = entry.unwrap();
        if entry.file_name() != "config.json" {
            std::os::unix::fs::symlink(entry.path(), other.join(entry.file_name())).unwrap();
        }
    }
    let mut config: serde_json::Value = serde_json::from_slice(&std::fs::read(real.join("config.json")).unwrap()).unwrap();
    let size = &mut config["text_config"]["hidden_size"];
    *size = serde_json::json!(size.as_u64().expect("text_config.hidden_size") / 2);
    std::fs::write(other.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();

    let (as_it_is, changed) = (refusal(&real), refusal(&other));
    std::fs::remove_dir_all(&top).unwrap();
    assert!(changed.contains("checkpoint shapes") && changed.contains("hidden_size"), "{changed}");
    assert!(!as_it_is.contains("hidden_size"), "{as_it_is}");
    // With its weights, the real one gets past the model check and stops at the packed file that does not exist. A
    // checkpoint of metadata only is refused for its missing tensors.
    let weights = std::fs::read_dir(&real).unwrap().any(|e| e.unwrap().path().extension().is_some_and(|x| x == "safetensors"));
    if weights {
        assert!(!as_it_is.contains("checkpoint shapes") && as_it_is.contains("x.dgxw"), "{as_it_is}");
    }
    println!("{changed}");
}

/// More lanes than copy drafts take are refused before anything is loaded: here before
/// the checkpoint is read for its vocabulary.
#[test]
fn too_many_lanes_for_copy_drafts_are_refused_before_the_weights() {
    if dgx_shapes::IS_MUSE {
        println!("Muse Glimmer has no copy drafts");
        return;
    }
    let Some(checkpoint) = dgx_model::default_checkpoint_dir() else {
        println!("skipped: set DGX_CHECKPOINT to this build's checkpoint");
        return;
    };
    let says = "copy drafts take at most 32 lanes; 33 lanes need DGX_COPY=0";
    let refused = refusal_with(&checkpoint, &["--lanes", "33"]);
    assert!(refused.contains(says) && !refused.contains("real vocab"), "{refused}");
    for allowed in [&["--lanes", "32"][..], &["--lanes", "33", "--no-copy"]] {
        let other = refusal_with(&checkpoint, allowed);
        assert!(!other.contains("copy drafts take at most") && other.contains("real vocab"), "{allowed:?}: {other}");
    }
}
