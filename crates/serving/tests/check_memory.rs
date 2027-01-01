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
        // Muse Glimmer counts its memory without pictures here.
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

/// A checkpoint of metadata only is refused for its missing tensors, before anything that these tests look at.
fn has_weights(checkpoint: &Path) -> bool {
    std::fs::read_dir(checkpoint).unwrap().any(|e| e.unwrap().path().extension().is_some_and(|x| x == "safetensors"))
}

/// With image input off a start counts the key-value pool too, and `dgxer start` asks for that sum before it stops anything.
/// Reads the header of the packed file, not the weights.
#[test]
fn check_memory_prints_the_sum_with_image_input_off_too() {
    let (Some(real), Some(packed)) = (dgx_model::default_checkpoint_dir(), std::env::var_os("DGX_TEST_DGXW")) else {
        println!("skipped: set DGX_CHECKPOINT and DGX_TEST_DGXW to this build's checkpoint and packed weights");
        return;
    };
    if dgx_shapes::IS_MUSE || !has_weights(&real) {
        println!("skipped: needs a Qwen checkpoint with its weights");
        return;
    }
    let ask = |more: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_dgx-serve-cuda"))
            .arg("--check-memory")
            .arg("--packed")
            .arg(&packed)
            .arg("--checkpoint")
            .arg(&real)
            .args(more)
            .env("CUDA_VISIBLE_DEVICES", "")
            .output()
            .unwrap();
        assert!(out.status.success(), "{more:?}: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap()
    };
    let number = |text: &str, key: &str| -> Option<u64> { text.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix(" = ")?.parse().ok()) };

    let off = ask(&[]);
    let needed = number(&off, "memory_needed_bytes").unwrap_or_else(|| panic!("no sum with image input off: {off:?}"));
    let parts: u64 = off.lines().filter(|l| l.starts_with("memory_part_")).map(|l| l.rsplit(' ').next().unwrap().parse::<u64>().unwrap()).sum();
    assert_eq!(parts, needed, "{off}");
    assert!(number(&off, "memory_part_conversations").unwrap() > 0 && number(&off, "memory_part_images") == Some(0), "{off}");
    let on = ask(&["--vision"]);
    assert!(number(&on, "memory_needed_bytes").unwrap() > needed, "{on}");

    // A pool that no DGX Spark holds: the ways to get room, as a note while the weights fit, because such a start goes on.
    let weights: u64 = ["weights", "staging", "reserve"].iter().map(|p| number(&off, &format!("memory_part_{p}")).unwrap()).sum();
    let (is, other) = if dgx_loader::mem_available().unwrap() >= weights { ("memory_note", "memory_refusal") } else { ("memory_refusal", "memory_note") };
    let large = ask(&["--kv-tokens", "100000000"]);
    assert!(large.contains(&format!("{is} = not enough memory: ")) && large.contains(&format!("{is} = To get room:")) && !large.contains(other), "{large}");
    // With image input on it is refused.
    let large = ask(&["--kv-tokens", "100000000", "--vision"]);
    assert!(large.contains("memory_refusal = not enough memory for image input: ") && !large.contains("memory_note"), "{large}");
    println!("{off}");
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
    if has_weights(&real) {
        assert!(!as_it_is.contains("checkpoint shapes") && as_it_is.contains("x.dgxw"), "{as_it_is}");
    }
    println!("{changed}");
}

/// More lanes than copy drafts take are refused before anything is loaded: here before the packed file, which does not
/// exist, is opened.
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
    // From the error on: the line with the settings above it names the packed file every time.
    let error = |more: &[&str]| {
        let e = refusal_with(&checkpoint, more);
        e.find("\nError: ").map(|at| e[at..].to_string()).unwrap_or_else(|| panic!("{more:?}: no error in {e}"))
    };
    let refused = error(&["--lanes", "33"]);
    assert!(refused.contains(says) && !refused.contains("x.dgxw"), "{refused}");
    for allowed in [&["--lanes", "32"][..], &["--lanes", "33", "--no-copy"], &["--lanes", "33", "--copy-max-lanes", "33"]] {
        let other = error(allowed);
        assert!(!other.contains("copy drafts") && (other.contains("x.dgxw") || !has_weights(&checkpoint)), "{allowed:?}: {other}");
    }
}
