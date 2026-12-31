//! Muse Glimmer's packed weight file, read by a reader of its own.

use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;

/// Entries of the packed file by name: place in the file, bytes. Read by the format's rules as written here, not with the loader.
pub struct Pack {
    file: File,
    pub entries: BTreeMap<String, (u64, usize)>,
}

impl Pack {
    pub fn open(path: &str) -> Self {
        let file = File::open(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let mut head = vec![0u8; 1 << 20];
        file.read_exact_at(&mut head, 0).unwrap();
        assert_eq!(&head[..8], b"DGXW0001", "{path}");
        let num = |at: usize, n: usize| head[at..at + n].iter().rev().fold(0u64, |v, b| v << 8 | *b as u64);
        assert!(num(8, 4) == 3 && num(12, 4) <= head.len() as u64);
        let (mut at, mut entries) = (156, BTreeMap::new());
        for _ in 0..num(152, 4) {
            let n = num(at, 2) as usize;
            let name = std::str::from_utf8(&head[at + 2..at + 2 + n]).unwrap().to_string();
            at += 2 + n;
            let region = num(88 + 16 * head[at] as usize, 8);
            entries.insert(name, (region + num(at + 1, 8), num(at + 9, 8) as usize));
            at += 17;
        }
        Pack { file, entries }
    }
    pub fn bytes(&self, name: &str) -> Vec<u8> {
        let (at, n) = *self.entries.get(name).unwrap_or_else(|| panic!("no entry {name}"));
        let mut v = vec![0u8; n];
        self.file.read_exact_at(&mut v, at).unwrap();
        v
    }
}
