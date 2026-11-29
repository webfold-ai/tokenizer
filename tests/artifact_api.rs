//! Public artifact-reader contracts over small, constructed vocabularies.

use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use tokenizer::artifact::Tokenizer;

struct Fixture(PathBuf);

impl Fixture {
    fn new(json: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "webfold-tokenizer-artifact-{}-{}.json",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .expect("create fixture");
        file.write_all(json.as_bytes()).expect("write fixture");
        Self(path)
    }

    fn load(&self) -> Tokenizer {
        Tokenizer::from_file(self.0.to_str().expect("fixture path"))
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn json_reader_preserves_merge_ranks_special_ids_and_text() {
    let fixture = Fixture::new(
        r#"{
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "use_regex": true},
            "added_tokens": [{"id": 3, "content": "<|endoftext|>", "special": true}],
            "model": {
                "type": "BPE",
                "vocab": {"a": 0, "b": 1, "ab": 2, "<|endoftext|>": 3},
                "merges": [["a", "b"]]
            }
        }"#,
    );
    let tok = fixture.load();
    assert_eq!(tok.vocab_size(), 4);
    assert_eq!(tok.special_id("<|endoftext|>"), Some(3));
    assert_eq!(tok.special_id("<missing>"), None);
    assert_eq!(tok.eos_id(), Some(3));
    let text = "ab<|endoftext|>ba";
    assert_eq!(tok.encode(text), [2, 3, 1, 0]);
    assert_eq!(tok.decode(&[2, 3, 1, 0]), text);
}

#[test]
fn json_reader_applies_metaspace_normalization_and_byte_fallback() {
    let fixture = Fixture::new(
        r#"{
            "normalizer": {"type": "Sequence", "normalizers": [
                {"type": "Prepend", "prepend": "▁"},
                {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
            ]},
            "pre_tokenizer": null,
            "decoder": {"type": "Sequence", "decoders": [
                {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
                {"type": "Strip", "content": " ", "start": 1, "stop": 0}
            ]},
            "model": {
                "type": "BPE", "byte_fallback": true, "unk_token": "<unk>",
                "vocab": {"▁": 0, "a": 1, "▁a": 2, "<0x62>": 3,
                          "<0xC3>": 4, "<0xA9>": 5, "<unk>": 6},
                "merges": ["▁ a"]
            }
        }"#,
    );
    let tok = fixture.load();
    assert_eq!(tok.encode("abé"), [2, 3, 4, 5]);
    assert_eq!(tok.decode(&[2, 3, 4, 5]), "abé");
}

#[test]
fn gguf_reader_uses_array_ids_and_control_tokens() {
    let tok = Tokenizer::from_gguf_parts(
        "gpt2",
        "gpt2",
        ["a", "b", "ab", "<|endoftext|>"].map(String::from).to_vec(),
        vec!["a b".into()],
        &[1, 1, 1, 3],
    );
    assert_eq!(tok.vocab_size(), 4);
    assert_eq!(tok.eos_id(), Some(3));
    assert_eq!(tok.encode("ab<|endoftext|>ba"), [2, 3, 1, 0]);
    assert_eq!(tok.decode(&[2, 3, 1, 0]), "ab<|endoftext|>ba");
}

#[test]
fn gguf_pretokenizer_family_controls_digit_boundaries() {
    let load = |pre| {
        Tokenizer::from_gguf_parts(
            "gpt2",
            pre,
            ["1", "2", "3", "12", "123"].map(String::from).to_vec(),
            vec!["1 2".into(), "12 3".into()],
            &[1; 5],
        )
    };
    assert_eq!(load("llama3").encode("123"), [4]);
    assert_eq!(load("qwen2").encode("123"), [0, 1, 2]);
}

#[test]
#[should_panic(expected = "is not a pre-tokenizer this build knows")]
fn unknown_gguf_pretokenizer_is_refused() {
    Tokenizer::from_gguf_parts("gpt2", "unknown-family", vec![], vec![], &[]);
}

#[test]
#[should_panic(expected = "only byte-level BPE")]
fn unsupported_gguf_model_is_refused() {
    Tokenizer::from_gguf_parts("llama", "gpt2", vec![], vec![], &[]);
}

#[test]
fn count_fold_remains_a_separate_root_api() {
    let mut tok = tokenizer::Tokenizer::new(2);
    tok.train("abc abc abc");
    assert_eq!(tok.decode(&tok.encode("abc")), "abc");
    assert_eq!(
        tok.predict(tok.context_hash(&[b'a' as u32, b'b' as u32])),
        Some(b'c' as u32)
    );
}
