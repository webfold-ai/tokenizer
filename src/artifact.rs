//! Readers for tokenizer JSON files and byte-level BPE metadata stored in GGUF.
//!
//! Adapted from the artifact reader introduced in tokenizer commit
//! 51310524325a057c933d532ffe77129558dfe5d0, originally moved from modelfold.
//! JSON is parsed through wirefold. The reader supports byte-level pre-tokenization,
//! metaspace normalization, byte fallback, ranked merges and declared special tokens.
//!
//! The JSON post-processor is not applied: callers must insert any required template,
//! beginning-of-sequence or end-of-sequence tokens themselves.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use apeiron::map::hashtrinity::Table;
use wirefold::codec::syntax::{Atom, SyntaxTerm};
use wirefold::codec::{parse_surface, Surface};

/// The SentencePiece space marker, U+2581 LOWER ONE EIGHTH BLOCK.
const SP_SPACE: &str = "\u{2581}";

/// The separator that joins a merge pair `(a, b)` into the single `Table` key `a ‖ SEP ‖ b`.
///
/// `Table`'s key must be one `Coord` value. A `(String, String)` tuple *is* `Coord`, but then every
/// probe has to materialize the tuple — which is the two `String` clones per probe the old
/// std-map-on-a-string-pair was paying inside the merge loop. Joining into one key lets a probe
/// write into a caller-owned buffer and allocate nothing at all (see [`Tokenizer::rank_of`]).
///
/// The encoding `(a, b) ↦ a ‖ SEP ‖ b` is **injective whenever SEP occurs in neither piece**: the
/// first SEP in the joined key then splits it back uniquely. That side condition is not assumed — it
/// is asserted for every merge pair at load ([`Tokenizer::from_file`]), so a vocabulary that violated
/// it would fail loudly rather than alias two merges. U+0000 is the right choice: in a byte-level
/// regime the pieces are `bytes_to_unicode` chars, whose alphabet starts at U+0021, and in the
/// SentencePiece regime a NUL byte is spelled `<0x00>`, five printable chars.
const RANK_SEP: char = '\u{0}';

/// The pre-tokenization split the checkpoint declares. `Gpt2` is `ByteLevel(use_regex)` (SmolLM/Llama);
/// `Cl100k` is the `Split` with the GPT-4 regex (Qwen) where a letter run absorbs one preceding
/// non-letter char; `Metaspace` is the SentencePiece regime (`pre_tokenizer: null` + a `▁` normalizer),
/// where there is no split at all and the whole span is one word. Together these cover essentially
/// every current BPE model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PreTok {
    Gpt2 {
        individual_digits: bool,
    },
    /// `digit_cap` is the `\p{N}` quantifier's upper bound, READ from the JSON's own regex text,
    /// not assumed. Qwen's cl100k pattern is bare `\p{N}` (cap 1, single digit); LFM2/Llama-3's is
    /// `\p{N}{1,3}` (cap 3). Confirmed the divergence for real: on `LiquidAI/LFM2.5-230M`,
    /// hardcoding cap 1 here split "189" into "1"/"8"/"9" (ids 526,533,534) where the real
    /// tokenizer emits one id (3405) — every occurrence of a 3-digit run in held-out text, verified
    /// against a live `transformers.AutoTokenizer`, 2026-08-13.
    Cl100k {
        digit_cap: usize,
        /// The letter class carries `\p{M}`: combining marks group with the letters they modify
        /// (the qwen35/qwen4 regex `[\p{L}\p{M}]`). False keeps the plain `\p{L}` behavior.
        marks: bool,
        /// A pre-split piece that IS a vocabulary token is emitted as its own id, skipping the
        /// BPE merges — llama.cpp's `ignore_merges` (qwen4 sets it; llama-vocab.cpp,
        /// `LLAMA_VOCAB_PRE_TYPE_QWEN35` + `ignore_merges = true`).
        ignore_merges: bool,
    },
    Metaspace,
}

/// A normalizer stage. Only the two SentencePiece stages are modelled; `NFC`/`NFKC` and friends parse
/// to nothing — which is exactly what the byte-level regimes already assumed, so they are unchanged.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Norm {
    Prepend(String),
    Replace { from: String, to: String },
}

/// A decoder stage, read off `decoder`. `ByteLevel` is the GPT-2 inverse (the historical path, and the
/// default when nothing parses); the rest are the SentencePiece chain.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Dec {
    ByteLevel,
    Replace {
        from: String,
        to: String,
    },
    ByteFallback,
    Fuse,
    Strip {
        content: char,
        start: usize,
        stop: usize,
    },
}

/// A loaded BPE tokenizer: vocab (token → id), merge ranks, special tokens, the byte↔unicode maps, the
/// declared normalizer/decoder chains, and the pre-tokenization regime.
pub struct Tokenizer {
    vocab: Table<String, u32>,
    id_to_tok: Vec<String>,
    /// merge ranks, keyed by the pair joined with [`RANK_SEP`] — see that constant for why the key is
    /// one string and not the `(String, String)` tuple.
    ranks: Table<String, u32>,
    specials: Vec<(String, u32)>,
    b2u: [char; 256],
    /// The inverse of `b2u`, as a **dense array indexed by the char itself**, not a map. `b2u` is a
    /// bijection onto 256 chars that all land below U+0144, so the char *is* its own address and the
    /// inverse needs no key, no fold and no probe — `Regen`'s "the address is the key" taken to the
    /// case where the address is already dense. Indices outside the alphabet hold `None`.
    u2b: Box<[Option<u8>]>,
    pre: PreTok,
    norms: Vec<Norm>,
    decs: Vec<Dec>,
    /// `model.byte_fallback` **and** a regime where the symbols are raw text — a piece with no vocab
    /// entry then becomes its `<0xNN>` bytes. Off for byte-level checkpoints; see `from_file`.
    byte_fallback: bool,
    /// ids of `<0x00>`..`<0xFF>`, when `byte_fallback` applies and the vocab declares them.
    byte_tok: [Option<u32>; 256],
    /// id of `model.unk_token` — the last resort before a piece would be dropped. Same gate.   CITATION-EXEMPT: a HuggingFace tokenizer JSON field, not a declaration
    unk_id: Option<u32>,
}

/// Read the pre-tokenizer regime from the config: no pre-tokenizer **and** a `▁` normalizer →
/// `Metaspace` (SentencePiece/Llama-2); a `Split` with an explicit `Regex` → `Cl100k`; otherwise
/// `ByteLevel(use_regex)` = GPT-2, with `individual_digits` if a `Digits` stage precedes it.
fn detect_pretok(t: &SyntaxTerm, norms: &[Norm]) -> PreTok {
    let mut split_regex_pattern: Option<String> = None;
    let mut individual_digits = false;
    let pt_absent = matches!(field(t, "pre_tokenizer"), None | Some(SyntaxTerm::Nb));
    let metaspace_norm = norms.iter().any(|n| match n {
        Norm::Prepend(p) => p == SP_SPACE,
        Norm::Replace { from, to } => from == " " && to == SP_SPACE,
    });
    if pt_absent && metaspace_norm {
        return PreTok::Metaspace;
    }
    // A `Split` stage whose pattern is a literal `" "` STRING (not a `Regex`) is a no-op once a
    // metaspace normalizer has already run: the normalizer replaces every ASCII space with "▁"
    // BEFORE the pre-tokenizer sees the text, so a literal-space Split can never match anything.
    let literal_space_split_noop = {
        let mut only_literal_split = true;
        let mut saw_any_stage = false;
        if let Some(pt) = field(t, "pre_tokenizer") {
            let stages = match field(pt, "pretokenizers") {
                Some(SyntaxTerm::Fourth(v)) => v.clone(),
                _ => vec![pt.clone()],
            };
            for p in &stages {
                saw_any_stage = true;
                let is_literal_space_split = field(p, "type").and_then(as_str) == Some("Split")
                    && field(p, "pattern")
                        .and_then(|x| field(x, "String"))
                        .and_then(as_str)
                        == Some(" ");
                if !is_literal_space_split {
                    only_literal_split = false;
                }
            }
        }
        saw_any_stage && only_literal_split
    };
    if literal_space_split_noop && metaspace_norm {
        return PreTok::Metaspace;
    }
    if let Some(pt) = field(t, "pre_tokenizer") {
        let stages = match field(pt, "pretokenizers") {
            Some(SyntaxTerm::Fourth(v)) => v.clone(),
            _ => vec![pt.clone()],
        };
        for p in &stages {
            match field(p, "type").and_then(as_str) {
                Some("Split") => {
                    if let Some(re) = field(p, "pattern")
                        .and_then(|x| field(x, "Regex"))
                        .and_then(as_str)
                    {
                        split_regex_pattern = Some(re.to_string());
                    }
                }
                Some("Digits") => {
                    individual_digits = matches!(
                        field(p, "individual_digits"),
                        Some(SyntaxTerm::B(Atom::Bool(true)))
                    );
                }
                _ => {}
            }
        }
    }
    if let Some(pattern) = split_regex_pattern {
        PreTok::Cl100k {
            digit_cap: digit_quantifier_cap(&pattern),
            // read off the declared regex text, same rule as `digit_cap`: the qwen35/qwen4
            // pattern is the cl100k one with `[\p{L}\p{M}]`
            marks: pattern.contains("\\p{M}"),
            // tokenizer.json's top-level `ignore_merges` is not consulted here: the JSON-side
            // consumers of this build read it as false (no measured checkpoint needed it).
            ignore_merges: false,
        }
    } else {
        PreTok::Gpt2 { individual_digits }
    }
}

/// Read the upper bound on a digit run from the declared regex quantifier.
/// A missing or unrecognized bound uses one digit per run.
fn digit_quantifier_cap(pattern: &str) -> usize {
    let needle = "\\p{N}{1,";
    if let Some(start) = pattern.find(needle) {
        let rest = &pattern[start + needle.len()..];
        if let Some(end) = rest.find('}') {
            if let Ok(n) = rest[..end].parse::<usize>() {
                return n.max(1);
            }
        }
    }
    1
}

fn field<'a>(t: &'a SyntaxTerm, k: &str) -> Option<&'a SyntaxTerm> {
    match t {
        SyntaxTerm::Bu(v) => v.iter().find(|(kk, _)| kk == k).map(|(_, x)| x),
        _ => None,
    }
}
fn as_str(t: &SyntaxTerm) -> Option<&str> {
    match t {
        SyntaxTerm::B(Atom::Str(s)) => Some(s),
        _ => None,
    }
}
fn as_u32(t: &SyntaxTerm) -> Option<u32> {
    match t {
        SyntaxTerm::B(Atom::Num(s)) => s.parse().ok(),
        _ => None,
    }
}

/// Re-decode a string that carries **one Latin-1 char per UTF-8 byte** back into real scalars:
/// `Ġ` spelled as the two chars U+00C4 U+00A0 becomes the one char U+0120.
///
/// **Do not apply this to [`parse_surface`] output.** It exists for input that is genuinely
/// byte-per-char. `parse_surface` used to be such a source — its JSON string reader widened each
/// byte to a `char` — and this shim was how the loader repaired the damage. That reader now
/// accumulates bytes and decodes UTF-8 once at the end, so it already yields real scalars, and
/// running this over them is a *second* decode: on Qwen2.5's vocabulary 6264 of 151643 keys are
/// silently rewritten (`Ã©`, the `bytes_to_unicode` spelling of `é`'s two UTF-8 bytes, collapses to
/// the single char `é`) and 91 groups of distinct tokens alias onto one key. The byte-level regime
/// never *wanted* bytes-as-chars — `bytes_to_unicode`'s alphabet is 256 Unicode scalars, which is
/// exactly what a correct JSON reader hands over.
pub fn undo_latin1(s: &str) -> String {
    if s.chars().all(|c| (c as u32) < 256) {
        String::from_utf8(s.chars().map(|c| c as u8).collect()).unwrap_or_else(|_| s.to_string())
    } else {
        s.to_string()
    }
}

/// The GPT-2 reversible byte→unicode map: printable bytes map to themselves, the rest to U+0100+n,
/// so every byte is a single printable char (the `Ġ`=space you see in the vocab).
fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = Vec::new();
    bs.extend((b'!' as u32)..=(b'~' as u32));
    bs.extend(0xA1u32..=0xAC);
    bs.extend(0xAEu32..=0xFF);
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..256 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs.iter()) {
        out[*b as usize] = char::from_u32(*c).unwrap();
    }
    out
}

/// `Replace`'s literal pattern (`{"String": " "}`) and its replacement, if both are present.
fn replace_pair(t: &SyntaxTerm) -> Option<(String, String)> {
    let from = field(t, "pattern")
        .and_then(|p| field(p, "String"))
        .and_then(as_str)?;
    let to = field(t, "content").and_then(as_str)?;
    Some((from.to_string(), to.to_string()))
}

/// Lift the `normalizer` stage tree. A `Sequence` flattens; anything we do not model (`NFC`, …)
/// contributes nothing, which is the behaviour the byte-level regimes have always had.
fn parse_norm(t: &SyntaxTerm) -> Vec<Norm> {
    match field(t, "type").and_then(as_str) {
        Some("Sequence") => match field(t, "normalizers") {
            Some(SyntaxTerm::Fourth(v)) => v.iter().flat_map(parse_norm).collect(),
            _ => Vec::new(),
        },
        Some("Prepend") => field(t, "prepend")
            .and_then(as_str)
            .map(|s| vec![Norm::Prepend(s.to_string())])
            .unwrap_or_default(),
        Some("Replace") => replace_pair(t)
            .map(|(from, to)| vec![Norm::Replace { from, to }])
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// Lift the `decoder` stage tree, same discipline as [`parse_norm`].
fn parse_dec(t: &SyntaxTerm) -> Vec<Dec> {
    match field(t, "type").and_then(as_str) {
        Some("Sequence") => match field(t, "decoders") {
            Some(SyntaxTerm::Fourth(v)) => v.iter().flat_map(parse_dec).collect(),
            _ => Vec::new(),
        },
        Some("ByteLevel") => vec![Dec::ByteLevel],
        Some("ByteFallback") => vec![Dec::ByteFallback],
        Some("Fuse") => vec![Dec::Fuse],
        Some("Replace") => replace_pair(t)
            .map(|(from, to)| vec![Dec::Replace { from, to }])
            .unwrap_or_default(),
        Some("Strip") => {
            let content = field(t, "content")
                .and_then(as_str)
                .and_then(|s| s.chars().next())
                .unwrap_or(' ');
            let start = field(t, "start").and_then(as_u32).unwrap_or(0) as usize;
            let stop = field(t, "stop").and_then(as_u32).unwrap_or(0) as usize;
            vec![Dec::Strip {
                content,
                start,
                stop,
            }]
        }
        _ => Vec::new(),
    }
}

/// A minimal binary min-heap over packed `(rank << 32) | pos` keys — the BPE merge queue, so a merge
/// costs a `log n` sift instead of a full rescan. Not the standard library's priority queue: the
/// trinity rule keeps std containers out of the fold libs and `apeiron::map::hashtrinity::Table` has no
/// ordered/priority face, so the twenty lines live here. Packing means the queue never touches a
/// `String`.
///
/// LOOP-EXEMPT: a priority queue is an ORDER, not a fold. `Table` is keyed retrieval with no ordering
/// face at all, so there is nothing here to convert to; the structure is written out in full above
/// rather than imported.
struct MergeQueue(Vec<u64>);

impl MergeQueue {
    fn with_capacity(n: usize) -> MergeQueue {
        MergeQueue(Vec::with_capacity(n))
    }
    fn push(&mut self, rank: u32, pos: usize) {
        let h = &mut self.0;
        h.push(((rank as u64) << 32) | pos as u64);
        let mut i = h.len() - 1;
        while i > 0 {
            let p = (i - 1) / 2;
            if h[p] <= h[i] {
                break;
            }
            h.swap(p, i);
            i = p;
        }
    }
    /// Pop the lowest `(rank, pos)` — HuggingFace's tie-break: lowest rank first, then leftmost.
    fn pop(&mut self) -> Option<(u32, usize)> {
        let h = &mut self.0;
        let top = *h.first()?;
        let last = h.pop().expect("non-empty");
        if !h.is_empty() {
            h[0] = last;
            let n = h.len();
            let mut i = 0;
            loop {
                let (l, r) = (2 * i + 1, 2 * i + 2);
                let mut m = i;
                if l < n && h[l] < h[m] {
                    m = l;
                }
                if r < n && h[r] < h[m] {
                    m = r;
                }
                if m == i {
                    break;
                }
                h.swap(i, m);
                i = m;
            }
        }
        Some(((top >> 32) as u32, (top & 0xffff_ffff) as usize))
    }
}

impl Tokenizer {
    /// Load a HuggingFace `tokenizer.json`.   CITATION-EXEMPT: HuggingFace `tokenizers` artifact, a data file, not a repo path
    pub fn from_file(path: &str) -> Tokenizer {
        let raw = std::fs::read_to_string(path).unwrap_or_else(|_| panic!("read {path}"));
        let t = parse_surface(Surface::Json, &raw).expect("parse tokenizer.json");
        let model = field(&t, "model").expect("tokenizer.json: model");

        // The fold on both tables is `insert_with(key, value, apeiron::map::hashtrinity::set)`: `f(new, old) = new`,
        // i.e. LAST-WINS, which is what a JSON object and a rank-ordered merge list already mean and
        // exactly what the std map's `insert` did here. Nothing is accumulated, so no other `f`
        // applies — but unlike `insert` the merge is explicit, so an accumulating face is one `f` away.
        let vsize = match field(model, "vocab") {
            Some(SyntaxTerm::Bu(v)) => v.len(),
            _ => 0,
        };
        let mut vocab: Table<String, u32> = Table::with_capacity(vsize);
        if let Some(SyntaxTerm::Bu(v)) = field(model, "vocab") {
            for (k, val) in v {
                if let Some(id) = as_u32(val) {
                    vocab.insert_with(k.clone(), id, apeiron::map::hashtrinity::set);
                }
            }
        }

        // merges: either "a b" strings (classic) or [a, b] pairs (newer). Index = rank.
        let msize = match field(model, "merges") {
            Some(SyntaxTerm::Fourth(ms)) => ms.len(),
            _ => 0,
        };
        let mut ranks: Table<String, u32> = Table::with_capacity(msize);
        if let Some(SyntaxTerm::Fourth(ms)) = field(model, "merges") {
            for (rank, m) in ms.iter().enumerate() {
                let (a, b) = match m {
                    SyntaxTerm::B(Atom::Str(s)) => {
                        let mut it = s.splitn(2, ' ');
                        (
                            it.next().unwrap_or("").to_string(),
                            it.next().unwrap_or("").to_string(),
                        )
                    }
                    SyntaxTerm::Fourth(p) if p.len() == 2 => (
                        as_str(&p[0]).unwrap_or("").to_string(),
                        as_str(&p[1]).unwrap_or("").to_string(),
                    ),
                    _ => continue,
                };
                // The side condition that makes `a ‖ SEP ‖ b` injective (see `RANK_SEP`). Checked, not
                // assumed: without it two different merges could alias onto one rank.
                assert!(
                    !a.contains(RANK_SEP) && !b.contains(RANK_SEP),
                    "{path}: merge {rank} piece contains U+0000, which the rank key uses as its separator"
                );
                let mut key = String::with_capacity(a.len() + 1 + b.len());
                key.push_str(&a);
                key.push(RANK_SEP);
                key.push_str(&b);
                ranks.insert_with(key, rank as u32, apeiron::map::hashtrinity::set);
            }
        }

        let maxid = vocab.iter().map(|(_, &id)| id).max().unwrap_or(0) as usize;
        let mut id_to_tok = vec![String::new(); maxid + 1];
        for (k, &id) in vocab.iter() {
            if (id as usize) < id_to_tok.len() {
                id_to_tok[id as usize] = k.clone();
            }
        }

        // special (added) tokens — matched literally in the raw text, decoded to their content.
        let mut specials = Vec::new();
        if let Some(SyntaxTerm::Fourth(ats)) = field(&t, "added_tokens") {
            for at in ats {
                if let (Some(id), Some(c)) = (
                    field(at, "id").and_then(as_u32),
                    field(at, "content").and_then(as_str),
                ) {
                    let c = c.to_string();
                    specials.push((c.clone(), id));
                    if (id as usize) >= id_to_tok.len() {
                        id_to_tok.resize((id as usize) + 1, String::new());
                    }
                    id_to_tok[id as usize] = c;
                }
            }
        }
        specials.sort_by_key(|a| std::cmp::Reverse(a.0.len())); // longest-match first

        let norms = field(&t, "normalizer").map(parse_norm).unwrap_or_default();
        let pre = detect_pretok(&t, &norms);

        // The decoder must invert the encoder we actually run — a chain that does not match the
        // pre-tokenization regime yields self-inconsistent text, which is worse than a wrong-but-
        // reversible one. So the declared chain is used only where we also run the matching encoder
        // (SentencePiece); every byte-level checkpoint keeps `ByteLevel`, its exact historical path.
        let mut decs = if pre == PreTok::Metaspace {
            field(&t, "decoder").map(parse_dec).unwrap_or_default()
        } else {
            Vec::new()
        };
        if decs.is_empty() {
            decs = vec![Dec::ByteLevel];
        }

        // byte fallback: `<0x00>`..`<0xFF>` are ordinary vocab entries the model reserves for raw bytes.
        // It only means anything where the symbols ARE the text's bytes. In a byte-level regime they
        // live in the `b2u` alphabet instead, so decomposing one would splice that *marker's* UTF-8
        // into the stream rather than the text's — so it stays off there, exactly as it always was.
        let byte_fallback = pre == PreTok::Metaspace
            && matches!(
                field(model, "byte_fallback"),
                Some(SyntaxTerm::B(Atom::Bool(true)))
            );
        let mut byte_tok = [None; 256];
        if byte_fallback {
            for (b, slot) in byte_tok.iter_mut().enumerate() {
                *slot = vocab.get(&format!("<{:#04X}>", b as u8)).copied();
            }
        }
        let unk_id = (pre == PreTok::Metaspace)
            .then(|| {
                field(model, "unk_token")
                    .and_then(as_str)
                    .and_then(|u| vocab.get(&u.to_string()).copied())
            })
            .flatten();

        let b2u = bytes_to_unicode();
        // Invert the bijection into a dense array sized by its own image — no map, no fold, no probe.
        let span = b2u.iter().map(|&c| c as usize).max().unwrap_or(0) + 1;
        let mut u2b = vec![None; span].into_boxed_slice();
        for (b, &c) in b2u.iter().enumerate() {
            u2b[c as usize] = Some(b as u8);
        }
        Tokenizer {
            vocab,
            id_to_tok,
            ranks,
            specials,
            b2u,
            u2b,
            pre,
            norms,
            decs,
            byte_fallback,
            byte_tok,
            unk_id,
        }
    }

    /// The merge rank of the adjacent pair `(a, b)`, if the table declares one.
    ///
    /// `key` is a caller-owned scratch buffer, reused across every probe of one word, so the whole
    /// merge loop allocates **nothing**: the tuple-keyed map this replaced had to clone both `String`s
    /// on every probe — including the probes that miss, which are most of them.
    #[inline]
    fn rank_of(&self, a: &str, b: &str, key: &mut String) -> Option<u32> {
        key.clear();
        key.push_str(a);
        key.push(RANK_SEP);
        key.push_str(b);
        self.ranks.get(key).copied()
    }

    /// Apply the declared normalizer chain — for SentencePiece, `Prepend "▁"` then `Replace " " → "▁"`.
    /// Only the SentencePiece encoder calls this, so the byte-level regimes are untouched by it.
    /// `Prepend` is a no-op on empty input; HuggingFace guards it the same way.
    fn normalize(&self, text: &str) -> String {
        let mut out = text.to_string();
        for n in &self.norms {
            match n {
                Norm::Prepend(p) => {
                    if !out.is_empty() {
                        out.insert_str(0, p);
                    }
                }
                Norm::Replace { from, to } => {
                    if !from.is_empty() {
                        out = out.replace(from.as_str(), to.as_str());
                    }
                }
            }
        }
        out
    }

    /// The end-of-turn token id, if the vocabulary declares one — searched among the added
    /// (special) tokens by the conventional names, chat end-of-turn first. What
    /// `tests/end_to_end_chat.rs` gates on (`finish_reason == "stop"` needs the eos wired).   CITATION-EXEMPT: deleted by `d84bda3`, 25 crates → 12
    /// The id of a named special token, or `None` if this vocabulary has no such token. The
    /// presence of one is how a chat DIALECT is detected — `<|start_header_id|>` is in Llama 3's
    /// vocabulary and in no other family's — so this is a membership test, not a lookup that is
    /// expected to succeed.
    pub fn special_id(&self, name: &str) -> Option<u32> {
        self.specials
            .iter()
            .find(|(c, _)| c.as_str() == name)
            .map(|(_, id)| *id)
    }

    pub fn eos_id(&self) -> Option<usize> {
        [
            "<|im_end|>",
            "<|eot_id|>",
            "<|endoftext|>",
            "</s>",
            "<|end|>",
        ]
        .iter()
        .find_map(|name| {
            self.specials
                .iter()
                .find(|(c, _)| c.as_str() == *name)
                .map(|(_, id)| *id as usize)
        })
    }

    /// Number of ids (max id + 1).
    pub fn vocab_size(&self) -> usize {
        self.id_to_tok.len()
    }

    /// Encode text → token ids. Special tokens are split out first (longest-match), the rest goes
    /// through the pre-tokenizer + BPE.
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::new();
        self.encode_into(text, &mut out);
        out
    }

    fn encode_into(&self, text: &str, out: &mut Vec<usize>) {
        if text.is_empty() {
            return;
        }
        let mut hit: Option<(usize, usize, u32)> = None; // (byte-pos, len, id)
        for (c, id) in &self.specials {
            if let Some(p) = text.find(c.as_str()) {
                if hit.is_none_or(|(bp, _, _)| p < bp) {
                    hit = Some((p, c.len(), *id));
                }
            }
        }
        if let Some((p, len, id)) = hit {
            self.bpe_span(&text[..p], out);
            out.push(id as usize);
            self.encode_into(&text[p + len..], out);
        } else {
            self.bpe_span(text, out);
        }
    }

    fn bpe_span(&self, text: &str, out: &mut Vec<usize>) {
        if self.pre == PreTok::Metaspace {
            return self.bpe_span_metaspace(text, out);
        }
        let pieces = match self.pre {
            PreTok::Cl100k {
                digit_cap,
                marks,
                ignore_merges,
            } => {
                let pieces = pretokenize_cl100k(text, digit_cap, marks);
                // `ignore_merges` (llama.cpp, qwen4): a piece that IS a vocabulary token is
                // emitted as its own id without merges; only pieces the vocab does not hold go
                // through BPE (llama-vocab.cpp: `text_to_token(word) != LLAMA_TOKEN_NULL`).
                if ignore_merges {
                    for piece in pieces {
                        if let Some(&id) = self.vocab.get(&piece) {
                            out.push(id as usize);
                        } else {
                            let mut sym = self.init_syms_bytes(&piece);
                            self.merge(&mut sym);
                            for s in sym {
                                self.push_piece(s, out);
                            }
                        }
                    }
                    return;
                }
                pieces
            }
            PreTok::Gpt2 { individual_digits } => pretokenize_gpt2(text, individual_digits),
            PreTok::Metaspace => unreachable!("handled above"),
        };
        for piece in pieces {
            let mut sym = self.init_syms_bytes(&piece);
            self.merge(&mut sym);
            for s in sym {
                self.push_piece(s, out);
            }
        }
    }

    /// The initial BPE symbols of one byte-level piece: one `b2u` char per byte.
    fn init_syms_bytes(&self, piece: &str) -> Vec<String> {
        piece
            .bytes()
            .map(|b| self.b2u[b as usize].to_string())
            .collect()
    }

    /// The initial BPE symbols of one already-normalized SentencePiece span: one char each, with a
    /// char the vocab does not know decomposed to its `<0xNN>` bytes (then `<unk>`) right here.
    fn init_syms_sp(&self, norm: &str) -> Vec<String> {
        let mut sym: Vec<String> = Vec::with_capacity(norm.len());
        for ch in norm.chars() {
            // `Table` has no `contains_key`; occupancy is `get(..).is_some()`. The symbol is built
            // owned either way — the vocab-hit branch pushed it, and it is what a miss inspects.
            let s = ch.to_string();
            if self.vocab.get(&s).is_some() {
                sym.push(s);
            } else {
                self.fallback_syms(&s, &mut sym);
            }
        }
        sym
    }

    /// Benchmark hook for `examples/trinity_tok.rs`: the initial symbol lists the merge loop starts
    /// from, one per BPE word, for `text`. Shares `init_syms_*` with the real encoder, so the A/B
    /// replays the encoder's actual key stream at its actual shape. Not part of the serving surface.
    #[doc(hidden)]
    pub fn bench_words(&self, text: &str) -> Vec<Vec<String>> {
        if self.pre == PreTok::Metaspace {
            let norm = self.normalize(text);
            return if norm.is_empty() {
                Vec::new()
            } else {
                vec![self.init_syms_sp(&norm)]
            };
        }
        let pieces = match self.pre {
            PreTok::Cl100k {
                digit_cap,
                marks,
                ignore_merges: _,
            } => pretokenize_cl100k(text, digit_cap, marks),
            PreTok::Gpt2 { individual_digits } => pretokenize_gpt2(text, individual_digits),
            PreTok::Metaspace => unreachable!("handled above"),
        };
        pieces.iter().map(|p| self.init_syms_bytes(p)).collect()
    }

    /// Benchmark hook, as above: the two loaded tables as flat pair lists — `(piece, id)` for the
    /// vocab, `((a, b), rank)` for the merges — so an A/B can build a std map and a `Table` from the
    /// SAME data in one binary. Also the collision audit: `ranks` is keyed on `a ‖ RANK_SEP ‖ b`, and
    /// splitting the key back at that separator is exactly the injectivity claim, so a caller that
    /// re-derives the pairs and finds a duplicate has falsified it. Not part of the serving surface.
    #[doc(hidden)]
    #[allow(clippy::type_complexity)]
    pub fn bench_tables(&self) -> (Vec<(String, u32)>, Vec<((String, String), u32)>) {
        let v = self.vocab.iter().map(|(k, &id)| (k.clone(), id)).collect();
        let r = self
            .ranks
            .iter()
            .map(|(k, &rank)| {
                let (a, b) = k
                    .split_once(RANK_SEP)
                    .expect("rank key carries its separator");
                ((a.to_string(), b.to_string()), rank)
            })
            .collect();
        (v, r)
    }

    /// Whether this checkpoint's merge loop is the queued (SentencePiece, one word per span) one.
    #[doc(hidden)]
    pub fn bench_is_metaspace(&self) -> bool {
        self.pre == PreTok::Metaspace
    }

    /// SentencePiece/Llama-2: there is no pre-tokenizer, so the **whole span** is one BPE word. The
    /// normalizer has already turned every space into `▁`; the initial symbols are single chars, and a
    /// char the vocab does not know decomposes to its `<0xNN>` bytes right here — which is what makes a
    /// silently-dropped piece impossible.
    fn bpe_span_metaspace(&self, text: &str, out: &mut Vec<usize>) {
        let norm = self.normalize(text);
        if norm.is_empty() {
            return;
        }
        let mut sym = self.init_syms_sp(&norm);
        self.merge_queued(&mut sym);
        for s in sym {
            self.push_piece(s, out);
        }
    }

    /// The `<0xNN>` decomposition of a piece the vocab does not know, as symbols. All-or-nothing: if any
    /// byte lacks a token the piece falls to `<unk>` instead, exactly as HuggingFace's BPE does.
    fn fallback_syms(&self, s: &str, sym: &mut Vec<String>) {
        if self.byte_fallback && s.bytes().all(|b| self.byte_tok[b as usize].is_some()) {
            sym.extend(s.bytes().map(|b| format!("<{b:#04X}>")));
        } else if let Some(u) = self.unk_id {
            sym.push(self.id_to_tok[u as usize].clone());
        }
    }

    /// Resolve one merged symbol to an id. The vocab is the fast path; a miss decomposes to
    /// byte-fallback tokens, then to `<unk>` — so in the SentencePiece regime a piece can never be
    /// silently dropped. Both fallbacks are off in the byte-level regimes (see `from_file`), where the
    /// symbols are `b2u` chars that a GPT-2-family vocab always contains, so this is their historical
    /// "look it up, else drop", unchanged.
    ///
    /// Takes the symbol **owned**: a `Table<String, _>` probe needs a `&String`, and the merge already
    /// produced one — so passing it by value costs nothing where borrowing it would have forced a
    /// re-allocation per emitted token.
    fn push_piece(&self, s: String, out: &mut Vec<usize>) {
        if let Some(&id) = self.vocab.get(&s) {
            out.push(id as usize);
            return;
        }
        if self.byte_fallback {
            if let Some(ids) = s
                .bytes()
                .map(|b| self.byte_tok[b as usize])
                .collect::<Option<Vec<u32>>>()
            {
                out.extend(ids.into_iter().map(|i| i as usize));
                return;
            }
        }
        if let Some(u) = self.unk_id {
            out.push(u as usize);
        }
    }

    /// BPE over one word, priority-queue driven: pop the lowest-rank (then leftmost) adjacent pair,
    /// merge it, push the two pairs it creates. The symbols live in a doubly-linked list over the
    /// original `Vec`, so a merge is O(1) plus the sift. [`merge`]'s full rescan is O(n²), which is fine
    /// for a pre-tokenized piece of a few chars but not for the SentencePiece regime, where one "word"
    /// is the entire span — a 128k-token prompt.
    fn merge_queued(&self, sym: &mut Vec<String>) {
        let n = sym.len();
        if n < 2 {
            return;
        }
        let mut next: Vec<i64> = (0..n as i64)
            .map(|i| if i + 1 < n as i64 { i + 1 } else { -1 })
            .collect();
        let mut prev: Vec<i64> = (0..n as i64).map(|i| i - 1).collect();
        let mut dead = vec![false; n];
        let mut q = MergeQueue::with_capacity(n);
        let mut key = String::new();
        for i in 0..n - 1 {
            if let Some(r) = self.rank_of(&sym[i], &sym[i + 1], &mut key) {
                q.push(r, i);
            }
        }
        while let Some((rank, i)) = q.pop() {
            if dead[i] || next[i] < 0 {
                continue;
            }
            let j = next[i] as usize;
            // Re-validate: a queue entry expires when either side has since been merged into something
            // else. Comparing the *current* pair's rank against the entry's is HuggingFace's own check.
            if self.rank_of(&sym[i], &sym[j], &mut key) != Some(rank) {
                continue;
            }
            let tail = std::mem::take(&mut sym[j]);
            sym[i].push_str(&tail);
            dead[j] = true;
            let k = next[j];
            next[i] = k;
            if k >= 0 {
                prev[k as usize] = i as i64;
                if let Some(r) = self.rank_of(&sym[i], &sym[k as usize], &mut key) {
                    q.push(r, i);
                }
            }
            let p = prev[i];
            if p >= 0 {
                if let Some(r) = self.rank_of(&sym[p as usize], &sym[i], &mut key) {
                    q.push(r, p as usize);
                }
            }
        }
        // Walk the list back into a dense vector. Index 0 is never merged away (a merge only kills
        // `next[i]`, which is strictly greater than `i`), so it is always the head.
        let mut outv = Vec::with_capacity(n);
        let mut cur = 0i64;
        while cur >= 0 {
            outv.push(std::mem::take(&mut sym[cur as usize]));
            cur = next[cur as usize];
        }
        *sym = outv;
    }

    fn merge(&self, sym: &mut Vec<String>) {
        let mut key = String::new();
        while sym.len() >= 2 {
            let mut best: Option<(usize, u32)> = None;
            for i in 0..sym.len() - 1 {
                if let Some(r) = self.rank_of(&sym[i], &sym[i + 1], &mut key) {
                    if best.is_none_or(|(_, br)| r < br) {
                        best = Some((i, r));
                    }
                }
            }
            let Some((i, _)) = best else { break };
            sym[i] = format!("{}{}", sym[i], sym[i + 1]);
            sym.remove(i + 1);
        }
    }

    /// Decode ids → text by running the decoder chain the config declares. For a byte-level checkpoint
    /// that chain is the single `ByteLevel` stage — the historical behaviour, unchanged. For
    /// SentencePiece it is `Replace "▁"→" "` → `ByteFallback` → `Fuse` → `Strip " " 1 0`.
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut toks: Vec<String> = ids
            .iter()
            .filter_map(|&id| self.id_to_tok.get(id))
            .cloned()
            .collect();
        for d in &self.decs {
            toks = match d {
                Dec::ByteLevel => vec![self.byte_level_decode(&toks)],
                Dec::Replace { from, to } => toks
                    .iter()
                    .map(|t| t.replace(from.as_str(), to.as_str()))
                    .collect(),
                Dec::ByteFallback => byte_fallback_decode(toks),
                Dec::Fuse => vec![toks.concat()],
                Dec::Strip {
                    content,
                    start,
                    stop,
                } => toks
                    .iter()
                    .map(|t| strip_token(t, *content, *start, *stop))
                    .collect(),
            };
        }
        toks.concat()
    }

    /// The GPT-2 byte↔unicode inverse: every char that came from a byte maps back to it; special-token
    /// content (chars outside the map) passes through as its own UTF-8.
    fn byte_level_decode(&self, toks: &[String]) -> String {
        let mut bytes = Vec::new();
        for tok in toks {
            for ch in tok.chars() {
                if let Some(b) = self.u2b.get(ch as usize).copied().flatten() {
                    bytes.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// `ByteFallback` decoder: a run of `<0xNN>` tokens is one raw byte string, re-read as UTF-8. A run
/// that is not valid UTF-8 becomes one replacement char per byte (HuggingFace's rule) — never a panic.
fn byte_fallback_decode(toks: Vec<String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(toks.len());
    let mut run: Vec<u8> = Vec::new();
    let flush = |run: &mut Vec<u8>, out: &mut Vec<String>| {
        if run.is_empty() {
            return;
        }
        match String::from_utf8(std::mem::take(run)) {
            Ok(s) => out.push(s),
            Err(e) => out.extend(e.as_bytes().iter().map(|_| "\u{fffd}".to_string())),
        }
    };
    for tok in toks {
        match byte_token(&tok) {
            Some(b) => run.push(b),
            None => {
                flush(&mut run, &mut out);
                out.push(tok);
            }
        }
    }
    flush(&mut run, &mut out);
    out
}

/// The byte a `<0xNN>` token stands for, if the token is one.
fn byte_token(tok: &str) -> Option<u8> {
    let hex = tok.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() == 2 {
        u8::from_str_radix(hex, 16).ok()
    } else {
        None
    }
}

/// `Strip` decoder: remove at most `start` leading and `stop` trailing occurrences of `content`.
fn strip_token(tok: &str, content: char, start: usize, stop: usize) -> String {
    let chars: Vec<char> = tok.chars().collect();
    let mut lo = 0;
    while lo < start && lo < chars.len() && chars[lo] == content {
        lo += 1;
    }
    let mut hi = chars.len();
    while hi > lo && chars.len() - hi < stop && chars[hi - 1] == content {
        hi -= 1;
    }
    chars[lo..hi].iter().collect()
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

/// `\p{M}` — categories Mn, Mc, Me — as sorted inclusive ranges, generated from Unicode 15.0.0
/// (Python `unicodedata`, 310 ranges; regenerate the same way if Unicode moves). Rust has no
/// stable mark-category query and no regex crate, so the split carries the table; consulted only
/// by the `marks: true` splits (qwen35/qwen4), via binary search, no allocation.
static MARK_RANGES: [(u32, u32); 310] = [
    (0x300, 0x36f),
    (0x483, 0x489),
    (0x591, 0x5bd),
    (0x5bf, 0x5bf),
    (0x5c1, 0x5c2),
    (0x5c4, 0x5c5),
    (0x5c7, 0x5c7),
    (0x610, 0x61a),
    (0x64b, 0x65f),
    (0x670, 0x670),
    (0x6d6, 0x6dc),
    (0x6df, 0x6e4),
    (0x6e7, 0x6e8),
    (0x6ea, 0x6ed),
    (0x711, 0x711),
    (0x730, 0x74a),
    (0x7a6, 0x7b0),
    (0x7eb, 0x7f3),
    (0x7fd, 0x7fd),
    (0x816, 0x819),
    (0x81b, 0x823),
    (0x825, 0x827),
    (0x829, 0x82d),
    (0x859, 0x85b),
    (0x898, 0x89f),
    (0x8ca, 0x8e1),
    (0x8e3, 0x903),
    (0x93a, 0x93c),
    (0x93e, 0x94f),
    (0x951, 0x957),
    (0x962, 0x963),
    (0x981, 0x983),
    (0x9bc, 0x9bc),
    (0x9be, 0x9c4),
    (0x9c7, 0x9c8),
    (0x9cb, 0x9cd),
    (0x9d7, 0x9d7),
    (0x9e2, 0x9e3),
    (0x9fe, 0x9fe),
    (0xa01, 0xa03),
    (0xa3c, 0xa3c),
    (0xa3e, 0xa42),
    (0xa47, 0xa48),
    (0xa4b, 0xa4d),
    (0xa51, 0xa51),
    (0xa70, 0xa71),
    (0xa75, 0xa75),
    (0xa81, 0xa83),
    (0xabc, 0xabc),
    (0xabe, 0xac5),
    (0xac7, 0xac9),
    (0xacb, 0xacd),
    (0xae2, 0xae3),
    (0xafa, 0xaff),
    (0xb01, 0xb03),
    (0xb3c, 0xb3c),
    (0xb3e, 0xb44),
    (0xb47, 0xb48),
    (0xb4b, 0xb4d),
    (0xb55, 0xb57),
    (0xb62, 0xb63),
    (0xb82, 0xb82),
    (0xbbe, 0xbc2),
    (0xbc6, 0xbc8),
    (0xbca, 0xbcd),
    (0xbd7, 0xbd7),
    (0xc00, 0xc04),
    (0xc3c, 0xc3c),
    (0xc3e, 0xc44),
    (0xc46, 0xc48),
    (0xc4a, 0xc4d),
    (0xc55, 0xc56),
    (0xc62, 0xc63),
    (0xc81, 0xc83),
    (0xcbc, 0xcbc),
    (0xcbe, 0xcc4),
    (0xcc6, 0xcc8),
    (0xcca, 0xccd),
    (0xcd5, 0xcd6),
    (0xce2, 0xce3),
    (0xcf3, 0xcf3),
    (0xd00, 0xd03),
    (0xd3b, 0xd3c),
    (0xd3e, 0xd44),
    (0xd46, 0xd48),
    (0xd4a, 0xd4d),
    (0xd57, 0xd57),
    (0xd62, 0xd63),
    (0xd81, 0xd83),
    (0xdca, 0xdca),
    (0xdcf, 0xdd4),
    (0xdd6, 0xdd6),
    (0xdd8, 0xddf),
    (0xdf2, 0xdf3),
    (0xe31, 0xe31),
    (0xe34, 0xe3a),
    (0xe47, 0xe4e),
    (0xeb1, 0xeb1),
    (0xeb4, 0xebc),
    (0xec8, 0xece),
    (0xf18, 0xf19),
    (0xf35, 0xf35),
    (0xf37, 0xf37),
    (0xf39, 0xf39),
    (0xf3e, 0xf3f),
    (0xf71, 0xf84),
    (0xf86, 0xf87),
    (0xf8d, 0xf97),
    (0xf99, 0xfbc),
    (0xfc6, 0xfc6),
    (0x102b, 0x103e),
    (0x1056, 0x1059),
    (0x105e, 0x1060),
    (0x1062, 0x1064),
    (0x1067, 0x106d),
    (0x1071, 0x1074),
    (0x1082, 0x108d),
    (0x108f, 0x108f),
    (0x109a, 0x109d),
    (0x135d, 0x135f),
    (0x1712, 0x1715),
    (0x1732, 0x1734),
    (0x1752, 0x1753),
    (0x1772, 0x1773),
    (0x17b4, 0x17d3),
    (0x17dd, 0x17dd),
    (0x180b, 0x180d),
    (0x180f, 0x180f),
    (0x1885, 0x1886),
    (0x18a9, 0x18a9),
    (0x1920, 0x192b),
    (0x1930, 0x193b),
    (0x1a17, 0x1a1b),
    (0x1a55, 0x1a5e),
    (0x1a60, 0x1a7c),
    (0x1a7f, 0x1a7f),
    (0x1ab0, 0x1ace),
    (0x1b00, 0x1b04),
    (0x1b34, 0x1b44),
    (0x1b6b, 0x1b73),
    (0x1b80, 0x1b82),
    (0x1ba1, 0x1bad),
    (0x1be6, 0x1bf3),
    (0x1c24, 0x1c37),
    (0x1cd0, 0x1cd2),
    (0x1cd4, 0x1ce8),
    (0x1ced, 0x1ced),
    (0x1cf4, 0x1cf4),
    (0x1cf7, 0x1cf9),
    (0x1dc0, 0x1dff),
    (0x20d0, 0x20f0),
    (0x2cef, 0x2cf1),
    (0x2d7f, 0x2d7f),
    (0x2de0, 0x2dff),
    (0x302a, 0x302f),
    (0x3099, 0x309a),
    (0xa66f, 0xa672),
    (0xa674, 0xa67d),
    (0xa69e, 0xa69f),
    (0xa6f0, 0xa6f1),
    (0xa802, 0xa802),
    (0xa806, 0xa806),
    (0xa80b, 0xa80b),
    (0xa823, 0xa827),
    (0xa82c, 0xa82c),
    (0xa880, 0xa881),
    (0xa8b4, 0xa8c5),
    (0xa8e0, 0xa8f1),
    (0xa8ff, 0xa8ff),
    (0xa926, 0xa92d),
    (0xa947, 0xa953),
    (0xa980, 0xa983),
    (0xa9b3, 0xa9c0),
    (0xa9e5, 0xa9e5),
    (0xaa29, 0xaa36),
    (0xaa43, 0xaa43),
    (0xaa4c, 0xaa4d),
    (0xaa7b, 0xaa7d),
    (0xaab0, 0xaab0),
    (0xaab2, 0xaab4),
    (0xaab7, 0xaab8),
    (0xaabe, 0xaabf),
    (0xaac1, 0xaac1),
    (0xaaeb, 0xaaef),
    (0xaaf5, 0xaaf6),
    (0xabe3, 0xabea),
    (0xabec, 0xabed),
    (0xfb1e, 0xfb1e),
    (0xfe00, 0xfe0f),
    (0xfe20, 0xfe2f),
    (0x101fd, 0x101fd),
    (0x102e0, 0x102e0),
    (0x10376, 0x1037a),
    (0x10a01, 0x10a03),
    (0x10a05, 0x10a06),
    (0x10a0c, 0x10a0f),
    (0x10a38, 0x10a3a),
    (0x10a3f, 0x10a3f),
    (0x10ae5, 0x10ae6),
    (0x10d24, 0x10d27),
    (0x10eab, 0x10eac),
    (0x10efd, 0x10eff),
    (0x10f46, 0x10f50),
    (0x10f82, 0x10f85),
    (0x11000, 0x11002),
    (0x11038, 0x11046),
    (0x11070, 0x11070),
    (0x11073, 0x11074),
    (0x1107f, 0x11082),
    (0x110b0, 0x110ba),
    (0x110c2, 0x110c2),
    (0x11100, 0x11102),
    (0x11127, 0x11134),
    (0x11145, 0x11146),
    (0x11173, 0x11173),
    (0x11180, 0x11182),
    (0x111b3, 0x111c0),
    (0x111c9, 0x111cc),
    (0x111ce, 0x111cf),
    (0x1122c, 0x11237),
    (0x1123e, 0x1123e),
    (0x11241, 0x11241),
    (0x112df, 0x112ea),
    (0x11300, 0x11303),
    (0x1133b, 0x1133c),
    (0x1133e, 0x11344),
    (0x11347, 0x11348),
    (0x1134b, 0x1134d),
    (0x11357, 0x11357),
    (0x11362, 0x11363),
    (0x11366, 0x1136c),
    (0x11370, 0x11374),
    (0x11435, 0x11446),
    (0x1145e, 0x1145e),
    (0x114b0, 0x114c3),
    (0x115af, 0x115b5),
    (0x115b8, 0x115c0),
    (0x115dc, 0x115dd),
    (0x11630, 0x11640),
    (0x116ab, 0x116b7),
    (0x1171d, 0x1172b),
    (0x1182c, 0x1183a),
    (0x11930, 0x11935),
    (0x11937, 0x11938),
    (0x1193b, 0x1193e),
    (0x11940, 0x11940),
    (0x11942, 0x11943),
    (0x119d1, 0x119d7),
    (0x119da, 0x119e0),
    (0x119e4, 0x119e4),
    (0x11a01, 0x11a0a),
    (0x11a33, 0x11a39),
    (0x11a3b, 0x11a3e),
    (0x11a47, 0x11a47),
    (0x11a51, 0x11a5b),
    (0x11a8a, 0x11a99),
    (0x11c2f, 0x11c36),
    (0x11c38, 0x11c3f),
    (0x11c92, 0x11ca7),
    (0x11ca9, 0x11cb6),
    (0x11d31, 0x11d36),
    (0x11d3a, 0x11d3a),
    (0x11d3c, 0x11d3d),
    (0x11d3f, 0x11d45),
    (0x11d47, 0x11d47),
    (0x11d8a, 0x11d8e),
    (0x11d90, 0x11d91),
    (0x11d93, 0x11d97),
    (0x11ef3, 0x11ef6),
    (0x11f00, 0x11f01),
    (0x11f03, 0x11f03),
    (0x11f34, 0x11f3a),
    (0x11f3e, 0x11f42),
    (0x13440, 0x13440),
    (0x13447, 0x13455),
    (0x16af0, 0x16af4),
    (0x16b30, 0x16b36),
    (0x16f4f, 0x16f4f),
    (0x16f51, 0x16f87),
    (0x16f8f, 0x16f92),
    (0x16fe4, 0x16fe4),
    (0x16ff0, 0x16ff1),
    (0x1bc9d, 0x1bc9e),
    (0x1cf00, 0x1cf2d),
    (0x1cf30, 0x1cf46),
    (0x1d165, 0x1d169),
    (0x1d16d, 0x1d172),
    (0x1d17b, 0x1d182),
    (0x1d185, 0x1d18b),
    (0x1d1aa, 0x1d1ad),
    (0x1d242, 0x1d244),
    (0x1da00, 0x1da36),
    (0x1da3b, 0x1da6c),
    (0x1da75, 0x1da75),
    (0x1da84, 0x1da84),
    (0x1da9b, 0x1da9f),
    (0x1daa1, 0x1daaf),
    (0x1e000, 0x1e006),
    (0x1e008, 0x1e018),
    (0x1e01b, 0x1e021),
    (0x1e023, 0x1e024),
    (0x1e026, 0x1e02a),
    (0x1e08f, 0x1e08f),
    (0x1e130, 0x1e136),
    (0x1e2ae, 0x1e2ae),
    (0x1e2ec, 0x1e2ef),
    (0x1e4ec, 0x1e4ef),
    (0x1e8d0, 0x1e8d6),
    (0x1e944, 0x1e94a),
    (0xe0100, 0xe01ef),
];

fn is_mark(c: char) -> bool {
    MARK_RANGES
        .binary_search_by(|&(lo, hi)| {
            if (c as u32) < lo {
                std::cmp::Ordering::Greater
            } else if (c as u32) > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}
fn is_digit(c: char) -> bool {
    c.is_numeric()
}
fn is_punct(c: char) -> bool {
    !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric()
}

/// GPT-2 split (SmolLM/Llama): contractions, ` ?\p{L}+`, ` ?\p{N}+` (single if `individual_digits`),
/// ` ?[^\s\p{L}\p{N}]+`, and whitespace runs — leaving the last space to attach to the next word (the
/// `\s+(?!\S)` rule). Pieces are returned in raw-char space (byte-encoded by the caller).
fn pretokenize_gpt2(text: &str, individual_digits: bool) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let c = chars[i];

        // contractions: 's 't 're 've 'm 'll 'd (lowercase, no leading space)
        if c == '\'' && i + 1 < n {
            let two: String = chars[i + 1..(i + 3).min(n)].iter().collect();
            let one = chars[i + 1];
            if ["re", "ve", "ll"].contains(&two.as_str()) {
                out.push(format!("'{two}"));
                i += 3;
                continue;
            } else if ['s', 't', 'm', 'd'].contains(&one) {
                out.push(format!("'{one}"));
                i += 2;
                continue;
            }
        }

        // ` ?X+`: optional single literal-space lead, then a run of one category.
        let lead_space = c == ' '
            && i + 1 < n
            && (is_letter(chars[i + 1]) || is_digit(chars[i + 1]) || is_punct(chars[i + 1]));
        let start = if lead_space { i + 1 } else { i };
        let head = chars[start];
        if is_letter(head) {
            let mut j = start;
            while j < n && is_letter(chars[j]) {
                j += 1;
            }
            out.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }
        if is_digit(head) {
            let mut j = start + 1;
            if !individual_digits {
                while j < n && is_digit(chars[j]) {
                    j += 1;
                }
            }
            out.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }
        if is_punct(head) {
            let mut j = start;
            while j < n && is_punct(chars[j]) {
                j += 1;
            }
            out.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }

        i = whitespace_run(&chars, i, &mut out);
    }
    out
}

/// cl100k/GPT-4-family split (Qwen, LFM2/Llama-3): contractions (case-insensitive),
/// `[^\r\n\p{L}\p{N}]?\p{L}+` (a letter run may absorb one preceding non-letter/non-digit/non-newline
/// char), `\p{N}{1,digit_cap}` (a digit run, capped — 1 for Qwen's bare `\p{N}`, 3 for LFM2/Llama-3's
/// `\p{N}{1,3}`, read off the checkpoint's own regex by [`digit_quantifier_cap`]),
/// ` ?[^\s\p{L}\p{N}]+[\r\n]*`, `\s*[\r\n]+`, and the trailing-whitespace rules. With `marks` the
/// letter class is the qwen35/qwen4 regex's `[\p{L}\p{M}]`: combining marks ride with the letters
/// they modify, in the letter run and out of the punctuation class alike.
fn pretokenize_cl100k(text: &str, digit_cap: usize, marks: bool) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let nl = |c: char| c == '\r' || c == '\n';
    // the letter class, `\p{L}` or the qwen35/qwen4 `[\p{L}\p{M}]`; the punctuation class is its
    // complement against whitespace and digits (` ?[^\s\p{L}\p{M}\p{N}]+`)
    let letter = |c: char| is_letter(c) || (marks && is_mark(c));
    let punct = |c: char| !c.is_whitespace() && !letter(c) && !is_digit(c);
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let c = chars[i];

        // contractions (?i): 's 't 're 've 'm 'll 'd
        if c == '\'' && i + 1 < n {
            let two: String = chars[i + 1..(i + 3).min(n)]
                .iter()
                .flat_map(|c| c.to_lowercase())
                .collect();
            let one = chars[i + 1].to_ascii_lowercase();
            if ["re", "ve", "ll"].contains(&two.as_str()) {
                out.push(chars[i..i + 3].iter().collect());
                i += 3;
                continue;
            } else if ['s', 't', 'm', 'd'].contains(&one) {
                out.push(chars[i..i + 2].iter().collect());
                i += 2;
                continue;
            }
        }

        // [^\r\n\p{L}\p{N}]?\p{L}+ : letters, optionally absorbing one preceding non-LN/non-alnum char.
        let absorb = !nl(c) && !letter(c) && !is_digit(c) && i + 1 < n && letter(chars[i + 1]);
        if letter(c) || absorb {
            let ls = if letter(c) { i } else { i + 1 };
            let mut j = ls;
            while j < n && letter(chars[j]) {
                j += 1;
            }
            out.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }
        // \p{N}{1,digit_cap} : a digit run, greedy up to the cap, then the next chunk starts fresh
        // (a 7-digit run at cap 3 splits "123456"+"7" -> "123","456","7", left to right). Stops at
        // BOTH the cap and the first non-digit -- a lone "5" before a letter must not swallow it.
        if is_digit(c) {
            let cap = digit_cap.max(1);
            let mut j = i;
            while j < n && j - i < cap && is_digit(chars[j]) {
                j += 1;
            }
            out.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }
        // ` ?[^\s\p{L}\p{N}]+[\r\n]*`
        let lead_space = c == ' ' && i + 1 < n && punct(chars[i + 1]);
        let pstart = if lead_space { i + 1 } else { i };
        if pstart < n && punct(chars[pstart]) {
            let mut j = pstart;
            while j < n && punct(chars[j]) {
                j += 1;
            }
            while j < n && nl(chars[j]) {
                j += 1;
            }
            out.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }
        // `\s*[\r\n]+` : a whitespace run that contains a newline → consume through the trailing newlines.
        let mut j = i;
        while j < n && chars[j].is_whitespace() {
            j += 1;
        }
        if (i..j).any(|k| nl(chars[k])) {
            // shrink back to end just after the last newline in the run
            let mut e = j;
            while e > i && !nl(chars[e - 1]) {
                e -= 1;
            }
            out.push(chars[i..e].iter().collect());
            i = e;
            continue;
        }
        i = whitespace_run(&chars, i, &mut out);
    }
    out
}

/// Shared trailing-whitespace handling: a run of whitespace emits as one piece, except a non-final
/// space run leaves its last char to attach to the next word (`\s+(?!\S)`). Returns the new cursor.
fn whitespace_run(chars: &[char], i: usize, out: &mut Vec<String>) -> usize {
    let n = chars.len();
    let mut j = i;
    while j < n && chars[j].is_whitespace() {
        j += 1;
    }
    if j == n {
        out.push(chars[i..j].iter().collect()); // trailing run: all of it
        j
    } else if j - i >= 2 {
        out.push(chars[i..j - 1].iter().collect()); // leave the last ws for the next word's ` ?`
        j - 1
    } else {
        out.push(chars[i..j].iter().collect()); // lone tab/newline before a word
        j
    }
}

impl Tokenizer {
    /// **Build a byte-level BPE tokenizer from the pieces a GGUF carries in its metadata** — the
    /// same object [`Tokenizer::from_file`] builds, assembled from arrays instead of from a
    /// `tokenizer.json` that a `.gguf` has no sibling for.
    ///
    /// A GGUF is self-contained by design: `tokenizer.ggml.tokens` is the vocab indexed BY ID,
    /// `tokenizer.ggml.merges` the rank-ordered `"a b"` pairs, and `tokenizer.ggml.token_type` marks
    /// which ids are control/user-defined rather than ordinary pieces. Serving a `.gguf` used to
    /// panic reading `<model>.gguf/tokenizer.json`, a path that cannot exist.
    ///
    /// `pre` is the `tokenizer.ggml.pre` string. It selects the SPLITTING regime, and getting it
    /// wrong is silent: the ids still decode, the text still reads, and the boundaries differ from
    /// the declared vocabulary. The mapping is explicit and unknown families are refused.
    ///
    /// Scope: BYTE-LEVEL families only (`gpt2`-model GGUFs — Qwen, Llama-3, GPT-NeoX …). A
    /// SentencePiece GGUF (`tokenizer.ggml.model == "llama"`) carries scores and a metaspace
    /// normalizer this does not read, so it is REFUSED rather than approximated.
    pub fn from_gguf_parts(
        model: &str,
        pre: &str,
        tokens: Vec<String>,
        merges: Vec<String>,
        token_type: &[i32],
    ) -> Tokenizer {
        assert!(
            model == "gpt2",
            "from_gguf_parts: tokenizer.ggml.model is {model:?}, not \"gpt2\" — only byte-level BPE \
             is built here; a SentencePiece GGUF carries scores and a metaspace normalizer this \
             does not read, and approximating it would tokenize plausibly and differently"
        );
        let mut vocab: Table<String, u32> = Table::with_capacity(tokens.len());
        for (id, t) in tokens.iter().enumerate() {
            vocab.insert_with(t.clone(), id as u32, apeiron::map::hashtrinity::set);
        }

        let mut ranks: Table<String, u32> = Table::with_capacity(merges.len());
        for (rank, m) in merges.iter().enumerate() {
            let mut it = m.splitn(2, ' ');
            let (a, b) = (it.next().unwrap_or(""), it.next().unwrap_or(""));
            assert!(
                !a.contains(RANK_SEP) && !b.contains(RANK_SEP),
                "merge {rank} piece contains U+0000, which the rank key uses as its separator"
            );
            let mut key = String::with_capacity(a.len() + 1 + b.len());
            key.push_str(a);
            key.push(RANK_SEP);
            key.push_str(b);
            ranks.insert_with(key, rank as u32, apeiron::map::hashtrinity::set);
        }

        // CONTROL (3) and USER_DEFINED (4) are ggml's marks for pieces matched literally in the raw
        // text rather than reached through BPE — `<|im_start|>` and friends. Longest-match first,
        // as `from_file` sorts its `added_tokens`.
        let mut specials: Vec<(String, u32)> = tokens
            .iter()
            .enumerate()
            .filter(|(i, _)| matches!(token_type.get(*i), Some(3) | Some(4)))
            .map(|(i, t)| (t.clone(), i as u32))
            .collect();
        specials.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        // The families that declare a regex split are cl100k-shaped; everything else is plain GPT-2
        // byte-level. Named rather than guessed — a wrong choice here changes token BOUNDARIES while
        // leaving every id decodable.
        let pre = match pre {
            // `qwen35` is its OWN family in llama.cpp (LLAMA_VOCAB_PRE_TYPE_QWEN35), and it differs
            // from `qwen2` in exactly one way: `\p{M}` joins the letter class, so combining marks
            // group with the letters they modify instead of splitting off. On ASCII the two regexes
            // are identical, which is why code and English tokenize the same; text carrying
            // combining marks (Devanagari, Arabic diacritics, decomposed accents) does not.
            // `digit_cap` is READ from the family's own regex where the regex is known by name:
            // Qwen's cl100k pattern is bare `\p{N}` (cap 1) — see the `PreTok::Cl100k` doc for the
            // 2026-08-13 byte-diff against a live tokenizer — while Llama-3's is `\p{N}{1,3}`
            // (cap 3). GGUF names only the family, so the cap rides the name, not a guess.
            "llama3" | "llama-bpe" => PreTok::Cl100k {
                digit_cap: 3,
                marks: false,
                ignore_merges: false,
            },
            // `qwen4` is llama.cpp's `LLAMA_VOCAB_PRE_TYPE_QWEN35` regex PLUS `ignore_merges = true`
            // (llama-vocab.cpp: a piece that is already a vocab token is emitted as-is), with the
            // same single-digit `\p{N}` cap as qwen2/qwen35.
            "qwen4" => PreTok::Cl100k {
                digit_cap: 1,
                marks: true,
                ignore_merges: true,
            },
            // qwen35 carries the real `[\p{L}\p{M}]` split now (`marks: true`); this arm used to
            // approximate it as plain cl100k, which was only exact on ASCII.
            "qwen35" => PreTok::Cl100k {
                digit_cap: 1,
                marks: true,
                ignore_merges: false,
            },
            "qwen2" | "deepseek-llm" | "deepseek-coder" | "cl100k" | "gpt-4o" | "smaug-bpe" => {
                PreTok::Cl100k {
                    digit_cap: 1,
                    marks: false,
                    ignore_merges: false,
                }
            }
            // `gpt2` is the name of the ACTUAL GPT-2 pre-tokenizer, not a synonym for "byte-level".
            "gpt2" | "olmoe" | "dbrx" | "jais" => PreTok::Gpt2 {
                individual_digits: false,
            },
            // ── AND ANY OTHER NAME IS A REFUSAL ──────────────────────────────────────────────────
            // This arm used to be `_ => Gpt2`, and the comment above it already knew what that
            // costs: "a wrong choice here changes token BOUNDARIES while leaving every id
            // decodable." That is the worst shape a bug can have — the text round-trips perfectly,
            // so nothing downstream can tell, and only the MODEL notices that it is being fed a
            // segmentation it never saw in training.
            //
            other => panic!(
                "tokenizer.ggml.pre = {other:?} is not a pre-tokenizer this build knows. Falling \
back to GPT-2 boundaries would tokenize DECODABLY and DIFFERENTLY, which no downstream check can \
see. Add the family (llama.cpp's `llama-vocab.cpp` names it) rather than guessing."
            ),
        };

        let b2u = bytes_to_unicode();
        let span = b2u.iter().map(|&c| c as usize).max().unwrap_or(0) + 1;
        let mut u2b = vec![None; span].into_boxed_slice();
        for (b, &c) in b2u.iter().enumerate() {
            u2b[c as usize] = Some(b as u8);
        }
        Tokenizer {
            vocab,
            id_to_tok: tokens,
            ranks,
            specials,
            b2u,
            u2b,
            pre,
            norms: Vec::new(),
            decs: vec![Dec::ByteLevel],
            byte_fallback: false,
            byte_tok: [None; 256],
            unk_id: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        byte_fallback_decode, byte_token, bytes_to_unicode, pretokenize_cl100k, pretokenize_gpt2,
        strip_token, undo_latin1, MergeQueue, Tokenizer,
    };

    /// [`undo_latin1`] still does what it says for input that really is one Latin-1 char per byte.
    /// It is no longer on the `tokenizer.json` load path — see the second half, which is why.   CITATION-EXEMPT: HuggingFace `tokenizers` artifact, a data file, not a repo path
    #[test]
    fn undo_latin1_recovers_byte_level_keys_but_double_decodes_real_scalars() {
        // genuinely byte-per-char input: "Ġ" (U+0120 = bytes C4 A0) spelled as two Latin-1 chars.
        let expanded: String = [0xC4u8 as char, 0xA0u8 as char].iter().collect();
        assert_eq!(undo_latin1(&expanded), "Ġ");
        assert_eq!(undo_latin1("hello"), "hello"); // ASCII unchanged

        // and the trap: `Ã©` is a REAL Qwen2.5 vocab key (the `bytes_to_unicode` spelling of the two
        // UTF-8 bytes of `é`). The JSON parser hands it over correctly as two scalars; a second
        // decode collapses it to one char, and the vocab entry for `é` is then unreachable.
        assert_eq!(undo_latin1("\u{c3}\u{a9}"), "é");
        assert_ne!(undo_latin1("\u{c3}\u{a9}"), "\u{c3}\u{a9}");
    }

    /// The load path must take `tokenizer.json` strings **as parsed** — no second UTF-8 decode.   CITATION-EXEMPT: HuggingFace `tokenizers` artifact, a data file, not a repo path
    ///
    /// Checkpoint-free, so it guards on any machine (unlike the round-trip tests below, which skip
    /// themselves when the model is not on this box). The vocabulary is the smallest one that can
    /// show the bug: a key over the `bytes_to_unicode` alphabet whose chars all sit under U+0100 and
    /// whose Latin-1 bytes happen to be valid UTF-8, so a re-decode silently rewrites it.
    #[test]
    fn byte_level_vocab_keys_are_not_decoded_twice() {
        // `é` is C3 A9; bytes_to_unicode maps both to themselves, so the piece is spelled "Ã©".
        let json = r#"{
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
            "model": {"type": "BPE", "vocab": {"Ã": 0, "©": 1, "Ã©": 2}, "merges": ["Ã ©"]}
        }"#;
        let path = std::env::temp_dir().join(format!(
            "webfold-tokenizer-bytelevel-{}.json",
            std::process::id()
        ));
        std::fs::write(&path, json).expect("write fixture");
        let tok = Tokenizer::from_file(path.to_str().unwrap());
        let _ = std::fs::remove_file(&path);

        // the merge fires, so the multi-char key is the one that gets looked up.
        assert_eq!(tok.encode("é"), vec![2], "the merged piece must resolve");
        assert_eq!(tok.decode(&[2]), "é");
        assert_eq!(tok.decode(&tok.encode("é")), "é");
    }

    #[test]
    fn bytes_to_unicode_is_a_bijection_with_space_as_g() {
        let m = bytes_to_unicode();
        // occupancy as the fold: `insert_with(c, (), keep-either)` — the set face of the one mutator.
        let mut uniq: apeiron::map::hashtrinity::Table<char, ()> =
            apeiron::map::hashtrinity::Table::with_capacity(256);
        for &c in m.iter() {
            uniq.insert_with(c, (), |new, _old| new);
        }
        assert_eq!(uniq.len(), 256); // every byte → a distinct char
        assert_eq!(m[b' ' as usize], 'Ġ'); // the space marker
        assert_eq!(m[b'a' as usize], 'a'); // printable ASCII maps to itself
    }

    #[test]
    fn gpt2_leaves_last_space_for_the_word() {
        // "  hi" → ["Ġ"(one space piece), " hi"] in raw space: [" ", " hi"]
        assert_eq!(
            pretokenize_gpt2("  hi", true),
            vec![" ".to_string(), " hi".to_string()]
        );
    }

    #[test]
    fn cl100k_absorbs_one_preceding_nonletter() {
        // "_case" is one piece (letter run absorbs the '_'); GPT-2 would split it.
        assert_eq!(
            pretokenize_cl100k("_case", 0, false),
            vec!["_case".to_string()]
        );
        assert_eq!(
            pretokenize_gpt2("_case", true),
            vec!["_".to_string(), "case".to_string()]
        );
    }

    /// **qwen4 splits like llama.cpp's `LLAMA_VOCAB_PRE_TYPE_QWEN35` regex with
    /// `ignore_merges = true`.** Three layers: the English sample the real prompt uses (identical
    /// to qwen2 there — that is the point of the regex family), a combining mark riding its base
    /// letter (the `[\p{L}\p{M}]` difference), and the ignore-merges rule (a piece already in the
    /// vocab is emitted as its own id, no BPE).
    #[test]
    fn qwen4_splits_and_ignores_merges_like_llama_cpp() {
        // the sample the real generation prompt uses: five pieces, as llama.cpp's qwen4 split
        assert_eq!(
            pretokenize_cl100k("The capital of France is", 1, true),
            vec![
                "The".to_string(),
                " capital".to_string(),
                " of".to_string(),
                " France".to_string(),
                " is".to_string()
            ]
        );
        // combining acute U+0301 rides with the letters it modifies (marks), and is
        // punctuation-class without them — the one qwen2/qwen35 difference
        assert_eq!(
            pretokenize_cl100k("cafe\u{301}", 1, true),
            vec!["cafe\u{301}".to_string()]
        );
        assert_eq!(
            pretokenize_cl100k("cafe\u{301}", 1, false),
            vec!["cafe".to_string(), "\u{301}".to_string()]
        );

        // ignore_merges: with pre "qwen4" the piece " capital" IS the vocab entry, so it is
        // emitted as that id directly; with pre "qwen2" (merges on, none declared) the same text
        // falls through to per-byte tokens instead.
        let toks: Vec<String> = ["<unk>", " capital", "x", " Paris"]
            .iter()
            .map(|s| s.to_string())
            .chain((0u32..=255).map(|b| format!("<{b:#04X}>")))
            .collect();
        // <unk> UNKNOWN(2); the named pieces NORMAL(1) — reachable only through the split lookup;
        // the byte spellings BYTE(6), as a GGUF carries them
        let types: Vec<i32> = [2, 1, 1, 1]
            .into_iter()
            .chain(std::iter::repeat_n(6, 256))
            .collect();
        assert_eq!(types.len(), toks.len());
        let qwen4 = Tokenizer::from_gguf_parts("gpt2", "qwen4", toks.clone(), vec![], &types);
        assert_eq!(qwen4.encode(" capital"), vec![1]);
        assert_eq!(qwen4.encode(" Paris"), vec![3]);
        let qwen2 = Tokenizer::from_gguf_parts("gpt2", "qwen2", toks, vec![], &types);
        let bpe = qwen2.encode(" capital");
        assert_ne!(bpe, vec![1], "qwen2 must still run merges (per-byte here)");
    }

    #[test]
    fn merge_queue_pops_lowest_rank_then_leftmost() {
        let mut q = MergeQueue::with_capacity(4);
        q.push(5, 1);
        q.push(2, 9);
        q.push(2, 3);
        q.push(0, 7);
        assert_eq!(q.pop(), Some((0, 7)));
        assert_eq!(q.pop(), Some((2, 3))); // same rank → leftmost first
        assert_eq!(q.pop(), Some((2, 9)));
        assert_eq!(q.pop(), Some((5, 1)));
        assert_eq!(q.pop(), None);
    }

    #[test]
    fn byte_tokens_decode_back_to_raw_bytes() {
        assert_eq!(byte_token("<0x0A>"), Some(10));
        assert_eq!(byte_token("<0xFF>"), Some(255));
        assert_eq!(byte_token("<0x00>"), Some(0));
        assert_eq!(byte_token("<0xZZ>"), None);
        assert_eq!(byte_token("hello"), None);
        assert_eq!(byte_token("<0x1>"), None);
        // a run of byte tokens is ONE utf-8 string; "→" is E2 86 92.
        let toks = ["a", "<0xE2>", "<0x86>", "<0x92>", "b"]
            .map(String::from)
            .to_vec();
        assert_eq!(
            byte_fallback_decode(toks),
            vec!["a".to_string(), "\u{2192}".to_string(), "b".to_string()]
        );
        // an invalid run degrades to one replacement char per byte, never a panic.
        assert_eq!(
            byte_fallback_decode(vec!["<0xE2>".to_string()]),
            vec!["\u{fffd}".to_string()]
        );
    }

    #[test]
    fn strip_removes_at_most_the_declared_count() {
        assert_eq!(strip_token("  hi ", ' ', 1, 0), " hi ");
        assert_eq!(strip_token("  hi ", ' ', 2, 1), "hi");
        assert_eq!(strip_token("hi", ' ', 1, 1), "hi");
        assert_eq!(strip_token("   ", ' ', 1, 0), "  ");
    }
}
