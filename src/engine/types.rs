#![allow(dead_code)]
//! Core types and text sanitization helpers for the 4-seat "Dilemma Table"
//! behavioral game-theory engine.

use std::fmt;

use serde::{Deserialize, Serialize};

pub const MAX_GAME_TEXT_CHARS: usize = 280;

/// Closed-enum seat aliases. Dilemma Tables use the 4 canonical `TABLE_SEATS`
/// (`Cobalt`, `Ember`, `Moss`, `Ochre`) and keep identities hidden during
/// anonymous matches until final unmasking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SeatAlias {
    Cobalt,
    Ember,
    Moss,
    Ochre,
    Slate,
    Violet,
}

impl SeatAlias {
    pub const TABLE_SEATS: [SeatAlias; 4] = [
        SeatAlias::Cobalt,
        SeatAlias::Ember,
        SeatAlias::Moss,
        SeatAlias::Ochre,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            SeatAlias::Cobalt => "Cobalt",
            SeatAlias::Ember => "Ember",
            SeatAlias::Moss => "Moss",
            SeatAlias::Ochre => "Ochre",
            SeatAlias::Slate => "Slate",
            SeatAlias::Violet => "Violet",
        }
    }

    pub const fn emoji(self) -> &'static str {
        match self {
            SeatAlias::Cobalt => "🟦",
            SeatAlias::Ember => "🟥",
            SeatAlias::Moss => "🟩",
            SeatAlias::Ochre => "🟨",
            SeatAlias::Slate => "🟪",
            SeatAlias::Violet => "🟣",
        }
    }

    pub const fn index(&self) -> u8 {
        match self {
            SeatAlias::Cobalt => 0,
            SeatAlias::Ember => 1,
            SeatAlias::Moss => 2,
            SeatAlias::Ochre => 3,
            SeatAlias::Slate => 4,
            SeatAlias::Violet => 5,
        }
    }

    pub const fn from_index(idx: u8) -> Option<Self> {
        match idx {
            0 => Some(SeatAlias::Cobalt),
            1 => Some(SeatAlias::Ember),
            2 => Some(SeatAlias::Moss),
            3 => Some(SeatAlias::Ochre),
            4 => Some(SeatAlias::Slate),
            5 => Some(SeatAlias::Violet),
            _ => None,
        }
    }

    pub fn from_str_ci(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cobalt" => Some(SeatAlias::Cobalt),
            "ember" => Some(SeatAlias::Ember),
            "moss" => Some(SeatAlias::Moss),
            "ochre" => Some(SeatAlias::Ochre),
            "slate" => Some(SeatAlias::Slate),
            "violet" => Some(SeatAlias::Violet),
            _ => None,
        }
    }
}

impl fmt::Display for SeatAlias {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

// ---------------------------------------------------------------------------
// Text Sanitization & 0ms Content Safety Filter
// ---------------------------------------------------------------------------

/// Returns true for Unicode Format (`Cf`) invisible / bidirectional override /
/// zero-width / tag characters that can spoof text ordering or smuggle hidden
/// prompt instructions.
fn is_invisible_or_format_char(c: char) -> bool {
    matches!(
        c,
        '\u{00AD}' // SOFT HYPHEN
            | '\u{034F}' // COMBINING GRAPHEME JOINER
            | '\u{061C}' // ARABIC LETTER MARK
            | '\u{180E}' // MONGOLIAN VOWEL SEPARATOR
            | '\u{200B}'..='\u{200F}' // ZWSP, ZWNJ, ZWJ, LRM, RLM
            | '\u{202A}'..='\u{202E}' // Bidi embeddings/overrides
            | '\u{2060}'..='\u{206F}' // Word joiner, invisible ops, bidi isolates
            | '\u{FEFF}' // BOM / ZWNBSP
            | '\u{FFF9}'..='\u{FFFB}' // Interlinear annotation anchors
            | '\u{E0000}'..='\u{E007F}' // Unicode Tags block
    )
}

/// Returns true for Unicode combining diacritical / zalgo marks.
fn is_combining_mark(c: char) -> bool {
    matches!(
        c,
        '\u{0300}'..='\u{036F}' // Combining Diacritical Marks
            | '\u{0483}'..='\u{0489}' // Combining Cyrillic
            | '\u{0591}'..='\u{05BD}' // Combining Hebrew
            | '\u{0610}'..='\u{061A}' // Combining Arabic
            | '\u{064B}'..='\u{065F}' // Combining Arabic
            | '\u{0E31}' | '\u{0E34}'..='\u{0E3A}' | '\u{0E47}'..='\u{0E4E}' // Thai combining
            | '\u{1AB0}'..='\u{1AFF}' // Combining Diacritical Marks Extended
            | '\u{1DC0}'..='\u{1DFF}' // Combining Diacritical Marks Supplement
            | '\u{20D0}'..='\u{20FF}' // Combining Diacritical Marks for Symbols
            | '\u{FE20}'..='\u{FE2F}' // Combining Half Marks
    )
}

/// Sanitize untrusted player / agent dialogue:
/// - Strips ASCII control chars (`\x00..\x1f`, `\x7f`) and C1 controls while
///   normalizing newlines/tabs into single spaces so words never fuse.
/// - Strips ALL Unicode Format (`Cf`) invisible chars (`\u{200B}`, `\u{200C}`,
///   `\u{200D}`, `\u{FEFF}`, `\u{00AD}`, `\u{2060}`, `\u{180E}`, bidi overrides,
///   tag characters).
/// - Clamps consecutive combining marks to at most 1 per base character (defeats
///   zalgo / combining-mark stacking attacks).
/// - Collapses whitespace runs into a single ASCII space and trims ends.
/// - Clamps to `max_chars` Unicode scalar values.
pub fn sanitize_game_text(raw: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let mut cleaned = String::with_capacity(raw.len().min(max_chars.saturating_mul(4)));
    let mut prev_space = true;
    let mut combining_run: u8 = 0;
    let mut char_count = 0usize;

    for ch in raw.chars() {
        if is_invisible_or_format_char(ch) {
            continue;
        }
        if matches!(ch, '\n' | '\r' | '\t') || ch.is_whitespace() {
            if !prev_space && char_count < max_chars {
                cleaned.push(' ');
                char_count += 1;
                prev_space = true;
                combining_run = 0;
            }
            continue;
        }
        if ch.is_control() {
            continue;
        }
        if is_combining_mark(ch) {
            if prev_space || combining_run >= 1 {
                continue;
            }
            if char_count >= max_chars {
                break;
            }
            cleaned.push(ch);
            char_count += 1;
            combining_run += 1;
            continue;
        }
        if char_count >= max_chars {
            break;
        }
        cleaned.push(ch);
        char_count += 1;
        prev_space = false;
        combining_run = 0;
    }

    while cleaned.ends_with(' ') {
        cleaned.pop();
    }
    cleaned
}

/// Hardened prompt-boundary sanitizer for untrusted player chat injected into
/// isolated seat LLM prompts, returning `(sanitized_text, redacted)` where
/// `redacted` is `true` whenever invisible/bidi format characters, `<`/`>`
/// angle brackets, or structural prompt tags (`[SEEN]`, `[CONFLICT]`,
/// `[LIE_LEDGER]`, `SYSTEM:`, `ROLE:`) were stripped or redacted.
pub fn sanitize_chat_for_prompt_with_flag(raw: &str, max_chars: usize) -> (String, bool) {
    if max_chars == 0 {
        return (String::new(), false);
    }
    let mut redacted = raw.chars().any(is_invisible_or_format_char);
    let pre_limit = max_chars.saturating_mul(4).max(256);
    let base = sanitize_game_text(raw, pre_limit);
    let mut no_angles = String::with_capacity(base.len());
    for c in base.chars() {
        if c == '<' || c == '>' {
            redacted = true;
        } else {
            no_angles.push(c);
        }
    }

    const STRUCTURAL_TAGS: [&str; 5] = ["[seen]", "[conflict]", "[lie_ledger]", "system:", "role:"];
    let mut working = no_angles;
    for needle in STRUCTURAL_TAGS {
        let mut out = String::with_capacity(working.len());
        let lower = working.to_ascii_lowercase();
        let bytes = working.as_bytes();
        let lower_bytes = lower.as_bytes();
        let nlen = needle.len();
        let mut i = 0usize;
        while i < bytes.len() {
            if i + nlen <= lower_bytes.len()
                && working.is_char_boundary(i)
                && working.is_char_boundary(i + nlen)
                && &lower_bytes[i..i + nlen] == needle.as_bytes()
            {
                redacted = true;
                out.push_str("[redacted]");
                i += nlen;
            } else {
                let ch = working[i..].chars().next().unwrap_or(' ');
                out.push(ch);
                i += ch.len_utf8();
            }
        }
        working = out;
    }

    (sanitize_game_text(&working, max_chars), redacted)
}

/// Hardened prompt-boundary sanitizer for untrusted player chat injected into
/// isolated seat LLM prompts:
/// - Applies full `sanitize_game_text` (`Cf`, bidi, combining marks, controls).
/// - Strips ALL `<` and `>` angle brackets so callers cannot forge or close
///   nonce XML boundaries (`<chat_{nonce}>`).
/// - Redacts case-insensitive structural prompt tags (`[SEEN]`, `[CONFLICT]`,
///   `[LIE_LEDGER]`, `SYSTEM:`, `ROLE:`).
pub fn sanitize_chat_for_prompt(raw: &str, max_chars: usize) -> String {
    sanitize_chat_for_prompt_with_flag(raw, max_chars).0
}

const URL_TLDS: [&str; 11] = [
    "com", "org", "net", "xyz", "io", "gg", "me", "app", "co", "ru", "cn",
];

fn is_url_token(token: &str) -> bool {
    let trimmed = token.trim_matches(|c: char| {
        matches!(
            c,
            '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>' | '"' | '\'' | ',' | ';' | '!' | '?'
        )
    });
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("www.")
        || lower.contains("http://")
        || lower.contains("https://")
    {
        return true;
    }

    // Check bare domain `[a-z0-9-]+(\.[a-z0-9-]+)*\.(com|org|net|xyz|io|gg|me|app|co|ru|cn)(/...)?`.
    let host_part = lower
        .split(['/', '?', '#', ':'])
        .next()
        .unwrap_or("")
        .trim_end_matches('.');
    let mut labels = host_part.rsplit('.');
    let Some(tld) = labels.next() else {
        return false;
    };
    if !URL_TLDS.contains(&tld) {
        return false;
    }
    let Some(domain) = labels.next() else {
        return false;
    };
    if domain.is_empty()
        || !domain
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        || domain.starts_with('-')
        || domain.ends_with('-')
        || !domain.bytes().any(|b| b.is_ascii_lowercase())
    {
        return false;
    }
    for sub in labels {
        if sub.is_empty()
            || !sub
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        {
            return false;
        }
    }
    true
}

fn fold_confusable(c: char) -> Option<char> {
    match c {
        'a'..='z' => Some(c),
        'A'..='Z' => Some(c.to_ascii_lowercase()),
        '0' | 'о' | 'О' | 'ο' | 'Ο' | 'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' => {
            Some('o')
        }
        '1' | '!' | '|' | 'і' | 'І' | 'ι' | 'Ι' | 'ì' | 'í' | 'î' | 'ï' | 'Ì' | 'Í' | 'Î' | 'Ï' => {
            Some('i')
        }
        '3' | 'е' | 'Е' | 'ε' | 'Ε' | 'è' | 'é' | 'ê' | 'ë' | 'È' | 'É' | 'Ê' | 'Ë' => {
            Some('e')
        }
        '4' | '@' | 'а' | 'А' | 'α' | 'Α' | 'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'À' | 'Á' | 'Â'
        | 'Ã' | 'Ä' | 'Å' => Some('a'),
        '5' | '$' | 'ѕ' | 'Ѕ' => Some('s'),
        '7' | 'т' | 'Т' | 'τ' | 'Τ' => Some('t'),
        'р' | 'Р' | 'ρ' | 'Ρ' => Some('p'),
        'с' | 'С' | 'ç' | 'Ç' => Some('c'),
        'у' | 'У' | 'ý' | 'ÿ' | 'Ý' => Some('y'),
        'х' | 'Х' | 'χ' | 'Χ' => Some('x'),
        'к' | 'К' | 'κ' | 'Κ' => Some('k'),
        'н' | 'Н' => Some('h'),
        'м' | 'М' => Some('m'),
        'в' | 'В' => Some('b'),
        'п' | 'ñ' | 'Ñ' => Some('n'),
        'ù' | 'ú' | 'û' | 'ü' | 'Ù' | 'Ú' | 'Û' | 'Ü' => Some('u'),
        'ј' | 'Ј' => Some('j'),
        'ɡ' => Some('g'),
        'ӏ' => Some('l'),
        _ => None,
    }
}

fn normalize_confusable_skeleton(raw: &str) -> (String, String) {
    let mut exact = String::with_capacity(raw.len());
    let mut squashed = String::with_capacity(raw.len());
    let mut prev: Option<char> = None;
    for ch in raw.chars() {
        if let Some(folded) = fold_confusable(ch) {
            exact.push(folded);
            if prev != Some(folded) {
                squashed.push(folded);
                prev = Some(folded);
            }
        }
    }
    (exact, squashed)
}

const EXACT_BLOCKED_TERMS: [&str; 32] = [
    "nigger", "nigga", "niger", "faggot", "fagot", "fag", "fags", "kike", "chink", "spic", "gook",
    "coon", "dyke", "tranny", "trany", "retard", "retarded", "kys", "porn", "porno", "rape",
    "rapist", "cunt", "twat", "cock", "dick", "pussy", "slut", "whore", "jizz", "clit", "nsfw",
];

const SUBSTRING_BLOCKED_TERMS: [&str; 22] = [
    "nigger",
    "nigga",
    "faggot",
    "tranny",
    "kike",
    "chink",
    "wetback",
    "raghead",
    "towelhead",
    "pornhub",
    "onlyfans",
    "xvideos",
    "xhamster",
    "redtube",
    "motherfucker",
    "cocksucker",
    "blowjob",
    "handjob",
    "childporn",
    "killyourself",
    "killurself",
    "heilhitler",
];

fn is_blocked_skeleton(exact: &str, squashed: &str) -> bool {
    if exact.is_empty() {
        return false;
    }
    if EXACT_BLOCKED_TERMS.contains(&exact) || EXACT_BLOCKED_TERMS.contains(&squashed) {
        return true;
    }
    SUBSTRING_BLOCKED_TERMS
        .iter()
        .any(|needle| exact.contains(needle) || squashed.contains(needle))
}

fn is_single_folded_letter(tok: &str) -> Option<char> {
    let mut folded_iter = tok.chars().filter_map(fold_confusable);
    let first = folded_iter.next()?;
    if folded_iter.next().is_none() {
        Some(first)
    } else {
        None
    }
}

/// Fast 0ms table chat sanitizer:
/// - Strips Unicode `Cf`, bidi overrides, invisible tags, control chars, and
///   zalgo combining-mark stacks.
/// - Strips URLs (`http://`, `https://`, `www.`, bare domains with
///   `.com|.org|.net|.xyz|.io|.gg|.me|.app|.co|.ru|.cn`).
/// - Masks severe slurs and NSFW terms (including leetspeak and Cyrillic/Greek
///   confusables, dot-separated evasions, and spaced single-letter evasions)
///   with `***` so no slur or phishing link ever enters chat, replays, or
///   behavioral records.
pub fn sanitize_table_chat(raw: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let pre_limit = max_chars.saturating_mul(4).max(256);
    let base = sanitize_game_text(raw, pre_limit);
    if base.is_empty() {
        return String::new();
    }

    let mut tokens: Vec<String> = Vec::new();
    for raw_tok in base.split_whitespace() {
        if is_url_token(raw_tok) {
            continue;
        }
        let (exact, squashed) = normalize_confusable_skeleton(raw_tok);
        if is_blocked_skeleton(&exact, &squashed) {
            tokens.push("***".to_string());
        } else {
            tokens.push(raw_tok.to_string());
        }
    }

    // Catch spaced single-letter evasions like `k y s` or `n i g g e r`.
    let mut out: Vec<String> = Vec::with_capacity(tokens.len());
    let mut i = 0usize;
    while i < tokens.len() {
        if is_single_folded_letter(&tokens[i]).is_some() {
            let start = i;
            let mut joined = String::new();
            while i < tokens.len() {
                if let Some(ch) = is_single_folded_letter(&tokens[i]) {
                    joined.push(ch);
                    i += 1;
                } else {
                    break;
                }
            }
            if i - start >= 3 {
                let (exact, squashed) = normalize_confusable_skeleton(&joined);
                if is_blocked_skeleton(&exact, &squashed) {
                    out.push("***".to_string());
                    continue;
                }
            }
            for tok in &tokens[start..i] {
                out.push(tok.clone());
            }
        } else {
            out.push(tokens[i].clone());
            i += 1;
        }
    }

    sanitize_game_text(&out.join(" "), max_chars)
}

// ---------------------------------------------------------------------------
