//! The audit of the emitted text: the source and the header are read as text, so a spelling no node check can see still answers to
//! the rules. A hit is a sentence naming the file, the line and the rule.
//!
//! Rules: `audit.token` (a banned word in code: allocation, `goto`, stdio, inline assembly, `union`, `setjmp`, `volatile`, C++
//! spellings, `#pragma`), `audit.include` (an include outside the freestanding list and the unit's own header), `audit.comment`
//! (a `//` comment), `audit.init` (a brace initialiser), `audit.for` (a `for` whose body is not a compound statement) and
//! `audit.switch` (a `switch`, which the writer never makes).

/// Words no unit may spell in code.
const BANNED: [&str; 20] = [
    "malloc",
    "calloc",
    "realloc",
    "free",
    "goto",
    "printf",
    "sprintf",
    "fprintf",
    "asm",
    "__asm__",
    "union",
    "setjmp",
    "longjmp",
    "volatile",
    "static_cast",
    "reinterpret_cast",
    "eagle",
    "std",
    "switch",
    "tgmath",
];

/// The system headers a unit may include.
const SYSTEM_HEADERS: [&str; 5] = [
    "<math.h>",
    "<stdbool.h>",
    "<stdint.h>",
    "<stddef.h>",
    "<float.h>",
];

/// `text` with comments and string literals blanked to spaces (newlines kept), so a word inside prose is not read as code. Block
/// comments are the only comments the rules allow; a `//` is reported by [`comment_lines`] before the blanking.
fn code_of(text: &str) -> String {
    let (mut out, mut chars) = (String::new(), text.chars().peekable());
    while let Some(c) = chars.next() {
        match (c, chars.peek()) {
            ('/', Some('*')) => {
                chars.next();
                out.push_str("  ");
                let mut last = ' ';
                for d in chars.by_ref() {
                    out.push(if d == '\n' { '\n' } else { ' ' });
                    if last == '*' && d == '/' {
                        break;
                    }
                    last = d;
                }
            }
            ('"', _) => {
                out.push(' ');
                for d in chars.by_ref() {
                    out.push(if d == '\n' { '\n' } else { ' ' });
                    if d == '"' {
                        break;
                    }
                }
            }
            _ => out.push(c),
        }
    }
    out
}

/// The 1-based lines of `text` that hold a `//` outside a string literal.
fn comment_lines(text: &str) -> Vec<usize> {
    let mut lines = vec![];
    let (mut in_block, mut in_string) = (false, false);
    for (index, line) in text.lines().enumerate() {
        let bytes = line.as_bytes();
        let mut at = 0;
        while at < bytes.len() {
            let (c, next) = (bytes[at], bytes.get(at + 1).copied());
            if in_block {
                if c == b'*' && next == Some(b'/') {
                    in_block = false;
                    at += 1;
                }
            } else if in_string {
                in_string = c != b'"';
            } else if c == b'"' {
                in_string = true;
            } else if c == b'/' && next == Some(b'*') {
                in_block = true;
                at += 1;
            } else if c == b'/' && next == Some(b'/') {
                lines.push(index + 1);
                break;
            }
            at += 1;
        }
        in_string = false;
    }
    lines
}

/// Whether `word` appears in `line` as a whole word.
fn has_word(line: &str, word: &str) -> bool {
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    line.match_indices(word).any(|(at, _)| {
        !line[..at].chars().next_back().is_some_and(is_word)
            && !line[at + word.len()..].chars().next().is_some_and(is_word)
    })
}

/// The hits of one file `file` of text `text`; `own_header` is the one quoted include a source may make.
fn file_hits(file: &str, text: &str, own_header: &str) -> Vec<String> {
    let mut hits = vec![];
    let mut hit = |line: usize, rule: &str, what: &str| {
        hits.push(format!(
            "{file}: the C target refuses line {line} under {rule}: {what}"
        ))
    };
    for line in comment_lines(text) {
        hit(line, "audit.comment", "a // comment; block comments only");
    }
    let code = code_of(text);
    let original: Vec<&str> = text.lines().collect();
    for (index, line) in code.lines().enumerate() {
        let number = index + 1;
        // the include target is a string literal, which the blanked code no longer shows
        if let Some(rest) = original[index].trim_start().strip_prefix('#') {
            let rest = rest.trim_start();
            if rest.starts_with("pragma") {
                hit(number, "audit.token", "#pragma");
            }
            if let Some(target) = rest.strip_prefix("include") {
                let target = target.trim();
                let own = target == format!("\"{own_header}\"");
                if !own && !SYSTEM_HEADERS.contains(&target) {
                    hit(number, "audit.include", target);
                }
            }
            continue;
        }
        for word in BANNED {
            if has_word(line, word) {
                hit(number, "audit.token", word);
            }
        }
        if line.contains("::") {
            hit(number, "audit.token", "::");
        }
        if line.contains("= {") || line.contains("={") {
            hit(number, "audit.init", "a brace initialiser");
        }
        if has_word(line, "for") && !line.trim_end().ends_with('{') {
            hit(
                number,
                "audit.for",
                "a for whose body is not a compound statement",
            );
        }
    }
    hits
}

/// The hits of the source `c_text` and the header `h_text` of the unit `name`; none when both are clean.
pub(crate) fn audit(c_text: &str, h_text: &str, name: &str) -> Vec<String> {
    let header = format!("{name}.h");
    let mut hits = file_hits(&format!("{name}.c"), c_text, &header);
    hits.extend(file_hits(&header, h_text, &header));
    hits
}

#[cfg(test)]
mod tests {
    //! Each rule refuses its own text and nothing else.
    use super::*;

    /// A unit of the shape the writer makes.
    const CLEAN: &str = "/* u.c */\n#include <math.h>\n#include \"u.h\"\nint f(void)\n{\n    for (;;) {\n        return 0;\n    }\n}\n";

    /// Oracle: the rule list in the module text; the clean unit has no hit.
    #[test]
    fn a_clean_unit_has_no_hit() {
        assert!(audit(CLEAN, "/* u.h */\n", "u").is_empty());
    }

    /// Oracle: one text per rule, each naming its rule.
    #[test]
    fn each_rule_names_itself() {
        let cases = [
            ("int *p = malloc(4);\n", "audit.token"),
            ("#include <stdio.h>\n", "audit.include"),
            ("int a; // c\n", "audit.comment"),
            ("int a[2] = {1, 2};\n", "audit.init"),
            ("for (;;) return;\n", "audit.for"),
            ("switch (x) {\n", "audit.token"),
        ];
        for (text, rule) in cases {
            let hits = audit(text, "", "u");
            assert!(hits.iter().any(|h| h.contains(rule)), "{text}: {hits:?}");
        }
    }

    /// Oracle: words inside block comments and string literals are prose, not code.
    #[test]
    fn prose_is_not_read_as_code() {
        assert!(audit("/* malloc goto */\nchar *s = \"free\";\n", "", "u").is_empty());
    }
}
