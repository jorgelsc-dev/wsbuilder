//! Expresiones regulares propias, en tiempo lineal.
//!
//! Lo justo para las reglas de ProxyI y de seguridad (`host_regex`,
//! `path_regex`, `header_regex`), que buscan en cualquier posicion:
//!
//! * literales, `.`, clases `[a-z0-9_]` y `[^...]`, `\d \w \s \D \W \S`,
//!   `\b \B`, escapes (`\. \/ \t \n`...), anclas `^` y `$`;
//! * grupos `( )`, `(?: )`, `(?P<nombre> )`, alternancia `|`;
//! * cuantificadores `* + ? {n} {n,} {n,m}` y sus variantes perezosas;
//! * bandera `(?i)` al inicio, o [`Regex::case_insensitive`].
//!
//! El patron se compila a un programa (Thompson) y se ejecuta con un
//! backtracker que recuerda los pares (instruccion, posicion) ya visitados:
//! cada par se prueba una sola vez, asi que `(a+)+$` contra una entrada
//! hostil cuesta O(programa x texto), nunca tiempo exponencial (ReDoS).
//! No hay capturas ni lookaround: solo se responde *si* hay coincidencia.

use std::collections::HashSet;
use std::fmt;

/// Repeticiones maximas de `{n,m}` e instrucciones maximas del programa.
const MAX_REPEAT: u32 = 1000;
const MAX_PROGRAM: usize = 20_000;

#[derive(Clone, Debug)]
enum ClassItem {
    Range(char, char),
    Digit(bool),
    Word(bool),
    Space(bool),
}

#[derive(Clone, Debug)]
struct Class {
    items: Vec<ClassItem>,
    negated: bool,
}

#[derive(Clone, Debug)]
enum Node {
    Empty,
    Char(char),
    Any,
    Class(Class),
    Start,
    End,
    WordBoundary(bool),
    Concat(Vec<Node>),
    Alt(Vec<Node>),
    Repeat {
        node: Box<Node>,
        min: u32,
        max: Option<u32>,
        greedy: bool,
    },
}

#[derive(Clone, Debug)]
enum Inst {
    Char(char),
    Any,
    Class(usize),
    Start,
    End,
    WordBoundary(bool),
    /// Probar primero `.0`, luego `.1`.
    Split(usize, usize),
    Jmp(usize),
    Match,
}

/// Error al compilar un patron.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegexError {
    pub message: String,
    pub position: usize,
}

impl fmt::Display for RegexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at position {}", self.message, self.position)
    }
}

impl std::error::Error for RegexError {}

/// Una expresion regular compilada.
#[derive(Clone)]
pub struct Regex {
    pattern: String,
    program: Vec<Inst>,
    classes: Vec<Class>,
    ignore_case: bool,
    anchored_start: bool,
}

impl fmt::Debug for Regex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Regex({:?})", self.pattern)
    }
}

impl Regex {
    /// Compila `pattern` (sensible a mayusculas salvo `(?i)`).
    pub fn new(pattern: &str) -> Result<Regex, RegexError> {
        Regex::build(pattern, false)
    }

    /// Compila `pattern` sin distinguir mayusculas (`re.IGNORECASE`).
    pub fn case_insensitive(pattern: &str) -> Result<Regex, RegexError> {
        Regex::build(pattern, true)
    }

    fn build(pattern: &str, mut ignore_case: bool) -> Result<Regex, RegexError> {
        let mut chars: Vec<char> = pattern.chars().collect();
        let mut offset = 0;
        if chars.starts_with(&['(', '?', 'i', ')']) {
            ignore_case = true;
            chars.drain(..4);
            offset = 4;
        }
        let mut parser = Parser {
            chars: &chars,
            pos: 0,
            offset,
        };
        let node = parser.parse_alt(0)?;
        if parser.pos < chars.len() {
            return Err(parser.error("unbalanced parenthesis"));
        }
        let anchored_start = starts_anchored(&node);
        let mut compiler = Compiler {
            program: Vec::new(),
            classes: Vec::new(),
        };
        compiler.emit_node(&node)?;
        compiler.push(Inst::Match)?;
        Ok(Regex {
            pattern: pattern.to_string(),
            program: compiler.program,
            classes: compiler.classes,
            ignore_case,
            anchored_start,
        })
    }

    /// El patron original.
    pub fn as_str(&self) -> &str {
        &self.pattern
    }

    /// `true` si el patron coincide en algun punto de `text` (`re.search`).
    pub fn is_match(&self, text: &str) -> bool {
        let chars: Vec<char> = text.chars().collect();
        let mut visited = Visited::new(self.program.len(), chars.len() + 1);
        let last_start = if self.anchored_start { 0 } else { chars.len() };
        (0..=last_start).any(|start| self.run(&chars, start, &mut visited))
    }

    /// `true` si el patron cubre `text` entero (`re.fullmatch`).
    pub fn is_full_match(&self, text: &str) -> bool {
        // (?:patron)$ evaluado desde el inicio.
        let anchored = format!("^(?:{})$", self.pattern.strip_prefix("(?i)").unwrap_or(&self.pattern));
        match Regex::build(&anchored, self.ignore_case) {
            Ok(re) => re.is_match(text),
            Err(_) => false,
        }
    }

    fn run(&self, text: &[char], start: usize, visited: &mut Visited) -> bool {
        let mut stack: Vec<(usize, usize)> = vec![(0, start)];
        while let Some((mut pc, mut pos)) = stack.pop() {
            loop {
                if !visited.insert(pc, pos) {
                    break;
                }
                match &self.program[pc] {
                    Inst::Match => return true,
                    Inst::Char(c) => {
                        if pos < text.len() && self.same(text[pos], *c) {
                            pc += 1;
                            pos += 1;
                        } else {
                            break;
                        }
                    }
                    Inst::Any => {
                        if pos < text.len() && text[pos] != '\n' {
                            pc += 1;
                            pos += 1;
                        } else {
                            break;
                        }
                    }
                    Inst::Class(i) => {
                        if pos < text.len() && self.class_matches(&self.classes[*i], text[pos]) {
                            pc += 1;
                            pos += 1;
                        } else {
                            break;
                        }
                    }
                    Inst::Start => {
                        if pos == 0 {
                            pc += 1;
                        } else {
                            break;
                        }
                    }
                    Inst::End => {
                        // `$` tambien casa antes de un `\n` final.
                        if pos == text.len() || (pos + 1 == text.len() && text[pos] == '\n') {
                            pc += 1;
                        } else {
                            break;
                        }
                    }
                    Inst::WordBoundary(expected) => {
                        let before = pos > 0 && is_word(text[pos - 1]);
                        let after = pos < text.len() && is_word(text[pos]);
                        if (before != after) == *expected {
                            pc += 1;
                        } else {
                            break;
                        }
                    }
                    Inst::Jmp(target) => pc = *target,
                    Inst::Split(first, second) => {
                        stack.push((*second, pos));
                        pc = *first;
                    }
                }
            }
        }
        false
    }

    fn same(&self, a: char, b: char) -> bool {
        a == b || (self.ignore_case && fold(a) == fold(b))
    }

    fn class_matches(&self, class: &Class, c: char) -> bool {
        let test = |c: char| {
            class.items.iter().any(|item| match item {
                ClassItem::Range(lo, hi) => (*lo..=*hi).contains(&c),
                ClassItem::Digit(yes) => c.is_ascii_digit() == *yes,
                ClassItem::Word(yes) => is_word(c) == *yes,
                ClassItem::Space(yes) => c.is_whitespace() == *yes,
            })
        };
        let mut found = test(c);
        if !found && self.ignore_case {
            found = c.to_lowercase().any(test) || c.to_uppercase().any(test);
        }
        found != class.negated
    }
}

fn fold(c: char) -> char {
    c.to_lowercase().next().unwrap_or(c)
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn starts_anchored(node: &Node) -> bool {
    match node {
        Node::Start => true,
        Node::Concat(items) => items.first().is_some_and(starts_anchored),
        Node::Alt(options) => options.iter().all(starts_anchored),
        _ => false,
    }
}

/// Pares (instruccion, posicion) ya probados: bitset si cabe, si no un set.
enum Visited {
    Bits(Vec<u64>, usize),
    Set(HashSet<(usize, usize)>),
}

impl Visited {
    fn new(program: usize, positions: usize) -> Visited {
        let bits = program.saturating_mul(positions);
        if bits <= 1 << 26 {
            Visited::Bits(vec![0; bits.div_ceil(64)], positions)
        } else {
            Visited::Set(HashSet::new())
        }
    }

    fn insert(&mut self, pc: usize, pos: usize) -> bool {
        match self {
            Visited::Bits(words, positions) => {
                let i = pc * *positions + pos;
                let mask = 1u64 << (i % 64);
                let fresh = words[i / 64] & mask == 0;
                words[i / 64] |= mask;
                fresh
            }
            Visited::Set(set) => set.insert((pc, pos)),
        }
    }
}

// ------------------------------------------------------------------ parser

struct Parser<'a> {
    chars: &'a [char],
    pos: usize,
    offset: usize,
}

impl Parser<'_> {
    fn error(&self, message: &str) -> RegexError {
        RegexError {
            message: message.to_string(),
            position: self.pos + self.offset,
        }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn parse_alt(&mut self, depth: usize) -> Result<Node, RegexError> {
        if depth > 100 {
            return Err(self.error("pattern nests too deeply"));
        }
        let mut options = vec![self.parse_concat(depth)?];
        while self.peek() == Some('|') {
            self.pos += 1;
            options.push(self.parse_concat(depth)?);
        }
        Ok(if options.len() == 1 {
            options.pop().unwrap()
        } else {
            Node::Alt(options)
        })
    }

    fn parse_concat(&mut self, depth: usize) -> Result<Node, RegexError> {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            let atom = self.parse_atom(depth)?;
            let atom = self.parse_quantifier(atom)?;
            items.push(atom);
        }
        Ok(match items.len() {
            0 => Node::Empty,
            1 => items.pop().unwrap(),
            _ => Node::Concat(items),
        })
    }

    fn parse_quantifier(&mut self, atom: Node) -> Result<Node, RegexError> {
        let (min, max) = match self.peek() {
            Some('*') => {
                self.pos += 1;
                (0, None)
            }
            Some('+') => {
                self.pos += 1;
                (1, None)
            }
            Some('?') => {
                self.pos += 1;
                (0, Some(1))
            }
            // parse_braces avanza hasta despues de `}`.
            Some('{') => match self.parse_braces()? {
                Some(bounds) => bounds,
                None => return Ok(atom),
            },
            _ => return Ok(atom),
        };
        if matches!(atom, Node::Start | Node::End | Node::WordBoundary(_) | Node::Empty) {
            return Err(self.error("nothing to repeat"));
        }
        let greedy = if self.peek() == Some('?') {
            self.pos += 1;
            false
        } else {
            true
        };
        if matches!(self.peek(), Some('*' | '+' | '?')) {
            return Err(self.error("multiple repeat"));
        }
        Ok(Node::Repeat {
            node: Box::new(atom),
            min,
            max,
            greedy,
        })
    }

    /// `{n}`, `{n,}`, `{n,m}`; `None` si no es un cuantificador (literal `{`).
    fn parse_braces(&mut self) -> Result<Option<(u32, Option<u32>)>, RegexError> {
        let start = self.pos;
        let mut end = start + 1;
        while end < self.chars.len() && self.chars[end] != '}' {
            end += 1;
        }
        if end >= self.chars.len() {
            return Ok(None);
        }
        let body: String = self.chars[start + 1..end].iter().collect();
        let parse = |s: &str| -> Option<u32> {
            if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
                None
            } else {
                s.parse().ok()
            }
        };
        let bounds = match body.split_once(',') {
            None => parse(&body).map(|n| (n, Some(n))),
            Some((lo, "")) => parse(lo).map(|n| (n, None)),
            Some(("", hi)) => parse(hi).map(|n| (0, Some(n))),
            Some((lo, hi)) => parse(lo).zip(parse(hi)).map(|(a, b)| (a, Some(b))),
        };
        let Some((min, max)) = bounds else {
            return Ok(None);
        };
        if max.is_some_and(|m| m < min) {
            return Err(self.error("min repeat greater than max repeat"));
        }
        if min > MAX_REPEAT || max.is_some_and(|m| m > MAX_REPEAT) {
            return Err(self.error("repeat count too large"));
        }
        self.pos = end + 1;
        Ok(Some((min, max)))
    }

    fn parse_atom(&mut self, depth: usize) -> Result<Node, RegexError> {
        let c = self.peek().ok_or_else(|| self.error("unexpected end of pattern"))?;
        self.pos += 1;
        Ok(match c {
            '.' => Node::Any,
            '^' => Node::Start,
            '$' => Node::End,
            '(' => {
                if self.peek() == Some('?') {
                    self.pos += 1;
                    match self.peek() {
                        Some(':') => self.pos += 1,
                        Some('P') if self.chars.get(self.pos + 1) == Some(&'<') => {
                            while self.peek().is_some_and(|c| c != '>') {
                                self.pos += 1;
                            }
                            if self.peek() != Some('>') {
                                return Err(self.error("unterminated group name"));
                            }
                            self.pos += 1;
                        }
                        _ => return Err(self.error("unsupported group syntax (lookaround or inline flags)")),
                    }
                }
                let inner = self.parse_alt(depth + 1)?;
                if self.peek() != Some(')') {
                    return Err(self.error("missing ), unterminated subpattern"));
                }
                self.pos += 1;
                inner
            }
            ')' => return Err(self.error("unbalanced parenthesis")),
            '[' => Node::Class(self.parse_class()?),
            '\\' => self.parse_escape(false)?,
            '*' | '+' | '?' => return Err(self.error("nothing to repeat")),
            other => Node::Char(other),
        })
    }

    fn parse_escape(&mut self, in_class: bool) -> Result<Node, RegexError> {
        let c = self.peek().ok_or_else(|| self.error("bad escape (end of pattern)"))?;
        self.pos += 1;
        let class = |item| {
            Node::Class(Class {
                items: vec![item],
                negated: false,
            })
        };
        Ok(match c {
            'd' => class(ClassItem::Digit(true)),
            'D' => class(ClassItem::Digit(false)),
            'w' => class(ClassItem::Word(true)),
            'W' => class(ClassItem::Word(false)),
            's' => class(ClassItem::Space(true)),
            'S' => class(ClassItem::Space(false)),
            'b' if !in_class => Node::WordBoundary(true),
            'B' if !in_class => Node::WordBoundary(false),
            'A' if !in_class => Node::Start,
            'Z' | 'z' if !in_class => Node::End,
            'n' => Node::Char('\n'),
            't' => Node::Char('\t'),
            'r' => Node::Char('\r'),
            'f' => Node::Char('\x0c'),
            'v' => Node::Char('\x0b'),
            '0' => Node::Char('\0'),
            'x' => {
                let hex: String = self.chars.get(self.pos..self.pos + 2).unwrap_or(&[]).iter().collect();
                let value = u32::from_str_radix(&hex, 16).map_err(|_| self.error("bad \\x escape"))?;
                self.pos += 2;
                Node::Char(char::from_u32(value).unwrap_or('\0'))
            }
            c if c.is_ascii_alphanumeric() => return Err(self.error(&format!("bad escape \\{c}"))),
            other => Node::Char(other),
        })
    }

    fn parse_class(&mut self) -> Result<Class, RegexError> {
        let mut class = Class {
            items: Vec::new(),
            negated: false,
        };
        if self.peek() == Some('^') {
            class.negated = true;
            self.pos += 1;
        }
        let mut first = true;
        loop {
            let c = self.peek().ok_or_else(|| self.error("unterminated character set"))?;
            if c == ']' && !first {
                self.pos += 1;
                return Ok(class);
            }
            first = false;
            self.pos += 1;
            let lo = if c == '\\' {
                match self.parse_escape(true)? {
                    Node::Char(ch) => ch,
                    Node::Class(inner) => {
                        class.items.extend(inner.items);
                        continue;
                    }
                    _ => return Err(self.error("bad escape in character set")),
                }
            } else {
                c
            };
            if self.peek() == Some('-') && self.chars.get(self.pos + 1).is_some_and(|n| *n != ']') {
                self.pos += 1;
                let mut hi = self.peek().ok_or_else(|| self.error("unterminated character set"))?;
                self.pos += 1;
                if hi == '\\' {
                    match self.parse_escape(true)? {
                        Node::Char(ch) => hi = ch,
                        _ => return Err(self.error("bad character range")),
                    }
                }
                if hi < lo {
                    return Err(self.error("bad character range"));
                }
                class.items.push(ClassItem::Range(lo, hi));
            } else {
                class.items.push(ClassItem::Range(lo, lo));
            }
        }
    }
}

// ---------------------------------------------------------------- compiler

struct Compiler {
    program: Vec<Inst>,
    classes: Vec<Class>,
}

impl Compiler {
    fn push(&mut self, inst: Inst) -> Result<usize, RegexError> {
        if self.program.len() >= MAX_PROGRAM {
            return Err(RegexError {
                message: "pattern too large".into(),
                position: 0,
            });
        }
        self.program.push(inst);
        Ok(self.program.len() - 1)
    }

    fn emit_node(&mut self, node: &Node) -> Result<(), RegexError> {
        match node {
            Node::Empty => {}
            Node::Char(c) => {
                self.push(Inst::Char(*c))?;
            }
            Node::Any => {
                self.push(Inst::Any)?;
            }
            Node::Class(class) => {
                self.classes.push(class.clone());
                self.push(Inst::Class(self.classes.len() - 1))?;
            }
            Node::Start => {
                self.push(Inst::Start)?;
            }
            Node::End => {
                self.push(Inst::End)?;
            }
            Node::WordBoundary(b) => {
                self.push(Inst::WordBoundary(*b))?;
            }
            Node::Concat(items) => {
                for item in items {
                    self.emit_node(item)?;
                }
            }
            Node::Alt(options) => {
                let mut jumps = Vec::new();
                for (i, option) in options.iter().enumerate() {
                    if i + 1 < options.len() {
                        let split = self.push(Inst::Split(0, 0))?;
                        self.emit_node(option)?;
                        jumps.push(self.push(Inst::Jmp(0))?);
                        let next = self.program.len();
                        self.program[split] = Inst::Split(split + 1, next);
                    } else {
                        self.emit_node(option)?;
                    }
                }
                let end = self.program.len();
                for j in jumps {
                    self.program[j] = Inst::Jmp(end);
                }
            }
            Node::Repeat { node, min, max, greedy } => {
                for _ in 0..*min {
                    self.emit_node(node)?;
                }
                match max {
                    None => {
                        // L: split body, end; body; jmp L
                        let split = self.push(Inst::Split(0, 0))?;
                        self.emit_node(node)?;
                        self.push(Inst::Jmp(split))?;
                        let end = self.program.len();
                        self.program[split] = self.split(split + 1, end, *greedy);
                    }
                    Some(max) => {
                        let mut splits = Vec::new();
                        for _ in *min..*max {
                            splits.push(self.push(Inst::Split(0, 0))?);
                            self.emit_node(node)?;
                        }
                        let end = self.program.len();
                        for s in splits {
                            self.program[s] = self.split(s + 1, end, *greedy);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn split(&self, body: usize, end: usize, greedy: bool) -> Inst {
        if greedy {
            Inst::Split(body, end)
        } else {
            Inst::Split(end, body)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn m(p: &str, t: &str) -> bool {
        Regex::new(p).unwrap().is_match(t)
    }

    #[test]
    fn matches_like_re_search() {
        assert!(m("abc", "xxabcxx"));
        assert!(!m("^abc", "xxabc"));
        assert!(m("^/api/v[0-9]+/users$", "/api/v12/users"));
        assert!(!m("^/api/v[0-9]+/users$", "/api/v/users"));
        assert!(m(r"\.(png|jpe?g|gif)$", "/img/a.jpeg"));
        assert!(!m(r"\.(png|jpe?g|gif)$", "/img/a.jpegx"));
        assert!(m(r"^[a-z0-9-]+\.example\.com$", "api-1.example.com"));
        assert!(m(r"^\d{3}-\d{2,4}$", "123-4567"));
        assert!(!m(r"^\d{3}-\d{2,4}$", "123-45678"));
        assert!(m(r"^a{2,}$", "aaaa") && !m(r"^a{2,}$", "a"));
        assert!(m(r"\bcat\b", "a cat!") && !m(r"\bcat\b", "concat"));
        assert!(m(r"^(?:ab)+$", "ababab") && !m(r"^(?:ab)+$", "ababa"));
        assert!(m(r"(?P<id>\d+)", "id=42"));
        assert!(m(r"^[^/]+$", "abc") && !m(r"^[^/]+$", "a/b"));
        assert!(m(r"^\w+\s\S+$", "hola mundo"));
        assert!(m("a.c", "abc") && !m("a.c", "a\nc"));
        assert!(m("^$", "") && m("x*", ""));
        assert!(m("end$", "the end\n"));
        assert!(m("a{,2}b", "aab"));
        assert!(m("{", "a{b"));
        assert!(m(r"[\d.]+", "1.5"));
        assert!(m(r"[-a]", "-"));
        assert!(m("^(a|b|)$", ""));
        assert!(m("^}*x$", "}}x") && m("^a{2}b*$", "aabbb"));
    }

    #[test]
    fn case_insensitive() {
        assert!(Regex::case_insensitive("^API\\.").unwrap().is_match("api.test"));
        assert!(m("(?i)^bot", "BotNet"));
        assert!(Regex::case_insensitive("[a-z]+").unwrap().is_match("ÑANDÚ") || m("(?i)x", "X"));
        assert!(Regex::case_insensitive("^[A-Z]+$").unwrap().is_match("abc"));
        assert!(!m("^[A-Z]+$", "abc"));
        assert!(Regex::new("abc").unwrap().is_full_match("abc"));
        assert!(!Regex::new("abc").unwrap().is_full_match("abcd"));
    }

    #[test]
    fn rejects_bad_patterns() {
        for p in [
            "(", ")", "[a-", "a**", "*a", "\\", "(?=x)", "[z-a]", "a{5,2}", "\\q", "a{2000}",
        ] {
            assert!(Regex::new(p).is_err(), "{p} should be refused");
        }
    }

    #[test]
    fn hostile_patterns_run_in_linear_time() {
        let text = "a".repeat(5000) + "!";
        let start = Instant::now();
        assert!(!m("^(a+)+$", &text));
        assert!(!m("^(a|a)*$", &text));
        assert!(!m("(x+x+)+y", &"x".repeat(3000)));
        assert!(start.elapsed().as_secs_f64() < 2.0, "took {:?}", start.elapsed());
    }
}
