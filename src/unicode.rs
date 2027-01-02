//! Unicode sin crates: categorías generales, normalización (NFC, NFD, NFKC,
//! NFKD), `casefold`, `lower`/`upper` y espacios, segun la base de datos de
//! caracteres de Unicode (tablas en `unicode_tables.rs`).
//!
//! ```
//! use wsbuilder::unicode;
//! assert_eq!(unicode::normalize("NFC", "e\u{301}").unwrap(), "\u{e9}");
//! assert_eq!(unicode::casefold("Straße"), "strasse");
//! assert_eq!(unicode::category('A'), "Lu");
//! ```

use crate::unicode_tables as t;

/// Versión de Unicode de las tablas.
pub use crate::unicode_tables::UNICODE_VERSION;

const S_BASE: u32 = 0xAC00;
const L_BASE: u32 = 0x1100;
const V_BASE: u32 = 0x1161;
const T_BASE: u32 = 0x11A7;
const L_COUNT: u32 = 19;
const V_COUNT: u32 = 21;
const T_COUNT: u32 = 28;
const N_COUNT: u32 = V_COUNT * T_COUNT;
const S_COUNT: u32 = L_COUNT * N_COUNT;

fn range_lookup(table: &[(u32, u32, u8)], cp: u32) -> Option<u8> {
    let index = table.partition_point(|entry| entry.1 < cp);
    match table.get(index) {
        Some(&(start, _, value)) if start <= cp => Some(value),
        _ => None,
    }
}

fn mapping_lookup<'a>(index: &[(u32, u16, u8)], data: &'a [u32], cp: u32) -> Option<&'a [u32]> {
    index.binary_search_by_key(&cp, |entry| entry.0).ok().map(|i| {
        let (_, start, len) = index[i];
        &data[start as usize..start as usize + len as usize]
    })
}

/// Categoría general de dos letras (`"Lu"`, `"Nd"`, `"Zs"`...), como
/// `unicodedata.category`.
pub fn category(c: char) -> &'static str {
    t::CATEGORY_NAMES[range_lookup(t::CATEGORY, c as u32).unwrap_or(0) as usize]
}

/// `true` si la categoría empieza por `L` (letra).
pub fn is_letter(c: char) -> bool {
    category(c).starts_with('L')
}

/// `true` si la categoría empieza por `N` (número).
pub fn is_number(c: char) -> bool {
    category(c).starts_with('N')
}

/// `true` si la categoría empieza por `M` (marca).
pub fn is_mark(c: char) -> bool {
    category(c).starts_with('M')
}

/// Espacio en blanco: categoría `Zs` o clase bidi `WS`/`B`/`S`.
pub fn is_py_space(c: char) -> bool {
    t::PY_SPACE.binary_search(&(c as u32)).is_ok()
}

/// Propiedad Unicode `White_Space` (`\s` de los tokenizadores): `isspace()`
/// sin los separadores U+001C..U+001F.
pub fn is_white_space(c: char) -> bool {
    is_py_space(c) && !('\u{1c}'..='\u{1f}').contains(&c)
}

/// Clase combinante canónica (`unicodedata.combining`).
pub fn combining(c: char) -> u8 {
    range_lookup(t::CCC, c as u32).unwrap_or(0)
}

fn push_mapped(out: &mut String, index: &[(u32, u16, u8)], data: &[u32], text: &str) {
    for c in text.chars() {
        match mapping_lookup(index, data, c as u32) {
            Some(mapped) => out.extend(mapped.iter().filter_map(|&cp| char::from_u32(cp))),
            None => out.push(c),
        }
    }
}

/// Plegado de mayúsculas completo (`CaseFolding.txt`, estados C y F).
pub fn casefold(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    push_mapped(&mut out, t::CASEFOLD_INDEX, t::CASEFOLD_DATA, text);
    out
}

/// Minúsculas completas (`SpecialCasing.txt` incluido).
pub fn lower(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if c == '\u{3a3}' {
            // Sigma final: tras una letra con mayúsculas/minúsculas
            // y sin otra a continuación.
            let cased = |ch: char| matches!(category(ch), "Lu" | "Ll" | "Lt");
            let ignorable = |ch: char| matches!(category(ch), "Mn" | "Me" | "Cf" | "Lm" | "Sk");
            let before = chars[..i]
                .iter()
                .rev()
                .find(|&&ch| !ignorable(ch))
                .is_some_and(|&ch| cased(ch));
            let after = chars[i + 1..]
                .iter()
                .find(|&&ch| !ignorable(ch))
                .is_some_and(|&ch| cased(ch));
            out.push(if before && !after { '\u{3c2}' } else { '\u{3c3}' });
            continue;
        }
        match mapping_lookup(t::LOWER_INDEX, t::LOWER_DATA, c as u32) {
            Some(mapped) => out.extend(mapped.iter().filter_map(|&cp| char::from_u32(cp))),
            None => out.push(c),
        }
    }
    out
}

/// Mayúsculas completas (`SpecialCasing.txt` incluido).
pub fn upper(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    push_mapped(&mut out, t::UPPER_INDEX, t::UPPER_DATA, text);
    out
}

/// Forma de normalización Unicode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    /// Composición canónica.
    Nfc,
    /// Descomposición canónica.
    Nfd,
    /// Composición de compatibilidad.
    Nfkc,
    /// Descomposición de compatibilidad.
    Nfkd,
}

impl Form {
    /// Lee `"NFC"`, `"NFD"`, `"NFKC"` o `"NFKD"`.
    pub fn parse(name: &str) -> Option<Form> {
        match name {
            "NFC" => Some(Form::Nfc),
            "NFD" => Some(Form::Nfd),
            "NFKC" => Some(Form::Nfkc),
            "NFKD" => Some(Form::Nfkd),
            _ => None,
        }
    }

    /// Nombre de la forma.
    pub fn name(self) -> &'static str {
        match self {
            Form::Nfc => "NFC",
            Form::Nfd => "NFD",
            Form::Nfkc => "NFKC",
            Form::Nfkd => "NFKD",
        }
    }
}

fn decompose_into(out: &mut Vec<u32>, cp: u32, compat: bool) {
    if (S_BASE..S_BASE + S_COUNT).contains(&cp) {
        let s = cp - S_BASE;
        out.push(L_BASE + s / N_COUNT);
        out.push(V_BASE + (s % N_COUNT) / T_COUNT);
        if s % T_COUNT != 0 {
            out.push(T_BASE + s % T_COUNT);
        }
        return;
    }
    if compat {
        if let Some(mapped) = mapping_lookup(t::COMPAT_INDEX, t::DECOMP_DATA, cp) {
            out.extend_from_slice(mapped);
            return;
        }
    }
    match mapping_lookup(t::CANON_INDEX, t::DECOMP_DATA, cp) {
        Some(mapped) => out.extend_from_slice(mapped),
        None => out.push(cp),
    }
}

fn ccc(cp: u32) -> u8 {
    range_lookup(t::CCC, cp).unwrap_or(0)
}

fn decompose(text: &str, compat: bool) -> Vec<u32> {
    let mut out = Vec::with_capacity(text.len());
    for c in text.chars() {
        decompose_into(&mut out, c as u32, compat);
    }
    // Orden canónico: ordenación estable de cada tramo de no iniciales.
    let mut i = 0;
    while i < out.len() {
        if ccc(out[i]) == 0 {
            i += 1;
            continue;
        }
        let start = i;
        while i < out.len() && ccc(out[i]) != 0 {
            i += 1;
        }
        out[start..i].sort_by_key(|&cp| ccc(cp));
    }
    out
}

fn compose_pair(a: u32, b: u32) -> Option<u32> {
    if (L_BASE..L_BASE + L_COUNT).contains(&a) && (V_BASE..V_BASE + V_COUNT).contains(&b) {
        return Some(S_BASE + ((a - L_BASE) * V_COUNT + (b - V_BASE)) * T_COUNT);
    }
    if (S_BASE..S_BASE + S_COUNT).contains(&a)
        && (a - S_BASE) % T_COUNT == 0
        && (T_BASE + 1..T_BASE + T_COUNT).contains(&b)
    {
        return Some(a + (b - T_BASE));
    }
    t::COMPOSE
        .binary_search_by_key(&(a, b), |entry| (entry.0, entry.1))
        .ok()
        .map(|i| t::COMPOSE[i].2)
}

fn compose(chars: &mut Vec<u32>) {
    let mut out: Vec<u32> = Vec::with_capacity(chars.len());
    let mut starter: Option<usize> = None;
    // Clase del último carácter conservado tras el inicial (`None`: ninguno).
    let mut last_class: Option<u8> = None;
    for &cp in chars.iter() {
        let class = ccc(cp);
        if let Some(index) = starter {
            let blocked = matches!(last_class, Some(last) if last == 0 || last >= class);
            if !blocked {
                if let Some(composite) = compose_pair(out[index], cp) {
                    out[index] = composite;
                    continue;
                }
            }
        }
        if class == 0 {
            starter = Some(out.len());
            last_class = None;
        } else {
            last_class = Some(class);
        }
        out.push(cp);
    }
    *chars = out;
}

/// Normaliza `text` en la forma indicada (`unicodedata.normalize`).
pub fn normalize_form(form: Form, text: &str) -> String {
    if text.is_ascii() {
        return text.to_string();
    }
    let compat = matches!(form, Form::Nfkc | Form::Nfkd);
    let mut chars = decompose(text, compat);
    if matches!(form, Form::Nfc | Form::Nfkc) {
        compose(&mut chars);
    }
    chars.into_iter().filter_map(char::from_u32).collect()
}

/// Como [`normalize_form`] con el nombre de la forma; `None` si no existe
/// (formas válidas: `NFC`, `NFD`, `NFKC` y `NFKD`).
pub fn normalize(form: &str, text: &str) -> Option<String> {
    Form::parse(form).map(|form| normalize_form(form, text))
}

/// Carácter imprimible: todo salvo las
/// categorías `C*` y `Z*`, con la excepción del espacio ASCII.
pub fn is_printable(c: char) -> bool {
    c == ' ' || !matches!(category(c).as_bytes()[0], b'C' | b'Z')
}

/// `str.isspace()` de un carácter: White_Space de Unicode más los
/// separadores U+001C..U+001F, que también cuentan.
pub(crate) fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `str.strip()`.
pub(crate) fn py_strip(value: &str) -> &str {
    value.trim_matches(py_isspace)
}

/// Texto entre comillas para mensajes: simples (dobles si el texto tiene `'` y no
/// `"`), con escapes `\n`, `\xNN`, `\uNNNN` y `\UNNNNNNNN` para lo no imprimible.
pub fn py_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if is_printable(c) => out.push(c),
            c if (c as u32) < 0x100 => out.push_str(&format!("\\x{:02x}", c as u32)),
            c if (c as u32) < 0x10000 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push_str(&format!("\\U{:08x}", c as u32)),
        }
    }
    out.push(quote);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn categories_and_spaces() {
        assert_eq!(category('a'), "Ll");
        assert_eq!(category('5'), "Nd");
        assert_eq!(category('\u{301}'), "Mn");
        assert_eq!(category('\u{10ffff}'), "Cn");
        assert!(is_letter('ñ') && is_number('٣') && !is_letter('-'));
        assert!(is_py_space('\u{1c}') && !is_white_space('\u{1c}'));
        assert!(is_white_space('\u{3000}') && is_white_space('\n') && !is_white_space('x'));
    }

    #[test]
    fn normalization_forms() {
        assert_eq!(normalize_form(Form::Nfd, "\u{e9}"), "e\u{301}");
        assert_eq!(normalize_form(Form::Nfc, "\u{1e0b}\u{323}"), "\u{1e0d}\u{307}");
        assert_eq!(normalize_form(Form::Nfc, "\u{d55c}"), "\u{d55c}");
        assert_eq!(normalize_form(Form::Nfd, "\u{d55c}"), "\u{1112}\u{1161}\u{11ab}");
        assert_eq!(normalize_form(Form::Nfc, "\u{1112}\u{1161}\u{11ab}"), "\u{d55c}");
        assert_eq!(normalize_form(Form::Nfkc, "\u{fb01}\u{2075}"), "fi5");
        assert_eq!(normalize_form(Form::Nfkd, "\u{385}"), " \u{308}\u{301}");
        assert_eq!(normalize_form(Form::Nfc, "\u{385}"), "\u{385}");
        assert!(normalize("XYZ", "a").is_none());
    }

    #[test]
    fn case_mappings() {
        assert_eq!(casefold("ΣΑΣ İ ﬀ"), "σασ i\u{307} ff");
        assert_eq!(lower("ΣΑΣ"), "σας");
        assert_eq!(upper("straße"), "STRASSE");
        assert_eq!(py_repr("a'b"), "\"a'b\"");
        assert_eq!(py_repr("x\n\u{7f}\u{200b}ñ"), "'x\\n\\x7f\\u200bñ'");
        assert_eq!(py_repr("'\""), "'\\'\"'");
    }
}
