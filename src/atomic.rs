//! Utilidades atomicas comunes a varios modulos.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Actualiza `a` con `f` en un bucle de compare-and-swap (`SeqCst`), como
/// `AtomicUsize::fetch_update`/`try_update`: `Ok(anterior)` si `f` devolvio un
/// valor nuevo y se guardo, `Err(actual)` si `f` devolvio `None`.
///
/// Se escribe a mano porque `fetch_update` esta obsoleto desde Rust 1.99 y su
/// sustituto `try_update` no existe en la version minima (1.75).
pub(crate) fn try_update(a: &AtomicUsize, mut f: impl FnMut(usize) -> Option<usize>) -> Result<usize, usize> {
    let mut prev = a.load(Ordering::SeqCst);
    while let Some(next) = f(prev) {
        match a.compare_exchange_weak(prev, next, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(old) => return Ok(old),
            Err(actual) => prev = actual,
        }
    }
    Err(prev)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn updates_until_the_closure_refuses() {
        let a = AtomicUsize::new(1);
        assert_eq!(try_update(&a, |n| (n < 2).then_some(n + 1)), Ok(1));
        assert_eq!(try_update(&a, |n| (n < 2).then_some(n + 1)), Err(2));
        assert_eq!(a.load(Ordering::SeqCst), 2);
    }
}
