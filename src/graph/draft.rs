//! El modelo borrador: uno pequeño escribe por delante lo que el grande comprueba en un
//! lote.
//!
//! Cada token sale de los logits del grande, así que el texto es el mismo. Lo que cambia
//! es el tiempo, y por eso se mide: una propuesta vale lo que ahorraría si el grande
//! elige esos tokens, con la confianza del borrador como probabilidad, menos lo que
//! cuesta escribirla y comprobarla. Si al final no compensa, el borrador se aparta un
//! rato.

use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use super::shared::{Pooled, Seat};
use super::{penalize, GraphModel, GraphResult, PREFILL_BATCH};
use crate::accel;

/// Tokens como mucho de una propuesta.
const MAX_TOKENS: usize = 8;
/// Confianza que se espera del token que aún no se ha escrito.
const HOPE: f64 = 0.7;
/// Peso de lo medido antes en cada medida nueva.
const MEMORY: f64 = 0.9;
/// Tokens sin borrador como mucho tras no compensar.
const MAX_PAUSE: usize = 64;
/// Tokens escritos con el borrador antes de juzgarlo.
const TRIAL: f64 = 4.0;
/// Tokens pendientes que el borrador lee junto al último, calculando también sus
/// logits: con más sale mejor un lote aparte.
const TOGETHER: usize = 4;

/// Lo que tarda el modelo grande en cada lote, en segundos.
#[derive(Clone, Copy, Default)]
struct Pace {
    /// Un lote de un token; 0 si no se ha medido.
    one: f64,
    /// Sumas de los mínimos cuadrados de los demás: peso, tokens, tokens al cuadrado,
    /// segundos y tokens por segundos.
    sums: [f64; 5],
    /// Un token del borrador.
    step: f64,
}

/// La media móvil `held` con una medida más. Una muy larga (otro programa, una pausa del
/// sistema) cuenta solo en parte.
fn blend(held: f64, value: f64) -> f64 {
    if held <= 0.0 {
        value
    } else {
        MEMORY * held + (1.0 - MEMORY) * value.min(4.0 * held)
    }
}

impl Pace {
    fn measure(&mut self, tokens: usize, seconds: f64) {
        if tokens == 1 {
            self.one = blend(self.one, seconds);
        } else if self.one > 0.0 {
            let (n, t) = (tokens as f64, seconds.min(4.0 * self.batch(tokens)));
            for (sum, value) in self.sums.iter_mut().zip([1.0, n, n * n, t, n * t]) {
                *sum = MEMORY * *sum + value;
            }
        }
    }

    /// La recta `(a, b)` de los lotes de dos tokens en adelante: tardan `a + b * tokens`.
    fn line(&self) -> (f64, f64) {
        let mut sums = self.sums;
        // Antes de medir, dos lotes supuestos. Luego apenas cuentan.
        for (n, cost) in [(2.0, 1.5), (8.0, 3.0)] {
            let t = cost * self.one;
            for (sum, value) in sums.iter_mut().zip([1.0, n, n * n, t, n * t]) {
                *sum += 0.5 * value;
            }
        }
        let [w, n, nn, t, nt] = sums;
        let b = ((w * nt - n * t) / (w * nn - n * n)).max(0.0);
        ((t - b * n) / w, b)
    }

    /// Lo que tardará un lote de `tokens`.
    fn batch(&self, tokens: usize) -> f64 {
        if tokens <= 1 {
            return self.one;
        }
        let (a, b) = self.line();
        (a + b * tokens as f64).max(self.one)
    }
}

/// Lo medido de un modelo grande, entre todas sus generaciones.
#[derive(Default)]
pub(super) struct Times(Mutex<Pace>);

impl Times {
    fn lock(&self) -> MutexGuard<'_, Pace> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn measure(&self, tokens: usize, seconds: f64) {
        self.lock().measure(tokens, seconds);
    }
}

/// Cómo elige el modelo grande cada token.
pub(super) struct Choice {
    pub(super) temperature: f64,
    pub(super) repeat_penalty: Option<f64>,
}

/// El borrador de una generación.
pub(super) struct Draft {
    model: Arc<GraphModel>,
    cache: Pooled,
    seat: Seat,
    times: Arc<Times>,
    prompt: usize,
    found: bool,
    /// Ya no propone más: falló o no le cabe la conversación.
    over: bool,
    /// Tokens que faltan para volver a proponer y los de la próxima pausa.
    wait: usize,
    pause: usize,
    /// Segundos y tokens de las últimas rondas.
    spent: f64,
    written: f64,
    /// Segundos de la ronda en marcha; `None` si no hay.
    round: Option<f64>,
}

impl Draft {
    /// El borrador de una generación de `target` con un prompt de `prompt` tokens.
    pub(super) fn new(target: &GraphModel, prompt: usize) -> Option<Draft> {
        let model = target.draft()?;
        Some(Draft {
            cache: Pooled::new(&model),
            seat: Seat::new(&model),
            model,
            times: target.times.clone(),
            prompt,
            found: false,
            over: false,
            wait: 0,
            pause: 1,
            spent: 0.0,
            written: 0.0,
            round: None,
        })
    }

    /// Hasta `limit` tokens que pueden seguir a `tokens`.
    pub(super) fn propose(&mut self, target: &GraphModel, tokens: &[u32], limit: usize, choice: &Choice) -> Vec<u32> {
        if self.over || limit == 0 {
            return Vec::new();
        }
        if self.wait > 0 {
            self.wait -= 1;
            return Vec::new();
        }
        // Un fallo del borrador (se cerró, por ejemplo) no lo es de la generación.
        let proposed = self.write(target, tokens, limit.min(MAX_TOKENS), choice);
        proposed.unwrap_or_else(|_| {
            self.over = true;
            Vec::new()
        })
    }

    fn write(&mut self, target: &GraphModel, tokens: &[u32], limit: usize, choice: &Choice) -> GraphResult<Vec<u32>> {
        let pace = *self.times.lock();
        if pace.one <= 0.0 {
            return Ok(Vec::new());
        }
        if tokens.len() + limit > self.model.max_context {
            self.over = true;
            return Ok(Vec::new());
        }
        if !self.found {
            self.found = true;
            self.cache.find(tokens);
        }
        let rate = self.rate(&pace);
        let cache = self.cache.get();
        let held = cache.common_prefix(tokens).min(tokens.len() - 1);
        let step = if pace.step > 0.0 {
            pace.step
        } else {
            pace.one * self.model.parameter_count as f64 / target.parameter_count.max(1) as f64
        };
        // Leer un prompt largo no se recupera en una respuesta corta: se empieza cuando
        // lo escrito ya ha costado lo mismo. En un lote, un token cuesta la cuarta parte.
        let unread = tokens.len() - held;
        if unread > MAX_PAUSE && unread as f64 * step / 4.0 > (tokens.len() - self.prompt) as f64 * pace.one {
            return Ok(Vec::new());
        }
        cache.truncate(held)?;
        let (_, slope) = pace.line();

        let mut started = Instant::now();
        let mut pending = tokens[held..].to_vec();
        if pending.len() > TOGETHER {
            let last = pending.split_off(pending.len() - 1);
            for chunk in pending.chunks(PREFILL_BATCH) {
                self.seat.pass(&self.model, chunk, cache, false, &mut || true)?;
                target.pause(started);
                // Es una lectura, no parte de la ronda.
                started = Instant::now();
            }
            pending = last;
        }
        let (mut out, mut chances) = (Vec::new(), Vec::new());
        let (mut chance, mut round) = (1.0, 0.0);
        loop {
            let logits = self.seat.pass(&self.model, &pending, cache, true, &mut || true)?;
            let mut logits = logits.and_then(|mut all| all.pop()).unwrap_or_default();
            if let Some(penalty) = choice.repeat_penalty {
                penalize(&mut logits, tokens, &out, penalty);
            }
            let (token, sure) = guess(&logits, choice.temperature);
            let seconds = started.elapsed().as_secs_f64();
            if pending.len() == 1 {
                let mut pace = self.times.lock();
                pace.step = blend(pace.step, seconds);
            }
            target.pause(started);
            started = Instant::now();
            round += seconds;
            let known = (token as usize) < target.logits_size.min(target.vocab_size)
                && target.blocked_ids.binary_search(&(token as usize)).is_err();
            if !known || target.stop_ids.contains(&token) {
                break;
            }
            chance *= sure;
            out.push(token);
            chances.push(chance);
            // ¿Ahorra el siguiente más de lo que cuesta escribirlo y comprobarlo?
            if out.len() >= limit || chance * HOPE * rate < step + slope {
                break;
            }
            pending = vec![token];
        }
        self.round = Some(round);
        // El trozo que más ahorra, quizá ninguno.
        let (mut best, mut most, mut saved) = (0, -pace.batch(1), 0.0);
        for (k, chance) in chances.iter().enumerate() {
            saved += chance * rate;
            let value = saved - pace.batch(k + 2);
            if value > most {
                (best, most) = (k + 1, value);
            }
        }
        out.truncate(best);
        Ok(out)
    }

    /// Segundos por token de las últimas rondas; nunca más que sin borrador.
    fn rate(&self, pace: &Pace) -> f64 {
        if self.written < TRIAL {
            pace.one
        } else {
            (self.spent / self.written).min(pace.one)
        }
    }

    /// Cuenta una ronda: el lote del grande tardó `seconds` y dio `written` tokens.
    pub(super) fn learn(&mut self, seconds: f64, written: usize) {
        let Some(round) = self.round.take() else {
            return;
        };
        self.spent = MEMORY * self.spent + round + seconds;
        self.written = MEMORY * self.written + written as f64;
        if self.written < TRIAL {
            return;
        }
        if self.spent > self.written * self.times.lock().one {
            self.wait = self.pause;
            self.pause = (2 * self.pause).min(MAX_PAUSE);
            // Al volver cuenta más lo que pase entonces.
            (self.spent, self.written) = (0.5 * self.spent, 0.5 * self.written);
        } else {
            self.pause = 1;
        }
    }
}

/// El token más probable de `logits` y su probabilidad.
///
/// Con temperaturas de menos de 1 se usa 1: la duda no es qué elegiría el borrador, sino
/// si el grande piensa lo mismo.
fn guess(logits: &[f64], temperature: f64) -> (u32, f64) {
    /// Lo que queda por debajo del mayor suma menos de una parte entre mil.
    const DEPTH: f64 = 20.0;
    let token = accel::argmax(logits);
    let Some(&most) = logits.get(token) else {
        return (u32::MAX, 0.0);
    };
    let temperature = temperature.max(1.0);
    let least = most - DEPTH * temperature;
    let total: f64 = logits
        .iter()
        .filter(|&&logit| logit > least)
        .map(|logit| ((logit - most) / temperature).exp())
        .sum();
    (token as u32, if total >= 1.0 { 1.0 / total } else { 0.0 })
}

/// `true` si cada token que puede proponer `draft` es el mismo en `target`.
pub(super) fn same_tokens(target: &GraphModel, draft: &GraphModel) -> bool {
    match (&target.tokenizer, &draft.tokenizer) {
        (Some(a), Some(b)) => {
            // Un mismo tokenizador puede llevar más o menos filas de relleno.
            let count = target.vocab_size.min(draft.vocab_size) as u32;
            (0..count).all(|id| a.id_to_token(id) == b.id_to_token(id))
        }
        _ => target.vocab_size == draft.vocab_size,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pace_learns_the_line() {
        let mut pace = Pace::default();
        pace.measure(1, 0.010);
        assert_eq!(pace.batch(1), 0.010);
        // Lo supuesto: 1,5 veces con dos tokens y 3 con ocho.
        assert!((pace.batch(2) - 0.015).abs() < 1e-9 && (pace.batch(8) - 0.030).abs() < 1e-9);
        for k in 0..60 {
            let n = 2 + k % 5;
            pace.measure(n, 0.020 + 0.001 * n as f64);
        }
        for n in 2..9 {
            let expected = 0.020 + 0.001 * n as f64;
            assert!((pace.batch(n) / expected - 1.0).abs() < 0.1, "{n}: {}", pace.batch(n));
        }
        // Una medida disparatada no lo cambia todo.
        pace.measure(1, 10.0);
        assert!(pace.batch(1) < 0.015);
    }

    #[test]
    fn the_guess_is_the_softmax() {
        let (token, sure) = guess(&[1.0, 3.0, 2.0, -50.0], 0.0);
        let expected = 1.0 / (1.0 + (-1.0f64).exp() + (-2.0f64).exp());
        assert_eq!(token, 1);
        assert!((sure - expected).abs() < 1e-9);
        assert!(guess(&[1.0, 3.0, 2.0], 2.0).1 < sure);
        assert_eq!(guess(&[], 1.0).1, 0.0);
        assert_eq!(guess(&[f64::NAN, f64::NAN], 1.0).1, 0.0);
    }
}
