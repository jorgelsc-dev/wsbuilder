//! Lo que comparten las generaciones de un modelo: las conversaciones ya leídas
//! y los lotes de las que escriben a la vez.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use super::{GraphCache, GraphError, GraphModel, GraphResult, Turn, PREFILL_BATCH};

/// Posiciones que merece la pena guardar o copiar: menos se leen en un lote.
const WORTH: usize = 16;
/// Conversaciones guardadas como mucho.
const MAX_IDLE: usize = 16;

/// Las cachés de las últimas generaciones, de la más antigua a la más reciente.
/// Entre todas no pasan de las posiciones de una secuencia completa.
/// `None` tras cerrar el modelo.
pub(super) struct Conversations(Mutex<Option<Vec<GraphCache>>>);

impl Default for Conversations {
    fn default() -> Conversations {
        Conversations(Mutex::new(Some(Vec::new())))
    }
}

impl Conversations {
    fn lock(&self) -> MutexGuard<'_, Option<Vec<GraphCache>>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// La caché guardada que más posiciones de `ids` tiene ya (sin la última,
    /// que siempre se calcula), recortada a ellas.
    ///
    /// Si con eso perdería otra conversación, se copia el principio común (unas
    /// instrucciones de sistema, por ejemplo) y la guardada se queda.
    fn take(&self, ids: &[u32], limit: usize) -> Option<GraphCache> {
        let mut held = self.lock();
        let idle = held.as_mut()?;
        let shared = |cache: &GraphCache| cache.common_prefix(ids).min(ids.len().saturating_sub(1));
        let (at, held) = idle
            .iter()
            .map(shared)
            .enumerate()
            .max_by_key(|&(at, held)| (held, at))?;
        if held < WORTH {
            return None;
        }
        let total: usize = idle.iter().map(|cache| cache.length).sum();
        if idle[at].length - held > PREFILL_BATCH && total + held <= limit {
            return Some(idle[at].fork(held));
        }
        let mut cache = idle.remove(at);
        cache.truncate(held).ok()?;
        Some(cache)
    }

    /// Guarda `cache` y suelta las más antiguas que no caben en `limit`
    /// posiciones, y las que son el principio de esta.
    fn give(&self, cache: GraphCache, limit: usize) {
        if cache.length < WORTH {
            return;
        }
        let mut held = self.lock();
        let Some(idle) = held.as_mut() else {
            return;
        };
        idle.retain(|old| old.common_prefix(&cache.tokens) < old.length);
        idle.push(cache);
        let mut total: usize = idle.iter().map(|cache| cache.length).sum();
        while idle.len() > 1 && (total > limit || idle.len() > MAX_IDLE) {
            total -= idle.remove(0).length;
        }
    }

    pub(super) fn close(&self) {
        *self.lock() = None;
    }
}

/// La caché de una generación sin una propia: sale de las conversaciones
/// guardadas del modelo y vuelve a ellas al terminar.
pub(super) struct Pooled {
    cache: GraphCache,
    limit: usize,
    home: Arc<Conversations>,
}

impl Pooled {
    pub(super) fn new(model: &GraphModel) -> Pooled {
        Pooled {
            cache: model.new_cache(),
            limit: model.max_context,
            home: model.conversations.clone(),
        }
    }

    /// Busca lo ya leído de `ids`.
    pub(super) fn find(&mut self, ids: &[u32]) {
        if let Some(cache) = self.home.take(ids, self.limit) {
            self.cache = cache;
        }
    }

    pub(super) fn get(&mut self) -> &mut GraphCache {
        &mut self.cache
    }
}

impl Drop for Pooled {
    fn drop(&mut self) {
        // Tras un pánico, la caché puede estar a medias.
        if !std::thread::panicking() {
            self.home.give(std::mem::take(&mut self.cache), self.limit);
        }
    }
}

// ------------------------------------------------------------ lotes

/// Tokens de un lote de varias generaciones: un trozo de prompt entero y los que
/// escriben los demás.
const SHARED_BATCH: usize = 2 * PREFILL_BATCH;
/// Lo que se espera como mucho a las generaciones que iban en el lote anterior.
const GATHER: Duration = Duration::from_millis(5);

/// Los tokens que una generación quiere pasar por el modelo.
struct Job {
    seat: u64,
    ids: Vec<u32>,
    cache: GraphCache,
    want_logits: bool,
    /// Los logits de cada token; un error hasta que se calculan.
    result: GraphResult<Vec<Vec<f64>>>,
}

#[derive(Default)]
struct State {
    /// `true` mientras una generación reúne o calcula un lote.
    busy: bool,
    waiting: VecDeque<Job>,
    done: HashMap<u64, Job>,
    /// Generaciones empezadas y sin terminar.
    writing: HashSet<u64>,
    /// Generaciones del último lote que aún no han pedido el token siguiente.
    expected: HashSet<u64>,
    /// Lo que tardó el último lote.
    spent: Duration,
}

/// Junta en un lote las generaciones que coinciden: cada matriz se lee una vez
/// para todas y cada una recibe los mismos bits que sola.
///
/// No hay un hilo aparte: la primera que llega calcula también lo que las demás
/// dejan en `waiting`. Antes espera un momento a las que iban con ella, que están
/// eligiendo su token; la que tarda deja de esperarse hasta que vuelve.
#[derive(Default)]
pub(super) struct Batches {
    state: Mutex<State>,
    changed: Condvar,
}

impl Batches {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// El lote en marcha. Al soltarlo, también por un pánico, cada generación recibe
/// su resultado y otra puede empezar.
struct Leading<'a> {
    batches: &'a Batches,
    jobs: Vec<Job>,
    spent: Duration,
}

impl Drop for Leading<'_> {
    fn drop(&mut self) {
        let mut state = self.batches.lock();
        for job in self.jobs.drain(..) {
            state.expected.insert(job.seat);
            state.done.insert(job.seat, job);
        }
        state.spent = self.spent;
        state.busy = false;
        drop(state);
        self.batches.changed.notify_all();
    }
}

/// El sitio de una generación en los lotes de su modelo.
pub(super) struct Seat {
    id: u64,
    batches: Arc<Batches>,
}

impl Drop for Seat {
    fn drop(&mut self) {
        self.leave();
    }
}

impl Seat {
    /// `true` si no hay otra generación en marcha.
    pub(super) fn alone(&self) -> bool {
        self.batches.lock().writing.iter().all(|&seat| seat == self.id)
    }

    /// Deja el sitio: los demás no la esperan.
    pub(super) fn leave(&self) {
        let mut state = self.batches.lock();
        state.writing.remove(&self.id);
        state.expected.remove(&self.id);
        state.done.remove(&self.id);
        drop(state);
        self.batches.changed.notify_all();
    }
}

impl Seat {
    pub(super) fn new(model: &GraphModel) -> Seat {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Seat {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            batches: model.batches.clone(),
        }
    }

    /// Pasa `ids` tras `cache`, con las demás generaciones que lo pidan a la vez,
    /// y da los logits de cada uno (ninguno sin `want_logits`).
    ///
    /// `go` se llama antes de cada bloque si esta generación calcula el lote. Si
    /// devuelve `false` da `None`: el lote se deja a medias si es solo suyo.
    pub(super) fn pass(
        &self,
        model: &GraphModel,
        ids: &[u32],
        cache: &mut GraphCache,
        want_logits: bool,
        go: &mut dyn FnMut() -> bool,
    ) -> GraphResult<Option<Vec<Vec<f64>>>> {
        model.check_batch(ids, cache)?;
        let batches = &*self.batches;
        let mut state = batches.lock();
        state.expected.remove(&self.id);
        state.writing.insert(self.id);
        state.waiting.push_back(Job {
            seat: self.id,
            ids: ids.to_vec(),
            cache: std::mem::take(cache),
            want_logits,
            result: Err(GraphError::Value("the batch was not completed".into())),
        });
        batches.changed.notify_all();
        while state.busy {
            state = batches.changed.wait(state).unwrap_or_else(|e| e.into_inner());
            if let Some(job) = state.done.remove(&self.id) {
                *cache = job.cache;
                return job.result.map(Some);
            }
        }
        state.busy = true;
        let limit = Instant::now() + GATHER.min(state.spent / 4);
        while !state.expected.is_empty() {
            let left = limit.saturating_duration_since(Instant::now());
            if left.is_zero() {
                state.expected.clear();
                break;
            }
            let waited = batches.changed.wait_timeout(state, left);
            state = waited.unwrap_or_else(|e| e.into_inner()).0;
        }
        let mut leading = Leading {
            batches,
            jobs: Vec::new(),
            spent: Duration::ZERO,
        };
        // La suya va siempre; las demás, por orden de llegada mientras quepan.
        let mut room = SHARED_BATCH.saturating_sub(ids.len());
        for job in std::mem::take(&mut state.waiting) {
            if job.seat != self.id && job.ids.len() > room {
                state.waiting.push_back(job);
                continue;
            }
            if job.seat != self.id {
                room -= job.ids.len();
            }
            leading.jobs.push(job);
        }
        drop(state);

        let alone = leading.jobs.len() == 1;
        let started = Instant::now();
        let mut going = true;
        let mut turns: Vec<Turn<'_>> = leading
            .jobs
            .iter_mut()
            .map(|job| Turn {
                ids: &job.ids,
                cache: &mut job.cache,
                want_logits: job.want_logits,
            })
            .collect();
        let result = model.pass(&mut turns, &mut || {
            going = going && go();
            going || !alone
        });
        drop(turns);
        match result {
            Ok(Some(logits)) => {
                for (job, logits) in leading.jobs.iter_mut().zip(logits) {
                    job.result = Ok(logits);
                }
            }
            Ok(None) => {}
            Err(error) => leading.jobs.iter_mut().for_each(|job| job.result = Err(error.clone())),
        }
        leading.spent = started.elapsed();
        drop(leading);
        let job = batches.lock().done.remove(&self.id);
        let job = job.ok_or_else(|| GraphError::Value("the batch was not completed".into()))?;
        *cache = job.cache;
        if !going {
            return Ok(None);
        }
        job.result.map(Some)
    }
}
