//! Pools de hilos escritos desde cero.
//!
//! - [`ThreadPool`]: hilos fijos con cola acotada para las conexiones del
//!   servidor. Si la cola esta llena el servidor responde 503 al instante en
//!   vez de acumular sockets.
//! - [`RoutePool`]: hilos dedicados a una vista (`App::view(..).workers(1, 4)`),
//!   con seleccion del menos cargado, crecimiento hasta `max`, limite de
//!   trabajos por hilo (503), plazo por trabajo (504) y afinidad por cookie.
//!
//! Los hilos ejecutan codigo en paralelo real: un handler que calcula ocupa un
//! nucleo propio.

use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::crypto::uuid4;
use crate::http::{Request, Response};
use crate::json::Json;
use crate::router::Handler;

pub const DEFAULT_WORKER_TIMEOUT_SECONDS: f64 = 5.0;
pub const DEFAULT_REQUESTS_PER_THREAD: usize = 256;
pub const DEFAULT_AFFINITY_TTL_SECONDS: f64 = 900.0;

/// Texto de un panic capturado.
pub fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "panic".to_string()
    }
}

// --------------------------------------------------------- ThreadPool

type Task = Box<dyn FnOnce() + Send + 'static>;

/// El pool no acepta mas trabajo (cola llena o apagado).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolFull;

impl std::fmt::Display for PoolFull {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("thread pool is full")
    }
}

impl std::error::Error for PoolFull {}

/// Pool de hilos fijo con cola acotada.
///
/// La capacidad (`size` hilos + `queue` en espera) se controla con un
/// contador atomico, no con el canal: asi una conexion no se rechaza por
/// la carrera de que un hilo libre aun no haya llegado a `recv()`.
pub struct ThreadPool {
    sender: Option<SyncSender<Task>>,
    handles: Vec<JoinHandle<()>>,
    /// Tareas en cola + en ejecucion.
    inflight: Arc<AtomicUsize>,
    capacity: usize,
    size: usize,
}

impl ThreadPool {
    /// `size` hilos y hasta `queue` tareas esperando.
    pub fn new(name: &str, size: usize, queue: usize) -> ThreadPool {
        let size = size.max(1);
        let capacity = size + queue;
        let (tx, rx) = mpsc::sync_channel::<Task>(capacity);
        let rx = Arc::new(Mutex::new(rx));
        let inflight = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::with_capacity(size);
        for i in 0..size {
            let rx: Arc<Mutex<Receiver<Task>>> = Arc::clone(&rx);
            let inflight = Arc::clone(&inflight);
            let handle = thread::Builder::new()
                .name(format!("{name}-{i}"))
                .spawn(move || loop {
                    let task = {
                        let guard = match rx.lock() {
                            Ok(g) => g,
                            Err(p) => p.into_inner(),
                        };
                        guard.recv()
                    };
                    match task {
                        Ok(task) => {
                            // Un panic no mata al hilo del pool.
                            let _ = catch_unwind(AssertUnwindSafe(task));
                            inflight.fetch_sub(1, Ordering::SeqCst);
                        }
                        Err(_) => break, // canal cerrado: apagado
                    }
                })
                .expect("spawn pool thread");
            handles.push(handle);
        }
        ThreadPool {
            sender: Some(tx),
            handles,
            inflight,
            capacity,
            size,
        }
    }

    /// Encola `task`; `Err(PoolFull)` si el pool esta saturado o cerrado.
    pub fn try_execute<F: FnOnce() + Send + 'static>(&self, task: F) -> Result<(), PoolFull> {
        let Some(sender) = &self.sender else {
            return Err(PoolFull);
        };
        let cap = self.capacity;
        if crate::atomic::try_update(&self.inflight, |n| (n < cap).then_some(n + 1)).is_err() {
            return Err(PoolFull);
        }
        match sender.try_send(Box::new(task)) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
                self.inflight.fetch_sub(1, Ordering::SeqCst);
                Err(PoolFull)
            }
        }
    }

    /// Tareas en cola o ejecutandose.
    pub fn busy(&self) -> usize {
        self.inflight.load(Ordering::SeqCst)
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// Cierra la cola y espera a los hilos como mucho `timeout`.
    /// Devuelve cuantos seguian ocupados al vencer el plazo.
    pub fn shutdown(&mut self, timeout: Duration) -> usize {
        self.sender.take();
        let deadline = std::time::Instant::now() + timeout;
        while self.busy() > 0 && std::time::Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        let remaining = self.busy();
        if remaining == 0 {
            for h in self.handles.drain(..) {
                let _ = h.join();
            }
        }
        remaining
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.sender.take();
    }
}

// ---------------------------------------------------------- RoutePool

/// Opciones del pool de una vista.
#[derive(Debug, Clone)]
pub struct WorkerOptions {
    pub min_threads: usize,
    pub max_threads: usize,
    pub timeout_seconds: f64,
    pub requests_per_thread: usize,
    pub affinity_ttl_seconds: f64,
}

impl Default for WorkerOptions {
    fn default() -> Self {
        WorkerOptions {
            min_threads: 0,
            max_threads: 0,
            timeout_seconds: DEFAULT_WORKER_TIMEOUT_SECONDS,
            requests_per_thread: DEFAULT_REQUESTS_PER_THREAD,
            affinity_ttl_seconds: DEFAULT_AFFINITY_TTL_SECONDS,
        }
    }
}

impl WorkerOptions {
    pub fn enabled(&self) -> bool {
        self.max_threads > 0
    }
}

/// Error al ejecutar en el pool de una ruta.
#[derive(Debug, Clone, PartialEq)]
pub enum RouteError {
    /// Respuesta de error con estado y mensaje (503/504).
    Status(u16, String),
    /// El handler entro en panico.
    Panic(String),
}

struct Job {
    request: Request,
    reply: mpsc::Sender<Result<Response, String>>,
    cancelled: Arc<AtomicBool>,
}

struct WorkerState {
    jobs: VecDeque<Job>,
    active: usize,
    served: u64,
    running: bool,
}

/// Un hilo dedicado de la ruta.
pub struct RouteWorker {
    pub index: usize,
    pub id: String,
    state: Mutex<WorkerState>,
    cond: Condvar,
}

impl RouteWorker {
    fn load(&self) -> usize {
        let s = self.state.lock().unwrap_or_else(|p| p.into_inner());
        s.active + s.jobs.len()
    }

    fn run(self: Arc<Self>, handler: Handler) {
        loop {
            let job = {
                let mut s = self.state.lock().unwrap_or_else(|p| p.into_inner());
                while s.running && s.jobs.is_empty() {
                    s = self.cond.wait(s).unwrap_or_else(|p| p.into_inner());
                }
                if !s.running && s.jobs.is_empty() {
                    return;
                }
                let job = s.jobs.pop_front().expect("job");
                if job.cancelled.load(Ordering::SeqCst) {
                    continue;
                }
                s.active += 1;
                job
            };
            let result = catch_unwind(AssertUnwindSafe(|| handler(&job.request))).map_err(|p| panic_message(&*p));
            {
                let mut s = self.state.lock().unwrap_or_else(|p| p.into_inner());
                s.active = s.active.saturating_sub(1);
                s.served += 1;
            }
            let _ = job.reply.send(result);
        }
    }

    pub fn describe(&self) -> Json {
        let s = self.state.lock().unwrap_or_else(|p| p.into_inner());
        crate::obj! {
            "id" => self.id.clone(),
            "index" => self.index,
            "pending_jobs" => s.jobs.len(),
            "active_jobs" => s.active,
            "current_load" => s.active + s.jobs.len(),
            "served_jobs" => s.served,
        }
    }
}

/// Pool de hilos dedicado a una vista.
pub struct RoutePool {
    handler: Handler,
    pub options: WorkerOptions,
    route_path: String,
    workers: Mutex<Vec<Arc<RouteWorker>>>,
    next_index: AtomicUsize,
}

impl RoutePool {
    pub fn new(route_path: &str, handler: Handler, options: WorkerOptions) -> Arc<RoutePool> {
        let pool = Arc::new(RoutePool {
            handler,
            options,
            route_path: route_path.to_string(),
            workers: Mutex::new(Vec::new()),
            next_index: AtomicUsize::new(0),
        });
        {
            let mut workers = pool.workers.lock().unwrap();
            for _ in 0..pool.options.min_threads {
                if let Some(w) = pool.spawn_locked(&mut workers) {
                    let _ = w;
                }
            }
        }
        pool
    }

    fn spawn_locked(&self, workers: &mut Vec<Arc<RouteWorker>>) -> Option<Arc<RouteWorker>> {
        if self.options.max_threads > 0 && workers.len() >= self.options.max_threads {
            return None;
        }
        let index = self.next_index.fetch_add(1, Ordering::SeqCst);
        let worker = Arc::new(RouteWorker {
            index,
            id: uuid4(),
            state: Mutex::new(WorkerState {
                jobs: VecDeque::new(),
                active: 0,
                served: 0,
                running: true,
            }),
            cond: Condvar::new(),
        });
        let runner = Arc::clone(&worker);
        let handler = Arc::clone(&self.handler);
        thread::Builder::new()
            .name(format!("wsbuilder-view-{}-{}", self.route_path, index))
            .spawn(move || runner.run(handler))
            .ok()?;
        workers.push(Arc::clone(&worker));
        Some(worker)
    }

    /// Elige hilo: el de la cookie de afinidad si tiene hueco, si no el menos
    /// cargado, si no crea uno nuevo (hasta `max`), si no el menos cargado
    /// aunque este lleno (y `submit` respondera 503).
    pub fn resolve(&self, affinity_id: Option<&str>) -> Option<Arc<RouteWorker>> {
        let limit = self.options.requests_per_thread;
        let mut workers = self.workers.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(id) = affinity_id {
            if let Some(w) = workers.iter().find(|w| w.id == id) {
                if limit == 0 || w.load() < limit {
                    return Some(Arc::clone(w));
                }
            }
        }
        let best = workers
            .iter()
            .map(|w| (w.load(), w.index, w))
            .filter(|(load, _, _)| limit == 0 || *load < limit)
            .min_by_key(|(load, index, _)| (*load, *index))
            .map(|(_, _, w)| Arc::clone(w));
        // Prefiere un hilo libre; con todos ocupados crece si puede.
        if let Some(w) = &best {
            if w.load() == 0 {
                return best;
            }
        }
        if let Some(w) = self.spawn_locked(&mut workers) {
            return Some(w);
        }
        if best.is_some() {
            return best;
        }
        workers.iter().min_by_key(|w| (w.load(), w.index)).cloned()
    }

    /// Ejecuta `request` en `worker` y espera el resultado.
    pub fn submit(&self, worker: &RouteWorker, request: Request) -> Result<Response, RouteError> {
        let (tx, rx) = mpsc::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        {
            let mut s = worker.state.lock().unwrap_or_else(|p| p.into_inner());
            if !s.running {
                return Err(RouteError::Status(503, "Route worker is closed".into()));
            }
            let limit = self.options.requests_per_thread;
            if limit > 0 && s.active + s.jobs.len() >= limit {
                return Err(RouteError::Status(503, "Route worker capacity reached".into()));
            }
            s.jobs.push_back(Job {
                request,
                reply: tx,
                cancelled: Arc::clone(&cancelled),
            });
            worker.cond.notify_one();
        }
        let timeout = self.options.timeout_seconds;
        let result = if timeout > 0.0 {
            rx.recv_timeout(Duration::from_secs_f64(timeout)).map_err(|_| ())
        } else {
            rx.recv().map_err(|_| ())
        };
        match result {
            Ok(Ok(response)) => Ok(response),
            Ok(Err(msg)) => Err(RouteError::Panic(msg)),
            Err(()) => {
                cancelled.store(true, Ordering::SeqCst);
                Err(RouteError::Status(504, "Route worker execution timeout".into()))
            }
        }
    }

    pub fn close(&self) {
        let workers = self.workers.lock().unwrap_or_else(|p| p.into_inner());
        for w in workers.iter() {
            let mut s = w.state.lock().unwrap_or_else(|p| p.into_inner());
            s.running = false;
            w.cond.notify_all();
        }
    }

    pub fn describe(&self) -> Json {
        let workers = self.workers.lock().unwrap_or_else(|p| p.into_inner());
        Json::Array(workers.iter().map(|w| w.describe()).collect())
    }

    pub fn size(&self) -> usize {
        self.workers.lock().map(|w| w.len()).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_pool_runs_and_refuses_when_full() {
        let pool = ThreadPool::new("t", 1, 1);
        let (tx, rx) = mpsc::channel();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let g = Arc::clone(&gate);
        pool.try_execute(move || {
            let (m, c) = &*g;
            let mut open = m.lock().unwrap();
            while !*open {
                open = c.wait(open).unwrap();
            }
            tx.send(1).unwrap();
        })
        .unwrap();
        thread::sleep(Duration::from_millis(50));
        pool.try_execute(|| {}).unwrap(); // ocupa la cola
        assert!(pool.try_execute(|| {}).is_err());
        let (m, c) = &*gate;
        *m.lock().unwrap() = true;
        c.notify_all();
        assert_eq!(rx.recv_timeout(Duration::from_secs(2)).unwrap(), 1);
    }

    #[test]
    fn route_pool_executes_times_out_and_catches_panics() {
        let handler: Handler = Arc::new(|r: &Request| {
            if r.path == "/slow" {
                thread::sleep(Duration::from_millis(300));
            }
            if r.path == "/boom" {
                panic!("boom");
            }
            Response::text(thread::current().name().unwrap_or("").to_string())
        });
        let opts = WorkerOptions {
            min_threads: 1,
            max_threads: 2,
            timeout_seconds: 0.1,
            ..Default::default()
        };
        let pool = RoutePool::new("/v", handler, opts);
        let w = pool.resolve(None).unwrap();
        let ok = pool.submit(&w, Request::new("GET", "/ok")).unwrap();
        assert!(ok.body_text().starts_with("wsbuilder-view-/v-"));
        let w = pool.resolve(None).unwrap();
        assert_eq!(
            pool.submit(&w, Request::new("GET", "/slow")).unwrap_err(),
            RouteError::Status(504, "Route worker execution timeout".into())
        );
        let w = pool.resolve(None).unwrap();
        assert_eq!(
            pool.submit(&w, Request::new("GET", "/boom")).unwrap_err(),
            RouteError::Panic("boom".into())
        );
        assert!(pool.size() <= 2);
        pool.close();
    }
}
