//! Tareas en segundo plano con estado, cancelacion cooperativa, grupos y
//! limite de concurrencia.
//!
//! Cada tarea recibe un [`TaskContext`] para comprobar si la cancelaron.
//! Las tareas por encima de `max_concurrent` esperan en cola.

use std::collections::{BTreeMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::json::Json;
use crate::obj;
use crate::timeutil::now_unix;
use crate::workers::panic_message;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskStatus {
    Pending,
    Running,
    Done,
    Failed,
    Cancelled,
}

impl TaskStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            TaskStatus::Pending => "pending",
            TaskStatus::Running => "running",
            TaskStatus::Done => "completed",
            TaskStatus::Failed => "failed",
            TaskStatus::Cancelled => "cancelled",
        }
    }
    pub fn finished(&self) -> bool {
        matches!(self, TaskStatus::Done | TaskStatus::Failed | TaskStatus::Cancelled)
    }
}

/// Lo que ve la tarea mientras corre.
#[derive(Clone)]
pub struct TaskContext {
    pub id: u64,
    pub name: String,
    cancel: Arc<AtomicBool>,
    metadata: Arc<Mutex<Json>>,
}

impl TaskContext {
    /// Cambia una clave de los metadatos de la tarea (`handle.metadata[key] = value`).
    pub fn set_metadata(&self, key: &str, value: impl Into<Json>) {
        self.metadata.lock().unwrap_or_else(|p| p.into_inner()).set(key, value);
    }

    /// Copia de los metadatos de la tarea.
    pub fn metadata(&self) -> Json {
        self.metadata.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }

    /// Duerme hasta `d` o hasta que cancelen; `false` si la cancelaron.
    pub fn sleep(&self, d: Duration) -> bool {
        let end = Instant::now() + d;
        while Instant::now() < end {
            if self.cancelled() {
                return false;
            }
            thread::sleep((end - Instant::now()).min(Duration::from_millis(20)));
        }
        !self.cancelled()
    }
}

type Job = Box<dyn FnOnce(TaskContext) -> Result<Json, String> + Send>;

struct TaskState {
    status: TaskStatus,
    result: Option<Json>,
    error: Option<String>,
    created_at: f64,
    started_at: Option<f64>,
    finished_at: Option<f64>,
}

/// Referencia a una tarea.
#[derive(Clone)]
pub struct TaskHandle {
    pub id: u64,
    pub name: String,
    pub group: String,
    cancel: Arc<AtomicBool>,
    state: Arc<(Mutex<TaskState>, Condvar)>,
    metadata: Arc<Mutex<Json>>,
}

impl TaskHandle {
    /// Copia de los metadatos de la tarea (la tarea puede cambiarlos mientras corre).
    pub fn metadata(&self) -> Json {
        self.metadata.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    pub fn status(&self) -> TaskStatus {
        self.state.0.lock().unwrap_or_else(|p| p.into_inner()).status
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }

    /// Espera a que termine; `false` si vencio `timeout`.
    pub fn wait(&self, timeout: Option<Duration>) -> bool {
        let (m, c) = &*self.state;
        let mut s = m.lock().unwrap_or_else(|p| p.into_inner());
        let deadline = timeout.map(|t| Instant::now() + t);
        while !s.status.finished() {
            match deadline {
                Some(d) => {
                    let now = Instant::now();
                    if now >= d {
                        return false;
                    }
                    s = c.wait_timeout(s, d - now).unwrap_or_else(|p| p.into_inner()).0;
                }
                None => s = c.wait(s).unwrap_or_else(|p| p.into_inner()),
            }
        }
        true
    }

    /// Resultado (espera si hace falta).
    pub fn result(&self, timeout: Option<Duration>) -> Result<Json, String> {
        if !self.wait(timeout) {
            return Err("task timeout".into());
        }
        let s = self.state.0.lock().unwrap_or_else(|p| p.into_inner());
        match s.status {
            TaskStatus::Done => Ok(s.result.clone().unwrap_or(Json::Null)),
            TaskStatus::Cancelled => Err("task cancelled".into()),
            _ => Err(s.error.clone().unwrap_or_else(|| "task failed".into())),
        }
    }

    fn set(&self, f: impl FnOnce(&mut TaskState)) {
        let (m, c) = &*self.state;
        let mut s = m.lock().unwrap_or_else(|p| p.into_inner());
        f(&mut s);
        c.notify_all();
    }

    pub fn snapshot(&self) -> Json {
        let s = self.state.0.lock().unwrap_or_else(|p| p.into_inner());
        obj! {
            "id" => self.id,
            "name" => self.name.clone(),
            "group" => self.group.clone(),
            "status" => s.status.as_str(),
            "cancel_requested" => self.cancel.load(Ordering::SeqCst),
            "created_at" => s.created_at,
            "started_at" => s.started_at,
            "finished_at" => s.finished_at,
            "error" => s.error.clone(),
            "metadata" => self.metadata(),
        }
    }
}

struct Inner {
    tasks: BTreeMap<u64, TaskHandle>,
    queue: VecDeque<(TaskHandle, Job)>,
    running: usize,
    closed: bool,
}

/// Gestor de tareas.
pub struct TaskManager {
    pub max_concurrent: usize,
    pub max_finished: usize,
    next_id: AtomicU64,
    inner: Arc<Mutex<Inner>>,
}

impl Default for TaskManager {
    fn default() -> Self {
        TaskManager::new(32, 1000)
    }
}

impl TaskManager {
    pub fn new(max_concurrent: usize, max_finished: usize) -> TaskManager {
        TaskManager {
            max_concurrent: max_concurrent.max(1),
            max_finished,
            next_id: AtomicU64::new(1),
            inner: Arc::new(Mutex::new(Inner {
                tasks: BTreeMap::new(),
                queue: VecDeque::new(),
                running: 0,
                closed: false,
            })),
        }
    }

    /// Lanza `f` en segundo plano.
    pub fn spawn<F>(&self, name: &str, group: &str, f: F) -> Result<TaskHandle, String>
    where
        F: FnOnce(TaskContext) -> Result<Json, String> + Send + 'static,
    {
        self.spawn_with_metadata(name, group, Json::object(), f)
    }

    /// Como [`spawn`](Self::spawn), con metadatos iniciales (un objeto JSON).
    pub fn spawn_with_metadata<F>(&self, name: &str, group: &str, metadata: Json, f: F) -> Result<TaskHandle, String>
    where
        F: FnOnce(TaskContext) -> Result<Json, String> + Send + 'static,
    {
        let metadata = if matches!(metadata, Json::Object(_)) {
            metadata
        } else {
            Json::object()
        };
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let handle = TaskHandle {
            id,
            name: name.to_string(),
            group: group.to_string(),
            cancel: Arc::new(AtomicBool::new(false)),
            state: Arc::new((
                Mutex::new(TaskState {
                    status: TaskStatus::Pending,
                    result: None,
                    error: None,
                    created_at: now_unix(),
                    started_at: None,
                    finished_at: None,
                }),
                Condvar::new(),
            )),
            metadata: Arc::new(Mutex::new(metadata)),
        };
        {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.closed {
                return Err("task manager is closed".into());
            }
            inner.tasks.insert(id, handle.clone());
            inner.queue.push_back((handle.clone(), Box::new(f)));
            Self::evict_finished(&mut inner, self.max_finished);
        }
        Self::dispatch(Arc::clone(&self.inner), self.max_concurrent);
        Ok(handle)
    }

    /// Tarea periodica: ejecuta `f` cada `every` hasta que la cancelen.
    pub fn every<F>(&self, name: &str, every: Duration, f: F) -> Result<TaskHandle, String>
    where
        F: Fn(&TaskContext) + Send + 'static,
    {
        self.spawn(name, "periodic", move |ctx| {
            while !ctx.cancelled() {
                f(&ctx);
                if !ctx.sleep(every) {
                    break;
                }
            }
            Ok(Json::Null)
        })
    }

    fn evict_finished(inner: &mut Inner, max: usize) {
        if max == 0 {
            return;
        }
        let finished: Vec<u64> = inner
            .tasks
            .iter()
            .filter(|(_, h)| h.status().finished())
            .map(|(id, _)| *id)
            .collect();
        if finished.len() > max {
            for id in &finished[..finished.len() - max] {
                inner.tasks.remove(id);
            }
        }
    }

    fn dispatch(inner: Arc<Mutex<Inner>>, max_concurrent: usize) {
        loop {
            let (handle, job) = {
                let mut g = inner.lock().unwrap_or_else(|p| p.into_inner());
                if g.running >= max_concurrent {
                    return;
                }
                let Some((handle, job)) = g.queue.pop_front() else {
                    return;
                };
                if handle.cancel.load(Ordering::SeqCst) {
                    handle.set(|s| {
                        s.status = TaskStatus::Cancelled;
                        s.finished_at = Some(now_unix());
                    });
                    continue;
                }
                g.running += 1;
                (handle, job)
            };
            let inner2 = Arc::clone(&inner);
            let spawn = thread::Builder::new()
                .name(format!("wsbuilder-task-{}", handle.id))
                .spawn(move || {
                    handle.set(|s| {
                        s.status = TaskStatus::Running;
                        s.started_at = Some(now_unix());
                    });
                    let ctx = TaskContext {
                        id: handle.id,
                        name: handle.name.clone(),
                        cancel: Arc::clone(&handle.cancel),
                        metadata: Arc::clone(&handle.metadata),
                    };
                    let outcome = catch_unwind(AssertUnwindSafe(|| job(ctx)));
                    let cancelled = handle.cancel.load(Ordering::SeqCst);
                    handle.set(|s| {
                        s.finished_at = Some(now_unix());
                        match outcome {
                            Ok(Ok(v)) if !cancelled => {
                                s.status = TaskStatus::Done;
                                s.result = Some(v);
                            }
                            Ok(Ok(_)) => s.status = TaskStatus::Cancelled,
                            Ok(Err(e)) => {
                                s.status = if cancelled {
                                    TaskStatus::Cancelled
                                } else {
                                    TaskStatus::Failed
                                };
                                s.error = Some(e);
                            }
                            Err(p) => {
                                s.status = TaskStatus::Failed;
                                s.error = Some(panic_message(&*p));
                            }
                        }
                    });
                    {
                        let mut g = inner2.lock().unwrap_or_else(|p| p.into_inner());
                        g.running -= 1;
                    }
                    TaskManager::dispatch(inner2, max_concurrent);
                });
            if spawn.is_err() {
                let mut g = inner.lock().unwrap_or_else(|p| p.into_inner());
                g.running -= 1;
                return;
            }
        }
    }

    pub fn get(&self, id: u64) -> Option<TaskHandle> {
        self.inner.lock().ok()?.tasks.get(&id).cloned()
    }

    pub fn list(&self, group: Option<&str>) -> Vec<TaskHandle> {
        let g = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        g.tasks
            .values()
            .filter(|h| group.map_or(true, |x| h.group == x))
            .cloned()
            .collect()
    }

    pub fn cancel(&self, id: u64) -> bool {
        match self.get(id) {
            Some(h) => {
                h.cancel();
                true
            }
            None => false,
        }
    }

    pub fn cancel_group(&self, group: &str) -> usize {
        let tasks = self.list(Some(group));
        tasks.iter().for_each(TaskHandle::cancel);
        tasks.len()
    }

    pub fn cancel_all(&self) -> usize {
        let tasks = self.list(None);
        tasks.iter().for_each(TaskHandle::cancel);
        tasks.len()
    }

    pub fn snapshot(&self) -> Json {
        let tasks = self.list(None);
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for t in &tasks {
            *counts.entry(t.status().as_str()).or_insert(0) += 1;
        }
        obj! {
            "max_concurrent" => self.max_concurrent,
            "total" => tasks.len(),
            "by_status" => Json::Object(counts.into_iter().map(|(k, v)| (k.to_string(), Json::from(v))).collect()),
            "tasks" => Json::Array(tasks.iter().map(TaskHandle::snapshot).collect()),
        }
    }

    /// Cierra el gestor: cancela todo y espera hasta `timeout`.
    pub fn close(&self, timeout: Duration) {
        self.inner.lock().unwrap_or_else(|p| p.into_inner()).closed = true;
        let tasks = self.list(None);
        for t in &tasks {
            t.cancel();
        }
        let end = Instant::now() + timeout;
        for t in &tasks {
            let left = end.saturating_duration_since(Instant::now());
            t.wait(Some(left));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_cancels_and_fails() {
        let tm = TaskManager::new(2, 100);
        let ok = tm.spawn("sum", "math", |_| Ok(Json::Int((1..=10).sum()))).unwrap();
        assert_eq!(ok.result(Some(Duration::from_secs(2))), Ok(Json::Int(55)));
        let slow = tm
            .spawn("slow", "bg", |ctx| {
                ctx.sleep(Duration::from_secs(10));
                Ok(Json::Null)
            })
            .unwrap();
        thread::sleep(Duration::from_millis(30));
        assert_eq!(tm.cancel_group("bg"), 1);
        assert!(slow.wait(Some(Duration::from_secs(2))));
        assert_eq!(slow.status(), TaskStatus::Cancelled);
        let bad = tm.spawn("bad", "x", |_| panic!("kaput")).unwrap();
        assert_eq!(bad.result(Some(Duration::from_secs(2))), Err("kaput".into()));
        assert_eq!(bad.status(), TaskStatus::Failed);
    }

    #[test]
    fn concurrency_limit_queues() {
        let tm = TaskManager::new(1, 100);
        let a = tm
            .spawn("a", "", |ctx| {
                ctx.sleep(Duration::from_millis(100));
                Ok(Json::Null)
            })
            .unwrap();
        let b = tm.spawn("b", "", |_| Ok(Json::Null)).unwrap();
        thread::sleep(Duration::from_millis(30));
        assert_eq!(b.status(), TaskStatus::Pending);
        assert!(a.wait(Some(Duration::from_secs(2))) && b.wait(Some(Duration::from_secs(2))));
        tm.close(Duration::from_secs(1));
        assert!(tm.spawn("c", "", |_| Ok(Json::Null)).is_err());
    }
}
