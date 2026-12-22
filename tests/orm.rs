//! ORM sobre una base en disco: WAL, replicas de solo lectura y hilos
//! escribiendo en transacciones a la vez.

use std::sync::Arc;
use std::thread;

use wsbuilder::model;
use wsbuilder::orm::{Database, DatabaseOptions, Field, Model, OptimizedOptions};
use wsbuilder::sqlite::{self, Value};

model! {
    pub struct Account("accounts") {
        id: Option<i64> = Field::integer().primary_key().auto_increment(),
        owner: String = Field::text().not_null().index(),
        balance: i64 = Field::integer().default(0),
    }
}

fn temp_db(name: &str) -> String {
    let dir = std::env::temp_dir().join(format!("wsbuilder-orm-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir.join("app.db").display().to_string()
}

#[test]
fn file_database_replicas_and_concurrent_transactions() {
    if !sqlite::available() {
        eprintln!("libsqlite3 no disponible; se omite");
        return;
    }
    let path = temp_db("replicas");
    let db = Database::open_with(
        &path,
        DatabaseOptions {
            enable_replicas: true,
            replica_count: 2,
            ..DatabaseOptions::default()
        },
    )
    .unwrap();
    assert!(db.has_replicas());
    assert_eq!(db.get_pragma("journal_mode").unwrap(), Some(Value::Text("wal".into())));
    Account::create_table(&db).unwrap();
    for owner in ["ada", "grace"] {
        Account::create(
            &db,
            Account {
                id: None,
                owner: owner.into(),
                balance: 100,
            },
        )
        .unwrap();
    }

    // 8 hilos mueven dinero en transacciones; el total se conserva.
    let db = Arc::new(db);
    let workers: Vec<_> = (0..8)
        .map(|i| {
            let db = Arc::clone(&db);
            thread::spawn(move || {
                for _ in 0..25 {
                    let (from, to) = if i % 2 == 0 { (1, 2) } else { (2, 1) };
                    db.transaction(|db| -> wsbuilder::sqlite::DbResult<()> {
                        db.execute("UPDATE accounts SET balance = balance - 1 WHERE id = ?", &[from.into()])?;
                        db.execute("UPDATE accounts SET balance = balance + 1 WHERE id = ?", &[to.into()])?;
                        Ok(())
                    })
                    .unwrap();
                }
            })
        })
        .collect();
    for w in workers {
        w.join().unwrap();
    }
    let total: i64 = Account::objects(&db).all().unwrap().iter().map(|a| a.balance).sum();
    assert_eq!(total, 200);

    // Las replicas ven lo confirmado y no pueden escribir.
    let replica = Account::objects(&db).using("replica");
    assert_eq!(replica.count().unwrap(), 2);
    assert_eq!(replica.clone().filter("owner", "ada").get().unwrap().balance, 100);
    let write = db.read_replica_execute("DELETE FROM accounts", &[]).unwrap_err();
    assert!(!write.message.is_empty());
    assert_eq!(Account::objects(&db).count().unwrap(), 2);

    db.checkpoint("TRUNCATE").unwrap();
    db.close();

    // Reabrir con las optimizaciones de OptimizedDatabase.
    let again = Database::open_optimized(&path, OptimizedOptions::default()).unwrap();
    assert_eq!(Account::objects(&again).filter("balance__gte", 0).count().unwrap(), 2);
    assert_eq!(
        again
            .read_replica_scalar("SELECT SUM(balance) FROM accounts", &[])
            .unwrap(),
        Some(Value::Integer(200))
    );
    again.close();
    let _ = std::fs::remove_dir_all(std::path::Path::new(&path).parent().unwrap());
}
