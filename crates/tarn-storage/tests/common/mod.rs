use std::sync::Arc;

use tarn_core::source::SourceSpec;
use tarn_storage::opendal::{ObjectStore, StoreError};

/// Assert that two concurrent `create_new` calls against the same object key
/// admit exactly one creator and reject the loser with `ConditionNotMatch`.
pub async fn assert_create_new_is_mutually_exclusive(spec: &SourceSpec, precondition: &str) {
    let store = Arc::new(ObjectStore::from_source_spec(spec).unwrap());
    let key = format!(
        "_tarn/v1/live/create-{}.json",
        uuid::Uuid::new_v4().simple()
    );

    let mut tasks = tokio::task::JoinSet::new();
    for payload in ["writer-a", "writer-b"] {
        let store = Arc::clone(&store);
        let key = key.clone();
        tasks.spawn(async move { store.create_new(&key, payload.as_bytes()).await });
    }

    let mut wins = 0;
    while let Some(joined) = tasks.join_next().await {
        match joined.unwrap() {
            Ok(()) => wins += 1,
            Err(StoreError::ConditionNotMatch) => {}
            Err(err) => panic!("unexpected store error: {err}"),
        }
    }
    assert_eq!(wins, 1, "{precondition} must admit exactly one creator");
}
