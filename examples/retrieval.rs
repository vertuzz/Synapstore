//! One isolated database per history, JSON lines in/out.
use std::io::{self, BufRead};
use synapstore::{
    Config, SynapStore,
    store::{MemorizeInput, RecallQuery},
};
fn main() {
    let p = std::env::temp_dir().join(format!("syn-eval-{}", std::process::id()));
    std::fs::create_dir(&p).unwrap();
    let db = p.join("temp.redb");
    for line in io::stdin().lock().lines() {
        let (docs, qs): (Vec<(String, String)>, Vec<String>) = serde_json::from_str(&line.unwrap()).unwrap();
        let store = SynapStore::open(&db, Config::default()).unwrap();
        let inputs: Vec<_> = docs
            .into_iter()
            .map(|(id, text)| MemorizeInput {
                source: Some(id),
                entities: Some(vec![]),
                ..MemorizeInput::text(text).at(1)
            })
            .collect();
        store.memorize_batch(&inputs).unwrap();
        for q in qs {
            let r = store
                .recall(&RecallQuery { text: Some(q), top_k: 100, now_ms: Some(1), ..Default::default() })
                .unwrap();
            let mut ids = Vec::new();
            for h in r.hits {
                if !ids.contains(&h.source) {
                    ids.push(h.source);
                }
            }
            println!("{}", serde_json::to_string(&ids).unwrap());
        }
        drop(store);
        std::fs::remove_file(&db).unwrap();
    }
    std::fs::remove_dir_all(p).unwrap();
}
