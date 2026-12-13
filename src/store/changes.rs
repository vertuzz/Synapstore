//! Commit-ordered memory mutations. No extra copy of forgotten text.
use super::SynapStore;
use crate::{
    archive::decode,
    error::Result,
    model::Chunk,
    tables::{CHANGES, CHUNKS, VECTORS},
};
use redb::{ReadableDatabase, ReadableTable, WriteTransaction};
use serde_json::{Value, json};
use std::ops::Bound::{Excluded, Unbounded};

pub(super) fn record(tx: &WriteTransaction, id: u64, deleted: bool) -> Result<()> {
    let mut t = tx.open_table(CHANGES)?;
    let seq = t.last()?.map_or(1, |(k, _)| k.value() + 1);
    t.insert(seq, (id, crate::timefmt::now_ms(), u64::from(deleted)))?;
    Ok(())
}

pub(crate) fn view(c: Chunk) -> Value {
    json!({"id":format!("{:016x}",c.id),"text":c.text,"source":c.source,"tags":c.tags,
        "created_at":c.created_at,"updated_at":c.updated_at,"hits":c.hits})
}

impl SynapStore {
    pub(crate) fn list_page(&self, after: Option<u64>, limit: usize) -> Result<Value> {
        let tx = self.db().begin_read()?;
        let table = tx.open_table(CHUNKS)?;
        let mut items = Vec::new();
        let mut more = false;
        for row in table.range((after.map_or(Unbounded, Excluded), Unbounded))? {
            let (_, v) = row?;
            if items.len() == limit {
                more = true;
                break;
            }
            items.push(view(decode(v.value())?));
        }
        let next = if more { items.last().map(|i| &i["id"]) } else { None };
        Ok(json!({"items":items,"next":next}))
    }
    pub(crate) fn changes(&self, cursor: u64, id: Option<u64>, limit: usize) -> Result<Value> {
        let tx = self.db().begin_read()?;
        let table = tx.open_table(CHANGES)?;
        let mut next = cursor;
        let mut items = Vec::new();
        let mut more = false;
        for row in table.range((Excluded(cursor), Unbounded))? {
            let (k, v) = row?;
            let (chunk, ts, deleted) = v.value();
            if id.is_some_and(|x| x != chunk) {
                next = k.value();
                continue;
            }
            if items.len() == limit {
                more = true;
                break;
            }
            next = k.value();
            items.push(json!({"cursor":next,"id":format!("{chunk:016x}"),"at":ts,"deleted":deleted!=0}));
        }
        Ok(json!({"items":items,"cursor":next,"more":more}))
    }
    pub(crate) fn similar(&self, id: u64, limit: usize) -> Result<Value> {
        let tx = self.db().begin_read()?;
        let t = tx.open_table(VECTORS)?;
        let chunks = tx.open_table(CHUNKS)?;
        let mut best = Vec::new();
        if let Some(q) = t.get(id)?
            && chunks.get(id)?.is_some()
        {
            for row in chunks.iter()? {
                let k = row?.0.value();
                if k != id
                    && let Some(v) = t.get(k)?
                {
                    best.push((k, crate::math::dot_le_le(q.value(), v.value())));
                }
            }
        }
        best.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        Ok(Value::Array(
            best.into_iter().take(limit).map(|(k, s)| json!({"id":format!("{k:016x}"),"similarity":s})).collect(),
        ))
    }
}
