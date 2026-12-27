//! LRU cache eviction for local cache management.
//!
//! Implements Least Recently Used (LRU) eviction to keep the cache
//! within size limits while maximizing cache hit rates.

use std::collections::hash_map::RandomState;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

/// Sentinel index for empty intrusive doubly-linked list links.
const NONE: u32 = u32::MAX;

/// Fast per-instance seeded hasher (FxHash-style 64-bit word mixing with random seed).
///
/// ~4x faster than SipHash-1-3 on short cache keys while retaining per-map randomization.
#[derive(Clone)]
struct FastBuildHasher {
    seed: u64,
}

impl FastBuildHasher {
    fn new() -> Self {
        let mut h = RandomState::new().build_hasher();
        h.write_u64(0x9e37_79b9_7f4a_7c15);
        Self {
            seed: h.finish() | 1,
        }
    }
}

struct FastHasher {
    hash: u64,
}

impl FastHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    fn add_word(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash ^ (self.hash >> 32)
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let word = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            self.add_word(word);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let word = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64;
            self.add_word(word);
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let word = u16::from_ne_bytes(bytes[..2].try_into().unwrap()) as u64;
            self.add_word(word);
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.add_word(b as u64);
        }
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_word(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_word(i);
    }
}

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher { hash: self.seed }
    }
}

/// A cache entry with metadata for eviction decisions.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CacheEntry {
    /// The storage key/address for this entry.
    pub key: String,
    /// Size in bytes.
    pub size: u64,
    /// When the entry was created.
    #[serde(skip)]
    #[allow(dead_code)]
    created_at: Option<Instant>,
    /// When the entry was last accessed.
    #[serde(skip)]
    last_accessed: Option<Instant>,
    /// Number of times this entry has been accessed.
    pub hit_count: u64,
}

impl CacheEntry {
    /// Create a new cache entry.
    #[must_use]
    pub fn new(key: String, size: u64) -> Self {
        let now = Instant::now();
        Self {
            key,
            size,
            created_at: Some(now),
            last_accessed: Some(now),
            hit_count: 0,
        }
    }

    /// Record an access to this entry.
    pub fn record_access(&mut self) {
        self.last_accessed = Some(Instant::now());
        self.hit_count += 1;
    }

    /// Get time since last access.
    #[must_use]
    pub fn time_since_access(&self) -> Option<Duration> {
        self.last_accessed.map(|t| t.elapsed())
    }
}

/// Intrusive doubly-linked list node stored in a contiguous slab.
struct LruNode {
    entry: CacheEntry,
    prev: u32,
    next: u32,
}

/// LRU cache with size-based eviction.
///
/// Uses a contiguous slab-allocated intrusive doubly-linked list paired with
/// a single fast-hashed index map for O(1) lookup, promotion, eviction, and
/// statistics without per-access allocations or redundant map probes.
///
/// # Example
///
/// ```
/// use mithril_cache::eviction::{LruCache, CacheEntry};
///
/// let mut cache = LruCache::new(1024); // 1KB limit
///
/// cache.put(CacheEntry::new("key1".to_string(), 256));
/// cache.put(CacheEntry::new("key2".to_string(), 256));
///
/// // Access key1 to make it recently used
/// cache.get("key1");
///
/// // When we exceed capacity, least recently used (key2) will be evicted
/// cache.put(CacheEntry::new("key3".to_string(), 768));
///
/// assert!(cache.get("key1").is_some());
/// assert!(cache.get("key2").is_none()); // evicted
/// ```
pub struct LruCache {
    /// Maximum cache size in bytes.
    max_size_bytes: u64,
    /// Current cache size in bytes.
    current_size: u64,
    /// Incremental total hit count across live entries for O(1) stats().
    total_hits: u64,
    /// Map from key to slab slot index.
    index: HashMap<String, u32, FastBuildHasher>,
    /// Contiguous slab of intrusive list nodes (Option<LruNode> uses String niche).
    slots: Vec<Option<LruNode>>,
    /// Recycled slot indices.
    free_list: Vec<u32>,
    /// Head of LRU list (most recently used), or `NONE`.
    head: u32,
    /// Tail of LRU list (least recently used), or `NONE`.
    tail: u32,
}

impl LruCache {
    /// Create a new LRU cache with the given size limit.
    #[must_use]
    pub fn new(max_size_bytes: u64) -> Self {
        Self {
            max_size_bytes,
            current_size: 0,
            total_hits: 0,
            index: HashMap::with_hasher(FastBuildHasher::new()),
            slots: Vec::new(),
            free_list: Vec::new(),
            head: NONE,
            tail: NONE,
        }
    }

    /// Get the maximum cache size in bytes.
    #[must_use]
    pub fn max_size(&self) -> u64 {
        self.max_size_bytes
    }

    /// Get the current cache size in bytes.
    #[must_use]
    pub fn current_size(&self) -> u64 {
        self.current_size
    }

    /// Get the number of entries in the cache.
    #[must_use]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Check if the cache is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Get an entry by key, updating its access time.
    pub fn get(&mut self, key: &str) -> Option<&CacheEntry> {
        let &idx = self.index.get(key)?;

        // Promote to head in O(1) with zero allocations or extra map lookups.
        if idx != self.head {
            self.detach(idx);
            self.attach_head(idx);
        }

        self.total_hits += 1;
        let node = self.slots[idx as usize].as_mut().unwrap();
        node.entry.record_access();
        Some(&node.entry)
    }

    /// Check if an entry exists without updating access time.
    #[must_use]
    pub fn contains(&self, key: &str) -> bool {
        self.index.contains_key(key)
    }

    /// Peek at an entry without updating its access time.
    #[must_use]
    pub fn peek(&self, key: &str) -> Option<&CacheEntry> {
        let &idx = self.index.get(key)?;
        self.slots[idx as usize].as_ref().map(|n| &n.entry)
    }

    /// Put an entry into the cache.
    ///
    /// If the entry already exists, it's updated and moved to front.
    /// If adding the entry would exceed capacity, least-recently-used
    /// entries are evicted until there's room.
    ///
    /// Returns a list of evicted keys.
    pub fn put(&mut self, entry: CacheEntry) -> Vec<String> {
        let size = entry.size;
        let entry_hits = entry.hit_count;

        // Fast in-place update if key already exists (avoids map remove+reinsert & key clone).
        if let Some(&existing_idx) = self.index.get(&entry.key) {
            self.detach(existing_idx);
            let old_node = self.slots[existing_idx as usize].as_mut().unwrap();
            self.current_size -= old_node.entry.size;
            self.total_hits -= old_node.entry.hit_count;
            old_node.entry = entry;

            let evicted = self.evict_if_needed(size);

            self.current_size += size;
            self.total_hits += entry_hits;
            self.attach_head(existing_idx);
            return evicted;
        }

        // Evict least-recently-used entries if needed
        let evicted = self.evict_if_needed(size);

        // Allocate a slab slot (reuse free slot if available)
        let idx = if let Some(free_idx) = self.free_list.pop() {
            free_idx
        } else {
            let next = self.slots.len() as u32;
            debug_assert!(next != NONE, "LRU slab capacity exceeded");
            self.slots.push(None);
            next
        };

        self.index.insert(entry.key.clone(), idx);
        self.slots[idx as usize] = Some(LruNode {
            entry,
            prev: NONE,
            next: NONE,
        });
        self.current_size += size;
        self.total_hits += entry_hits;
        self.attach_head(idx);

        evicted
    }

    /// Remove an entry from the cache.
    ///
    /// Returns the removed entry if it existed.
    pub fn remove(&mut self, key: &str) -> Option<CacheEntry> {
        let idx = self.index.remove(key)?;
        self.detach(idx);
        let node = self.slots[idx as usize].take().unwrap();
        self.free_list.push(idx);
        self.current_size -= node.entry.size;
        self.total_hits -= node.entry.hit_count;
        Some(node.entry)
    }

    /// Clear all entries from the cache.
    pub fn clear(&mut self) {
        self.index.clear();
        self.slots.clear();
        self.free_list.clear();
        self.head = NONE;
        self.tail = NONE;
        self.current_size = 0;
        self.total_hits = 0;
    }

    /// Get all keys in LRU order (most recent first).
    #[must_use]
    pub fn keys_lru_order(&self) -> Vec<String> {
        let mut keys = Vec::with_capacity(self.index.len());
        let mut current = self.head;

        while current != NONE {
            let node = self.slots[current as usize].as_ref().unwrap();
            keys.push(node.entry.key.clone());
            current = node.next;
        }

        keys
    }

    /// Get cache statistics in O(1).
    #[must_use]
    pub fn stats(&self) -> CacheStats {
        CacheStats {
            entry_count: self.index.len(),
            current_size_bytes: self.current_size,
            max_size_bytes: self.max_size_bytes,
            utilization: if self.max_size_bytes > 0 {
                self.current_size as f64 / self.max_size_bytes as f64
            } else {
                0.0
            },
            total_hits: self.total_hits,
        }
    }

    /// Evict entries until we have room for `needed_bytes`.
    ///
    /// Returns a list of evicted keys.
    fn evict_if_needed(&mut self, needed_bytes: u64) -> Vec<String> {
        // If the single entry is bigger than max, we still add it
        // but evict everything else first
        let target = self.max_size_bytes.saturating_sub(needed_bytes);
        if self.current_size <= target {
            return Vec::new();
        }

        let mut evicted = Vec::new();

        while self.current_size > target && self.tail != NONE {
            let tail_idx = self.tail;
            self.detach(tail_idx);
            let node = self.slots[tail_idx as usize].take().unwrap();
            self.free_list.push(tail_idx);
            self.index.remove(&node.entry.key);
            self.current_size -= node.entry.size;
            self.total_hits -= node.entry.hit_count;
            evicted.push(node.entry.key);
        }

        evicted
    }

    /// Detach `idx` from the intrusive doubly-linked list.
    #[inline]
    fn detach(&mut self, idx: u32) {
        let (prev, next) = {
            let node = self.slots[idx as usize].as_mut().unwrap();
            let p = node.prev;
            let n = node.next;
            node.prev = NONE;
            node.next = NONE;
            (p, n)
        };

        if prev != NONE {
            self.slots[prev as usize].as_mut().unwrap().next = next;
        } else {
            self.head = next;
        }

        if next != NONE {
            self.slots[next as usize].as_mut().unwrap().prev = prev;
        } else {
            self.tail = prev;
        }
    }

    /// Attach a detached node `idx` at the head (most recently used) of the list.
    #[inline]
    fn attach_head(&mut self, idx: u32) {
        let old_head = self.head;
        {
            let node = self.slots[idx as usize].as_mut().unwrap();
            node.prev = NONE;
            node.next = old_head;
        }

        if old_head != NONE {
            self.slots[old_head as usize].as_mut().unwrap().prev = idx;
        } else {
            self.tail = idx;
        }

        self.head = idx;
    }
}

/// Cache statistics.
#[derive(Clone, Debug)]
pub struct CacheStats {
    /// Number of entries in the cache.
    pub entry_count: usize,
    /// Current cache size in bytes.
    pub current_size_bytes: u64,
    /// Maximum cache size in bytes.
    pub max_size_bytes: u64,
    /// Cache utilization (0.0 to 1.0).
    pub utilization: f64,
    /// Total number of cache hits.
    pub total_hits: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lru_basic_operations() {
        let mut cache = LruCache::new(1000);

        // Add entries
        cache.put(CacheEntry::new("key1".to_string(), 100));
        cache.put(CacheEntry::new("key2".to_string(), 200));
        cache.put(CacheEntry::new("key3".to_string(), 300));

        assert_eq!(cache.len(), 3);
        assert_eq!(cache.current_size(), 600);

        // Get entries
        assert!(cache.get("key1").is_some());
        assert!(cache.get("key2").is_some());
        assert!(cache.get("key3").is_some());
        assert!(cache.get("nonexistent").is_none());
    }

    #[test]
    fn test_lru_eviction() {
        let mut cache = LruCache::new(500);

        // Fill cache
        cache.put(CacheEntry::new("key1".to_string(), 200));
        cache.put(CacheEntry::new("key2".to_string(), 200));

        assert_eq!(cache.current_size(), 400);
        assert_eq!(cache.len(), 2);

        // Adding this should evict key1 (least recently used)
        let evicted = cache.put(CacheEntry::new("key3".to_string(), 200));

        assert_eq!(evicted, vec!["key1"]);
        assert!(cache.get("key1").is_none());
        assert!(cache.get("key2").is_some());
        assert!(cache.get("key3").is_some());
    }

    #[test]
    fn test_lru_access_updates_order() {
        let mut cache = LruCache::new(500);

        cache.put(CacheEntry::new("key1".to_string(), 100));
        cache.put(CacheEntry::new("key2".to_string(), 100));
        cache.put(CacheEntry::new("key3".to_string(), 100));

        // Order should be: key3, key2, key1 (most to least recent)
        assert_eq!(cache.keys_lru_order(), vec!["key3", "key2", "key1"]);

        // Access key1 to make it most recent
        cache.get("key1");

        // Order should now be: key1, key3, key2
        assert_eq!(cache.keys_lru_order(), vec!["key1", "key3", "key2"]);

        // Adding new entry should evict key2 (now least recent)
        let evicted = cache.put(CacheEntry::new("key4".to_string(), 300));

        assert_eq!(evicted, vec!["key2"]);
        assert!(cache.contains("key1"));
        assert!(!cache.contains("key2"));
        assert!(cache.contains("key3"));
        assert!(cache.contains("key4"));
    }

    #[test]
    fn test_lru_update_existing() {
        let mut cache = LruCache::new(500);

        cache.put(CacheEntry::new("key1".to_string(), 100));
        cache.put(CacheEntry::new("key2".to_string(), 100));

        assert_eq!(cache.current_size(), 200);

        // Update key1 with larger size
        cache.put(CacheEntry::new("key1".to_string(), 300));

        assert_eq!(cache.current_size(), 400);
        assert_eq!(cache.len(), 2);

        // key1 should now be most recent
        assert_eq!(cache.keys_lru_order(), vec!["key1", "key2"]);
    }

    #[test]
    fn test_lru_remove() {
        let mut cache = LruCache::new(500);

        cache.put(CacheEntry::new("key1".to_string(), 100));
        cache.put(CacheEntry::new("key2".to_string(), 200));

        assert_eq!(cache.current_size(), 300);

        let removed = cache.remove("key1");
        assert!(removed.is_some());
        assert_eq!(removed.unwrap().size, 100);

        assert_eq!(cache.current_size(), 200);
        assert_eq!(cache.len(), 1);
        assert!(cache.get("key1").is_none());
    }

    #[test]
    fn test_lru_clear() {
        let mut cache = LruCache::new(500);

        cache.put(CacheEntry::new("key1".to_string(), 100));
        cache.put(CacheEntry::new("key2".to_string(), 200));

        cache.clear();

        assert_eq!(cache.len(), 0);
        assert_eq!(cache.current_size(), 0);
        assert!(cache.is_empty());
    }

    #[test]
    fn test_lru_peek_does_not_update_order() {
        let mut cache = LruCache::new(500);

        cache.put(CacheEntry::new("key1".to_string(), 100));
        cache.put(CacheEntry::new("key2".to_string(), 100));
        cache.put(CacheEntry::new("key3".to_string(), 100));

        // Order: key3, key2, key1
        assert_eq!(cache.keys_lru_order(), vec!["key3", "key2", "key1"]);

        // Peek at key1 - should not update order
        assert!(cache.peek("key1").is_some());
        assert_eq!(cache.keys_lru_order(), vec!["key3", "key2", "key1"]);

        // Get at key1 - should update order
        cache.get("key1");
        assert_eq!(cache.keys_lru_order(), vec!["key1", "key3", "key2"]);
    }

    #[test]
    fn test_lru_stats() {
        let mut cache = LruCache::new(1000);

        cache.put(CacheEntry::new("key1".to_string(), 100));
        cache.put(CacheEntry::new("key2".to_string(), 200));

        // Access key1 a few times
        cache.get("key1");
        cache.get("key1");
        cache.get("key1");

        let stats = cache.stats();
        assert_eq!(stats.entry_count, 2);
        assert_eq!(stats.current_size_bytes, 300);
        assert_eq!(stats.max_size_bytes, 1000);
        assert!((stats.utilization - 0.3).abs() < 0.01);
        assert_eq!(stats.total_hits, 3);
    }

    #[test]
    fn test_lru_evicts_multiple() {
        let mut cache = LruCache::new(400);

        cache.put(CacheEntry::new("key1".to_string(), 100));
        cache.put(CacheEntry::new("key2".to_string(), 100));
        cache.put(CacheEntry::new("key3".to_string(), 100));
        cache.put(CacheEntry::new("key4".to_string(), 100));

        assert_eq!(cache.current_size(), 400);

        // Adding a 300 byte entry should evict key1, key2, key3
        let evicted = cache.put(CacheEntry::new("key5".to_string(), 300));

        assert_eq!(evicted.len(), 3);
        assert!(evicted.contains(&"key1".to_string()));
        assert!(evicted.contains(&"key2".to_string()));
        assert!(evicted.contains(&"key3".to_string()));

        assert!(cache.contains("key4"));
        assert!(cache.contains("key5"));
    }

    #[test]
    fn test_cache_entry_access_tracking() {
        let mut entry = CacheEntry::new("test".to_string(), 100);

        assert_eq!(entry.hit_count, 0);

        entry.record_access();
        assert_eq!(entry.hit_count, 1);

        entry.record_access();
        entry.record_access();
        assert_eq!(entry.hit_count, 3);

        // Time since access should be very small
        let elapsed = entry.time_since_access().unwrap();
        assert!(elapsed < Duration::from_secs(1));
    }

    #[test]
    fn test_lru_single_item_larger_than_max() {
        let mut cache = LruCache::new(100);

        // Add a small item first
        cache.put(CacheEntry::new("small".to_string(), 50));

        // Add an item larger than max - should evict everything and still add it
        let evicted = cache.put(CacheEntry::new("large".to_string(), 200));

        assert_eq!(evicted, vec!["small"]);
        assert!(cache.contains("large"));
        assert_eq!(cache.current_size(), 200);
    }
}
