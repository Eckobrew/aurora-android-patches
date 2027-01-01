#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <optional>
#include <string>
#include <filesystem>
#include <vector>

#include "../internal.hpp"
#include "../io.hpp"
#include "../sqlite_utils.hpp"

#include <sqlite3.h>
#include <fmt/format.h>
#if defined(AURORA_CACHE_USE_ZSTD)
#include <zstd.h>
#endif
#define XXH_STATIC_LINKING_ONLY
#include <xxhash.h>

namespace aurora::webgpu {
static Module Log("aurora::gpu::cache");

static sqlite3* db;
static sqlite3_stmt* load_stmt;
static sqlite3_stmt* store_stmt;
static bool cache_broken;
static std::mutex cache_mutex;
static std::vector<XXH128_hash_t> cache_keys_used;
#if defined(AURORA_CACHE_USE_ZSTD)
static std::vector<uint8_t> compress_buffer;
#endif

constexpr int CACHE_SCHEMA = 2;
// % of rows pruned to trigger a full VACUUM
constexpr uint64_t VacuumPrunePercentThreshold = 25;

// Several programs may share one cache file (two copies of the game, a helper run). SQLite lets one of them write at
// a time; without a busy timeout the other's write fails at once with "database is locked".
// Opening and the schema check wait this long for the other program (start-up, nothing is drawn yet):
constexpr int InitBusyTimeoutMs = 5000;
// A store waits only this long (it runs while the game draws); if the database is still busy the entry is kept in
// memory and a helper thread stores it when the database is free again.
constexpr int StoreBusyTimeoutMs = 25;
// The last try when the cache shuts down.
constexpr int ShutdownBusyTimeoutMs = 3000;
constexpr auto DeferredRetryInterval = std::chrono::milliseconds(100);

struct DeferredStore {
  XXH128_hash_t keyHash;
  std::vector<uint8_t> value; // as stored (compressed or not)
  size_t valueSize;           // uncompressed size
  int compressed;
};
// (All under cache_mutex. On the heap and never freed: the helper thread is detached, so a program that ends without
// cache_shutdown neither aborts on a joinable std::thread nor has the thread touch destroyed objects.)
static std::deque<DeferredStore>& deferred_stores = *new std::deque<DeferredStore>;
static std::condition_variable& deferred_cv = *new std::condition_variable;
static std::atomic<uint32_t> deferred_count{0};
static uint64_t deferred_total = 0;
static uint32_t deferred_bursts = 0; // times the database went from free to busy
constexpr uint32_t MaxLoggedBursts = 3;
static bool deferred_stop = false;
static bool deferred_thread_running = false;

// Ends the helper thread (it stores nothing more) and waits until it has.
static void stop_deferred_worker() {
  std::unique_lock lock(cache_mutex);
  deferred_stop = true;
  deferred_cv.notify_all();
  deferred_cv.wait_for(lock, std::chrono::seconds(5), [] { return !deferred_thread_running; });
}
// Destroyed before the objects above when the program ends by exit(): the helper thread is stopped first.
static struct DeferredExitGuard {
  ~DeferredExitGuard() { stop_deferred_worker(); }
} deferred_exit_guard;
// Rows with a higher rowid were stored after this program opened the database (by it or by another program):
// cache_prune leaves them alone, since "not used by this run" says nothing about another program's new entries.
static sqlite3_int64 prune_max_rowid = 0;

static std::filesystem::path cache_path() {
  return io::fs_path_from_string(g_config.cachePath) / "dawn_cache.db";
}

static void init_abort() {
  cache_broken = true;
  sqlite3_close(db);
  db = nullptr;
}

static int check(int ret) {
  if (ret != SQLITE_OK) {
    Log.error("SQLite operation failed: {}", sqlite3_errmsg(db));
  }

  return ret;
}

static bool ensure_schema_up_to_date() {
  sqlite::Transaction tx(db, Log, true);
  if (!tx) {
    Log.error("Failed to open schema check transaction", sqlite3_errmsg(db));
    return false;
  }

  auto ret = sqlite::exec(db, "CREATE TABLE IF NOT EXISTS aurora_schema(value INTEGER);");
  if (ret != SQLITE_OK) {
    Log.error("Failed to create schema table: {}", sqlite3_errmsg(db));
    return false;
  }

  bool match = false;
  auto cmd = fmt::format("SELECT * FROM aurora_schema WHERE value = {}", CACHE_SCHEMA);
  ret = sqlite::exec(db, cmd.c_str(), [&match](int, char**, char**) { match = true; }, nullptr);
  if (ret != SQLITE_OK) {
    Log.error("Failed to check schema table: {}", sqlite3_errmsg(db));
    return false;
  }

  if (match) {
    return true;
  }

  cmd = fmt::format(
      R"(DROP TABLE IF EXISTS cache;
CREATE TABLE cache (
  key BLOB PRIMARY KEY NOT NULL,
  value BLOB NOT NULL,
  size INTEGER NOT NULL,
  compressed INTEGER NOT NULL
);
DELETE FROM aurora_schema;
INSERT INTO aurora_schema VALUES ({});)",
      CACHE_SCHEMA);
  ret = sqlite::exec(db, cmd.c_str());
  if (ret != SQLITE_OK) {
    Log.error("Failed to update schema: {}", sqlite3_errmsg(db));
    return false;
  }

  tx.commit();
  return true;
}

static bool cache_init_core() {
  Log.debug("SQLite version {}", sqlite3_libversion());

  std::string file = io::fs_path_to_string(cache_path());
  Log.debug("Using dawn cache at {}", file);
  auto ret = sqlite3_open(file.c_str(), &db);
  if (ret != SQLITE_OK) {
    Log.error("Failed to open database: {}", sqlite3_errmsg(db));
    return false;
  }
  sqlite3_busy_timeout(db, InitBusyTimeoutMs);

  // WAL mode + NORMAL = no need for disk syncs, consistent but not durable is fine.
  ret = sqlite::exec(db, "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;");
  if (ret != SQLITE_OK) {
    Log.error("Failed to set pragmas: {}", sqlite3_errmsg(db));
    return false;
  }

  if (!ensure_schema_up_to_date()) {
    Log.error("Failed to validate schema");
    return false;
  }

  ret = sqlite3_prepare_v3(db, "SELECT value, size, compressed FROM cache WHERE key = ?", -1, SQLITE_PREPARE_PERSISTENT,
                           &load_stmt, nullptr);
  if (ret != SQLITE_OK) {
    Log.error("Failed to prepare statement: {}", sqlite3_errmsg(db));
    return false;
  }

  ret = sqlite3_prepare_v3(db, "REPLACE INTO cache (key, value, size, compressed) VALUES (?, ?, ?, ?)", -1,
                           SQLITE_PREPARE_PERSISTENT, &store_stmt, nullptr);
  if (ret != SQLITE_OK) {
    Log.error("Failed to prepare statement: {}", sqlite3_errmsg(db));
    return false;
  }

  prune_max_rowid = 0;
  sqlite3_stmt* stmt = nullptr;
  if (sqlite3_prepare_v3(db, "SELECT COALESCE(MAX(rowid), 0) FROM cache", -1, 0, &stmt, nullptr) == SQLITE_OK) {
    if (sqlite3_step(stmt) == SQLITE_ROW) {
      prune_max_rowid = sqlite3_column_int64(stmt, 0);
    }
  }
  sqlite3_finalize(stmt);

  sqlite3_busy_timeout(db, StoreBusyTimeoutMs);
  return true;
}

static std::optional<uint64_t> select_uint64(const char* sql) {
  sqlite3_stmt* stmt = nullptr;
  auto ret = sqlite3_prepare_v3(db, sql, -1, 0, &stmt, nullptr);
  if (ret != SQLITE_OK) {
    Log.error("Failed to prepare statement '{}': {}", sql, sqlite3_errmsg(db));
    return std::nullopt;
  }

  std::optional<uint64_t> result;
  ret = sqlite3_step(stmt);
  if (ret == SQLITE_ROW) {
    result = static_cast<uint64_t>(sqlite3_column_int64(stmt, 0));
  } else if (ret != SQLITE_DONE) {
    Log.error("Failed to execute statement '{}': {}", sql, sqlite3_errmsg(db));
  }

  sqlite3_finalize(stmt);
  return result;
}

static bool fill_used_key_table(const std::vector<XXH128_hash_t>& usedKeys) {
  auto ret = sqlite::exec(db,
                          "CREATE TEMP TABLE IF NOT EXISTS cache_keys_used ("
                          "key BLOB PRIMARY KEY NOT NULL"
                          ");"
                          "DELETE FROM cache_keys_used;");
  if (ret != SQLITE_OK) {
    Log.error("Failed to prepare dawn cache prune key table: {}", sqlite3_errmsg(db));
    return false;
  }

  sqlite3_stmt* stmt = nullptr;
  ret = sqlite3_prepare_v3(db, "INSERT OR IGNORE INTO cache_keys_used (key) VALUES (?)", -1, 0, &stmt, nullptr);
  if (ret != SQLITE_OK) {
    Log.error("Failed to prepare dawn cache prune key insert: {}", sqlite3_errmsg(db));
    return false;
  }

  for (const auto& keyHash : usedKeys) {
    ret = sqlite3_bind_blob(stmt, 1, &keyHash, sizeof(keyHash), SQLITE_TRANSIENT);
    if (ret != SQLITE_OK) {
      Log.error("Failed to bind dawn cache prune key: {}", sqlite3_errmsg(db));
      sqlite3_finalize(stmt);
      return false;
    }

    ret = sqlite3_step(stmt);
    if (ret != SQLITE_DONE) {
      Log.error("Failed to insert dawn cache prune key: {}", sqlite3_errmsg(db));
      sqlite3_finalize(stmt);
      return false;
    }

    sqlite3_reset(stmt);
    sqlite3_clear_bindings(stmt);
  }

  sqlite3_finalize(stmt);
  return true;
}

static bool cache_init() {
  if (cache_broken) {
    return false;
  }

  if (db) {
    return true;
  }

  if (!cache_init_core()) {
    Log.error("SQLite DB init failed");
    init_abort();
    return false;
  }

  Log.debug("SQLite cache init succeeded");

  return true;
}

size_t load_from_cache(void const* key, size_t keySize, void* value, size_t valueSize, void*) {
  std::lock_guard lock(cache_mutex);

  if (!cache_init()) {
    return 0;
  }

  sqlite::Transaction tx(db, Log);
  if (!tx) {
    Log.error("Failed to open load transaction");
    return 0;
  }

  const auto keyHash = XXH128(key, keySize, 0);
  check(sqlite3_bind_blob(load_stmt, 1, &keyHash, sizeof(keyHash), SQLITE_TRANSIENT));

  const auto ret = sqlite3_step(load_stmt);
  size_t foundSize;
  bool loadSucceeded = false;
  if (ret == SQLITE_ROW) {
    // Hit
    const auto foundPtr = sqlite3_column_blob(load_stmt, 0);
    foundSize = sqlite3_column_int64(load_stmt, 1);
    const bool compressed = sqlite3_column_int(load_stmt, 2) != 0;

    if (value && valueSize == foundSize) {
      loadSucceeded = true;
      if (compressed) {
#if defined(AURORA_CACHE_USE_ZSTD)
        const auto compSize = sqlite3_column_bytes(load_stmt, 0);
        const auto zstdRet = ZSTD_decompress(value, valueSize, foundPtr, compSize);
        if (ZSTD_isError(zstdRet)) {
          Log.error("zstd decompression error: {}", ZSTD_getErrorName(zstdRet));
          foundSize = 0;
          loadSucceeded = false;
        } else if (zstdRet != foundSize) {
          Log.error("zstd decompression size mismatch: expected {}, got {}", foundSize, zstdRet);
          foundSize = 0;
          loadSucceeded = false;
        }
#else
        Log.error("Cache entry is zstd-compressed but zstd support is disabled");
        foundSize = 0;
        loadSucceeded = false;
#endif
      } else {
        if (foundSize != 0 && !foundPtr) {
          Log.error("Cache entry is missing raw value data");
          foundSize = 0;
          loadSucceeded = false;
        } else if (foundSize != 0) {
          std::memcpy(value, foundPtr, foundSize);
        }
      }
    }
  } else if (ret == SQLITE_DONE) {
    // Miss
    foundSize = 0;
  } else {
    Log.error("Looking up cache key failed: {}", sqlite3_errmsg(db));
    sqlite3_reset(load_stmt);
    return 0;
  }

  check(sqlite3_reset(load_stmt));

  if (loadSucceeded) {
    cache_keys_used.push_back(keyHash);
  }

  return foundSize;
}

enum class StoreResult { Stored, Busy, Failed };

// One row in its own transaction (cache_mutex held). Busy: another program holds the database's write lock.
static StoreResult store_row(const XXH128_hash_t& keyHash, const void* storedValue, sqlite3_uint64 storedValueSize,
                             size_t valueSize, int compressed) {
  sqlite::Transaction tx(db, Log, true, true);
  if (!tx) {
    if (tx.busy()) {
      return StoreResult::Busy;
    }
    Log.error("Failed to open store transaction");
    return StoreResult::Failed;
  }

  check(sqlite3_bind_blob64(store_stmt, 1, &keyHash, sizeof(keyHash), SQLITE_STATIC));
  check(sqlite3_bind_blob64(store_stmt, 2, storedValue, storedValueSize, SQLITE_STATIC));
  check(sqlite3_bind_int64(store_stmt, 3, static_cast<sqlite3_int64>(valueSize)));
  check(sqlite3_bind_int(store_stmt, 4, compressed));

  const auto ret = sqlite3_step(store_stmt);
  if (ret != SQLITE_DONE) {
    // Error or something
    Log.error("Failed to insert row: {}", sqlite3_errmsg(db));
  }
  sqlite3_reset(store_stmt);
  sqlite3_clear_bindings(store_stmt);
  if (ret != SQLITE_DONE) {
    return StoreResult::Failed;
  }

  tx.commit();
  if (tx) {
    return StoreResult::Failed; // (the commit failed and said why; rolled back)
  }
  cache_keys_used.push_back(keyHash);
  return StoreResult::Stored;
}

// Stores the entries that waited for the database, oldest first, until it is busy again (cache_mutex held).
static void flush_deferred_stores() {
  if (db == nullptr) {
    return;
  }
  bool busy = false;
  while (!deferred_stores.empty()) {
    const auto& entry = deferred_stores.front();
    const auto result = store_row(entry.keyHash, entry.value.data(), entry.value.size(), entry.valueSize, entry.compressed);
    if (result == StoreResult::Busy) {
      busy = true;
      break;
    }
    deferred_stores.pop_front(); // (stored; or failed for another reason, which was logged: not tried again)
  }
  deferred_count.store(static_cast<uint32_t>(deferred_stores.size()));
  if (!busy && deferred_total != 0 && deferred_bursts <= MaxLoggedBursts) {
    Log.info("Shader cache: the database is free again; all {} entries that waited for it so far are stored{}",
             deferred_total, deferred_bursts == MaxLoggedBursts ? " (further messages like this are left out)" : "");
  }
}

static void deferred_worker() {
  std::unique_lock lock(cache_mutex);
  while (true) {
    deferred_cv.wait(lock, [] { return deferred_stop || !deferred_stores.empty(); });
    if (deferred_stop) {
      deferred_thread_running = false;
      deferred_cv.notify_all();
      return;
    }
    flush_deferred_stores();
    if (!deferred_stores.empty()) {
      deferred_cv.wait_for(lock, DeferredRetryInterval, [] { return deferred_stop; });
    }
  }
}

// Keeps an entry the database was too busy to take (cache_mutex held).
static void defer_store(const XXH128_hash_t& keyHash, const void* storedValue, size_t storedValueSize, size_t valueSize,
                        int compressed) {
  if (deferred_stores.empty() && ++deferred_bursts <= MaxLoggedBursts) {
    Log.warn("Shader cache: the database is busy (another program is using it); new entries wait in memory and are "
             "stored when it is free");
  }
  const auto* bytes = static_cast<const uint8_t*>(storedValue);
  deferred_stores.push_back({keyHash, std::vector<uint8_t>(bytes, bytes + storedValueSize), valueSize, compressed});
  deferred_count.store(static_cast<uint32_t>(deferred_stores.size()));
  ++deferred_total;
  if (!deferred_thread_running) {
    deferred_thread_running = true;
    deferred_stop = false;
    std::thread(deferred_worker).detach();
  }
  deferred_cv.notify_all();
}

uint32_t cache_deferred_count() { return deferred_count.load(); }

void store_to_cache(void const* key, size_t keySize, void const* value, size_t valueSize, void*) {
  std::lock_guard lock(cache_mutex);

  if (!cache_init()) {
    return;
  }

  const void* storedValue = value;
  sqlite3_uint64 storedValueSize = valueSize;
  int compressed = 0;
#if defined(AURORA_CACHE_USE_ZSTD)
  const auto bound = ZSTD_compressBound(valueSize);
  if (ZSTD_isError(bound)) {
    Log.error("Failed to calculate ZSTD_compressBound: {}", ZSTD_getErrorName(bound));
    return;
  }

  if (compress_buffer.size() < bound) {
    compress_buffer.resize(bound);
  }

  const auto compressRet = ZSTD_compress(compress_buffer.data(), compress_buffer.size(), value, valueSize, 0);
  if (ZSTD_isError(compressRet)) {
    Log.error("ZSTD compression error: {}", ZSTD_getErrorName(compressRet));
    return;
  }

  if (compressRet < valueSize) {
    storedValue = compress_buffer.data();
    storedValueSize = compressRet;
    compressed = 1;
  }
#endif

  const auto keyHash = XXH128(key, keySize, 0);
  // While older entries still wait for the database, a new one waits behind them (no second wait for the lock while
  // the game draws; the helper thread stores them in order).
  if (!deferred_stores.empty() ||
      store_row(keyHash, storedValue, storedValueSize, valueSize, compressed) == StoreResult::Busy) {
    defer_store(keyHash, storedValue, static_cast<size_t>(storedValueSize), valueSize, compressed);
  }
}

void cache_prune() {
  std::lock_guard lock(cache_mutex);
  if (!cache_init()) {
    return;
  }
  if (cache_keys_used.empty()) {
    Log.warn("Skipping Dawn cache prune because no cache keys were used");
    return;
  }

  uint64_t totalRows = 0;
  sqlite3_int64 deletedRows = 0;
  {
    sqlite::Transaction tx(db, Log, true, true);
    if (!tx) {
      if (tx.busy()) {
        Log.warn("Skipping Dawn cache prune: the database is busy (another program is using it)");
      } else {
        Log.error("Failed to open dawn cache prune transaction");
      }
      return;
    }

    if (!fill_used_key_table(cache_keys_used)) {
      return;
    }

    const auto totalRowsResult = select_uint64("SELECT COUNT(*) FROM cache");
    if (!totalRowsResult) {
      return;
    }
    totalRows = *totalRowsResult;

    // Only rows that were there when this program opened the database: newer ones are this run's own, or another
    // running program's new entries, which this run can't know.
    const auto pruneSql = fmt::format("DELETE FROM cache "
                                      "WHERE rowid <= {} AND NOT EXISTS ("
                                      "  SELECT 1 FROM cache_keys_used WHERE cache_keys_used.key = cache.key"
                                      ")",
                                      static_cast<long long>(prune_max_rowid));
    const auto ret = sqlite::exec(db, pruneSql.c_str());
    if (ret != SQLITE_OK) {
      Log.error("Failed to prune dawn cache rows: {}", sqlite3_errmsg(db));
      return;
    }
    deletedRows = sqlite3_changes64(db);

    tx.commit();
  }

  if (deletedRows == 0) {
    Log.debug("Dawn cache prune completed; no stale entries found");
    return;
  }

  Log.info("Pruned {} stale Dawn cache entries", deletedRows);

  // VACUUM if we removed at least 25% of the rows
  if (totalRows != 0 && static_cast<uint64_t>(deletedRows) * 100ull >= totalRows * VacuumPrunePercentThreshold) {
    if (const auto ret = sqlite::exec(db, "VACUUM;"); ret != SQLITE_OK) {
      Log.warn("Failed to vacuum dawn cache after pruning: {}", sqlite3_errmsg(db));
      return;
    }
  }

  if (const auto ret = sqlite::exec(db, "PRAGMA wal_checkpoint(TRUNCATE);"); ret != SQLITE_OK) {
    Log.warn("Failed to checkpoint dawn cache WAL: {}", sqlite3_errmsg(db));
  }
}

void cache_shutdown() {
  stop_deferred_worker();
  {
    std::lock_guard lock(cache_mutex);
    if (db != nullptr && !deferred_stores.empty()) {
      // The last chance for entries still waiting: wait longer for the other program.
      sqlite3_busy_timeout(db, ShutdownBusyTimeoutMs);
      flush_deferred_stores();
    }
    if (!deferred_stores.empty()) {
      Log.warn("Shader cache: {} entries could not be stored (the database stayed busy); they are compiled again "
               "next time",
               deferred_stores.size());
    }
    deferred_stores.clear();
    deferred_count.store(0);
    deferred_total = 0;
    deferred_bursts = 0;
    deferred_stop = false;
  }
#if defined(AURORA_CACHE_USE_ZSTD)
  compress_buffer.clear();
#endif
  cache_keys_used.clear();
  if (load_stmt != nullptr) {
    check(sqlite3_finalize(load_stmt));
    load_stmt = nullptr;
  }
  if (store_stmt != nullptr) {
    check(sqlite3_finalize(store_stmt));
    store_stmt = nullptr;
  }
  if (db != nullptr) {
    check(sqlite3_close(db));
    db = nullptr;
  }
}

} // namespace aurora::webgpu
