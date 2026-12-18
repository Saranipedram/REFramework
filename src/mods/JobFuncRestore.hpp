#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <shared_mutex>
#include <unordered_map>

// Cache used by IntegrityCheckBypass to remember the original function pointer of a job node before the game's
// anti-tamper replaces it with a UD2 trap pointer.
//
// The node address alone is not a stable key: RE Engine recycles job nodes, so an address that held job A can later
// hold a different job B. Restoring A's function pointer onto B calls A with B's owner/arguments and crashes
// (issue #1902). Every record therefore carries the node fields that the validation callsites pass to the job
// function (owner at +0x00, arguments at +0x10 and +0x18; the function pointer itself is at +0x08). A restore only
// happens when the current node fields still match a record remembered for that node.
namespace job_func_restore {

constexpr size_t kFuncPtrOffset = 0x08;
constexpr size_t kFieldCount = 3;

// Node fields that are not the function pointer: [node+0x00], [node+0x10], [node+0x18].
using Fields = std::array<uint64_t, kFieldCount>;

inline bool fields_equal(const Fields& a, const Fields& b) {
    for (size_t i = 0; i < kFieldCount; ++i) {
        if (a[i] != b[i]) {
            return false;
        }
    }
    return true;
}

class Cache {
public:
    static constexpr size_t kHistoryPerNode = 4;
    static constexpr size_t kMaxNodes = 4096;

    // Remembers func_ptr for this node contents. A node keeps a few recent (fields -> func_ptr) pairs so a pool slot
    // used by more than one job function can still be restored for any job it has already run normally.
    void remember(uintptr_t node, uintptr_t func_ptr, const Fields& fields) {
        if (node == 0 || func_ptr == 0) {
            return;
        }

        std::unique_lock lock{mutex_};

        auto& history = entries_[node];
        for (size_t i = 0; i < history.count; ++i) {
            if (fields_equal(history.records[i].fields, fields)) {
                history.records[i].func_ptr = func_ptr;
                return;
            }
        }

        if (history.count < kHistoryPerNode) {
            history.records[history.count++] = Record{fields, func_ptr};
        } else {
            history.records[history.next_evict] = Record{fields, func_ptr};
            history.next_evict = (history.next_evict + 1) % kHistoryPerNode;
        }

        if (entries_.size() > kMaxNodes) {
            entries_.erase(entries_.begin());
        }
    }

    // Returns the remembered function pointer only if the node contents match a remembered entry exactly.
    uintptr_t find(uintptr_t node, const Fields& fields) const {
        if (node == 0) {
            return 0;
        }

        std::shared_lock lock{mutex_};

        const auto it = entries_.find(node);
        if (it == entries_.end()) {
            return 0;
        }

        const auto& history = it->second;
        for (size_t i = 0; i < history.count; ++i) {
            if (fields_equal(history.records[i].fields, fields)) {
                return history.records[i].func_ptr;
            }
        }

        return 0;
    }

    void clear() {
        std::unique_lock lock{mutex_};
        entries_.clear();
    }

    size_t size() const {
        std::shared_lock lock{mutex_};
        return entries_.size();
    }

private:
    struct Record {
        Fields fields{};
        uintptr_t func_ptr{};
    };

    struct History {
        std::array<Record, kHistoryPerNode> records{};
        size_t count{};
        size_t next_evict{};
    };

    mutable std::shared_mutex mutex_{};
    std::unordered_map<uintptr_t, History> entries_{};
};

} // namespace job_func_restore
