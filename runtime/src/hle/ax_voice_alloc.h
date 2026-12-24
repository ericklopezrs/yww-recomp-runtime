// Which voice AXAcquireVoiceEx hands out. Pure logic, tested by runtime/tools/ax_voice_test.cpp.
#pragma once
#include <cstdint>

namespace ax_alloc {

// 1 is dropped first; a voice at 31 is never dropped, since no request can be higher
constexpr uint32_t kPriorityMin = 1, kPriorityMax = 31;

struct Slot {
    bool acquired = false;
    bool dropping = false;  // being taken from its owner: its drop callback is running
    uint32_t priority = 0;
    uint64_t order = 0;  // when it was acquired or last given a priority; lower is older
};

// A free voice, or else the oldest one among the lowest priority strictly below `priority`
// (`steal` is then true). -1 when there is neither.
inline int pick(const Slot* slots, int count, uint32_t priority, bool& steal) {
    steal = false;
    int victim = -1;
    for (int i = 0; i < count; i++) {
        const Slot& s = slots[i];
        if (s.dropping) continue;
        if (!s.acquired) return i;
        if (s.priority >= priority) continue;
        if (victim < 0 || s.priority < slots[victim].priority ||
            (s.priority == slots[victim].priority && s.order < slots[victim].order))
            victim = i;
    }
    steal = victim >= 0;
    return victim;
}

}  // namespace ax_alloc
