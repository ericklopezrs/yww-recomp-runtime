// Voice allocation: free voices first, then dropping a lower priority one.
#include <cassert>
#include <cstdio>

#include "hle/ax_voice_alloc.h"

int main() {
    using ax_alloc::Slot;
    Slot s[4];
    bool steal = true;
    assert(ax_alloc::pick(s, 4, 1, steal) == 0 && !steal);

    s[0] = {true, false, 10, 1};
    s[1] = {true, false, 5, 3};
    s[2] = {true, false, 5, 2};
    s[3] = {false, false, 0, 0};
    assert(ax_alloc::pick(s, 4, 31, steal) == 3 && !steal);  // a free voice wins over dropping

    s[3] = {true, false, 31, 0};
    assert(ax_alloc::pick(s, 4, 20, steal) == 2 && steal);  // lowest priority, then oldest
    assert(ax_alloc::pick(s, 4, 6, steal) == 2 && steal);
    assert(ax_alloc::pick(s, 4, 5, steal) == -1 && !steal);  // equal priority is not dropped

    s[2].dropping = true;
    assert(ax_alloc::pick(s, 4, 6, steal) == 1 && steal);  // one drop at a time per voice

    for (Slot& v : s) v = {true, false, 31, 0};
    assert(ax_alloc::pick(s, 4, 31, steal) == -1 && !steal);
    std::puts("ax_voice_test: ok");
    return 0;
}
