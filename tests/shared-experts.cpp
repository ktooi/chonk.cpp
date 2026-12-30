#include "src/chonk/shared-experts.h"

#include <cassert>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>

struct Mapping {
    char * addr;
    size_t size;
    dev_t device;
    ino_t inode;
    bool identified;
    uint64_t mtime_ns = 0;
};
static const size_t page = getpagesize();
static std::vector<Mapping> open_file(const char * name) {
    const int fd = open(name, O_RDWR | O_CREAT, 0600);
    assert(fd >= 0);
    struct stat st{};
    assert(fstat(fd, &st) == 0);
    if (!st.st_size) {
        assert(ftruncate(fd, 4 * page) == 0);
    }
    auto * p = static_cast<char *>(mmap(nullptr, 4 * page, PROT_READ, MAP_SHARED, fd, 0));
    assert(p != MAP_FAILED);
    close(fd);
    return {{p, 4 * page, st.st_dev, st.st_ino, true}};
}

static int calls, live, fail_on;
static bool pin(void * ptr, size_t len) {
    assert(reinterpret_cast<uintptr_t>(ptr) % page == 0);
    assert(len == page);
    if (++calls == fail_on) {
        return false;
    }
    ++live;
    return true;
}
static void unpin(void *) { assert(live > 0); --live; }

static void attach(chonk::SharedExperts & s, const std::vector<Mapping> & m, const char * mode) {
    const char * p = m[0].addr;
    s.add(m, p + 3 * page, 4);
    s.add(m, p + 4, 8);
    s.add(m, p + 8, 12);
    s.add(m, p + 8, 12);
    s.start(m, mode, pin, unpin);
    assert(s.bytes == 20);
}

static bool arena_pin(void * ptr, size_t len) {
    assert(uintptr_t(ptr) % page == 0);
    assert(len == 2 * page);
    assert(std::memcmp(ptr, "shared", 6) == 0);
    assert(static_cast<char *>(ptr)[page] == 'z');
    if (++calls == fail_on) { return false; }
    ++live;
    return true;
}

static void join(chonk::SharedExperts & s, const std::vector<Mapping> & maps, size_t available = 0) {
    auto * p = maps[0].addr;
    s.add(maps, p + 3 * page, 1);
    s.add(maps, p + 4, 4);
    s.add(maps, p + 6, 4);
    s.add(maps, p + 4, 4);
    s.start(maps, "memfd", arena_pin, unpin, available);
    assert(s.uses_arena() && s.registered == 2 * page && s.bytes == 7);
    auto * base = static_cast<const char *>(s.source(p + 4));
    assert(base != p + 4 && !std::memcmp(base, "shared", 6));
    assert(s.source(p + 6) == base + 2 && s.source(p + 3 * page) == base + page);
}

static void test_arena() {
    const auto m = open_file("arena");
    int fd = open("arena", O_RDWR);
    assert(fd >= 0 && pwrite(fd, "shared", 6, 4) == 6 && pwrite(fd, "z", 1, 3 * page) == 1);
    close(fd);
    try {
        chonk::SharedExperts low;
        join(low, m, 1);
        assert(false);
    } catch (const std::runtime_error &) {}
    fail_on = calls + 1;
    try {
        chonk::SharedExperts fail;
        join(fail, m);
        assert(false);
    } catch (const std::runtime_error &) {}
    assert(!live);
    int ready[2], stop[2];
    assert(!pipe(ready) && !pipe(stop));
    pid_t child = fork();
    assert(child >= 0);
    char c;
    if (!child) {
        chonk::SharedExperts owner;
        const auto original = open_file("arena");
        join(owner, original);
        assert(write(ready[1], "x", 1) == 1);
        assert(read(stop[0], &c, 1) == 1);
        // Test-only mutation proves that peers see one physical backing.
        const_cast<char *>(static_cast<const char *>(owner.source(original[0].addr + 4)))[32] = 'x';
        _exit(0);
    }
    assert(read(ready[0], &c, 1) == 1);
    {
        chonk::SharedExperts survivor;
        join(survivor, m, 1); // no room for a second copy
        assert(survivor.workers() == 2);
        assert(write(stop[1], "x", 1) == 1);
        int status;
        assert(waitpid(child, &status, 0) == child && status == 0);
        auto * base = static_cast<const char *>(survivor.source(m[0].addr + 4));
        assert(base[32] == 'x' && m[0].addr[36] == 0);
        chonk::SharedExperts replacement;
        const auto other = open_file("arena");
        join(replacement, other, 1);
        assert(static_cast<const char *>(replacement.source(other[0].addr + 4))[32] == 'x');
        assert(live == 2);
        auto changed = other;
        ++changed[0].mtime_ns;
        try {
            chonk::SharedExperts different;
            join(different, changed, 1);
            assert(false);
        } catch (const std::runtime_error &) {}
    }
    assert(!live);
    chonk::SharedExperts fresh;
    join(fresh, m);
    assert(static_cast<const char *>(fresh.source(m[0].addr + 4))[32] == 0);
}

static void test_scheduler_upload() {
    const auto m = open_file("scheduler");
    auto * w = m[0].addr;
    constexpr size_t row = 1024;
    std::vector<unsigned char> expected(3 * row);
    for (size_t i = 0; i < expected.size(); ++i) { expected[i] = (i % 251) + 1; }
    int fd = open("scheduler", O_RDWR);
    assert(fd >= 0 && pwrite(fd, expected.data(), expected.size(), 0) == ssize_t(expected.size()));
    close(fd);
    chonk::SharedExperts s;
    auto unexpected = [](const void *) { assert(false); };
    assert(!s.upload_slice(w, 0, row, unexpected));
    s.add(m, w, row);
    s.add(m, w, expected.size());
    s.start(m, "memfd", pin, unpin);
    // A fallback read of the original mapping must fail this test.
    assert(mprotect(w, m[0].size, PROT_NONE) == 0);
    assert(!s.upload_slice(w + 3 * row, 0, 1, unexpected));
    std::vector<unsigned char> dst(3 * row);
    auto transfer = [&](size_t offset, size_t bytes) {
        assert(s.upload_slice(w, offset, bytes, [&](const void * src) {
            assert(src == static_cast<const unsigned char *>(s.source(w)) + offset);
            std::memcpy(dst.data() + offset, src, bytes);
        }));
    };
    transfer(0, row);
    transfer(row, row + 512); // include the scheduler's MMQ padding
    transfer(2 * row, row);
    assert(dst == expected && s.scheduled_bytes() == 3 * row + 512);
    for (size_t offset : {expected.size() - 1, SIZE_MAX}) {
        try {
            s.upload_slice(w, offset, 2, unexpected);
            assert(false);
        } catch (const std::runtime_error &) {}
    }
    assert(munmap(w, m[0].size) == 0);
}

int main() {
    test_arena();
    test_scheduler_upload();
    const auto m = open_file("model");
    for (const auto & mode : {std::string("pinned"), std::string("auto"), std::string("pageable")}) {
        calls = 0;
        fail_on = 2;
        bool failed = false;
        try {
            chonk::SharedExperts s;
            attach(s, m, mode.c_str());
            assert(s.registered == 0 && !live);
        } catch (const std::runtime_error &) {
            failed = true;
        }
        assert(failed == (mode == "pinned"));
        assert(!live && calls == (mode == "pageable" ? 0 : 2));
    }
    try {
        chonk::SharedExperts s;
        s.add(m, m[0].addr + 4 * page - 1, 2);
        assert(false);
    } catch (const std::runtime_error &) {}
    fail_on = 0;
    {
        chonk::SharedExperts owner;
        attach(owner, m, "pinned");
        assert(live == 2 && owner.registered == 2 * page);
    }
    assert(!live);
    int ready[2], done[2];
    assert(!pipe(ready) && !pipe(done));
    pid_t child = fork();
    assert(child >= 0);
    char c;
    if (!child) {
        close(done[1]);
        chonk::SharedExperts s;
        attach(s, open_file("model"), "pageable");
        assert(write(ready[1], "x", 1) == 1);
        assert(read(done[0], &c, 1) == 1);
        _exit(0); // deliberately omit destructors
    }
    close(ready[1]);
    assert(read(ready[0], &c, 1) == 1);
    chonk::SharedExperts sibling, replacement;
    attach(sibling, m, "pageable");
    assert(sibling.workers() == 2);
    const auto other = open_file("other");
    assert(rename("other", "model") == 0);
    attach(replacement, other, "pageable");
    assert(replacement.workers() == 1 && sibling.workers() == 2);
    assert(write(done[1], "x", 1) == 1);
    int status;
    assert(waitpid(child, &status, 0) == child && status == 0);
    assert(sibling.workers() == 1);
}
