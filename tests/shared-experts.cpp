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

int main() {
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
