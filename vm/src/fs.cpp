// rvvm: build the read-only RVFS image (see linux.h) from host directories and files.
#include <sys/stat.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include "linux.h"
#include "vm.h"

namespace fsys = std::filesystem;

namespace rv {

namespace {
struct FNode {
    bool dir = false;
    std::string host;  // file contents source
    uint32_t mtime = 0;
    std::set<std::string> kids;  // child names
};

std::string parent_of(const std::string& p) {
    size_t k = p.find_last_of('/');
    return k == 0 ? "/" : p.substr(0, k);
}

void add_dirs(std::map<std::string, FNode>& t, const std::string& p) {  // mkdir -p p
    std::string cur = p;
    while (true) {
        auto& n = t[cur];
        n.dir = true;
        if (cur == "/") break;
        std::string par = parent_of(cur);
        t[par].dir = true;
        t[par].kids.insert(cur.substr(cur.find_last_of('/') + 1));
        cur = par;
    }
}

void add_file(std::map<std::string, FNode>& t, const std::string& g, const std::string& host, uint32_t mtime) {
    add_dirs(t, parent_of(g));
    auto& n = t[g];
    n.dir = false; n.host = host; n.mtime = mtime;
    std::string par = parent_of(g);
    t[par].kids.insert(g.substr(g.find_last_of('/') + 1));
}
}  // namespace

std::vector<uint8_t> build_fs(const std::vector<std::pair<std::string, std::string>>& mounts, const std::string& cwd,
                              bool verbose) {
    std::map<std::string, FNode> t;
    add_dirs(t, "/");
    add_dirs(t, "/tmp");
    add_dirs(t, "/dev");
    for (auto& m : mounts) {
        std::string g = m.first;
        if (g.empty() || g[0] != '/') throw std::runtime_error("mount point must be absolute: " + g);
        while (g.size() > 1 && g.back() == '/') g.pop_back();
        fsys::path hp(m.second);
        struct stat st;
        if (stat(m.second.c_str(), &st) != 0) throw std::runtime_error("cannot stat " + m.second);
        if (S_ISREG(st.st_mode)) { add_file(t, g, m.second, (uint32_t)st.st_mtime); continue; }
        add_dirs(t, g);
        for (auto it = fsys::recursive_directory_iterator(hp, fsys::directory_options::follow_directory_symlink);
             it != fsys::recursive_directory_iterator(); ++it) {
            std::string rel = fsys::relative(it->path(), hp).generic_string();
            std::string gp = g == "/" ? "/" + rel : g + "/" + rel;
            if (stat(it->path().c_str(), &st) != 0) continue;
            if (S_ISDIR(st.st_mode)) add_dirs(t, gp);
            else if (S_ISREG(st.st_mode)) add_file(t, gp, it->path().string(), (uint32_t)st.st_mtime);
        }
    }
    // BFS order: every directory's children are contiguous
    std::vector<std::string> order{"/"};
    std::vector<uint32_t> parent{0}, cstart, ccount;
    for (size_t i = 0; i < order.size(); i++) {
        const FNode& n = t[order[i]];
        cstart.push_back((uint32_t)order.size());
        ccount.push_back((uint32_t)n.kids.size());
        for (auto& k : n.kids) {
            order.push_back(order[i] == "/" ? "/" + k : order[i] + "/" + k);
            parent.push_back((uint32_t)i);
        }
    }
    uint32_t ne = (uint32_t)order.size(), hcap = 16;
    while (hcap < 2 * ne) hcap *= 2;
    std::string strs;
    std::vector<uint32_t> ents((size_t)ne * (lx::FS_ENT / 4), 0), hash(hcap, 0);
    std::vector<uint8_t> data;
    for (uint32_t i = 0; i < ne; i++) {
        const std::string& p = order[i];
        const FNode& n = t[p];
        uint32_t* e = &ents[(size_t)i * (lx::FS_ENT / 4)];
        e[lx::E_PATH] = (uint32_t)strs.size(); e[lx::E_PLEN] = (uint32_t)p.size();
        e[lx::E_NAME] = p == "/" ? 1 : (uint32_t)p.find_last_of('/') + 1;
        strs += p;
        e[lx::E_MODE] = n.dir ? (lx::LS_IFDIR | 0755) : (lx::LS_IFREG | 0644);
        e[lx::E_CHILD] = n.dir ? cstart[i] : 0; e[lx::E_NCHILD] = n.dir ? ccount[i] : 0;
        e[lx::E_MTIME] = n.mtime; e[lx::E_PARENT] = parent[i];
        if (!n.dir) {
            std::ifstream f(n.host, std::ios::binary);
            std::vector<uint8_t> d((std::istreambuf_iterator<char>(f)), {});
            while (data.size() & 3) data.push_back(0);
            e[lx::E_DATA] = (uint32_t)data.size(); e[lx::E_SIZE] = (uint32_t)d.size();
            data.insert(data.end(), d.begin(), d.end());
        }
        uint32_t s = lx::fnv32(p.data(), (uint32_t)p.size()) & (hcap - 1);
        while (hash[s]) s = (s + 1) & (hcap - 1);
        hash[s] = i + 1;
    }
    uint32_t ent_off = lx::FS_HDR, hash_off = ent_off + (uint32_t)ents.size() * 4, str_off = hash_off + hcap * 4;
    uint32_t cwd_off = str_off + (uint32_t)strs.size();
    uint32_t data_off = (cwd_off + (uint32_t)cwd.size() + 15) & ~15u;
    uint64_t total = (uint64_t)data_off + data.size();
    if (total > 0xffff0000ull) throw std::runtime_error("file-system image too large");
    std::vector<uint8_t> img(total, 0);
    uint32_t hdr[10] = {lx::FS_MAGIC, ne, hcap, ent_off, hash_off, str_off, data_off, (uint32_t)total, cwd_off,
                        (uint32_t)cwd.size()};
    memcpy(img.data(), hdr, sizeof hdr);
    memcpy(img.data() + ent_off, ents.data(), ents.size() * 4);
    memcpy(img.data() + hash_off, hash.data(), hash.size() * 4);
    memcpy(img.data() + str_off, strs.data(), strs.size());
    memcpy(img.data() + cwd_off, cwd.data(), cwd.size());
    if (!data.empty()) memcpy(img.data() + data_off, data.data(), data.size());
    if (verbose) fprintf(stderr, "rvfs: %u entries, %zu bytes of file data, image %llu bytes\n", ne, data.size(), (unsigned long long)total);
    return img;
}

}  // namespace rv

namespace rv {
// A workspace in sbx_vfs layout from a host directory (tests of the agentd file path on the rvvm tiers). Insertion
// matches sbx_vfs_get: slot = mix64(fnv64(path)) & (hcap - 1), linear probing, entries = inode index + 1.
void build_ws(WsHost& w, const std::string& dir) {
    std::vector<std::pair<std::string, bool>> items;   // relative path, is directory
    items.push_back({std::string(1, (char)lx::WS_TMP_MARK) + "tmp", true});
    if (!dir.empty())
        for (auto it = fsys::recursive_directory_iterator(dir); it != fsys::recursive_directory_iterator(); ++it) {
            std::string rel = fsys::relative(it->path(), dir).generic_string();
            if (it->is_directory()) items.push_back({rel, true});
            else if (it->is_regular_file()) items.push_back({rel, false});
        }
    // Sort workspace entries so every parent directory precedes its children when linking child_head/next_sib.
    if (items.size() > 1) std::sort(items.begin() + 1, items.end());
    uint32_t cap = 1024;
    while (cap < 2 * items.size() + 64) cap *= 2;
    w.ino.assign(cap / 2, lx::WsInode{});
    w.htab.assign(cap, 0);
    w.paths.clear(); w.data.clear();
    w.v.root_head = 0;
    uint32_t n = 0, clock = 0;
    for (auto& [rel, isdir] : items) {
        lx::WsInode& I = w.ino[n];
        I.hash = lx::ws_fnv((const uint8_t*)rel.data(), (uint32_t)rel.size());
        I.path_off = (uint32_t)w.paths.size(); I.path_len = (uint32_t)rel.size();
        w.paths.insert(w.paths.end(), rel.begin(), rel.end());
        I.flags = lx::WS_USED | (isdir ? lx::WS_DIR : 0); I.mode = isdir ? 0755 : 0644; I.mtime = ++clock;
        I.data_off = w.data.size(); I.size = 0;
        I.child_head = 0; I.next_sib = 0;
        if (!isdir) {
            std::ifstream f(fsys::path(dir) / rel, std::ios::binary);
            std::vector<uint8_t> d((std::istreambuf_iterator<char>(f)), {});
            w.data.insert(w.data.end(), d.begin(), d.end());
            I.size = (uint32_t)d.size();
        }
        uint32_t s = (uint32_t)(lx::ws_mix64(I.hash) & (cap - 1));
        while (w.htab[s]) s = (s + 1) & (cap - 1);
        const uint32_t idx = n++;
        w.htab[s] = idx + 1;
        // Link into parent's 1-based child list
        if (!rel.empty()) {
            size_t sl = rel.rfind('/');
            if (sl == std::string::npos) {
                if ((uint8_t)rel[0] >= 0x08) { I.next_sib = w.v.root_head; w.v.root_head = idx + 1; }
            } else {
                w.v.ino = w.ino.data(); w.v.n_ino = n; w.v.htab = w.htab.data(); w.v.hcap = cap; w.v.paths = w.paths.data();
                int32_t par = lx::ws_lookup(&w.v, (const uint8_t*)rel.data(), (uint32_t)sl);
                if (par >= 0) { I.next_sib = w.ino[par].child_head; w.ino[par].child_head = idx + 1; }
            }
        }
    }
    w.data.reserve(w.data.size() + 1);
    w.v.ino = w.ino.data(); w.v.ino_cap = (uint32_t)w.ino.size(); w.v.n_ino = n;
    w.v.htab = w.htab.data(); w.v.hcap = cap;
    w.v.paths = w.paths.data(); w.v.paths_cap = w.v.paths_used = (uint32_t)w.paths.size();
    w.v.data = w.data.data(); w.v.data_cap = w.v.data_used = w.v.data_live = w.data.size();
    w.v.clock = clock;
}
}  // namespace rv
