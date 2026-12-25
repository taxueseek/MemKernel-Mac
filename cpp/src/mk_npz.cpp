#include "mk_npz.hpp"

#include <zlib.h>

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <fcntl.h>
#include <unistd.h>

namespace mk {

namespace {

inline uint16_t rd_u16(const uint8_t * p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }
inline uint32_t rd_u32(const uint8_t * p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
inline void wr_u16(std::vector<uint8_t> & b, uint16_t v) {
    b.push_back(uint8_t(v & 0xFFu)); b.push_back(uint8_t((v >> 8) & 0xFFu));
}
inline void wr_u32(std::vector<uint8_t> & b, uint32_t v) {
    b.push_back(uint8_t(v & 0xFFu)); b.push_back(uint8_t((v >> 8) & 0xFFu));
    b.push_back(uint8_t((v >> 16) & 0xFFu)); b.push_back(uint8_t((v >> 24) & 0xFFu));
}

std::vector<uint8_t> raw_deflate(const uint8_t * src, size_t len) {
    z_stream zs{};
    if (deflateInit2(&zs, Z_BEST_SPEED, Z_DEFLATED, -MAX_WBITS, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
        throw std::runtime_error("zlib deflateInit2 failed");
    }
    zs.next_in = const_cast<Bytef *>(src);
    zs.avail_in = static_cast<uInt>(len);
    std::vector<uint8_t> out(deflateBound(&zs, static_cast<uLong>(len)) + 64);
    zs.next_out = out.data();
    zs.avail_out = static_cast<uInt>(out.size());
    int rc = deflate(&zs, Z_FINISH);
    size_t produced = static_cast<size_t>(zs.total_out);
    deflateEnd(&zs);
    if (rc != Z_STREAM_END) throw std::runtime_error("zlib deflate failed");
    out.resize(produced);
    return out;
}

std::vector<uint8_t> raw_inflate(const uint8_t * src, size_t comp_len, size_t uncomp_len) {
    z_stream zs{};
    if (inflateInit2(&zs, -MAX_WBITS) != Z_OK) throw std::runtime_error("zlib inflateInit2 failed");
    zs.next_in = const_cast<Bytef *>(src);
    zs.avail_in = static_cast<uInt>(comp_len);
    std::vector<uint8_t> out(uncomp_len);
    zs.next_out = out.data();
    zs.avail_out = static_cast<uInt>(out.size());
    int rc = inflate(&zs, Z_FINISH);
    size_t produced = static_cast<size_t>(zs.total_out);
    inflateEnd(&zs);
    if (rc != Z_STREAM_END || produced != uncomp_len) {
        throw std::runtime_error("zlib inflate failed (size mismatch or corrupt stream)");
    }
    return out;
}

}  // namespace

std::vector<uint8_t> encode_npy(const NpyArray & arr) {
    std::ostringstream oss;
    oss << "{'descr': " << arr.descr << ", 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < arr.shape.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << arr.shape[i];
    }
    if (arr.shape.size() == 1) oss << ",";
    oss << "), }";
    std::string hdr = oss.str();
    size_t pad = (64 - ((10 + hdr.size() + 1) % 64)) % 64;
    hdr.append(pad, ' ');
    hdr.push_back('\n');

    bool v2 = hdr.size() > 65535;
    std::vector<uint8_t> out;
    out.reserve((v2 ? 12 : 10) + hdr.size() + arr.data.size());
    const uint8_t magic[6] = {0x93, 'N', 'U', 'M', 'P', 'Y'};
    out.insert(out.end(), magic, magic + 6);
    out.push_back(v2 ? 2 : 1);
    out.push_back(0);
    if (v2) wr_u32(out, static_cast<uint32_t>(hdr.size()));
    else wr_u16(out, static_cast<uint16_t>(hdr.size()));
    out.insert(out.end(), hdr.begin(), hdr.end());
    out.insert(out.end(), arr.data.begin(), arr.data.end());
    return out;
}

NpyArray decode_npy(const uint8_t * buf, size_t len) {
    if (len < 10 || buf[0] != 0x93 || std::memcmp(buf + 1, "NUMPY", 5) != 0)
        throw std::runtime_error("invalid .npy magic header");
    uint8_t major = buf[6];
    size_t hdr_len = (major == 1) ? rd_u16(buf + 8)
                   : ((major == 2 || major == 3) && len >= 12 ? rd_u32(buf + 8) : 0);
    size_t data_off = (major == 1 ? 10 : 12) + hdr_len;
    if ((major < 1 || major > 3) || data_off > len) throw std::runtime_error("invalid or truncated .npy");

    std::string hdr(reinterpret_cast<const char *>(buf + (data_off - hdr_len)), hdr_len);
    NpyArray out;
    if (size_t sp = hdr.find("'shape'"); sp != std::string::npos) {
        size_t lp = hdr.find('(', sp), rp = (lp != std::string::npos) ? hdr.find(')', lp) : std::string::npos;
        if (lp != std::string::npos && rp != std::string::npos) {
            std::string inner = hdr.substr(lp + 1, rp - lp - 1);
            for (size_t pos = 0; pos < inner.size();) {
                while (pos < inner.size() && (inner[pos] == ' ' || inner[pos] == ',')) ++pos;
                size_t end = pos;
                while (end < inner.size() && inner[end] >= '0' && inner[end] <= '9') ++end;
                if (end > pos) out.shape.push_back(static_cast<size_t>(std::stoull(inner.substr(pos, end - pos))));
                pos = end;
            }
        }
    }
    if (size_t dp = hdr.find("'descr'"); dp != std::string::npos) {
        size_t c = hdr.find(':', dp), fo = hdr.find("'fortran_order'", dp);
        if (c != std::string::npos && fo != std::string::npos && fo > c) {
            std::string sub = hdr.substr(c + 1, fo - c - 1);
            while (!sub.empty() && (sub.front() == ' ' || sub.front() == '\t')) sub.erase(sub.begin());
            while (!sub.empty() && (sub.back() == ' ' || sub.back() == ',' || sub.back() == '\t')) sub.pop_back();
            out.descr = std::move(sub);
        }
    }
    out.data.assign(buf + data_off, buf + len);
    return out;
}

void write_npz(const std::string & path, const std::map<std::string, NpyArray> & arrays) {
    struct Meta { std::string fname; uint32_t crc, comp, uncomp, off; };
    std::vector<uint8_t> zip;
    std::vector<Meta> entries;
    entries.reserve(arrays.size());

    for (const auto & [k, arr] : arrays) {
        std::string fname = (k.size() >= 4 && k.compare(k.size() - 4, 4, ".npy") == 0) ? k : (k + ".npy");
        auto raw = encode_npy(arr);
        uint32_t crc = static_cast<uint32_t>(crc32(0L, raw.empty() ? Z_NULL : raw.data(), static_cast<uInt>(raw.size())));
        auto comp = raw_deflate(raw.data(), raw.size());
        Meta m{fname, crc, static_cast<uint32_t>(comp.size()), static_cast<uint32_t>(raw.size()), static_cast<uint32_t>(zip.size())};
        entries.push_back(m);
        wr_u32(zip, 0x04034B50u); wr_u16(zip, 20); wr_u16(zip, 0); wr_u16(zip, 8);
        wr_u16(zip, 0); wr_u16(zip, 0); wr_u32(zip, m.crc); wr_u32(zip, m.comp); wr_u32(zip, m.uncomp);
        wr_u16(zip, static_cast<uint16_t>(fname.size())); wr_u16(zip, 0);
        zip.insert(zip.end(), fname.begin(), fname.end());
        zip.insert(zip.end(), comp.begin(), comp.end());
    }
    uint32_t cd_off = static_cast<uint32_t>(zip.size());
    for (const auto & m : entries) {
        wr_u32(zip, 0x02014B50u); wr_u16(zip, 20); wr_u16(zip, 20); wr_u16(zip, 0); wr_u16(zip, 8);
        wr_u16(zip, 0); wr_u16(zip, 0); wr_u32(zip, m.crc); wr_u32(zip, m.comp); wr_u32(zip, m.uncomp);
        wr_u16(zip, static_cast<uint16_t>(m.fname.size())); wr_u16(zip, 0); wr_u16(zip, 0);
        wr_u16(zip, 0); wr_u16(zip, 0); wr_u32(zip, 0); wr_u32(zip, m.off);
        zip.insert(zip.end(), m.fname.begin(), m.fname.end());
    }
    uint32_t cd_sz = static_cast<uint32_t>(zip.size()) - cd_off;
    wr_u32(zip, 0x06054B50u); wr_u16(zip, 0); wr_u16(zip, 0);
    wr_u16(zip, static_cast<uint16_t>(entries.size())); wr_u16(zip, static_cast<uint16_t>(entries.size()));
    wr_u32(zip, cd_sz); wr_u32(zip, cd_off); wr_u16(zip, 0);

    static std::atomic<uint64_t> tmp_seq{0};
    const std::string tmp_path = path + ".tmp." + std::to_string(static_cast<long>(::getpid()))
                               + "." + std::to_string(tmp_seq.fetch_add(1, std::memory_order_relaxed));
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0) {
        throw std::runtime_error("failed creating temp npz file: " + tmp_path + " (" + std::strerror(errno) + ")");
    }
    const uint8_t * ptr = zip.data();
    size_t rem = zip.size();
    while (rem > 0) {
        ssize_t n = ::write(fd, ptr, rem);
        if (n < 0) {
            if (errno == EINTR) continue;
            int err = errno;
            ::close(fd);
            ::unlink(tmp_path.c_str());
            throw std::runtime_error("failed writing npz file: " + path + " (" + std::strerror(err) + ")");
        }
        ptr += static_cast<size_t>(n);
        rem -= static_cast<size_t>(n);
    }
    if (::fsync(fd) != 0) {
        int err = errno;
        ::close(fd);
        ::unlink(tmp_path.c_str());
        throw std::runtime_error("failed syncing npz file: " + path + " (" + std::strerror(err) + ")");
    }
    if (::close(fd) != 0) {
        int err = errno;
        ::unlink(tmp_path.c_str());
        throw std::runtime_error("failed closing npz file: " + path + " (" + std::strerror(err) + ")");
    }
    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
        int err = errno;
        ::unlink(tmp_path.c_str());
        throw std::runtime_error("failed atomically replacing npz file: " + path + " (" + std::strerror(err) + ")");
    }
}

std::map<std::string, NpyArray> read_npz(const std::string & path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    const auto sz = ifs ? ifs.tellg() : std::streampos(-1);
    if (!ifs || sz < 22) throw std::runtime_error("cannot open or invalid npz: " + path);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char *>(buf.data()), sz)) throw std::runtime_error("failed reading npz: " + path);

    size_t eocd = std::string::npos, min_pos = buf.size() > 65557 ? buf.size() - 65557 : 0;
    for (size_t pos = buf.size() - 22;; --pos) {
        if (rd_u32(buf.data() + pos) == 0x06054B50u) { eocd = pos; break; }
        if (pos == min_pos) break;
    }
    if (eocd == std::string::npos) throw std::runtime_error("invalid ZIP/npz: EOCD not found");

    uint16_t n_ent = rd_u16(buf.data() + eocd + 10);
    uint32_t cd_sz = rd_u32(buf.data() + eocd + 12), cd_off = rd_u32(buf.data() + eocd + 16);
    if (size_t(cd_off) + cd_sz > buf.size()) throw std::runtime_error("corrupt ZIP central directory");

    std::map<std::string, NpyArray> out;
    size_t cur = cd_off;
    for (uint16_t i = 0; i < n_ent; ++i) {
        if (cur + 46 > buf.size() || rd_u32(buf.data() + cur) != 0x02014B50u)
            throw std::runtime_error("corrupt ZIP central directory entry");
        uint16_t method = rd_u16(buf.data() + cur + 10);
        uint32_t comp = rd_u32(buf.data() + cur + 20), uncomp = rd_u32(buf.data() + cur + 24);
        uint16_t nlen = rd_u16(buf.data() + cur + 28), elen = rd_u16(buf.data() + cur + 30), clen = rd_u16(buf.data() + cur + 32);
        uint32_t loff = rd_u32(buf.data() + cur + 42);
        if (cur + 46 + nlen + elen + clen > buf.size()) throw std::runtime_error("truncated ZIP entry");
        std::string fname(reinterpret_cast<const char *>(buf.data() + cur + 46), nlen);
        cur += 46 + nlen + elen + clen;

        if (size_t(loff) + 30 > buf.size() || rd_u32(buf.data() + loff) != 0x04034B50u)
            throw std::runtime_error("corrupt ZIP local header: " + fname);
        size_t poff = size_t(loff) + 30 + rd_u16(buf.data() + loff + 26) + rd_u16(buf.data() + loff + 28);
        if (poff + comp > buf.size()) throw std::runtime_error("truncated ZIP payload: " + fname);

        std::vector<uint8_t> raw = (method == 0)
            ? std::vector<uint8_t>(buf.data() + poff, buf.data() + poff + uncomp)
            : (method == 8 ? raw_inflate(buf.data() + poff, comp, uncomp)
                           : throw std::runtime_error("unsupported ZIP method: " + fname));
        if (fname.size() >= 4 && fname.compare(fname.size() - 4, 4, ".npy") == 0) fname.resize(fname.size() - 4);
        out.emplace(std::move(fname), decode_npy(raw.data(), raw.size()));
    }
    return out;
}

}  // namespace mk
