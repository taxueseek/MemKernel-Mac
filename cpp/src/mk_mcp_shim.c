/*
 * mk_mcp_shim.c - Ultra-lightweight native C11 MCP stdio <-> Unix Domain Socket shim.
 *
 * Replaces per-agent Python + Metal processes (~1.4 GB RSS each, ~80 ms startup)
 * with a <1.5 MB RSS, <3 ms startup arm64 binary that forwards JSON-RPC to the
 * single shared MemKernel daemon (~/.cache/memkernel/daemon.sock).
 *
 * Features:
 * - Supports both newline-delimited JSON and Content-Length MCP stdio framing.
 * - Auto-spawns `mcp_daemon.py` on demand if neither launchd nor a running daemon answers.
 * - Attaches caller `cwd` via `memkernel/attach` for automatic per-project namespace routing.
 * - Caches the initial `initialize` handshake and transparently replays it on reconnect.
 */
#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#ifndef MK_DEFAULT_DAEMON_PYTHON
#define MK_DEFAULT_DAEMON_PYTHON ""
#endif
#ifndef MK_DEFAULT_DAEMON_SCRIPT
#define MK_DEFAULT_DAEMON_SCRIPT ""
#endif

typedef struct {
    char * data;
    size_t len;
    size_t cap;
} Buf;

static void buf_free(Buf * b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

static bool buf_reserve(Buf * b, size_t need) {
    if (need <= b->cap) return true;
    size_t ncap = b->cap ? b->cap : 1024;
    while (ncap < need) {
        if (ncap > (SIZE_MAX / 2)) return false;
        ncap *= 2;
    }
    char * p = (char *)realloc(b->data, ncap);
    if (!p) return false;
    b->data = p;
    b->cap = ncap;
    return true;
}

static bool buf_append(Buf * b, const char * s, size_t n) {
    if (!buf_reserve(b, b->len + n + 1)) return false;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return true;
}

static bool write_all_fd(int fd, const char * p, size_t n) {
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        p += (size_t)w;
        n -= (size_t)w;
    }
    return true;
}

/* Read one line (including '\n') from FILE* into Buf. Returns false on EOF. */
static bool read_line_file(FILE * fp, Buf * out) {
    out->len = 0;
    char chunk[1024];
    bool got = false;
    while (fgets(chunk, (int)sizeof(chunk), fp) != NULL) {
        got = true;
        size_t clen = strlen(chunk);
        if (!buf_append(out, chunk, clen)) return false;
        if (clen > 0 && chunk[clen - 1] == '\n') break;
    }
    return got;
}

static bool starts_with_ci(const char * s, const char * prefix) {
    while (*prefix) {
        if (!*s || tolower((unsigned char)*s) != tolower((unsigned char)*prefix)) return false;
        ++s;
        ++prefix;
    }
    return true;
}

/* Read one MCP message from stdin (either Content-Length framed or newline JSON). */
static bool read_mcp_stdin(FILE * fp, Buf * payload, bool * out_framed) {
    Buf line = {0};
    for (;;) {
        if (!read_line_file(fp, &line)) {
            buf_free(&line);
            return false;
        }
        char * p = line.data;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
        if (*p == '\0') continue;

        if (starts_with_ci(p, "content-length:")) {
            const char * num = p + strlen("content-length:");
            while (*num == ' ' || *num == '\t') ++num;
            unsigned long clen = strtoul(num, NULL, 10);
            /* Consume remaining headers up to blank line */
            for (;;) {
                if (!read_line_file(fp, &line)) {
                    buf_free(&line);
                    return false;
                }
                if (strcmp(line.data, "\r\n") == 0 || strcmp(line.data, "\n") == 0) break;
            }
            payload->len = 0;
            if (!buf_reserve(payload, (size_t)clen + 1)) {
                buf_free(&line);
                return false;
            }
            size_t got = 0;
            while (got < (size_t)clen) {
                size_t r = fread(payload->data + got, 1, (size_t)clen - got, fp);
                if (r == 0) {
                    buf_free(&line);
                    return false;
                }
                got += r;
            }
            payload->len = (size_t)clen;
            payload->data[payload->len] = '\0';
            *out_framed = true;
            buf_free(&line);
            return true;
        }

        /* Newline-delimited JSON */
        size_t len = strlen(p);
        while (len > 0 && (p[len - 1] == '\n' || p[len - 1] == '\r')) --len;
        payload->len = 0;
        if (!buf_append(payload, p, len)) {
            buf_free(&line);
            return false;
        }
        *out_framed = false;
        buf_free(&line);
        return true;
    }
}

static void write_mcp_stdout(const char * payload, size_t len, bool framed) {
    if (framed) {
        fprintf(stdout, "Content-Length: %zu\r\n\r\n", len);
        fwrite(payload, 1, len, stdout);
    } else {
        fwrite(payload, 1, len, stdout);
        fputc('\n', stdout);
    }
    fflush(stdout);
}

static bool json_has_key_value_str(const char * json, const char * key, const char * expected) {
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char * p = strstr(json, pat);
    if (!p) return false;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p != ':') return false;
    ++p;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p != '"') return false;
    ++p;
    size_t elen = strlen(expected);
    return strncmp(p, expected, elen) == 0 && p[elen] == '"';
}

static bool json_has_id_field(const char * json) {
    const char * p = strstr(json, "\"id\"");
    while (p) {
        const char * q = p + 4;
        while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') ++q;
        if (*q == ':') {
            ++q;
            while (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n') ++q;
            if (strncmp(q, "null", 4) != 0) return true;
        }
        p = strstr(p + 4, "\"id\"");
    }
    return false;
}

static void json_escape_append(Buf * out, const char * s) {
    for (; *s; ++s) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') {
            char pair[2] = {'\\', (char)c};
            buf_append(out, pair, 2);
        } else if (c == '\n') {
            buf_append(out, "\\n", 2);
        } else if (c == '\r') {
            buf_append(out, "\\r", 2);
        } else if (c == '\t') {
            buf_append(out, "\\t", 2);
        } else if (c >= 0x20) {
            char ch = (char)c;
            buf_append(out, &ch, 1);
        }
    }
}

static void ensure_parent_dir(const char * file_path) {
    char tmp[PATH_MAX];
    snprintf(tmp, sizeof(tmp), "%s", file_path);
    char * slash = strrchr(tmp, '/');
    if (!slash || slash == tmp) return;
    *slash = '\0';
    for (char * p = tmp + 1; *p; ++p) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0700);
            *p = '/';
        }
    }
    mkdir(tmp, 0700);
}

static void spawn_daemon(const char * sock_path, const char * py_bin, const char * daemon_script) {
    if (!py_bin[0] || !daemon_script[0]) return;
    ensure_parent_dir(sock_path);

    char log_path[PATH_MAX];
    snprintf(log_path, sizeof(log_path), "%s", sock_path);
    char * slash = strrchr(log_path, '/');
    if (slash) {
        snprintf(slash + 1, sizeof(log_path) - (size_t)(slash + 1 - log_path), "daemon.log");
    } else {
        snprintf(log_path, sizeof(log_path), "/tmp/memkernel-daemon.log");
    }

    pid_t pid = fork();
    if (pid != 0) return; /* parent returns immediately */

    setsid();
    int devnull = open("/dev/null", O_RDONLY);
    if (devnull >= 0) { dup2(devnull, STDIN_FILENO); close(devnull); }
    int logfd = open(log_path, O_WRONLY | O_CREAT | O_APPEND, 0600);
    if (logfd >= 0) {
        dup2(logfd, STDOUT_FILENO);
        dup2(logfd, STDERR_FILENO);
        close(logfd);
    }
    char * const argv[] = {
        (char *)py_bin,
        (char *)daemon_script,
        "--socket",
        (char *)sock_path,
        NULL
    };
    execv(py_bin, argv);
    _exit(127);
}

static int connect_unix_once(const char * sock_path) {
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(sock_path) >= sizeof(addr.sun_path)) {
        close(fd);
        errno = ENAMETOOLONG;
        return -1;
    }
    strncpy(addr.sun_path, sock_path, sizeof(addr.sun_path) - 1);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static int connect_daemon(const char * sock_path, const char * py_bin, const char * daemon_script, int timeout_ms) {
    bool spawned = false;
    int waited = 0;
    int backoff_ms = 2;
    while (waited <= timeout_ms) {
        int fd = connect_unix_once(sock_path);
        if (fd >= 0) return fd;
        if (!spawned) {
            spawn_daemon(sock_path, py_bin, daemon_script);
            spawned = true;
        }
        struct timespec ts = {0, (long)backoff_ms * 1000000L};
        nanosleep(&ts, NULL);
        waited += backoff_ms;
        if (backoff_ms < 50) {
            backoff_ms *= 2;
            if (backoff_ms > 50) backoff_ms = 50;
        }
    }
    return -1;
}

static bool send_line_fd(int fd, const char * payload, size_t len) {
    return write_all_fd(fd, payload, len) && write_all_fd(fd, "\n", 1);
}

static bool send_attach(int fd, const char * cwd) {
    Buf msg = {0};
    buf_append(&msg, "{\"jsonrpc\":\"2.0\",\"method\":\"memkernel/attach\",\"params\":{\"cwd\":\"", 62);
    json_escape_append(&msg, cwd);
    char tail[64];
    int tn = snprintf(tail, sizeof(tail), "\",\"client_pid\":%ld}}", (long)getpid());
    buf_append(&msg, tail, (size_t)tn);
    bool ok = send_line_fd(fd, msg.data, msg.len);
    buf_free(&msg);
    return ok;
}

static void default_socket_path(char * out, size_t out_sz) {
    const char * env = getenv("MEMKERNEL_DAEMON_SOCK");
    if (env && env[0]) {
        snprintf(out, out_sz, "%s", env);
        return;
    }
    const char * home = getenv("HOME");
    if (home && home[0]) {
        snprintf(out, out_sz, "%s/.cache/memkernel/daemon.sock", home);
    } else {
        snprintf(out, out_sz, "/tmp/memkernel-daemon.sock");
    }
}

int main(int argc, char ** argv) {
    signal(SIGPIPE, SIG_IGN);

    char sock_path[PATH_MAX];
    default_socket_path(sock_path, sizeof(sock_path));
    const char * env_py = getenv("MEMKERNEL_PYTHON");
    const char * env_sc = getenv("MEMKERNEL_DAEMON_SCRIPT");
    const char * py_bin = (env_py && env_py[0]) ? env_py : MK_DEFAULT_DAEMON_PYTHON;
    const char * daemon_script = (env_sc && env_sc[0]) ? env_sc : MK_DEFAULT_DAEMON_SCRIPT;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--socket") == 0 && i + 1 < argc) {
            snprintf(sock_path, sizeof(sock_path), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--daemon-python") == 0 && i + 1 < argc) {
            py_bin = argv[++i];
        } else if (strcmp(argv[i], "--daemon-script") == 0 && i + 1 < argc) {
            daemon_script = argv[++i];
        } else if (strcmp(argv[i], "--version") == 0) {
            printf("memkernel-mcp 1.1.0 (native C11 Unix-socket shim)\n");
            return 0;
        }
    }

    char cwd[PATH_MAX];
    if (!getcwd(cwd, sizeof(cwd))) cwd[0] = '\0';

    int sock_fd = -1;
    FILE * sock_r = NULL;
    Buf cached_init = {0};
    Buf payload = {0};
    Buf resp = {0};

    bool framed = false;
    while (read_mcp_stdin(stdin, &payload, &framed)) {
        bool is_init = json_has_key_value_str(payload.data, "method", "initialize");
        bool wants_reply = json_has_id_field(payload.data);

        if (is_init) {
            cached_init.len = 0;
            buf_append(&cached_init, payload.data, payload.len);
        }

        for (int attempt = 0; attempt < 2; ++attempt) {
            if (sock_fd < 0) {
                sock_fd = connect_daemon(sock_path, py_bin, daemon_script, 15000);
                if (sock_fd >= 0) {
                    sock_r = fdopen(sock_fd, "rb");
                    if (!sock_r) {
                        close(sock_fd);
                        sock_fd = -1;
                    } else {
                        bool ok = send_attach(sock_fd, cwd);
                        if (ok && cached_init.len > 0 && !is_init) {
                            ok = send_line_fd(sock_fd, cached_init.data, cached_init.len)
                                 && read_line_file(sock_r, &resp);
                        }
                        if (!ok) {
                            fclose(sock_r);
                            sock_r = NULL;
                            sock_fd = -1;
                        }
                    }
                }
            }

            if (sock_fd >= 0 && send_line_fd(sock_fd, payload.data, payload.len)) {
                if (!wants_reply) break;
                if (read_line_file(sock_r, &resp)) {
                    while (resp.len > 0 && (resp.data[resp.len - 1] == '\n' || resp.data[resp.len - 1] == '\r')) {
                        resp.data[--resp.len] = '\0';
                    }
                    write_mcp_stdout(resp.data, resp.len, framed);
                    break;
                }
            }

            /* Drop broken connection and retry once with reconnect + initialize replay */
            if (sock_r) { fclose(sock_r); sock_r = NULL; sock_fd = -1; }
            else if (sock_fd >= 0) { close(sock_fd); sock_fd = -1; }

            if (attempt == 1 && wants_reply) {
                const char * err = "{\"jsonrpc\":\"2.0\",\"id\":null,\"error\":{\"code\":-32603,\"message\":\"memkernel daemon unreachable\"}}";
                write_mcp_stdout(err, strlen(err), framed);
            }
        }
    }

    if (sock_r) fclose(sock_r);
    else if (sock_fd >= 0) close(sock_fd);
    buf_free(&cached_init);
    buf_free(&payload);
    buf_free(&resp);
    return 0;
}
