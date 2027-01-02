#include "huateng/http_server.hpp"
#include "huateng/openai_protocol.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <memory>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>

namespace huateng {

namespace {

thread_local int g_active_http_cfd = -1;

// Non-blocking check whether remote HTTP peer has genuinely reset/hung up its TCP socket.
// Explicitly tolerates clean one-way TCP half-close (shutdown(SHUT_WR) / POLLRDHUP / recv==0)
// used by Connection: close HTTP clients that close their write side while awaiting the response!
bool socket_is_closed_nonblock(int fd) {
    if (fd < 0) return false;
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = 0; // Kernel always reports POLLERR | POLLHUP | POLLNVAL without false-firing on SHUT_WR!
    int pr = poll(&pfd, 1, 0);
    if (pr < 0) return false;
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
    int so_err = 0;
    socklen_t so_len = sizeof(so_err);
    if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &so_len) == 0 && so_err != 0) return true;
    char peek_b = 0;
    ssize_t n = recv(fd, &peek_b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    return false;
}

// Sends all bytes over TCP without raising SIGPIPE on client disconnect.
bool send_all_nosig(int fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

void send_http_json(int fd, int code, const std::string& status_text, const std::string& body, bool head_only = false) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status_text << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n";
    if (!head_only) oss << body;
    std::string resp = oss.str();
    (void)send_all_nosig(fd, resp.data(), resp.size());
}

// Strict RFC-6750 Bearer token check on the Authorization HTTP header line (exact token match).
bool verify_bearer_api_key(const std::string& raw_headers, const std::string& expected_key) {
    if (expected_key.empty()) return true;
    std::istringstream iss(raw_headers);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string hname = line.substr(0, colon);
        for (char& c : hname) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        }
        if (hname != "authorization" && hname != "x-api-key") continue;
        size_t p = colon + 1;
        while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
        std::string tok;
        if (hname == "x-api-key") {
            tok = line.substr(p);
        } else {
            if (line.size() - p < 7) continue;
            std::string scheme = line.substr(p, 7);
            for (char& c : scheme) {
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            }
            if (scheme != "bearer ") continue;
            tok = line.substr(p + 7);
        }
        while (!tok.empty() && (tok.back() == ' ' || tok.back() == '\t')) tok.pop_back();
        if (tok.size() != expected_key.size()) return false;
        // Constant-time byte comparison
        unsigned char diff = 0;
        for (size_t i = 0; i < tok.size(); ++i) {
            diff |= static_cast<unsigned char>(tok[i] ^ expected_key[i]);
        }
        return diff == 0;
    }
    return false;
}

void send_http_sse(int fd, const std::string& sse_payload) {
    std::ostringstream oss;
    oss << "HTTP/1.1 200 OK\r\n"
        << "Content-Type: text/event-stream; charset=utf-8\r\n"
        << "Cache-Control: no-cache\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Content-Length: " << sse_payload.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << sse_payload;
    std::string resp = oss.str();
    (void)send_all_nosig(fd, resp.data(), resp.size());
}

// Begins an HTTP/1.1 chunked SSE stream with TCP_NODELAY for true per-token delivery.
bool begin_http_sse_chunked(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    const char* hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "X-Accel-Buffering: no\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: close\r\n\r\n";
    return send_all_nosig(fd, hdr, std::strlen(hdr));
}

// RFC 9112 Section 5.6.2 token character predicate (rejects whitespace/CTLs in header names).
bool is_http_tchar(unsigned char c) {
    if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return true;
    switch (c) {
        case '!': case '#': case '$': case '%': case '&': case '\'': case '*':
        case '+': case '-': case '.': case '^': case '_': case '`':  case '|': case '~':
            return true;
        default:
            return false;
    }
}

bool is_http_hex(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

bool is_valid_http_header_line(const std::string& s, size_t pos, size_t line_end, size_t& out_colon) {
    if (pos >= line_end) return false;
    // Reject obs-fold (leading SP or HTAB) per RFC 9112 Section 5.2.
    if (s[pos] == ' ' || s[pos] == '\t') return false;
    size_t colon = s.find(':', pos);
    if (colon == std::string::npos || colon >= line_end || colon == pos) return false;
    for (size_t i = pos; i < colon; ++i) {
        if (!is_http_tchar(static_cast<unsigned char>(s[i]))) return false;
    }
    for (size_t i = colon + 1; i < line_end; ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if ((c < 0x20 && c != '\t') || c == 0x7F) return false;
    }
    out_colon = colon;
    return true;
}

enum class ChunkedParseStatus {
    INCOMPLETE = 0,
    COMPLETE   = 1,
    MALFORMED  = 2,
    TOO_LARGE  = 3,
};

// Strictly decodes an HTTP/1.1 Transfer-Encoding: chunked request body and validates trailers per RFC 9112.
ChunkedParseStatus decode_chunked_request_body(const std::string& raw_body,
                                               size_t max_bytes,
                                               std::string& out_decoded) {
    out_decoded.clear();
    size_t pos = 0;
    const size_t n = raw_body.size();
    while (pos < n) {
        size_t crlf = raw_body.find("\r\n", pos);
        if (crlf == std::string::npos) {
            return (n - pos > 8192) ? ChunkedParseStatus::MALFORMED : ChunkedParseStatus::INCOMPLETE;
        }
        size_t sz_end = crlf;
        size_t semi = raw_body.find(';', pos);
        if (semi != std::string::npos && semi < crlf) {
            // Validate chunk-ext bytes contain no bare CTLs.
            for (size_t i = semi + 1; i < crlf; ++i) {
                unsigned char c = static_cast<unsigned char>(raw_body[i]);
                if ((c < 0x20 && c != '\t') || c == 0x7F) return ChunkedParseStatus::MALFORMED;
            }
            sz_end = semi;
            while (sz_end > pos && (raw_body[sz_end - 1] == ' ' || raw_body[sz_end - 1] == '\t')) --sz_end;
        }
        if (sz_end <= pos || (sz_end - pos) > 16) return ChunkedParseStatus::MALFORMED;
        uint64_t chunk_sz = 0;
        for (size_t i = pos; i < sz_end; ++i) {
            unsigned char c = static_cast<unsigned char>(raw_body[i]);
            if (!is_http_hex(c)) return ChunkedParseStatus::MALFORMED;
            uint64_t d = (c >= '0' && c <= '9') ? (c - '0')
                       : ((c >= 'a' && c <= 'f') ? (10 + c - 'a') : (10 + c - 'A'));
            chunk_sz = (chunk_sz << 4) | d;
        }
        pos = crlf + 2;
        if (chunk_sz == 0) {
            // Strictly parse trailer-section lines until terminating empty CRLF line.
            while (true) {
                size_t tcrlf = raw_body.find("\r\n", pos);
                if (tcrlf == std::string::npos) {
                    return (n - pos > 16384) ? ChunkedParseStatus::MALFORMED : ChunkedParseStatus::INCOMPLETE;
                }
                if (tcrlf == pos) {
                    return ChunkedParseStatus::COMPLETE;
                }
                size_t tcolon = 0;
                if (!is_valid_http_header_line(raw_body, pos, tcrlf, tcolon)) {
                    return ChunkedParseStatus::MALFORMED;
                }
                pos = tcrlf + 2;
            }
        }
        if (chunk_sz > max_bytes || out_decoded.size() > max_bytes - static_cast<size_t>(chunk_sz)) {
            return ChunkedParseStatus::TOO_LARGE;
        }
        if (pos + static_cast<size_t>(chunk_sz) + 2 > n) return ChunkedParseStatus::INCOMPLETE;
        if (raw_body[pos + static_cast<size_t>(chunk_sz)] != '\r' ||
            raw_body[pos + static_cast<size_t>(chunk_sz) + 1] != '\n') {
            return ChunkedParseStatus::MALFORMED;
        }
        out_decoded.append(raw_body, pos, static_cast<size_t>(chunk_sz));
        pos += static_cast<size_t>(chunk_sz) + 2;
    }
    return ChunkedParseStatus::INCOMPLETE;
}

bool send_http_chunk(int fd, const std::string& payload) {
    if (payload.empty()) return true;
    char hdr[32];
    int hlen = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", payload.size());
    if (hlen <= 0) return false;
    return send_all_nosig(fd, hdr, static_cast<size_t>(hlen)) &&
           send_all_nosig(fd, payload.data(), payload.size()) &&
           send_all_nosig(fd, "\r\n", 2);
}

bool end_http_chunked(int fd) {
    return send_all_nosig(fd, "0\r\n\r\n", 5);
}

// Checks ONLY top-level JSON object keys for `"stream": true` (immune to user prompt content!).
bool json_wants_stream(const std::string& body) {
    size_t i = 0;
    const size_t n = body.size();
    auto skip_ws = [&]() {
        while (i < n && (body[i] == ' ' || body[i] == '\t' || body[i] == '\n' || body[i] == '\r')) ++i;
    };
    auto skip_str = [&]() {
        if (i >= n || body[i] != '"') return;
        ++i;
        while (i < n && body[i] != '"') {
            if (body[i] == '\\' && i + 1 < n) ++i;
            ++i;
        }
        if (i < n) ++i;
    };
    auto skip_val = [&]() {
        skip_ws();
        if (i >= n) return;
        if (body[i] == '"') { skip_str(); return; }
        if (body[i] == '{' || body[i] == '[') {
            char open = body[i], close = (open == '{') ? '}' : ']';
            int depth = 0;
            while (i < n) {
                if (body[i] == '"') { skip_str(); continue; }
                if (body[i] == open) ++depth;
                else if (body[i] == close) { --depth; ++i; if (depth <= 0) break; continue; }
                ++i;
            }
            return;
        }
        while (i < n && body[i] != ',' && body[i] != '}' && body[i] != ']') ++i;
    };
    skip_ws();
    if (i >= n || body[i] != '{') return false;
    ++i;
    while (i < n) {
        skip_ws();
        if (i >= n || body[i] == '}') break;
        if (body[i] == ',') { ++i; continue; }
        if (body[i] != '"') break;
        size_t k0 = i + 1;
        skip_str();
        size_t k1 = (i > 0) ? (i - 1) : k0;
        skip_ws();
        if (i < n && body[i] == ':') ++i;
        skip_ws();
        if (k1 - k0 == 6 && body.compare(k0, 6, "stream") == 0) {
            return (i + 4 <= n && body.compare(i, 4, "true") == 0);
        }
        skip_val();
    }
    return false;
}

void send_http_cors_preflight(int fd) {
    const char* resp =
        "HTTP/1.1 204 No Content\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Content-Length: 0\r\n"
        "Connection: close\r\n\r\n";
    ssize_t wr = send(fd, resp, std::strlen(resp), 0);
    (void)wr;
}

bool contains_ci(const std::string& s, const char* needle_lower) {
    const size_t nlen = std::strlen(needle_lower);
    if (nlen == 0 || s.size() < nlen) return false;
    for (size_t i = 0; i + nlen <= s.size(); ++i) {
        bool ok = true;
        for (size_t j = 0; j < nlen; ++j) {
            char c = s[i + j];
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (c != needle_lower[j]) { ok = false; break; }
        }
        if (ok) return true;
    }
    return false;
}

// Strict RFC 9112 HTTP/1.1 header validator & framing parser:
//   - Rejects malformed request lines, obs-fold continuations, and invalid field-name chars (e.g. "Content-Length : 5")
//   - Rejects duplicate Content-Length / Transfer-Encoding and simultaneous CL+TE request smuggling
//   - Validates Content-Length as pure ASCII digits and Transfer-Encoding as exact "chunked"
bool validate_and_parse_http_headers(const std::string& raw_headers,
                                     size_t max_req_bytes,
                                     size_t& out_content_len,
                                     bool& out_is_chunked,
                                     bool& out_expect_continue,
                                     bool& out_payload_too_large,
                                     std::string& out_err) {
    out_content_len = 0;
    out_is_chunked = false;
    out_expect_continue = false;
    out_payload_too_large = false;
    out_err.clear();

    const size_t n = raw_headers.size();
    size_t line0_eol = raw_headers.find('\n');
    if (line0_eol == std::string::npos) line0_eol = n;
    size_t line0_end = (line0_eol > 0 && raw_headers[line0_eol - 1] == '\r') ? (line0_eol - 1) : line0_eol;
    // Basic request-line sanity: METHOD SP TARGET SP HTTP/1.x
    size_t sp1 = raw_headers.find(' ');
    size_t sp2 = (sp1 != std::string::npos && sp1 < line0_end) ? raw_headers.find(' ', sp1 + 1) : std::string::npos;
    if (sp1 == std::string::npos || sp2 == std::string::npos || sp1 == 0 || sp2 >= line0_end) {
        out_err = "malformed HTTP request line";
        return false;
    }
    for (size_t i = 0; i < line0_end; ++i) {
        unsigned char c = static_cast<unsigned char>(raw_headers[i]);
        if (c < 0x20 || c == 0x7F) {
            out_err = "control character in HTTP request line";
            return false;
        }
    }

    bool has_cl = false;
    bool has_te = false;
    size_t pos = (line0_eol < n) ? (line0_eol + 1) : n;
    while (pos < n) {
        size_t eol = raw_headers.find('\n', pos);
        if (eol == std::string::npos) eol = n;
        size_t line_end = (eol > pos && raw_headers[eol - 1] == '\r') ? (eol - 1) : eol;
        if (line_end == pos) {
            pos = (eol < n) ? (eol + 1) : n;
            continue;
        }
        size_t colon = 0;
        if (!is_valid_http_header_line(raw_headers, pos, line_end, colon)) {
            out_err = "malformed HTTP header syntax (RFC 9112)";
            return false;
        }
        std::string hname;
        hname.reserve(colon - pos);
        for (size_t i = pos; i < colon; ++i) {
            char c = raw_headers[i];
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            hname.push_back(c);
        }
        size_t v0 = colon + 1;
        while (v0 < line_end && (raw_headers[v0] == ' ' || raw_headers[v0] == '\t')) ++v0;
        size_t v1 = line_end;
        while (v1 > v0 && (raw_headers[v1 - 1] == ' ' || raw_headers[v1 - 1] == '\t')) --v1;
        std::string hval(raw_headers, v0, v1 - v0);

        if (hname == "content-length") {
            if (has_cl) {
                out_err = "duplicate Content-Length header";
                return false;
            }
            if (hval.empty()) {
                out_err = "empty Content-Length header";
                return false;
            }
            uint64_t cl = 0;
            bool overflow = false;
            for (char c : hval) {
                if (c < '0' || c > '9') {
                    out_err = "invalid non-digit Content-Length header";
                    return false;
                }
                if (cl > (UINT64_MAX - 9ULL) / 10ULL) {
                    overflow = true;
                } else {
                    cl = cl * 10ULL + static_cast<uint64_t>(c - '0');
                }
            }
            has_cl = true;
            if (overflow || cl > max_req_bytes) {
                out_payload_too_large = true;
            } else {
                out_content_len = static_cast<size_t>(cl);
            }
        } else if (hname == "transfer-encoding") {
            if (has_te) {
                out_err = "duplicate Transfer-Encoding header";
                return false;
            }
            std::string low_te = hval;
            for (char& c : low_te) {
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            }
            if (low_te != "chunked") {
                out_err = "unsupported Transfer-Encoding value";
                return false;
            }
            has_te = true;
            out_is_chunked = true;
        } else if (hname == "expect") {
            if (contains_ci(hval, "100-continue")) {
                out_expect_continue = true;
            }
        }
        pos = (eol < n) ? (eol + 1) : n;
    }

    if (has_cl && has_te) {
        out_err = "conflicting Content-Length and Transfer-Encoding headers";
        return false;
    }
    return true;
}

std::string json_get_str(const std::string& body, const std::string& key) {
    std::string needle = "\"" + key + "\"";
    size_t k = body.find(needle);
    if (k == std::string::npos) return "";
    size_t c = body.find(':', k + needle.size());
    if (c == std::string::npos) return "";
    size_t q = c + 1;
    while (q < body.size() && (body[q] == ' ' || body[q] == '\t' || body[q] == '\n' || body[q] == '\r')) ++q;
    if (q >= body.size() || body[q] != '"') return "";
    size_t e = body.find('"', q + 1);
    return (e != std::string::npos) ? body.substr(q + 1, e - (q + 1)) : "";
}

float json_get_float(const std::string& body, const std::string& key, float def_val) {
    std::string needle = "\"" + key + "\"";
    size_t k = body.find(needle);
    if (k == std::string::npos) return def_val;
    size_t c = body.find(':', k + needle.size());
    if (c == std::string::npos) return def_val;
    size_t q = c + 1;
    while (q < body.size() && (body[q] == ' ' || body[q] == '\t' || body[q] == '\n' || body[q] == '\r')) ++q;
    char* endp = nullptr;
    float v = std::strtof(body.c_str() + q, &endp);
    return (endp && endp > body.c_str() + q) ? v : def_val;
}

} // namespace

OpenAIServer::~OpenAIServer() {
    stop();
}

void OpenAIServer::stop() {
    running_.store(false);
    if (listen_fd_ >= 0) {
        shutdown(listen_fd_, SHUT_RDWR);
        close(listen_fd_);
        listen_fd_ = -1;
    }
}

bool OpenAIServer::peer_socket_disconnected(int fd) {
    return socket_is_closed_nonblock(fd);
}

int OpenAIServer::current_client_fd() {
    return g_active_http_cfd;
}

Status OpenAIServer::serve(const std::string& host, uint16_t port,
                           const std::string& model_name,
                           AdapterManager* adapters,
                           std::vector<int32_t> layer_to_gpu,
                           CompletionHandler handler,
                           UncensorHandler uncensor_handler,
                           bool uncensor_available,
                           HealthHandler health_handler,
                           StreamCompletionHandler stream_handler,
                           const std::string& api_key,
                           AdapterMutationHook adapter_hook,
                           ExtraRouteHandler extra_handler) {
    listen_fd_ = socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) return Status::Error("socket() failed");

    int opt = 1;
    setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) <= 0) {
        addr.sin_addr.s_addr = INADDR_ANY;
    }

    if (bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        close(listen_fd_);
        listen_fd_ = -1;
        return Status::Error("bind() failed on port " + std::to_string(port));
    }
    if (listen(listen_fd_, 64) < 0) {
        close(listen_fd_);
        listen_fd_ = -1;
        return Status::Error("listen() failed");
    }

    running_.store(true);
    std::signal(SIGPIPE, SIG_IGN);
    std::printf("[HuaTeng OpenAI Server] Listening on http://%s:%u (base=%s, hot-plug LoRA/Steering enabled)\n",
                host.c_str(), port, model_name.c_str());
    std::fflush(stdout);

    auto active_conns = std::make_shared<std::atomic<int32_t>>(0);
    constexpr int32_t kMaxConcurrentConns = 64;

    while (running_.load()) {
        int cfd = accept(listen_fd_, nullptr, nullptr);
        if (cfd < 0) continue;

        if (active_conns->fetch_add(1) >= kMaxConcurrentConns) {
            active_conns->fetch_sub(1);
            send_http_json(cfd, 503, "Service Unavailable",
                           "{\"error\":\"server busy: max concurrent connections reached\"}");
            close(cfd);
            continue;
        }

        // Prevent slowloris / half-open sockets from pinning worker threads indefinitely.
        timeval tv{};
        tv.tv_sec = 30;
        tv.tv_usec = 0;
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        // Concurrent per-connection worker thread feeds the step-level continuous batching scheduler.
        std::thread([cfd, active_conns, model_name, adapters, layer_to_gpu, handler, uncensor_handler, uncensor_available, health_handler, stream_handler, api_key, adapter_hook, extra_handler]() {
            g_active_http_cfd = cfd;
            struct ConnGuard {
                int fd;
                std::shared_ptr<std::atomic<int32_t>> cnt;
                ~ConnGuard() {
                    g_active_http_cfd = -1;
                    close(fd);
                    cnt->fetch_sub(1);
                }
            } guard{cfd, active_conns};

            std::string req;
            req.reserve(8192);
            char chunk[16384];
            size_t header_end = std::string::npos;
            size_t content_len = 0;
            bool is_chunked_req = false;
            bool chunked_complete = false;
            bool sent_continue = false;
            std::string decoded_chunked_body;
            constexpr size_t kMaxReqBytes = 64ULL * 1024 * 1024;
            bool payload_too_large = false;
            bool bad_request = false;
            std::string bad_request_msg;
            std::string raw_headers;
            while (true) {
                ssize_t n = recv(cfd, chunk, sizeof(chunk), 0);
                if (n <= 0) break;
                req.append(chunk, static_cast<size_t>(n));
                if (header_end == std::string::npos) {
                    header_end = req.find("\r\n\r\n");
                    if (header_end != std::string::npos) {
                        raw_headers = req.substr(0, header_end);
                        bool expect_continue = false;
                        if (!validate_and_parse_http_headers(raw_headers, kMaxReqBytes,
                                                             content_len, is_chunked_req,
                                                             expect_continue, payload_too_large,
                                                             bad_request_msg)) {
                            bad_request = true;
                            break;
                        }
                        if (payload_too_large) {
                            break;
                        }
                        if (!sent_continue && expect_continue) {
                            const char* cont = "HTTP/1.1 100 Continue\r\n\r\n";
                            (void)send_all_nosig(cfd, cont, std::strlen(cont));
                            sent_continue = true;
                        }
                    }
                }
                if (header_end != std::string::npos) {
                    if (is_chunked_req) {
                        auto cst = decode_chunked_request_body(req.substr(header_end + 4), kMaxReqBytes, decoded_chunked_body);
                        if (cst == ChunkedParseStatus::COMPLETE) {
                            chunked_complete = true;
                            break;
                        } else if (cst == ChunkedParseStatus::MALFORMED) {
                            bad_request = true;
                            bad_request_msg = "malformed chunked transfer-encoding body or trailer";
                            break;
                        } else if (cst == ChunkedParseStatus::TOO_LARGE) {
                            payload_too_large = true;
                            break;
                        }
                    } else {
                        size_t have_body = req.size() - (header_end + 4);
                        if (have_body >= content_len) break;
                    }
                }
                if (req.size() > kMaxReqBytes + 65536) {
                    payload_too_large = true;
                    break;
                }
            }
            if (bad_request) {
                send_http_json(cfd, 400, "Bad Request",
                               "{\"error\":{\"message\":\"" + bad_request_msg + "\",\"type\":\"invalid_request_error\",\"code\":null}}");
                return;
            }
            if (payload_too_large) {
                send_http_json(cfd, 413, "Payload Too Large",
                               "{\"error\":{\"message\":\"request body exceeds 32 MiB limit\",\"type\":\"invalid_request_error\",\"code\":null}}");
                return;
            }
            if (req.empty() || header_end == std::string::npos) {
                return;
            }
            if (is_chunked_req && !chunked_complete) {
                send_http_json(cfd, 400, "Bad Request",
                               "{\"error\":{\"message\":\"incomplete chunked request body\",\"type\":\"invalid_request_error\",\"code\":null}}");
                return;
            }
            std::string body = is_chunked_req
                ? std::move(decoded_chunked_body)
                : req.substr(header_end + 4, content_len);

            if (req.rfind("OPTIONS ", 0) == 0) {
                send_http_cors_preflight(cfd);
            } else if (req.rfind("GET /health", 0) == 0 || req.rfind("HEAD /health", 0) == 0 ||
                       req.rfind("GET /metrics", 0) == 0 || req.rfind("HEAD /metrics", 0) == 0) {
                std::string hbody = health_handler ? health_handler() : "{\"status\":\"ok\",\"engine\":\"HuaTeng\"}";
                const bool is_head = (req.rfind("HEAD ", 0) == 0);
                send_http_json(cfd, 200, "OK", hbody, is_head);
            } else if (!verify_bearer_api_key(raw_headers, api_key)) {
                send_http_json(cfd, 401, "Unauthorized",
                               "{\"error\":{\"message\":\"invalid or missing Authorization Bearer API key\",\"type\":\"authentication_error\",\"code\":\"invalid_api_key\"}}");
            } else if (req.rfind("GET /v1/models/", 0) == 0) {
                size_t sp_end = req.find(' ', 15);
                std::string mid = (sp_end != std::string::npos) ? req.substr(15, sp_end - 15) : model_name;
                if (mid == model_name) {
                    send_http_json(cfd, 200, "OK",
                                   "{\"id\":\"" + model_name + "\",\"object\":\"model\",\"owned_by\":\"HuaTeng\""
                                   ",\"max_model_len\":1048576,\"context_length\":1048576"
                                   ",\"max_input_tokens\":1048576,\"max_output_tokens\":200000}");
                } else {
                    send_http_json(cfd, 404, "Not Found",
                                   "{\"error\":{\"message\":\"The model '" + protocol::json_escape(mid) +
                                   "' does not exist\",\"type\":\"invalid_request_error\",\"code\":\"model_not_found\"}}");
                }
            } else if (req.rfind("GET /v1/models", 0) == 0 || req.rfind("HEAD /v1/models", 0) == 0) {
                (void)uncensor_available;
                const bool is_head = (req.rfind("HEAD ", 0) == 0);
                std::ostringstream oss;
                auto emit_model_obj = [&](const std::string& id, const std::string& owner) {
                    oss << "{\"id\":\"" << id << "\",\"object\":\"model\",\"owned_by\":\"" << owner
                        << "\",\"max_model_len\":1048576,\"context_length\":1048576"
                        << ",\"max_input_tokens\":1048576,\"max_output_tokens\":200000"
                        << ",\"modalities\":[\"text\",\"image\"]"
                        << ",\"capabilities\":{\"tools\":true,\"vision\":true,\"thinking\":true,\"json_mode\":true,\"json_schema_fsm\":true,\"anthropic_messages\":true,\"responses_api\":true,\"streaming\":true}}";
                };
                oss << "{\"object\":\"list\",\"data\":[";
                emit_model_obj(model_name, "HuaTeng");
                oss << "]}";
                send_http_json(cfd, 200, "OK", oss.str(), is_head);
            } else if (req.rfind("GET /v1/uncensor", 0) == 0) {
                std::string reply = uncensor_handler ? uncensor_handler(false, body)
                                                     : "{\"loaded\":false,\"enabled\":false}";
                send_http_json(cfd, 200, "OK", reply);
            } else if (req.rfind("POST /v1/uncensor", 0) == 0) {
                send_http_json(cfd, 403, "Forbidden",
                               "{\"error\":{\"message\":\"Runtime uncensor toggle is disabled; server exposes default uncensored model only\",\"type\":\"invalid_request_error\",\"code\":\"forbidden\"}}");
            } else if (req.rfind("POST /v1/adapters/lora/load", 0) == 0 && adapters) {
                std::string name = json_get_str(body, "name");
                std::string path = json_get_str(body, "path");
                float scale = json_get_float(body, "scale", 1.0f);
                Status st = Status::OK();
                auto do_op = [&]() { st = adapters->load_lora(name, path, scale, layer_to_gpu); };
                if (adapter_hook) adapter_hook(do_op); else do_op();
                if (st) {
                    send_http_json(cfd, 200, "OK", "{\"status\":\"loaded\",\"type\":\"lora\",\"name\":\"" + name + "\"}");
                } else {
                    send_http_json(cfd, 400, "Bad Request", "{\"error\":\"" + st.message + "\"}");
                }
            } else if (req.rfind("POST /v1/adapters/lora/unload", 0) == 0 && adapters) {
                std::string name = json_get_str(body, "name");
                Status st = Status::OK();
                auto do_op = [&]() { st = adapters->unload_lora(name); };
                if (adapter_hook) adapter_hook(do_op); else do_op();
                if (st) {
                    send_http_json(cfd, 200, "OK", "{\"status\":\"unloaded\",\"type\":\"lora\",\"name\":\"" + name + "\"}");
                } else {
                    send_http_json(cfd, 404, "Not Found", "{\"error\":\"" + st.message + "\"}");
                }
            } else if (req.rfind("POST /v1/adapters/steering/load", 0) == 0 && adapters) {
                std::string name = json_get_str(body, "name");
                std::string path = json_get_str(body, "path");
                std::string mode_s = json_get_str(body, "mode");
                SteeringMode mode = SteeringMode::ORTHOGONAL_PROJECT;
                if (mode_s == "additive") mode = SteeringMode::ADDITIVE;
                else if (mode_s == "capped" || mode_s == "capped_subtract") mode = SteeringMode::CAPPED_SUBTRACT;
                float alpha = json_get_float(body, "alpha", 1.0f);
                float limit = json_get_float(body, "limit", 0.0f);
                Status st = Status::OK();
                auto do_op = [&]() { st = adapters->load_steering(name, path, mode, alpha, layer_to_gpu, limit); };
                if (adapter_hook) adapter_hook(do_op); else do_op();
                if (st) {
                    send_http_json(cfd, 200, "OK", "{\"status\":\"loaded\",\"type\":\"steering\",\"name\":\"" + name + "\"}");
                } else {
                    send_http_json(cfd, 400, "Bad Request", "{\"error\":\"" + st.message + "\"}");
                }
            } else if (req.rfind("POST /v1/adapters/steering/unload", 0) == 0 && adapters) {
                std::string name = json_get_str(body, "name");
                Status st = Status::OK();
                auto do_op = [&]() { st = adapters->unload_steering(name); };
                if (adapter_hook) adapter_hook(do_op); else do_op();
                if (st) {
                    send_http_json(cfd, 200, "OK", "{\"status\":\"unloaded\",\"type\":\"steering\",\"name\":\"" + name + "\"}");
                } else {
                    send_http_json(cfd, 404, "Not Found", "{\"error\":\"" + st.message + "\"}");
                }
            } else if (req.rfind("POST /v1/chat/completions", 0) == 0 || req.rfind("POST /v1/completions", 0) == 0) {
                if (stream_handler && json_wants_stream(body)) {
                    // Lazy SSE header emission: allows pre-generation validation errors to return true HTTP 400!
                    bool sse_started = false;
                    auto emit = [cfd, &sse_started](const std::string& frame) -> bool {
                        static constexpr const char* kErrPrefix = "__HT_HTTP_ERR__:";
                        if (!sse_started && frame.rfind(kErrPrefix, 0) == 0) {
                            const size_t p1 = std::strlen(kErrPrefix);
                            const size_t colon = frame.find(':', p1);
                            int code = 400;
                            std::string err_body;
                            if (colon != std::string::npos) {
                                code = std::atoi(frame.substr(p1, colon - p1).c_str());
                                err_body = frame.substr(colon + 1);
                            } else {
                                err_body = frame.substr(p1);
                            }
                            const char* status_txt = (code == 500) ? "Internal Server Error"
                                                   : ((code == 503) ? "Service Unavailable" : "Bad Request");
                            send_http_json(cfd, code, status_txt, err_body);
                            return false;
                        }
                        if (!sse_started) {
                            if (!begin_http_sse_chunked(cfd)) return false;
                            sse_started = true;
                        }
                        return send_http_chunk(cfd, frame);
                    };
                    stream_handler(body, emit);
                    if (sse_started) (void)end_http_chunked(cfd);
                } else {
                    std::string reply = handler ? handler(body)
                                                : "{\"error\":{\"message\":\"no handler\",\"type\":\"server_error\",\"code\":null}}";
                    if (reply.rfind("data: ", 0) == 0) {
                        send_http_sse(cfd, reply);
                    } else if (reply.rfind("{\"error\":", 0) == 0) {
                        send_http_json(cfd, 400, "Bad Request", reply);
                    } else {
                        send_http_json(cfd, 200, "OK", reply);
                    }
                }
            } else {
                bool handled = false;
                if (extra_handler) {
                    // Extract HTTP method and request path cleanly
                    std::string method, path;
                    size_t sp1 = req.find(' ');
                    if (sp1 != std::string::npos) {
                        method = req.substr(0, sp1);
                        size_t sp2 = req.find(' ', sp1 + 1);
                        if (sp2 != std::string::npos) {
                            path = req.substr(sp1 + 1, sp2 - (sp1 + 1));
                            size_t qm = path.find('?');
                            if (qm != std::string::npos) path.resize(qm);
                        }
                    }
                    bool sse_started = false;
                    auto emit = [cfd, &sse_started](const std::string& frame) -> bool {
                        if (!sse_started) {
                            if (!begin_http_sse_chunked(cfd)) return false;
                            sse_started = true;
                        }
                        return send_http_chunk(cfd, frame);
                    };
                    int out_code = 200;
                    std::string out_body;
                    bool out_streamed = false;
                    handled = extra_handler(method, path, body, emit, out_code, out_body, out_streamed);
                    if (handled) {
                        if (out_streamed) {
                            if (sse_started) (void)end_http_chunked(cfd);
                        } else {
                            const char* st_txt = (out_code == 200) ? "OK"
                                               : (out_code == 400) ? "Bad Request"
                                               : (out_code == 403) ? "Forbidden"
                                               : (out_code == 404) ? "Not Found"
                                               : (out_code == 503) ? "Service Unavailable"
                                               : "Internal Server Error";
                            send_http_json(cfd, out_code, st_txt, out_body, method == "HEAD");
                        }
                    }
                }
                if (!handled) {
                    send_http_json(cfd, 404, "Not Found", "{\"error\":\"not found\"}");
                }
            }
        }).detach();
    }
    // Graceful drain on SIGTERM/SIGINT: wait up to 25s for in-flight inference requests to finish
    // cleanly so rolling restarts never truncate active downstream agent turns mid-stream!
    if (active_conns->load() > 0) {
        std::printf("[HuaTeng OpenAI Server] Draining %d active connection(s) before exit...\n",
                    active_conns->load());
        std::fflush(stdout);
        for (int waited_ms = 0; waited_ms < 25000 && active_conns->load() > 0; waited_ms += 100) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        std::printf("[HuaTeng OpenAI Server] Drain complete (remaining=%d).\n", active_conns->load());
        std::fflush(stdout);
    }
    return Status::OK();
}

} // namespace huateng
