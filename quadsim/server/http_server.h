#ifndef QUADSIM_SERVER_HTTP_SERVER_H
#define QUADSIM_SERVER_HTTP_SERVER_H

// ─────────────────────────────────────────────────────────────────────────────
// quadsim/server/http_server.h   —   GIVEN. A tiny dependency-free HTTP server.
//
// Just enough HTTP, on raw POSIX sockets, to (a) serve the static web files and
// (b) push a live telemetry stream to the browser via Server-Sent Events (SSE).
//
// Why SSE instead of WebSockets? SSE is plain HTTP: open a response with
// Content-Type: text/event-stream and keep writing "data: <json>\n\n" lines. The
// browser's built-in EventSource consumes them. No handshake, no frame masking,
// no library — perfect for a one-way server→browser telemetry feed.
//
// One std::thread per connection keeps the long-lived stream from blocking the
// static-file requests the browser makes in parallel. Standard library only.
// ─────────────────────────────────────────────────────────────────────────────

#include <string>
#include <functional>
#include <thread>
#include <cstring>
#include <csignal>
#include <unistd.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <fstream>
#include <sstream>

namespace quadsim::server {

    struct Request { std::string method, path; };
    struct Connection { int fd; };

    inline std::string content_type_for(const std::string& path) {
        auto ends = [&](const char* s){ size_t n = std::strlen(s);
            return path.size() >= n && path.compare(path.size()-n, n, s) == 0; };
        if (ends(".html")) return "text/html; charset=utf-8";
        if (ends(".js"))   return "text/javascript; charset=utf-8";
        if (ends(".css"))  return "text/css; charset=utf-8";
        if (ends(".json")) return "application/json";
        return "application/octet-stream";
    }

    inline void send_raw(Connection& c, const std::string& s) {
        ::send(c.fd, s.data(), s.size(), MSG_NOSIGNAL);
    }

    inline void send_text(Connection& c, int status, const std::string& ctype, const std::string& body) {
        std::ostringstream h;
        h << "HTTP/1.1 " << status << " OK\r\n"
          << "Content-Type: " << ctype << "\r\n"
          << "Content-Length: " << body.size() << "\r\n"
          << "Cache-Control: no-cache\r\n"
          << "Connection: close\r\n\r\n";
        send_raw(c, h.str());
        send_raw(c, body);
    }

    // Serve a file from disk; returns false (and sends 404) if missing.
    inline bool send_file(Connection& c, const std::string& fs_path) {
        std::ifstream f(fs_path, std::ios::binary);
        if (!f) { send_text(c, 404, "text/plain", "Not found: " + fs_path); return false; }
        std::stringstream ss; ss << f.rdbuf();
        send_text(c, 200, content_type_for(fs_path), ss.str());
        return true;
    }

    // Begin an SSE stream (call once, then push_event repeatedly).
    inline void begin_sse(Connection& c) {
        std::string h =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: keep-alive\r\n"
            "Access-Control-Allow-Origin: *\r\n\r\n";
        send_raw(c, h);
        int one = 1; setsockopt(c.fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    }

    // Push one SSE event. Returns false if the client has disconnected.
    inline bool push_event(Connection& c, const std::string& json) {
        std::string msg = "data: " + json + "\n\n";
        ssize_t n = ::send(c.fd, msg.data(), msg.size(), MSG_NOSIGNAL);
        return n == (ssize_t)msg.size();
    }

    // Blocking accept loop. `handler(req, conn)` runs on its own thread per client.
    inline int run(int port, const std::function<void(const Request&, Connection&)>& handler) {
        std::signal(SIGPIPE, SIG_IGN);
        int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return -1;
        int yes = 1; setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
        sockaddr_in addr{}; addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = INADDR_ANY; addr.sin_port = htons(port);
        if (::bind(fd, (sockaddr*)&addr, sizeof(addr)) < 0) return -2;
        if (::listen(fd, 16) < 0) return -3;

        for (;;) {
            int cfd = ::accept(fd, nullptr, nullptr);
            if (cfd < 0) continue;
            std::thread([cfd, &handler]() {
                Connection c{cfd};
                char buf[4096];
                ssize_t n = ::recv(cfd, buf, sizeof(buf) - 1, 0);
                if (n > 0) {
                    buf[n] = 0;
                    Request req;
                    std::istringstream rs(buf);
                    std::string target;
                    rs >> req.method >> target;            // "GET /path?x HTTP/1.1"
                    auto qpos = target.find('?');
                    req.path = qpos == std::string::npos ? target : target.substr(0, qpos);
                    handler(req, c);
                }
                ::close(cfd);
            }).detach();
        }
    }
}

#endif
