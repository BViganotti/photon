# Security model

Photon Studio is a local developer tool. Its security model is intentionally
small and must remain so.

## What is exposed

- An HTTP/1.1 server bound to `127.0.0.1` only.
- A `Host` header check that accepts `127.0.0.1`, `localhost` and `[::1]`
  (optionally with the port), mitigating DNS rebinding.
- No TLS, authentication, cookies, sessions or remote storage.
- No CORS headers; the UI is same-origin only.
- No external network requests from the browser application.

## Input limits

| Input | Limit |
|---|---:|
| HTTP headers | 64 KiB |
| HTTP body | 2 MiB |
| JSON nesting | 64 |
| Shader source | 256 KiB per stage |
| Parser nesting | 64 |
| Checked AST nodes | 200,000 |
| Executor steps | 65,536 per invocation |
| Call depth | 32 |
| Texture dimensions | 4096 |
| Framebuffer | 4096 per axis, 16M pixels |
| Lab render | 480×480, 230,400 pixels |
| Game steps per request | 60 |

All malformed inputs return typed errors. The 1,000-shader and 1,000-scene fuzz
campaigns and the malformed-bytecode/image tests are part of the test suite.

## Do not expose the port

There is no authentication. Binding to a public interface, port forwarding or
putting the Studio behind a reverse proxy without authentication is unsupported.
The server's loopback bind is a security boundary, not a suggestion.

## Reporting

If you find a panic, unbounded allocation, path traversal, request smuggling or a
way to make the Studio issue a non-loopback request, open a private security
advisory on the repository or contact the maintainer. Do not include exploit
payloads against systems you do not own.

## Out of scope

- Browser vulnerabilities, operating-system networking, or a compromised local
  user account.
- Denial of service from a process that can already connect to loopback.
- Running untrusted shader authors on a shared machine; the Studio is
  single-user.
