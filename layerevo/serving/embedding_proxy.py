import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import itertools
import json
import threading
import time
import urllib.request


class EmbeddingPool:
    def __init__(self, endpoints):
        self.endpoints = [endpoint.rstrip('/') for endpoint in endpoints]
        if not self.endpoints:
            raise ValueError('At least one embedding endpoint is required')
        self._counter = itertools.count()
        self._inflight = {endpoint: 0 for endpoint in self.endpoints}
        self._lock = threading.Lock()
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def health(self):
        def probe(endpoint):
            try:
                with self._opener.open(endpoint + '/health', timeout=3) as response:
                    data = json.load(response)
                dev = str(data.get('device') or '')
                if (data.get('model') != 'Qwen3-Embedding-0.6B'
                        or (dev != 'cpu' and not dev.startswith('cuda')) or data.get('dimensions') != 1024):
                    raise ValueError('Incompatible embedding replica')
                return {'endpoint': endpoint, 'healthy': True, 'device': dev}
            except Exception as exc:
                return {'endpoint': endpoint, 'healthy': False, 'error': type(exc).__name__}

        with ThreadPoolExecutor(max_workers=len(self.endpoints)) as executor:
            replicas = list(executor.map(probe, self.endpoints))
        devices = sorted({row['device'] for row in replicas if row.get('healthy') and row.get('device')})
        summary_dev = devices[0] if len(devices) == 1 else ('cuda' if any(d.startswith('cuda') for d in devices) else 'cpu')
        return {'model': 'Qwen3-Embedding-0.6B', 'device': summary_dev, 'dimensions': 1024,
                'replicas': replicas, 'healthy': any(row['healthy'] for row in replicas)}

    def embed(self, payload, timeout=300):
        with self._lock:
            start = next(self._counter) % len(self.endpoints)
            rotated = self.endpoints[start:] + self.endpoints[:start]
            order = sorted(rotated, key=lambda ep: self._inflight[ep])
        errors = []
        deadline = time.monotonic() + timeout
        for endpoint in order:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            with self._lock:
                self._inflight[endpoint] += 1
            try:
                request = urllib.request.Request(endpoint + '/v1/embeddings', data=payload,
                                                 headers={'Content-Type': 'application/json'})
                with self._opener.open(request, timeout=remaining) as response:
                    return response.read()
            except (OSError, ValueError) as exc:
                errors.append(type(exc).__name__)
            finally:
                with self._lock:
                    self._inflight[endpoint] -= 1
        raise RuntimeError(f'No embedding replica available: {errors}')


def make_handler(pool):
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, payload):
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path != '/health':
                self.send(404, b'{"error":"unknown path"}')
                return
            health = pool.health()
            self.send(200 if health['healthy'] else 503, json.dumps(health).encode())

        def do_POST(self):
            if self.path != '/v1/embeddings':
                self.send(404, b'{"error":"unknown path"}')
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 2_000_000:
                    raise ValueError('Invalid request size')
                payload = self.rfile.read(length)
                data = json.loads(payload)
                texts = data.get('input')
                if isinstance(texts, str):
                    texts = [texts]
                if (not isinstance(texts, list) or not 1 <= len(texts) <= 32
                        or any(not isinstance(text, str) for text in texts)
                        or data.get('model', 'qwen3-embedding-0.6b') != 'qwen3-embedding-0.6b'):
                    raise ValueError('Invalid embedding request')
            except (ValueError, AttributeError):
                self.send(400, b'{"error":"invalid request"}')
                return
            try:
                self.send(200, pool.embed(payload))
            except RuntimeError:
                self.send(503, b'{"error":"embedding replicas unavailable"}')

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--endpoints', nargs='+', required=True)
    parser.add_argument('--ports', nargs='+', type=int, default=[28196, 28197])
    args = parser.parse_args()
    pool = EmbeddingPool(args.endpoints)
    servers = [ThreadingHTTPServer(('127.0.0.1', port), make_handler(pool)) for port in args.ports]
    for server in servers[:-1]:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    servers[-1].serve_forever()


if __name__ == '__main__':
    main()
