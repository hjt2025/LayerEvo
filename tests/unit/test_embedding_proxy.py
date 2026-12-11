from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import urllib.error
import urllib.request

import pytest

from recipe.agent_benchmarks.embedding_proxy import EmbeddingPool, make_handler


@contextmanager
def replica(name, calls):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            payload = json.dumps({'model': 'Qwen3-Embedding-0.6B', 'device': 'cpu',
                                  'dimensions': 1024}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            calls.append((name, data['input']))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({'replica': name, 'data': [
                {'index': 0, 'embedding': [1.0] * 1024}]}).encode())

    with server(Handler) as endpoint:
        yield endpoint


@contextmanager
def server(handler):
    httpd = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{httpd.server_port}'
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()


def test_pool_distributes_requests_and_reports_cpu_replicas():
    calls = []
    with replica('local', calls) as local, replica('lab', calls) as lab:
        pool = EmbeddingPool([local, lab])
        payload = json.dumps({'input': ['text']}).encode()
        assert [json.loads(pool.embed(payload))['replica'] for _ in range(4)] == [
            'local', 'lab', 'local', 'lab']
        health = pool.health()
        assert health['healthy']
        assert all(row['healthy'] for row in health['replicas'])
        assert len(calls) == 4


def test_pool_fails_over_when_first_replica_is_unreachable():
    calls = []
    with replica('lab', calls) as lab:
        pool = EmbeddingPool(['http://127.0.0.1:0', lab])
        assert json.loads(pool.embed(b'{"input":["text"]}', timeout=3))['replica'] == 'lab'
        assert pool.health()['healthy']
        assert not pool.health()['replicas'][0]['healthy']


def test_proxy_preserves_response_and_rejects_bad_input():
    calls = []
    with replica('local', calls) as local:
        with server(make_handler(EmbeddingPool([local]))) as proxy:
            request = urllib.request.Request(proxy + '/v1/embeddings',
                                             data=b'{"input":["text"]}')
            with urllib.request.urlopen(request, timeout=3) as response:
                assert len(json.load(response)['data'][0]['embedding']) == 1024
            request = urllib.request.Request(proxy + '/v1/embeddings', data=b'{"input":[]}')
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(request, timeout=3)
            assert error.value.code == 400
            assert len(calls) == 1
