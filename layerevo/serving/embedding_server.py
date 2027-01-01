import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--port', type=int, default=28196)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--report-device', default=None)
    parser.add_argument('--batch-size', type=int, default=0)
    args = parser.parse_args()
    report_device = args.report_device or args.device
    batch_size = args.batch_size if args.batch_size > 0 else (2 if args.device == 'cpu' else 4)
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side='left', local_files_only=True)
    dtype = torch.float32 if args.device == 'cpu' else torch.bfloat16
    model = AutoModel.from_pretrained(args.model, dtype=dtype,
        local_files_only=True, attn_implementation='sdpa').to(args.device).eval()
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, data):
            payload = json.dumps(data).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == '/health':
                self.send(200, {'model': 'Qwen3-Embedding-0.6B', 'device': report_device,
                                'dimensions': model.config.hidden_size})
            else:
                self.send(404, {'error': 'unknown path'})

        def do_POST(self):
            if self.path != '/v1/embeddings':
                self.send(404, {'error': 'unknown path'})
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 2_000_000:
                    raise ValueError('Invalid request size')
                data = json.loads(self.rfile.read(length))
                texts = data['input']
                if isinstance(texts, str):
                    texts = [texts]
                if not isinstance(texts, list) or not 1 <= len(texts) <= 32 or any(not isinstance(t, str) for t in texts):
                    raise ValueError('input must contain 1 to 32 strings')
                if data.get('model', 'qwen3-embedding-0.6b') != 'qwen3-embedding-0.6b':
                    raise ValueError('Unsupported embedding model')
                vectors = []
                with lock, torch.inference_mode():
                    for start in range(0, len(texts), batch_size):
                        batch = tokenizer(texts[start:start+batch_size], padding=True, truncation=True,
                            max_length=4096, return_tensors='pt').to(args.device)
                        hidden = model(**batch).last_hidden_state[:, -1]
                        vectors.extend(torch.nn.functional.normalize(hidden.float(), p=2, dim=1).cpu().tolist())
                self.send(200, {'object': 'list', 'model': 'qwen3-embedding-0.6b',
                    'data': [{'index': i, 'embedding': vector} for i, vector in enumerate(vectors)]})
            except ValueError as error:
                self.send(400, {'error': str(error)})
            except Exception as error:
                self.send(503, {'error': type(error).__name__})

    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
