from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import urllib.request


def main():
    root = Path('/home/tsinghua/LayerEvo')
    setup = root/'runs/case_memory_setup_20261126'
    metadata = json.loads((setup/'model_file_manifest.json').read_text())
    target = root/'.models/Qwen3-Embedding-0.6B/model.safetensors'
    expected = metadata['Sha256']
    def digest(path):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
    if target.exists() and digest(target) == expected:
        return
    parts = setup/'download_parts'; parts.mkdir(exist_ok=True)
    size, chunk = metadata['Size'], 8*1024*1024
    url = f'https://modelscope.cn/models/Qwen/Qwen3-Embedding-0.6B/resolve/{metadata["Revision"]}/model.safetensors'
    def one(start):
        end = min(size, start+chunk)-1
        path = parts/str(start)
        if path.exists() and path.stat().st_size == end-start+1:
            return path
        for attempt in range(5):
            try:
                request = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}'})
                with urllib.request.urlopen(request, timeout=120) as response:
                    if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{size}':
                        raise ValueError('Server returned an unexpected byte range')
                    data = response.read()
                if len(data) != end-start+1:
                    raise ValueError('Incomplete range')
                temporary = path.with_suffix('.tmp'); temporary.write_bytes(data); temporary.replace(path)
                return path
            except Exception:
                if attempt == 4: raise
                time.sleep(2)
    with ThreadPoolExecutor(max_workers=8) as pool:
        paths = list(pool.map(one, range(0, size, chunk)))
    temporary = target.with_suffix('.assembled')
    with temporary.open('wb') as output:
        for path in paths:
            output.write(path.read_bytes())
    if digest(temporary) != expected:
        raise ValueError('Downloaded weights failed ModelScope SHA256 verification')
    temporary.replace(target)
    for path in paths: path.unlink()
    incomplete = target.with_suffix('.safetensors.incomplete')
    if incomplete.exists(): incomplete.unlink()
    print('ModelScope download verified:', expected, flush=True)


if __name__ == '__main__':
    main()
