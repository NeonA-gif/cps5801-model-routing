"""Local GPU reproduction (Vulkan backend, GTX 1660 Ti).
Mirrors run_inference.py exactly (same prompts, decoding, seed, 120 items) except:
  - uses the Vulkan llama.cpp server with full GPU offload (-ngl 99)
  - writes to NEW run IDs E05_0.5b.jsonl / E06_1.5b.jsonl (never E01/E02)
Records hardware details for honest labeling. NOT A5000 results.
"""
import json, subprocess, time, urllib.request, hashlib, datetime, re, argparse, platform
from pathlib import Path
ROOT = Path(__file__).resolve().parent
PORT = 8087
RUN_IDS = {'0.5': 'E05', '1.5': 'E06'}


def now():
    return datetime.datetime.now().astimezone().isoformat()


def request(path, data=None, timeout=180):
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}' + path,
          data=json.dumps(data).encode() if data is not None else None,
          headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def prompt(r):
    opts = '\n'.join(f'{l}. {c}' for l, c in zip('ABCD', r['choices']))
    instruction = ('Answer the multiple-choice question. Return exactly two lines: '
                   'Answer: <one letter A, B, C, or D> and Confidence: <integer from 0 to 100 '
                   'for the probability your answer is correct>. Do not include reasoning.')
    return f'<|im_start|>system\n{instruction}<|im_end|>\n<|im_start|>user\n{r["question"]}\n{opts}<|im_end|>\n<|im_start|>assistant\n'


def generate(p):
    return request('/completion', {'prompt': p, 'n_predict': 48, 'temperature': 0,
                   'seed': 5801, 'top_k': 1, 'repeat_penalty': 1.0, 'cache_prompt': False,
                   'stop': ['<|im_end|>']})


def event(record):
    with (ROOT / 'runs/gpu_events.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps({'time': now(), **record}, ensure_ascii=False) + '\n')


def gpu_info():
    try:
        out = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,driver_version',
              '--format=csv,noheader'], text=True).strip()
    except Exception as e:
        out = f'unavailable: {e}'
    return {'gpu': out, 'os': platform.platform(), 'python': platform.python_version(),
            'backend': 'llama.cpp b12101 Vulkan', 'ngl': 99, 'precision': 'Q4_K_M (4-bit)'}


def main(size):
    rid = RUN_IDS[size]
    data = json.loads((ROOT / 'data/selected_mmlu.json').read_text(encoding='utf-8'))
    out = ROOT / 'runs' / f'{rid}_{size}b.jsonl'
    done = {json.loads(l)['id'] for l in out.read_text(encoding='utf-8').splitlines()} if out.exists() else set()
    if len(done) == len(data):
        print('Already complete', size)
        return
    model = ROOT / 'models' / f'qwen2.5-{size}b-instruct-q4_k_m.gguf'
    server = ROOT / 'runtime/vulkan/llama-server.exe'
    cmd = [str(server), '-m', str(model), '-c', '2048', '-t', '8', '-tb', '8', '-ngl', '99',
           '--parallel', '1', '--port', str(PORT), '--host', '127.0.0.1']
    start = time.perf_counter()
    log = (ROOT / 'runs' / f'server_{rid}_{size}b.log').open('a', encoding='utf-8')
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        while True:
            if proc.poll() is not None:
                raise RuntimeError('Server exited ' + str(proc.returncode))
            try:
                if request('/health', timeout=2).get('status') == 'ok':
                    break
            except Exception:
                pass
            if time.perf_counter() - start > 180:
                raise TimeoutError('model load exceeded 180s')
            time.sleep(.5)
        load_s = time.perf_counter() - start
        event({'event': 'model_loaded', 'run_id': rid, 'model': size,
               'seconds': round(load_s, 2), 'command': cmd, 'hardware': gpu_info()})
        for _ in range(3):
            generate(prompt({'question': 'What is 2 plus 2?', 'choices': ['1', '2', '3', '4']}))
        for i, r in enumerate(data):
            if r['id'] in done:
                continue
            p = prompt(r)
            t = time.perf_counter()
            try:
                response = generate(p)
            except Exception as e:
                event({'event': 'inference_failure', 'run_id': rid, 'model': size,
                       'id': r['id'], 'error': repr(e)})
                raise
            elapsed = time.perf_counter() - t
            text = response['content']
            a = re.search(r'Answer\s*:\s*([ABCD])\b', text, re.I)
            c = re.search(r'Confidence\s*:\s*(\d+(?:\.\d+)?)', text, re.I)
            conf = float(c[1]) / 100 if c and 0 <= float(c[1]) <= 100 else None
            result = {**r, 'run_id': rid, 'model': size, 'date': now(),
                      'prompt_sha256': hashlib.sha256(p.encode()).hexdigest(),
                      'raw_output': text, 'answer': a[1].upper() if a else None,
                      'confidence': conf, 'correct': bool(a and a[1].upper() == r['gold']),
                      'elapsed_s': elapsed, 'tokens_evaluated': response.get('tokens_evaluated'),
                      'tokens_predicted': response.get('tokens_predicted'),
                      'timings': response.get('timings'), 'truncated': response.get('truncated'),
                      'stopped_limit': response.get('stopped_limit')}
            with out.open('a', encoding='utf-8') as f:
                f.write(json.dumps(result, ensure_ascii=False) + '\n')
                f.flush()
            if (i + 1) % 10 == 0:
                print(size, i + 1, '/', len(data), 'last', text.replace('\n', ' '),
                      'seconds', round(elapsed, 2), flush=True)
        event({'event': 'inference_complete', 'run_id': rid, 'model': size, 'count': len(data)})
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', choices=['0.5', '1.5', 'both'], default='both')
    args = ap.parse_args()
    for s in (['0.5', '1.5'] if args.size == 'both' else [args.size]):
        main(s)
