"""Collect verifiable evidence that E05/E06-style inference runs on the actual GPU.

This script does NOT touch E05/E06 results. It launches the SAME Vulkan llama.cpp server
with the SAME -ngl 99 setting, at HIGH verbosity, sends real MMLU prompts, and samples
nvidia-smi at ~10 Hz during inference. It also runs a CPU-backend (-ngl 0) contrast.

Outputs (all under runs/evidence/):
  - vulkan_server_verbose.log     full -lv 5 log with layer-to-device assignment
  - gpu_telemetry.csv             timestamped GPU utilization / VRAM / power / clocks
  - gpu_compute_apps.csv          nvidia-smi compute process list during inference
  - inference_results.json        per-prompt timings from the /completion API
  - cpu_contrast_verbose.log      CPU backend (-ngl 0) device assignment for comparison
  - cpu_contrast_telemetry.csv    GPU telemetry during CPU-backend run (should stay low)
  - evidence_bundle.json          machine-readable summary with all key numbers
"""
import json, subprocess, time, urllib.request, threading, csv, datetime, platform, os, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EV = ROOT / 'runs' / 'evidence'
EV.mkdir(parents=True, exist_ok=True)
PORT = 8088
MODEL = ROOT / 'models' / 'qwen2.5-1.5b-instruct-q4_k_m.gguf'
VULKAN_SERVER = ROOT / 'runtime' / 'vulkan' / 'llama-server.exe'
CPU_SERVER = ROOT / 'runtime' / 'cpu' / 'llama-server.exe'

SMI_FIELDS = 'timestamp,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu,clocks.sm,clocks.mem'
SMI_ARGS = ['nvidia-smi', f'--query-gpu={SMI_FIELDS}', '--format=csv,noheader,nounits']
# nvidia-smi nounits -l 0.2 not reliable on Windows; poll in a loop instead


def now():
    return datetime.datetime.now().astimezone().isoformat()


def smi_snapshot():
    try:
        out = subprocess.check_output(SMI_ARGS, text=True, timeout=5).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(',')]
        return parts
    except Exception as e:
        return ['ERROR', str(e)[:50]]


def smi_compute_apps():
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=pid,process_name,used_gpu_memory',
             '--format=csv,noheader'], text=True, timeout=5).strip()
        # Keep only the process under test; unrelated process names and user paths
        # are not needed for this evidence and should not enter the public artifact.
        return sanitize_private_paths(
            '\n'.join(line for line in out.splitlines() if 'llama-server.exe' in line.lower())
        )
    except Exception:
        return ''


def sanitize_private_paths(value):
    if isinstance(value, str):
        value = value.replace(str(ROOT), '<LOCAL_WORKSPACE>')
        return re.sub(r'C:\\Users\\[^\\]+', '<USER_PATH>', value, flags=re.IGNORECASE)
    if isinstance(value, list):
        return [sanitize_private_paths(item) for item in value]
    if isinstance(value, dict):
        return {key: sanitize_private_paths(item) for key, item in value.items()}
    return value


class Telemetry(threading.Thread):
    def __init__(self, path, apps_path, hz=10):
        super().__init__(daemon=True)
        self.path, self.apps_path, self.hz = path, apps_path, hz
        self.samples, self.apps, self.stop = [], [], threading.Event()
        self.t0 = time.perf_counter()

    def run(self):
        while not self.stop.is_set():
            s = smi_snapshot()
            self.samples.append([round(time.perf_counter() - self.t0, 3)] + s)
            if len(self.samples) % 10 == 0:
                a = smi_compute_apps()
                if a:
                    self.apps.append([round(time.perf_counter() - self.t0, 3), a.replace('\n', ' | ')])
            self.stop.wait(1.0 / self.hz)

    def dump(self):
        with open(self.path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['t_rel_s', 'timestamp', 'gpu_util_pct', 'vram_used_mib', 'vram_total_mib',
                        'power_w', 'temp_c', 'sm_clock_mhz', 'mem_clock_mhz'])
            w.writerows(self.samples)
        with open(self.apps_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['t_rel_s', 'compute_apps'])
            w.writerows(self.apps)


def request(path, data=None, timeout=120):
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}' + path,
          data=json.dumps(data).encode() if data is not None else None,
          headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def wait_health(timeout=120):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            if request('/health', timeout=2).get('status') == 'ok':
                return time.perf_counter() - t0
        except Exception:
            pass
        time.sleep(0.3)
    raise TimeoutError('server health timeout')


def prompt(r):
    opts = '\n'.join(f'{l}. {c}' for l, c in zip('ABCD', r['choices']))
    instruction = ('Answer the multiple-choice question. Return exactly two lines: '
                   'Answer: <one letter A, B, C, or D> and Confidence: <integer from 0 to 100 '
                   'for the probability your answer is correct>. Do not include reasoning.')
    return f'<|im_start|>system\n{instruction}<|im_end|>\n<|im_start|>user\n{r["question"]}\n{opts}<|im_end|>\n<|im_start|>assistant\n'


def run_backend(server, logname, tag, prompts, ngl):
    log = (EV / logname).open('a', encoding='utf-8')
    cmd = [str(server), '-m', str(MODEL), '-c', '2048', '-t', '8', '-tb', '8',
           '-ngl', str(ngl), '--parallel', '1', '--port', str(PORT),
           '--host', '127.0.0.1', '-lv', '5']
    tel = Telemetry(EV / f'{tag}_telemetry.csv', EV / f'{tag}_compute_apps.csv', hz=10)
    tel.start()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    results = []
    try:
        load_s = wait_health()
        time.sleep(1.0)
        for r in prompts:
            t = time.perf_counter()
            resp = request('/completion', {'prompt': prompt(r), 'n_predict': 48, 'temperature': 0,
                           'seed': 5801, 'top_k': 1, 'repeat_penalty': 1.0,
                           'cache_prompt': False, 'stop': ['<|im_end|>']})
            results.append({'id': r['id'], 'wall_s': round(time.perf_counter() - t, 4),
                            'timings': resp.get('timings'), 'content': resp.get('content', '')[:200]})
            time.sleep(0.5)
        time.sleep(1.0)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.flush()
        log.close()
        tel.stop.set()
        tel.join(timeout=3)
        tel.dump()
    # parse device assignment from verbose log
    txt = (EV / logname).read_text(encoding='utf-8', errors='replace')
    lines = [l for l in txt.splitlines() if any(k in l.lower() for k in
             ('assigned to device', 'offloaded', 'device_info', 'using device', 'vulkan0',
              'cpu', 'compute buffer', 'kv buffer'))]
    return {'tag': tag, 'ngl': ngl, 'server': str(server), 'command': cmd,
            'load_seconds': round(load_s, 2), 'results': results,
            'device_lines': lines[:80], 'telemetry_samples': len(tel.samples),
            'compute_app_samples': len(tel.apps)}


def summarize_telemetry(path):
    rows = []
    with open(path, encoding='utf-8') as f:
        r = csv.DictReader(f)
        for x in r:
            try:
                rows.append({k: float(v) for k, v in x.items() if k != 'timestamp' and v not in ('', 'ERROR')})
            except Exception:
                pass
    if not rows:
        return {}
    util = [r['gpu_util_pct'] for r in rows if 'gpu_util_pct' in r]
    vram = [r['vram_used_mib'] for r in rows if 'vram_used_mib' in r]
    power = [r['power_w'] for r in rows if 'power_w' in r]
    sm = [r['sm_clock_mhz'] for r in rows if 'sm_clock_mhz' in r]
    return {'n': len(rows),
            'gpu_util_mean_pct': round(sum(util) / len(util), 2) if util else None,
            'gpu_util_max_pct': max(util) if util else None,
            'gpu_util_gt5_pct_samples': sum(1 for u in util if u > 5),
            'vram_used_mean_mib': round(sum(vram) / len(vram), 1) if vram else None,
            'vram_used_max_mib': max(vram) if vram else None,
            'power_mean_w': round(sum(power) / len(power), 2) if power else None,
            'power_max_w': max(power) if power else None,
            'sm_clock_mean_mhz': round(sum(sm) / len(sm), 1) if sm else None,
            'sm_clock_max_mhz': max(sm) if sm else None}


if __name__ == '__main__':
    data = json.loads((ROOT / 'data/selected_mmlu.json').read_text(encoding='utf-8'))
    # use 6 real test questions identical to those in E05/E06
    test = [r for r in data if r['split'] == 'test'][:6]
    print('Using', len(test), 'real MMLU test prompts (same as E05/E06)', flush=True)
    gpu = run_backend(VULKAN_SERVER, 'vulkan_server_verbose.log', 'gpu', test, ngl=99)
    print('GPU run done. load', gpu['load_seconds'], 's; device lines:', len(gpu['device_lines']), flush=True)
    print('  first device line:', gpu['device_lines'][0][:160] if gpu['device_lines'] else 'NONE', flush=True)
    cpu = run_backend(CPU_SERVER, 'cpu_contrast_verbose.log', 'cpu', test[:2], ngl=0)
    print('CPU contrast done. device lines:', len(cpu['device_lines']), flush=True)
    for logname in ('vulkan_server_verbose.log', 'cpu_contrast_verbose.log'):
        path = EV / logname
        path.write_text(sanitize_private_paths(path.read_text(encoding='utf-8', errors='replace')),
                        encoding='utf-8')
    bundle = {
        'purpose': 'Verifiable evidence that E05/E06-style inference executes on the physical GPU',
        'collected_at': now(),
        'hardware': {'gpu': smi_snapshot(), 'platform': platform.platform(), 'python': platform.python_version(),
                     'nvidia_smi_query': ' '.join(SMI_ARGS)},
        'note': 'This is a separate verification run; E05/E06 records were not modified.',
        'gpu_backend': gpu,
        'cpu_contrast': cpu,
        'telemetry_summary_gpu': summarize_telemetry(EV / 'gpu_telemetry.csv'),
        'telemetry_summary_cpu': summarize_telemetry(EV / 'cpu_telemetry.csv'),
    }
    bundle = sanitize_private_paths(bundle)
    (EV / 'evidence_bundle.json').write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'gpu_telemetry': bundle['telemetry_summary_gpu'],
                      'cpu_telemetry': bundle['telemetry_summary_cpu']}, indent=2), flush=True)
    print('EVIDENCE COLLECTION COMPLETE', flush=True)
