import json, os, sys, time, threading, subprocess
from concurrent.futures import ThreadPoolExecutor
# usage: python3 -I dl_zenodo_v1.py <connections> <record_id> <file1,file2,...|all>   (run inside the folder that holds resp.txt)
W  = int(sys.argv[1]) if len(sys.argv) > 1 else 8       # connections
REC = sys.argv[2] if len(sys.argv) > 2 else '7258035'
WANT = sys.argv[3] if len(sys.argv) > 3 else 'all'
CH = 4 * 1024 * 1024
BASE = 'https://zenodo.org/records/%s/files/' % REC
d = json.load(open('resp.txt'))
sizes = {f['key']: f['size'] for f in d['files']}
keys = [k for k in sizes if WANT == 'all' or k in WANT.split(',')]
assert keys, 'no matching files'
lock = threading.Lock(); got = [0]; errs = [0]

def done_of(k):
    p = k + '.chunks'
    return set(int(x) for x in open(p).read().split()) if os.path.exists(p) else set()

def fetch(k, i, fd):
    size = sizes[k]; s = i * CH; e = min(size, s + CH) - 1
    for a in range(30):
        wait = min(60, 2 ** min(a, 6))
        try:
            r = subprocess.run(['curl', '-sSLf', '--max-time', '900', '-r', f'{s}-{e}',
                                BASE + k + '?download=1'], capture_output=True)
            if r.returncode != 0:
                raise RuntimeError('curl rc=%d %s' % (r.returncode, r.stderr.decode()[:100].strip()))
            if len(r.stdout) != e - s + 1:
                raise RuntimeError('size %d != %d' % (len(r.stdout), e - s + 1))
            os.pwrite(fd, r.stdout, s)
            with lock:
                open(k + '.chunks', 'a').write(f'{i}\n'); got[0] += e - s + 1
            return
        except Exception as ex:
            with lock:
                errs[0] += 1
                if errs[0] <= 25:
                    print('ERR', k[:12], i, str(ex)[:140], 'wait', wait, flush=True)
            time.sleep(wait)
    print('FAILED', k, i, flush=True)

def prog():
    t0 = time.time()
    while True:
        time.sleep(30)
        print(f'{got[0]/1e9:.2f} GB this run, {got[0]/1e6/(time.time()-t0):.2f} MB/s', flush=True)
threading.Thread(target=prog, daemon=True).start()

fds = {}; tasks = []
for k in keys:
    fd = os.open(k, os.O_RDWR | os.O_CREAT)
    if os.fstat(fd).st_size != sizes[k]: os.ftruncate(fd, sizes[k])
    fds[k] = fd
    n = -(-sizes[k] // CH); dn = done_of(k)
    tasks += [(k, i) for i in range(n) if i not in dn]
print(len(keys), 'files,', len(tasks), 'chunks to fetch', flush=True)
with ThreadPoolExecutor(W) as ex:
    for k, i in tasks: ex.submit(fetch, k, i, fds[k])
print('DONE', flush=True)
