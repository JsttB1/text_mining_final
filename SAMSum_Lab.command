#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
host=labcomputer2
socket=${1:-"$(mktemp -d /private/tmp/samsum-ssh.XXXXXX)/lab"}
gateway=s4784863@ssh.liacs.nl
gate="${socket%/*}/gateway"
if ! ssh -S "$socket" -O check "$host" 2>/dev/null; then
    echo "SAMSum • LIACS labcomputer2"
    echo "1/2   LIACS geçiş sunucusu"
    if ! ssh -S "$gate" -O check "$gateway" 2>/dev/null; then
        ssh -fMN -S "$gate" -o ServerAliveInterval=30 -o ControlPersist=30m "$gateway"
    fi
    echo "2/2   Lab bilgisayarı"
    ssh -fMN -S "$socket" -o ControlPersist=60m -o "ProxyCommand=ssh -S $gate -o BatchMode=yes -W %h:%p $gateway" "$host"
fi
remote() { ssh -S "$socket" -o BatchMode=yes -o ProxyCommand=false "$host" "$@"; }
finish() { ssh -S "$socket" -O exit "$host" 2>/dev/null || true; }
echo "SSH bağlantısı $socket"
remote 'hostname; python3 --version; nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv'
run=$(remote 'umask 077; mktemp -d /tmp/samsum-lab.XXXXXXXX')
[[ "$run" =~ ^/[a-zA-Z0-9_./-]+/samsum-lab\.[a-zA-Z0-9]+$ ]]
echo "Lab klasörü $run"
mkdir -p lab_runs
dest=lab_runs/${run##*/}
mkdir "$dest"
printf '%s\n' "$host $run" > "$dest/location.txt"
COPYFILE_DISABLE=1 tar --no-xattrs -cf - 01_samsum_lab.ipynb reader_1.csv reader_2.csv requirements.txt | remote "cd '$run' && tar -xf -"
# Include only verified, public SAMSum and BERT Mini inputs if already available.
cache="$HOME/Desktop/Text_mining_final"
raw=data/raw/6b929ff10edec703164e3ddb2e94aae058c9ab5f
if [[ -f "$cache/$raw/train.csv" && -f "$cache/models/bert-mini/pytorch_model.bin" ]]; then
    (cd "$cache" && COPYFILE_DISABLE=1 tar --no-xattrs -cf - "$raw"/{train,validation,test}.csv models/bert-mini/{config.json,vocab.txt,pytorch_model.bin}) | remote "cd '$run' && tar -xf - && mv '$raw' data/samsum && mv models/bert-mini models/bert_mini"
fi
remote "cd '$run' && cat > execute.py" <<'PY'
import os, time, sys, json, html
import nbformat, torch
from nbclient import NotebookClient
from pathlib import Path
assert torch.cuda.is_available(), "CUDA unavailable"
os.environ.update(TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                  MPLBACKEND='module://matplotlib_inline.backend_inline')
nb=nbformat.read('01_samsum_lab.ipynb',4)
nbformat.validate(nb)
ks=Path('kernels/python3')
ks.mkdir(parents=True, exist_ok=True)
(ks/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Python 3',language='python')))
os.environ['JUPYTER_PATH']=str(Path.cwd())
client=NotebookClient(nb,timeout=None,kernel_name='python3',allow_errors=False)
def save():
    nbformat.write(nb,'progress.ipynb')
    os.replace('progress.ipynb','outputs.ipynb')
    out=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SAMSum · Lab outputs</title>
<style>body{font:16px/1.6 system-ui;color:#162e42;max-width:1080px;margin:3rem auto;padding:0 4%}h1,h2{line-height:1.2}h2{border-top:1px solid #d5dee4;margin-top:2rem;padding-top:1.5rem}summary{cursor:pointer;color:#166865;font-weight:600}pre,section{overflow:auto}pre{padding:1rem;background:#f2f6f9;font:14px/1.55 monospace}img{max-width:100%}table{border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{padding:8px 14px;border:1px solid #dae1e6;text-align:right}th{background:#edf4f8}details{margin-top:1.4rem}p{max-width:85ch}</style><body>''']
    for c in nb.cells:
        if c.cell_type=='markdown':
            for line in c.source.splitlines():
                if not line.strip():continue
                level=len(line)-len(line.lstrip('#'))
                tag=f'h{level}' if level else 'p'
                out.append(f'<{tag}>'+html.escape(line[level:].strip().replace('**','').replace(chr(96),''))+f'</{tag}>')
        elif c.execution_count:
            out.append(f'<details><summary>In [{c.execution_count}] · Python</summary><pre>'+html.escape(c.source)+'</pre></details>')
            for o in c.outputs:
                d=o.get('data',{})
                if 'image/png' in d:out.append('<img alt="SAMSum plot" src="data:image/png;base64,'+d['image/png']+'">')
                elif 'text/html' in d:out.append('<section>'+d['text/html']+'</section>')
                else:out.append('<pre>'+html.escape(o.get('text',d.get('text/plain',o.get('evalue',''))))+'</pre>')
    Path('progress.html').write_text(''.join(out)+'</body></html>')
    os.replace('progress.html','outputs.html')
with client.setup_kernel():
    for i,cell in enumerate(nb.cells):
        if cell.cell_type!='code':continue
        print(time.strftime('%H:%M:%S'),i+1,cell.source.splitlines()[0],flush=True)
        try:
            client.execute_cell(cell,i)
        finally:
            save()
codes=[c for c in nb.cells if c.cell_type=='code']
assert len(codes)==23 and [c.execution_count for c in codes]==list(range(1,24))
assert not any(o.output_type=='error' for c in codes for o in c.outputs)
assert sum('image/png' in o.get('data',{}) for c in codes for o in c.outputs)==3
assert all(any('text/html' in o.get('data',{}) for o in nb.cells[i].outputs) for i in [38,40])
nbformat.validate(nb)
print('Verified 23 code cells, 3 figures and both reader tables.')
PY
remote "cd '$run' && cat > start.sh" <<'REMOTE'
#!/bin/bash
set -eu
umask 077
trap 'echo $? > status' EXIT
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/cache" IPYTHONDIR="$PWD/ipython" MPLCONFIGDIR="$PWD/mpl" JUPYTER_RUNTIME_DIR="$PWD/runtime" JUPYTER_CONFIG_DIR="$PWD/jupyter" CUDA_CACHE_PATH="$PWD/cuda" PIP_NO_CACHE_DIR=1
check_env() {
    "$1" - <<'PY'
from importlib.metadata import version
import sys
assert sys.version_info[:2]==(3,12)
for line in open('requirements.txt'):
    if '==' in line:
        name,v=line.strip().split('==')
        assert version(name).split('+')[0]==v
import torch
assert torch.cuda.is_available()
PY
}
py=""
for env in "$HOME"/.venv "$HOME"/*[sS][aA][mM][sS][uU][mM]*/.venv "$HOME"/*[sS][aA][mM][sS][uU][mM]*venv* "$HOME"/*[tT]ext*[mM]ining*/.venv; do
    if [[ -x "$env/bin/python" ]] && check_env "$env/bin/python" 2>/dev/null; then
        py="$env/bin/python"
        break
    fi
done
if [[ -z "$py" ]]; then
    py="$PWD/lab-env/bin/python"
    if command -v uv >/dev/null; then
        export UV_CACHE_DIR="$PWD/cache/uv"
        uv venv --python /usr/bin/python3.12 lab-env
        uv pip install --python "$py" -r requirements.txt
    else
        python3.12 -m venv lab-env
        "$py" -m pip install --disable-pip-version-check -r requirements.txt
    fi
    check_env "$py"
fi
echo "Python: $py"
"$py" -u execute.py
REMOTE
remote "cd '$run'; nohup bash start.sh </dev/null >run.log 2>&1 &"
echo "Notebook lab bilgisayarında başlatıldı. Çıktı klasörü $dest"
while :; do
    state=$(remote "cd '$run'; if test -s status; then cat status; else echo running; fi")
    remote "cd '$run'; tail -3 run.log; for f in results/corrected_v1/train/*/training_?.csv; do if test -f \"\$f\"; then echo \"\$f\"; tail -1 \"\$f\"; fi; done"
    if remote "cd '$run' && test -s outputs.ipynb && test -s outputs.html"; then
        remote "cd '$run' && tar -cf - outputs.ipynb outputs.html" | tar -xf - -C "$dest"
    fi
    if [[ "$state" != running ]]; then break; fi
    sleep 45
done
remote "cd '$run' && tar -cf - run.log status \$(find results -type f -name '*.csv' 2>/dev/null)" | tar -xf - -C "$dest"
if [[ "$state" != 0 ]]; then
    tail -30 "$dest/run.log"
    exit 1
fi
echo "Tamamlandı. $dest/outputs.ipynb ve $dest/outputs.html"
if [[ $# -eq 0 ]]; then finish; fi
