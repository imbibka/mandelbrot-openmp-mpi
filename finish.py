"""Run inside Mandelbrot103. Python standard library only."""
import argparse, csv, os, platform, random, subprocess, time
from pathlib import Path
from statistics import mean
from html import escape
from collections import defaultdict

parser=argparse.ArgumentParser()
parser.add_argument('--limits',nargs=2,type=int,default=[250,500])
args=parser.parse_args()
limits=sorted({100,1000,*args.limits})
if len(limits)!=4 or min(limits)<1: parser.error('choose two new positive limits')
modes=['seq','static','dynamic','guided','sendrecv','gather']
sizes=[1,2,4,8]
def read(path):
    with path.open() as f: return list(csv.DictReader(f))
def run(cmd, env=None):
    return subprocess.check_output(list(map(str,cmd)),env=env,text=True).strip()
def fields(s): return dict(v.split('=') for v in s.split())
def write(path,header,rows):
    with path.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
def env_for(p,mode):
    return dict(os.environ,OMP_DYNAMIC='FALSE',OMP_NUM_THREADS=str(p),OMP_SCHEDULE=mode)
def render(side,limit,mode,p):
    env=None
    if mode=='seq': cmd=['./sequential','seq']
    elif mode in ('sendrecv','gather'): cmd=['mpirun','-np',p,'./distributed',mode]
    else: cmd=['./threaded','omp'];env=env_for(p,mode)
    result=fields(run(cmd+[side,limit],env))
    if int(result['p'])!=p: raise RuntimeError(result)
    return result
configs=[(m,p) for m in modes for p in ([1] if m=='seq' else sizes)]
expected={(l,m,p,i) for l in [100,1000] for m,p in configs for i in [1,2,3]}
base=None
for path in sorted(Path('results').glob('study-*/runs.csv'),key=lambda x:x.stat().st_mtime,reverse=True):
    rows=read(path)
    keys={(int(r['limit']),r['mode'],int(r['p']),int(r['repeat'])) for r in rows if int(r['side'])==1024}
    if keys==expected and len(rows)==126: base=path;break
if not base: raise SystemExit('Run inside Mandelbrot103 with the completed results/study-*/runs.csv')
out=Path('results')/('final-'+base.parent.name+'-'+'-'.join(map(str,limits)))
out.mkdir(exist_ok=True)
mac=platform.system()=='Darwin'
flags=['-O3','-std=c++17','-ffp-contract=off']
if mac:
    sdk=Path(run(['xcrun','--show-sdk-path']))
    inc=next((a.parent for root in [sdk,Path(run(['xcode-select','-p']))] for a in (root/'usr/include').glob('**/c++/v1/algorithm')),None)
    if inc: flags+=['-isystem',inc]
    flags+=['-isysroot',sdk]
    omp=Path(run(['brew','--prefix','libomp']))
    omp_cmd=['xcrun','clang++',*flags,'-Xpreprocessor','-fopenmp','-I'+str(omp/'include'),'profile.cpp','-L'+str(omp/'lib'),'-Wl,-rpath,'+str(omp/'lib'),'-lomp']
else: omp_cmd=['g++',*flags,'-fopenmp','profile.cpp']
run(omp_cmd+['-o',out/'profile'])
run(['mpicxx',*flags,'blocks.cpp','-o',out/'blocks'])
log=out/'runs.csv'
if not log.exists(): write(log,list(rows[0]),[r.values() for r in rows])
records=read(log)
def key(r):return int(r['side']),int(r['limit']),r['mode'],int(r['p']),int(r['repeat'])
done={key(r) for r in records}
checks={}
def verify(k,h):
    if checks.setdefault(k,h)!=h: raise RuntimeError('Different pixel checksums at '+str(k))
for r in records:verify((int(r['side']),int(r['limit'])),r['checksum'])
jobs=[(1024,l,m,p,i) for l in limits for m,p in configs for i in [1,2,3]]
jobs += [(side,1000,m,1 if m=='seq' else 4,i) for side in [512,2048] for m in modes for i in [1,2,3]]
random.Random(103).shuffle(jobs)
pending=[j for j in jobs if j not in done]
print(f'Reusing {base}; remaining timing runs: {len(pending)}',flush=True)
with log.open('a',newline='') as f:
    writer=csv.writer(f)
    for idx,(side,l,m,p,i) in enumerate(pending,1):
        r=render(side,l,m,p);verify((side,l),r['checksum'])
        writer.writerow([side,l,m,p,i,r['seconds'],r['checksum']]);f.flush()
        if idx%10==0:print(idx,'/',len(pending),flush=True)
times=defaultdict(list)
for r in read(log):
    side,l,m,p,_=key(r);times[side,l,m,p].append(float(r['seconds']))
summary=[]
for (side,l,m,p),ts in sorted(times.items()):
    t=mean(ts);s=mean(times[side,l,'seq',1])/t
    summary.append([side,l,m,p,t,s,100*s/p])
write(out/'summary.csv',['side','limit','mode','p','mean_seconds','speedup','efficiency_percent'],summary)
workers=[]
total_steps=None
for mode in modes[1:4]:
    part=[list(map(int,line.split(','))) for line in run([out/'profile',1024,1000],env_for(4,mode)).splitlines()]
    steps=sum(v for _,_,v in part)
    if sorted(w for w,_,_ in part)!=list(range(4)) or sum(n for _,n,_ in part)!=1024**2 or total_steps not in (None,steps):raise RuntimeError('Work counts mismatch')
    total_steps=steps
    workers.extend([mode,*r] for r in sorted(part))
write(out/'workers.csv',['mode','thread','pixels','iterations'],workers)
blocks=[]
for i in range(3):
    for b in [1,8,32][i:]+[1,8,32][:i]:
        r=fields(run(['mpirun','-np',4,out/'blocks',1024,1000,b]))
        verify((1024,1000),r['checksum']);blocks.append([b,i+1,float(r['seconds']),r['checksum']])
write(out/'blocks.csv',['rows_per_job','repeat','seconds','checksum'],blocks)
colors=['#27364d','#2275b5','#ca522a','#008264','#974581','#a86e00']
html=['<meta charset=utf-8><title>Mandelbrot measurements</title><style>body{max-width:850px;margin:40px auto;font:16px system-ui;color:#192b40}svg{width:100%}section{break-inside:avoid}</style><h1>Mandelbrot measurements</h1>']
def plot(slug,title,xlab,ylab,series):
    xs=sorted({x for name,pts in series for x,y in pts})
    ymax=max(y for name,pts in series for x,y in pts)*1.05 or 1
    def X(x):return 85+535*xs.index(x)/max(1,len(xs)-1)
    def Y(y):return 225-180*y/ymax
    s=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 290" font-family="sans-serif" font-size="13"><rect width="840" height="290" fill="white"/>',f'<text x="12" y="20">{escape(title)} · {escape(ylab)}</text>']
    for j in range(5):
        val=ymax*j/4;y=Y(val)
        s.append(f'<path d="M80 {y}h550" stroke="#ddd"/><text x="4" y="{y}">{val:.3g}</text>')
    for x in xs:s.append(f'<text x="{X(x)-7}" y="249">{x}</text>')
    for i,(name,pts) in enumerate(series):
        c=colors[i];coords=' '.join(f'{X(x)},{Y(y)}' for x,y in sorted(pts))
        s.append(f'<polyline fill="none" stroke="{c}" stroke-width="2" points="{coords}"/><text x="660" y="{55+24*i}" fill="{c}">{name}</text>')
        for x,y in pts:s.append(f'<circle cx="{X(x)}" cy="{Y(y)}" r="4" fill="{c}"><title>{name}: {y:.5g}</title></circle>')
    s.append(f'<text x="230" y="276">{escape(xlab)}</text></svg>')
    svg=''.join(s);(out/(slug+'.svg')).write_text(svg);html.append('<section>'+svg+'</section>')
for l in limits:
    for idx,label in [(4,'Mean time (s)'),(5,'Speedup (x)'),(6,'Efficiency (%)')]:
        plot(f'limit-{l}-{idx}',f'Iteration limit {l}','Threads / MPI ranks',label,[(m,[(p,r[idx]) for r in summary for side,ll,mm,p in [r[:4]] if (side,ll,mm)==(1024,l,m)]) for m in modes])
plot('resolution','Image resolution, limit 1000','Side length (pixels), square image','Mean time (s)',[(m,[(r[0],r[4]) for r in summary if r[1]==1000 and r[2]==m and r[3]==(1 if m=='seq' else 4)]) for m in modes])
for idx,label in [(2,'Pixels'),(3,'Escape iterations')]:
    plot(f'workers-{idx}','OpenMP work, 4 threads, limit 1000','Thread ID',label,[(m,[(r[1],r[idx]) for r in workers if r[0]==m]) for m in modes[1:4]])
plot('blocks','Dynamic MPI, 1 coordinator + 3 workers','Rows per job','Mean time (s)',[('MPI blocks',[(b,mean(r[2] for r in blocks if r[0]==b)) for b in [1,8,32]])])
(out/'charts.html').write_text(''.join(html));print((out/'charts.html').resolve())
