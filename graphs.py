"""Write an offline HTML report with three SVG charts for each iteration limit."""
import csv
import sys
from pathlib import Path

folder = Path(sys.argv[1]) if len(sys.argv)>1 else max(Path('results').glob('*/summary.csv'), key=lambda f:f.stat().st_mtime).parent
rows = list(csv.DictReader((folder/'summary.csv').open()))
palette = dict(seq='#363636',static='#3974bf',dynamic='#008367',guided='#cb6400',sendrecv='#993681',gather='#6654ad')
parts = ['<meta charset="utf-8"><title>Mandelbrot timings</title><style>body{font:16px system-ui;max-width:900px;margin:36px auto}svg{max-width:100%;border:1px solid #ddd}span{margin-right:14px}</style><h1>Mandelbrot experiment</h1>']
for limit in sorted({int(r['limit']) for r in rows}):
    group = [r for r in rows if int(r['limit'])==limit]
    sizes = sorted({int(r['p']) for r in group})
    parts.append(f'<h2>Iteration limit {limit}</h2>')
    for key, title in [('mean_seconds','Mean time (s)'),('speedup','Speedup (×)'),('efficiency_percent','Efficiency (%)')]:
        top = max(float(r[key]) for r in group)*1.05
        parts.append(f'<h3>{title}</h3><svg viewBox="0 0 640 240">')
        for j in range(5):
            y=190-j*40
            parts.append(f'<path d="M65 {y}h530" stroke="#ddd"/><text x="3" y="{y}">{top*j/4:.3g}</text>')
        def xpos(p):return 75+510*sizes.index(p)/max(1,len(sizes)-1)
        for p in sizes:
            parts.append(f'<text x="{xpos(p)}" y="213">{p}</text>')
        for mode,color in palette.items():
            points=sorted((int(r['p']),float(r[key])) for r in group if r['mode']==mode)
            coords=[(xpos(p),190-v/top*160) for p,v in points]
            line=' '.join(f'{x},{y}' for x,y in coords)
            parts.append(f'<polyline points="{line}" stroke="{color}" fill="none"/>')
            for (x,y),(p,v) in zip(coords,points):
                parts.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"><title>{mode}, p={p}: {v:.5g}</title></circle>')
        parts.append('<text x="180" y="235">Threads (OpenMP) or processes (MPI)</text></svg><p>'+''.join(f'<span style="color:{c}">{m}</span>' for m,c in palette.items())+'</p>')
(folder/'charts.html').write_text(''.join(parts))
print((folder/'charts.html').resolve())
