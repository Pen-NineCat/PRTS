"""Render complete PE8X internal learning curves; never opens a corpus or checkpoint."""
from html import escape
import math
from statistics import mean


DOMAINS = ('sst2', 'amazon')
ARMS = ('MB', 'SB')
COLORS = ('#a34116', '#135c9c')


def paint(curves):
    """`curves[domain][arm][seed][epoch]` contains exact internal correct counts."""
    if set(curves) != set(DOMAINS) or any(set(v) != set(ARMS) for v in curves.values()):
        raise ValueError('Both training domains and representations are required')
    for group in curves.values():
        for seeds in group.values():
            if (len(seeds) != 10 or any(len(s) != 6 or any(type(x) is not int or not 0 <= x <= 4000 for x in s)
                                        for s in seeds)):
                raise ValueError('Require complete 10-seed by 6-epoch internal counts')
    data = {dom: {a:[mean(col)/40 for col in zip(*seeds, strict=True)] for a,seeds in g.items()}
            for dom,g in curves.items()}
    lo = min(v for g in data.values() for s in g.values() for v in s)
    hi = max(v for g in data.values() for s in g.values() for v in s)
    step = 5 if hi-lo < 18 else 10 if hi-lo < 44 else 20
    low, high = max(0, math.floor((lo-1)/step)*step), min(100, math.ceil((hi+1)/step)*step)
    if low == high:
        low = max(0, low-step)
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 400" width="1040" height="400" role="img" aria-labelledby="title desc">',
         '<title id="title">PE8X internal learning curves</title>',
         '<desc id="desc">Ten seed means from each training domain’s own internal validation split, not external results.</desc>',
         '<rect width="1040" height="400" fill="white"/>',
         '<g font-family="Segoe UI, Arial, sans-serif" fill="#173047">']

    def txt(x,y,text,attrs=''):
        svg.append(f'<text x="{x:.2f}" y="{y:.2f}" {attrs}>{escape(text)}</text>')

    def line(x1,y1,x2,y2,stroke,width=1):
        svg.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" stroke-width="{width}"/>')

    txt(40,38,'PE8X  /  Internal validation during training','font-size="25" font-weight="700"')
    txt(40,64,'Mean accuracy across 10 paired seeds • 4,000 validation items within each domain', 'font-size="14" fill="#495c71"')
    def y(v): return 310-(v-low)*174/(high-low)
    for start,dom,label in ((82,'sst2','SST-2 train → SST-2 internal'),(575,'amazon','Amazon train → Amazon internal')):
        txt(start,106,label,'font-size="17" font-weight="600"')
        for tick in range(low,high+1,step):
            line(start,y(tick),start+365,y(tick),'#dfe7ed')
            txt(start-10,y(tick)+4,f'{tick}%','font-size="13" text-anchor="end" fill="#495c71"')
        for i in range(6):
            txt(start+i*72,332,str(i+1),'font-size="13" text-anchor="middle" fill="#495c71"')
        for arm,color in zip(ARMS,COLORS,strict=True):
            values=data[dom][arm]
            points=' '.join(f'{start+i*72:.2f},{y(v):.2f}' for i,v in enumerate(values))
            dash=' stroke-dasharray="6 4"' if arm=='MB' else ''
            svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5"{dash}/>')
            for i,v in enumerate(values):
                svg.append(f'<circle cx="{start+i*72:.2f}" cy="{y(v):.2f}" r="3.2" fill="{color}"><title>{arm} epoch {i+1}: {v:.2f}%</title></circle>')
        txt(start+180,352,'Epoch','font-size="13" text-anchor="middle" fill="#495c71"')
    for i, (arm,color) in enumerate(zip(ARMS,COLORS,strict=True)):
        x=82+i*160
        line(x,377,x+26,377,color,3)
        txt(x+34,382,f'{arm} '+('folded' if arm=='MB' else 'signed'),'font-size="13"')
    txt(955,382,'Different validation texts; not a shared test panel.', 'font-size="13" text-anchor="end" fill="#495c71"')
    return '\n'.join([*svg,'</g></svg>',''])
