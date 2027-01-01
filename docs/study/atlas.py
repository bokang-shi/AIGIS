"""The six-stage publication figure. Coordinates use the same grid as the book."""
from __future__ import annotations

import math
from layout import (B, C, R, CELADON, FOG, FOREST, INK, JADE, SAGE, SILVER,
                    STAGES, WHITE, arrow, circ, figure, line, page, rect, text)

HEIGHT = 542


def molecule(c, x, y):
    vertices = [(x+10*math.cos(i*math.pi/3), y+10*math.sin(i*math.pi/3)) for i in range(6)]
    for j, (a, b) in enumerate(zip(vertices, vertices[1:] + vertices[:1])):
        line(c, *a, *b, FOREST, 1.4)
        if j % 2 == 0:
            line(c, x+0.69*(a[0]-x), y+0.69*(a[1]-y), x+0.69*(b[0]-x), y+0.69*(b[1]-y), JADE, 0.95)
    line(c, *vertices[0], x+19, y-5, FOREST, 1.4)
    line(c, x+19, y-5, x+28, y+1, FOREST, 1.4)
    circ(c, x+28, y+1, 2.4, JADE)
    line(c, *vertices[3], x-17, y+4, FOREST, 1.4)


def side(c, x, y, i):
    """Six tiny, deliberately schematic diagrams. The text carries the quantitative detail."""
    if i == 1:
        molecule(c, x+24, y+26)
        for a, row in enumerate(['010011','101110','010111','110010','010101']):
            for b, v in enumerate(row):
                rect(c,x+63+5*b,y+14+a*5,3.5,3.5,JADE if v == '1' else SILVER)
    elif i == 2:
        for j, bits in enumerate(['01001101','11010001','10100111','11110010']):
            for k,v in enumerate(bits):
                rect(c,x+9+5*k,y+10+j*9,3.9,5,FOREST if v=='1' else SILVER)
            rect(c,x+58,y+10+j*9,[27,13,32,19][j],5,JADE if j in (0,2) else '#956442')
    elif i == 3:
        pts=[(14,29),(39,11),(46,39),(72,24),(89,40),(86,9)]
        for u,v in [(0,1),(0,2),(0,3),(1,3),(1,2),(2,3),(3,4),(3,5)]:
            arrow(c,x+pts[u][0],y+pts[u][1],x+pts[v][0]-4,y+pts[v][1],SAGE,1.4,3.4)
        for j,(a,b) in enumerate(pts):
            circ(c,x+a,y+b,5 if j==3 else 3.6,FOREST if j==3 else JADE)
    elif i == 4:
        for j,(v,target) in enumerate(zip([29,26,22,20,16,12],[0,2,1,4,3,5])):
            rect(c,x+7,y+9+6*j,v,4,JADE if j<3 else SAGE)
            line(c,x+39,y+11+6*j,x+57,y+11+6*target,JADE if target<=2 else SAGE,1)
            rect(c,x+60,y+9+6*target,30-3*target,4,FOREST if target<=2 else SAGE)
    elif i == 5:
        line(c,x+50,y+6,x+50,y+46,FOREST,1)
        for j,(active,weak) in enumerate([(31,5),(18,7),(12,20),(8,29)]):
            rect(c,x+52,y+10+9*j,active,5.8,JADE)
            rect(c,x+48-weak,y+10+9*j,weak,5.8,'#956442')
    elif i == 6:
        for j in range(10):
            x0=x+5+44*(j//5)
            row=y+6+8.4*(j%5)
            text(c,x0+12,row+5.8,str(j+1),C,7.7,FOREST,'right')
            rect(c,x0+16,row+1.7,25-1.5*j,3.4,JADE if j<3 else SAGE)


def circuit(c, w, h):
    """A single scientific spine. No separate model picker or parallel product lanes."""
    rows = [
        ('Parent SMILES and IDs', 'Resolve identity and molecular views',
         'Canonical structures, five fingerprints and fitted features where required.'),
        ('Molecular evidence', 'Match ligands and score evidence',
         'Distinguish active and weak measurements from untested pairs.'),
        ('Eligible proteins', 'Nominate proteins within the chosen catalogue',
         'Use 2,117 or 20,429 proteins. Exclude known pairs for discovery.'),
        ('Candidate order', 'Resolve admission and order by accession',
         'Established can use a learned order. Joint adds library evidence.'),
        ('Ranking objective', 'Keep the order or refine the shortlist',
         'Balanced retains priorities. Selective uses evidence of weak interactions.'),
        ('Ranked targets', 'Attach evidence and account for each row',
         'Return ten per eligible input or up to ten additional hypotheses.'),
    ]
    for j,(title,rule,detail) in enumerate(rows):
        y=j*92
        i=j+1
        detail_x=144
        circ(c,11,y+11,10.4,FOREST)
        text(c,11,y+15,str(i),B,12.5,WHITE,'center')
        text(c,32,y+15,STAGES[j],B,14.1,FOREST,limit=w-33)
        rect(c,32,y+24,w-32,53,FOG if i not in (1,6) else CELADON)
        side(c,34,y+24,i)
        line(c,136,y+31,136,y+70,SILVER,0.7)
        text(c,detail_x,y+39,title.upper(),B,9.6,JADE,limit=w-detail_x-6)
        text(c,detail_x,y+54,rule,B,12.7,FOREST,limit=w-detail_x-6)
        text(c,detail_x,y+68,detail,R,10.9,INK,limit=w-detail_x-6)
        if j<5:
            arrow(c,11,y+25,11,y+86,JADE,1.2,5.2)


def map_page(quick=False):
    return page(
        1, 'The six-stage architecture',
        'Follow a new compound down the figure. For known compounds, open Recovery in the footer. Additional targets uses the same six stages and excludes recorded proteins.',
        'Architecture v1.0   /   src/aigis/release   /   docs/architecture.md',
        figure(HEIGHT, circuit),
        label='System map',
        anchor='' if quick else 'architecture',
    )
