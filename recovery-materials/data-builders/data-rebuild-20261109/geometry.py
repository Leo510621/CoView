"""Check proposed evidence against the CoView 16-cell grid."""
from itertools import combinations
from functools import lru_cache

def boxes(value):
    if not value:return []
    if isinstance(value[0],(float,int)):value=[value]
    result=[tuple(map(float,b)) for b in value]
    if any(len(b)!=4 or not(0<=b[0]<b[2]<=1 and 0<=b[1]<b[3]<=1) for b in result):
        raise ValueError('unknown target geometry')
    return result

def remote_rectangles():
    for w,h in ((8,4),(8,8),(12,8),(16,8)):
        def anchors(n):return sorted({0,16-n,(16-n)//2,*range(0,17-n,4)})
        rs=[(x,y,x+w,y+h) for y in anchors(h) for x in anchors(w)]
        for r in rs:
            if any(s[0]>=r[2] or s[2]<=r[0] or s[1]>=r[3] or s[3]<=r[1] for s in rs):yield r

REMOTE=list(remote_rectangles())
def contains(r,bb):
    return all(all((r[0]/16<=x+.000001,r[1]/16<=y+.000001,r[2]/16>=X-.000001,r[3]/16>=Y-.000001)) for x,y,X,Y in bb)
def best_remote(bb,declared=None):
    if declared and tuple(declared) in REMOTE and contains(declared,bb):return list(declared)
    if not bb:return None
    return next((list(r) for r in REMOTE if contains(r,bb)),None)

def make_shapes():
    shapes=[]
    neighbors={i:{j for j in range(16) if abs(j//4-i//4)+abs(j%4-i%4)==1} for i in range(16)}
    for n in range(1,9):
        for group in combinations(range(16),n):
            cells=set(group);reached={group[0]};stack=[group[0]]
            while stack:
                new=(neighbors[stack.pop()]&cells)-reached;reached.update(new);stack.extend(new)
            if len(reached)!=n:continue
            points=[(i%4,i//4) for i in group]
            def fits(dx,dy):
                return (dx or dy) and all(0<=x+dx<4 and 0<=y+dy<4 and (y+dy)*4+x+dx not in cells for x,y in points)
            if any(fits(dx,dy) for dx in range(-3,4) for dy in range(-3,4)):shapes.append((sum(1<<i for i in group),group))
    return shapes
@lru_cache(maxsize=1)
def shapes():return make_shapes()
@lru_cache(maxsize=65536)
def minshape(mask):
    return next((['T%02d'%(i+1) for i in group] for bits,group in shapes() if bits&mask==mask),None)
def local_tiles(bb):
    mask=0
    for x,y,X,Y in bb:
        for i in range(16):
            x0=i%4/4;y0=i//4/4
            if min(X,x0+.25)>max(x,x0)+1e-6 and min(Y,y0+.25)>max(y,y0)+1e-6:mask|=1<<i
    return minshape(mask) if mask else None
