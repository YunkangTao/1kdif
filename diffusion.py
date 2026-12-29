import struct, zlib, numpy as np  # pip install numpy
from pathlib import Path
WEIGHTS = Path(__file__).with_name("weights.txt").read_text("utf-8-sig").strip()
LABEL, SEED, STEP = 3, 42, 8
STEPS, ETA, VIEW = 8, 0, 0
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
if len(WEIGHTS)!=1024 or not WEIGHTS.startswith("Y34") or set(WEIGHTS)-set(ALPHABET):
    raise ValueError("Expected a 1,024-character Y34 weights.txt")
def unpack(label):
    q = np.array([ALPHABET.index(c) for c in WEIGHTS[3:]])
    rows = q[:760].reshape(10,76)
    if (rows[:,[0,20,35]] < 16).any(): raise ValueError("Missing contour start")
    row = rows[label]
    bits = (row[:55,None] >> np.arange(5,-1,-1) & 1).ravel()
    w = (np.stack(divmod(row[55:],8), axis=1).ravel()-4)/3
    net = np.split((q[760:]-32)/16, [136,144,208,216,240,252])
    return bits, w, net
def contours(bits, width):
    q = bits.reshape(-1,width) @ (1 << np.arange(width-1,-1,-1))
    starts = np.flatnonzero(tag := q >> (width-2))
    ends = np.r_[starts[1:],len(q)] - 1
    x = ((q>>4 & (15 if width==10 else 7))*(2 if width==10 else 15/7)+.5)[:,None,None]
    y = (2*(q & 15)+.5)[:,None,None]
    (nxt := np.arange(1,len(q)+1))[ends] = starts
    u, v = x[nxt]-x, y[nxt]-y
    dx, dy = np.arange(32)-x, np.arange(32)[:,None]-y
    t = ((u*dx+v*dy)/(u*u+v*v+1e-12)).clip(0,1)
    dist = np.minimum.reduceat(np.hypot(dx-u*t, dy-v*t), starts)
    cross = ((dy>=0)!=(dy>=v)) & (dx < dy*u/(v+1e-12))
    inside = np.logical_xor.reduceat(cross, starts)
    radius = np.choose((ends-starts).clip(0,2), [1.52,.94,.24])
    mask = (.5+radius[:,None,None]+np.where(inside,dist,-dist)).clip(0,1)
    return np.dstack([mask[tag[starts]==k].max(0,initial=0) for k in (1,2,3)])
def condition(bits, w, z, net, noise):
    axis, k = (np.arange(32)-15.5)/16, np.arange(7)
    basis = np.cos((axis[:,None]+1)*k*np.pi/2)/(1+k)**.6
    local = np.einsum("ia,jb,abc->ijc", basis[:,:6], basis[:,:6], noise[:6,:6])
    h, v = (basis @ w[:28].reshape(4,7).T).reshape(32,2,2).transpose(1,0,2)
    h, v = h[None], v[:,None]
    side, half = contours(bits[:120],10), contours(bits[120:210],9)
    f = np.dstack([h*v*(1+np.tanh(w[40]*z[7:9])), h+v, side, np.maximum(half,half[:,::-1]), contours(bits[210:],10)])
    (sx,sy,dx,dy), (rx,ry,m,n) = z[[0,1,2,10,11,12]].reshape(2,3) @ net[5].reshape(3,4)/4
    x = (axis*(1+sx)+dx+(rx*axis+.5*m*(1-axis**2))[:,None])*np.sign(z[3])
    y = axis[:,None]*(1+sy)+dy+ry*axis+.5*n*(1-axis**2)
    flow = 0.18*local @ net[5].reshape(3,4)[:,2:] / 4
    flow += 0.082*np.tanh((h+v)*z[7:9])
    x, y = ((np.dstack([x,y])+flow)*16+15.5).clip(0,31).transpose(2,0,1)
    i, j = x.astype(int), y.astype(int)
    r, t = np.minimum(i+1,31), np.minimum(j+1,31)
    def mix(a,b,p): return a+(b-a)*(p%1)[...,None]
    f = mix(mix(f[j,i],f[j,r],x), mix(f[t,i],f[t,r],x), y)
    ripple, colors = local-noise[0,0], net[6].reshape(3,3)/2
    f[...,:4] += 0.26*np.dstack([ripple,ripple.mean(2)])
    style = w[28:31]+z[4:7]@colors+0.41*((light:=local@colors)+light.mean(2,keepdims=True))/2
    tint = w[31:40].reshape(3,3)*(1+np.tanh(w[41]*z[10]))
    tint[0] += 1.25*z[9:12]@colors
    return [np.dstack([f[...,:4],g,style+g@tint]) for g in np.split(f[...,4:],3,axis=2)]
def denoise(x, s, fields, net):
    w, b, v, c, out = net[:5]
    h = (x-(mean:=0.62*fields[...,7:]))/np.sqrt(1+s*s)
    pad = np.pad(h, ((1,1),(1,1),(0,0)), mode="edge")
    local = np.lib.stride_tricks.sliding_window_view(pad,(3,3),(0,1)) @ [1,2,1] @ [1,2,1] / 16
    h = (h+local)/2
    inp = np.dstack([fields, h, local, np.full((32,32),(s-1)/(s+1))])
    r = np.tanh(inp @ w.reshape(8,17).T + b)
    r += np.tanh(r @ v.reshape(8,8).T + c)
    return mean+(h+s*(r @ out.reshape(3,8).T))/np.sqrt(1+s*s)
def generate(label=LABEL,seed=SEED,step=STEP,steps=STEPS,eta=ETA,view=VIEW):
    rng = np.random.Generator(np.random.PCG64(seed))
    def normal():
        u, v = rng.random((2,32,32,3))
        return np.sqrt(-2*np.log1p(-u))*np.cos(2*np.pi*v)
    bits,w,net = unpack(label)
    r = np.r_[1,w[:15]]
    def pool(a): return r @ a.reshape(16,12,16).sum(1)/np.sqrt(12*(r@r))
    z = pool(x := normal())
    fields = condition(bits,w,z,net,x)
    x,p,sigma = 16*x, 16*z[13:], np.r_[np.exp2(np.linspace(4,-3,steps)),0.]
    for s,t in zip(sigma[:step],sigma[1:]):
        q = np.exp(4*(p-p.max())/(s*s))
        pose = np.eye(3)[max(0,view)] if view else q/q.sum()
        clean = denoise(x,s,np.tensordot(pose,fields,1),net)
        up = eta*t*np.sqrt(1-(t/s)**2)
        carry = np.sqrt(max(0,t*t-up*up))/s
        e = up*normal() if up else np.zeros_like(x)
        x = clean+(x-clean)*carry+e
        p = 4*pose+(p-4*pose)*carry+pool(e)[13:]
    return (128+64*x/np.sqrt(1+sigma[step]**2)).clip(0,255).round().astype("uint8")
def png(rgb):
    def chunk(tag,data):
        return struct.pack(">I",len(data))+tag+data+struct.pack(">I",zlib.crc32(tag+data))
    head = struct.pack(">IIBBBBB",32,32,8,2,0,0,0)
    rows = b"".join(b"\0"+row.tobytes() for row in rgb)
    return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",head)+chunk(b"IDAT",zlib.compress(rows,0))+chunk(b"IEND",b"")

if __name__=="__main__":
    rgb = generate()
    with open("sample.png","wb") as file: file.write(png(rgb))
