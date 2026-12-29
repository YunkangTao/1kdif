# pip install numpy pillow
import base64, io, zlib
import numpy as np
from PIL import Image, ImageDraw
WEIGHTS = "HwwPkyNoZHqHZ2jwJ3/xSr+lN4wpppItftmHd/indGaGQ3gSMrZieCKmAGR0jWRDGRQ0Z8MVJEY2Jwg4teb211o5hhhIteb21llKOdYKxtYPdw+WQ7d9XmhieKdtyl59IImqiomoDaluJlhUu1ikJZVlSWWqlJdoWGn0o7WDRsSVeEfK4IhtWZcAG+xIGDV1pcfn+esbYxg1pdijKEWlxwM3VXV3A4eFpcejh4Wmt46Vt0p1d24o2Oop6YHZ6QHa+c0ZTlqqECpMfTsfOy54eo+JNScmgzR3ZJfhSI7zlXFIl3MJl4AJa5hXZdZ4jHVYKg78bg29K3p8bQuana0jVwxLiWobWUBGu0Bpu8CHqUCDxyR0k8PGhoKVtqfCxfbGLsbmjbUNtY+1I3eoairgV4mOWIlqWWl2sxiCJ5iYtHeGdjnEkgzZIVeLmHhVSsZZ2oiNd3hAKt9gW68zFxFzaFMXIXNo0jUiVUAU7WBJvGJ0mGlSVFZEMiRGNTo4GDo5KTBGZ3BGVx1Xn1aQWXoCaYl6ymmJPnp7nkkpnloLVzcmYrUaqTV4hXZ4d2AkdrJ4l3NpuZAJtYHTaWfFK8WjoSvE0+Eqs8Eu09Eus5JitpO0QsXT4ytZa24qmZ1DOFhLPipLPg8+K6m7vkA3qmM6qZlpjThGiaXE5se2qmKZtriPWY94D8UN5mq2xxQXJnO3aYo0eXN4aYpQN3nBhntnSkZsxFdcO9eQHkAr34Bbr0AT7DQTUkc6GjATSvAkOn40KHJzVXnwRXd6RWUQVmefVmBYqyBqnMB7jS6LjJBZewB5mY95GnuLVzmJoTRJiGSFZkpYeGAFdYFpqmQ5x3ALyNCWjmgqACvcMBlMUBhLOitKYDnMUERmQCXYcEVVPVUfVZ9F5ThpmciKWh44aWppmT9nW1hcPX5YW31NXk0uXk1ePyk/OD9JNpk2hMUpmaXTh3Z3hUV5hXUpilArXVgZttGHe1dZA1YmHDorNhgbK0lrXiupm55EN1hJPC4qOy5Cmbi+K6m7vg0uDb5uqr5ANrrgOFkiOamKbkaGA3aRssdHiZSxw+XWtakio5GyD8QN5orD1Sq1qDWVeCdPlmhKh2d4dxp/4jfOp4VnO1w5pWfplmp4iCQJ+cmcTEMayZxMahnpgUe4gXWnqoe3CoOFimOjroNYroPZwVVmClVlgTZHqkdnDlnZjjnpjBxdre2qPY2ODS1uTs6OuelXNcoGb2hVS3h1R3ltOmdV2bSYZT6GlXj28Id9aHgBGuuBE5phF5qqE5OhGZouJCguhIhBNHZuNXVFpMTo+uuro6XF2KgBtsdKqOgqpKkQKkydOx87AFp8jWuN6gHq+o7p+Sqaug=="
LABEL, SEED, STEP = 3, 42, 8
SIGMA = (16, 8, 4, 2, 1, .5, .25, .125, 0)

def unpack(label):
    data = io.BytesIO(base64.b64decode(WEIGHTS))
    scales = np.array(list(data.read(3)))
    for _ in range(label + 1):
        header = int.from_bytes(data.read(3), "little")
        palette = [d for b in data.read(27) for d in (b&15, b>>4)]
        parts = []
        for _ in range(header & 31):
            tag = data.read(1)[0]
            n = (2,2,3,4,5,6,7,8,9,10,2,3,4,1,2,1)[tag & 15]
            parts.append((tag, [divmod(b,16) for b in data.read(n)]))
    fields = [(header >> k) & mask for k,mask in zip((5,9,12,15,17,20,23),(15,7,7,3,7,7,1))]
    mu = (np.reshape(palette, (6,3,3)) * [17,8,8] - [128,56,64]) / scales
    # Rasterize the class outline stored in the weights.
    tile = Image.new("L", (128,128), 8)
    pen = ImageDraw.Draw(tile)
    for tag, points in parts:
        op, color = tag & 15, tag >> 5
        for flip in range(1 + (tag >> 4 & 1)):
            pts = [(8 * (15-x if flip else x) + 4, 8*y+4) for x,y in points]
            if op < 2:
                box = np.sort(pts,axis=0).ravel() + [-4,-4,3,3]
                (pen.ellipse, pen.rectangle)[op](box.tolist(), color)
            elif op <= 9:
                pen.polygon(pts, color)
            elif op in (13,15):
                r = 5 if op == 13 else 3
                for x,y in pts:
                    pen.ellipse((x-r,y-r,x+r-1,y+r-1), color)
            else:
                pen.line(pts, color, 3 if op == 14 else 5, "curve")
    return scales, fields, mu.reshape(6,9), np.asarray(tile)

def generate(label=LABEL, seed=SEED, step=STEP):
    scales, (h,sky,land,detail,warp,grain,cast), mu, tile = unpack(label)
    z = np.random.default_rng(seed+label).standard_normal(1497, dtype="f").astype(float)
    z = z.clip(-3.65, 3.65) * SIGMA[0]
    # Only the first nine coordinates have class-specific color priors.
    for s,t in zip(SIGMA[:step], SIGMA[1:]):
        logits = (mu @ z[:9] - .5 * (mu**2).sum(1)) / (1+s*s)
        w = np.exp(logits - logits.max())
        center = np.tanh(z / (1+s*s))
        center[:9] = w @ mu / w.sum()
        z += s*(s-t)/(1+s*s) * (center-z)
    Y,U,V = (z[:9].reshape(3,3) * scales).T
    U[2], V[2] = .86*U[2]-.12*sum(U[:2]), .92*V[2]-.12*sum(V[:2])
    V = .82*V - .36*U
    top,base,body = np.stack([Y+U, Y-.51*U-.19*V, Y+V], 1) + 128
    a, *maps = np.split(z[9:]/1.55, [12,28,44,69,94,175,464])
    def resize(q, d):
        a = np.maximum(0, 1 - abs(np.linspace(0, d-1, 32)[:,None] - np.arange(d)))
        return a @ q.reshape(d,d) @ a.T
    fx,fy,c,w,m,f,g = map(resize, maps, (4,4,5,5,9,17,32))
    y,x = np.mgrid[-15.5:16,-15.5:16] * np.array([.5,.5*np.sign(a[0])])[:,None,None]
    amp, mix = .09*(warp+2), grain/7
    u = x + .9*a[4] + amp*(x*(.16*a[1]+.12*a[2])+.135*y*a[3]+fx)
    v = y + .78*a[6] + amp*(y*(.16*a[1]+.12*a[5])-.1*x*a[3]+fy)
    tex = .8*w + .78*m + .73*f + .69*g
    line = (1.7*w + 2.5*m + 2.2*f).mean(1,keepdims=True)
    rough = 15*tex + 22*np.tanh(4*(c+.42*m+.14*g)) + 9*c
    high = (1-.55*mix)*rough + 13*mix*line
    low = (1-.8*mix)*rough + mix*(21*line+10*g)
    level = y+7.5-h+.85*a[7]+.045*a[8]*x+(.55-.46*mix)*c
    horizon = (.5+.95*level).clip(0,1)[...,None]
    bg = (1-horizon)*(top+(.24*(sky+.7)*high+2.5*y)[...,None])
    bg += horizon*(base+(.24*(land+.7)*low-.85*y)[...,None]) + c[...,None]*[6,-2.1,-6]
    b, paper = body.clip(38,215), .79*255+.19*top
    red = [191+35*a[10],76+50*a[10],39+20*a[11]]
    colors = np.array([.08*base,.42*b,b,.53*b+.47*paper,paper,.41*top+[2,10,22],red,.75*b,b*0])
    offsets = np.array([[-1,-1,1,1],[-1,1,-1,1]])[:,:,None,None]
    j,i = np.floor(8*(np.stack([v,u])+8))[:,None].astype(int) + offsets
    mat = np.pad(tile, 1, constant_values=8)[(j+1).clip(0,129),(i+1).clip(0,129)]
    fg = colors[mat].mean(0)
    mask = profile = (mat!=8).mean(0)
    shade = (tex*(6+5*detail)+11*c)[:,::-1]-3.7*v-1.55*u+9*a[9]
    fg += (mask*shade)[...,None]*(.13+.0087*np.minimum(fg,255-fg).clip(0,100))
    lap = -np.diff(np.pad(np.eye(32), ((1,1),(0,0)), mode="edge"), 2, axis=0)
    for _ in range(3):
        profile = profile - (lap @ profile + profile @ lap)/5
    dy,dx = np.gradient(fg.mean(2))
    ny,nx = np.gradient(profile)
    fg += (mask*(.28*(dy+.5*dx)+42*(ny+.55*nx)))[...,None]
    bg[1:] *= 1-.23*cast*mask[:-1,:,None]
    rgb = fg + (1-mask[...,None])*bg
    blur = np.eye(32) - .08*lap
    return (blur @ rgb.transpose(2,0,1) @ blur).transpose(1,2,0).clip(0,255).round().astype("u1")

if __name__ == "__main__":
    pixels = generate()
    assert (LABEL, SEED, STEP) != (3, 42, 8) or zlib.crc32(pixels.tobytes()) == 0xaf3b592d
    Image.fromarray(pixels).save("sample.png")
