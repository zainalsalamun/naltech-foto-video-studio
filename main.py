"""Naltech Foto Video Studio · Pemrosesan video lokal."""
import argparse, subprocess, os
from pathlib import Path
import cv2 as c
import numpy as n
import imageio_ffmpeg as ff

def extract_masks(src):
    import onnxruntime as o
    opt = o.SessionOptions()
    opt.intra_op_num_threads = 4
    s = o.InferenceSession('assets/rvm_mobilenetv3_fp32.onnx', opt, providers=['CPUExecutionProvider'])
    v = c.VideoCapture(src)
    rec = [n.zeros((1, 1, 1, 1), 'f')] * 4
    for i in range(363):
        f = v.read()[1]
        x = c.resize(f, (432, 768))[:, :, ::-1].transpose(2, 0, 1)[None].astype('f') / 255
        _, al, *rec = s.run(None, dict(zip([j.name for j in s.get_inputs()], [x, *rec, n.array([0.5], 'f')])))
        m = c.resize(al[0, 0], (576, 1024))
        c.imwrite('work/nw%03d.png' % i, n.uint8(m * 255))
    v.release()

def render(src):
    v = c.VideoCapture(src)

    def enc(name, w):
        return subprocess.Popen([ff.get_ffmpeg_exe(), '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', str(w) + 'x1024', '-r', '30', '-i', '-', '-i', src, '-map', '0:v', '-map', '1:a', '-c:a', 'copy', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '15', '-preset', 'veryfast', '-movflags', '+faststart', '-y', 'outputs/Naltech-Foto-Video-Studio-' + name + '.mp4'], stdin=subprocess.PIPE)
    a = enc('Edit', 576)
    b = enc('Before-After', 1152)
    lab = c.resize(c.imread('assets/labels.png', -1), (1152, 1024))
    masklab = lab[:, :, 3] > 128
    bg = c.resize(c.imread('assets/background.png'), (576, 1024), interpolation=c.INTER_AREA).astype('f')
    y, x = n.mgrid[:1024, :576].astype('f')
    r = []

    def sm(z):
        z = n.clip(z, 0, 1)
        return z * z * (3 - 2 * z)
    for i in range(363):
        f = v.read()[1]
        m = c.imread('work/nw%03d.png' % i, 0)
        m[650:, 360:] = 0
        cs, _ = c.findContours(n.uint8(m > 98), c.RETR_EXTERNAL, c.CHAIN_APPROX_SIMPLE)
        u = n.zeros_like(m)
        c.drawContours(u, [max(cs, key=c.contourArea)], -1, 255, -1)
        u = c.morphologyEx(u, c.MORPH_CLOSE, c.getStructuringElement(c.MORPH_ELLIPSE, (19, 19)))
        # Perbaiki batas kain dan warna kulit di dekat lantai
        roi = f[645:, :355].astype('f')
        B, G, R = c.split(roi)
        old = u[645:, :355]
        near = c.dilate(old, c.getStructuringElement(c.MORPH_ELLIPSE, (45, 57))) > 0
        cloth = (R < 40) & (G < 42) & (B < 60) & (B + 1 >= R) & (B + 1 >= G) & (c.dilate(old, n.ones((27, 7), n.uint8)) > 0)
        skin = (R - G > 20) & (R - B > 20) & (R > 50) & (R - G > 0.21 * R) & (G > B - 3)
        keep = n.uint8((cloth | skin) & near) * 255
        keep = c.morphologyEx(keep, c.MORPH_CLOSE, c.getStructuringElement(c.MORPH_ELLIPSE, (5, 5)))
        num, labels, stats, _ = c.connectedComponentsWithStats(keep)
        valid = (stats[:, 4] > 34) & (n.bincount(labels.ravel(), weights=(old > 0).ravel(), minlength=num) > 5)
        valid[0] = False
        keep = c.medianBlur(n.uint8(valid[labels]) * 255, 5)
        keep = c.morphologyEx(keep, c.MORPH_CLOSE, n.ones((10, 3), n.uint8), anchor=(1, 5))
        blend = sm((y[645:, :355] - 650) / 54)
        u[645:, :355] = n.uint8(old * (1 - blend) + keep * blend)
        m = c.GaussianBlur(u, (7, 7), 1.2) / n.float32(255)
        cy, cx = n.where(u > 0)
        top = cy.min()
        bottom = float(n.percentile(cy, 99.8))
        center = float(n.median(cx[cy > bottom - 65]))
        mid = float(n.median(cx[(cy > top + 80) & (cy < top + 180)]))
        # Rampingkan siluet tanpa memindahkan latar
        dx = x - mid
        mx = x + dx * 0.145 * sm((y - float(top) - 98) / 105) * sm(x / 57) * sm((490 - abs(dx)) / 250)
        fg = c.remap(f, mx, y, c.INTER_CUBIC, borderMode=c.BORDER_REPLICATE).astype('f')
        mask = c.remap(m, mx, y, c.INTER_LINEAR)
        fg = fg * n.array([0.92, 1, 1.08], 'f') + n.array([3, 4, 7], 'f')
        # Bayangan kontak dan proyeksi mengikuti kontur bawah
        lo = 610
        piece = mask[lo:]
        yy = y[lo:]
        xx = x[lo:]
        foot = 1023 - n.argmax(piece[::-1] > 0.5, axis=0)
        foot[~(piece > 0.5).any(axis=0)] = 0
        base = float(n.percentile(foot[foot > 650], 98)) if (foot > 650).any() else 1023.0
        depth = n.maximum(0, base - foot).astype('f')
        diff = yy - foot.astype('f')[None, :]
        contact = n.exp(-((diff - 1) / (5 + 0.19 * depth)) ** 2 - depth / 39) * 0.72
        contact = c.GaussianBlur(contact, (15, 7), 3)
        ao = n.exp(-((diff - 1) / 18) ** 2 - depth / 58) * 0.44
        ao = c.GaussianBlur(ao, (55, 23), 10)
        projected = c.warpAffine(mask, n.float32([[1, -0.82, 0.82 * base], [0, -0.115, base * 1.115 - lo]]), (576, 414), flags=c.INTER_LINEAR)
        cast = c.GaussianBlur(c.resize(projected, (144, 104)), (25, 15), 4)
        cast = c.resize(cast, (576, 414)) * 0.32
        # Cari kaki belakang pada langkah awal
        footcolor = (fg[lo:, :, 2] - fg[lo:, :, 1] > 20) & (fg[lo:, :, 2] > 65) & (piece > 0.6) & (yy > base - 155) & (yy > 750)
        back = n.zeros_like(piece)
        for contour in c.findContours(n.uint8(footcolor), c.RETR_EXTERNAL, c.CHAIN_APPROX_SIMPLE)[0]:
            l, t, w, h = c.boundingRect(contour)
            if w > 8 and h > 4 and (t + h + lo < base - 24) and (i < 83):
                c.ellipse(back, (l + w // 2 + 4, t + h), (w // 2 + 6, 6), 0, 0, 360, 0.58, -1)
        back = c.GaussianBlur(back, (25, 17), 5)
        shade = 1 - (1 - back) * (1 - contact) * (1 - ao) * (1 - cast)
        shadow = n.zeros_like(m)
        shadow[lo:] = shade * float(sm((1026 - base) / 12))
        fg[lo:] += sm((yy - base + 115) / 115)[:, :, None] * n.array([1, 3, 6], 'f')
        # Gabungkan subjek dengan latar senja
        g = n.uint8(n.clip(bg * ((1 - mask) * (1 - shadow))[:, :, None] + fg * mask[:, :, None], 0, 255))
        a.stdin.write(g.tobytes())
        p = n.hstack((f, g))
        p[masklab] = lab[masklab, :3]
        b.stdin.write(p.tobytes())
        if i in [0, 24, 42, 63, 78, 85, 180, 210, 235, 255, 276, 340]:
            end = min(1024, int(base) + 64)
            r.append(c.resize(g[end - 220:end, :440], (320, 160)))
    for z in [a, b]:
        z.stdin.close()
        assert z.wait() == 0

    def digest(x):
        return subprocess.check_output([ff.get_ffmpeg_exe(), '-loglevel', 'error', '-i', x, '-map', '0:a', '-c', 'copy', '-f', 'hash', '-'])
    for name in ['Edit', 'Before-After']:
        path = 'outputs/Naltech-Foto-Video-Studio-' + name + '.mp4'
        v = c.VideoCapture(path)
        assert v.get(7) == 363 and digest(path) == digest(src)
        v.set(1, 362)
        assert v.read()[0]
    c.imwrite('work/grid.jpg', n.vstack([n.hstack(r[i:i + 4]) for i in range(0, 12, 4)]))
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--reuse-masks', action='store_true', help='Gunakan mask yang sudah dihitung untuk video yang sama')
    args = parser.parse_args()
    src = str(args.video.resolve(strict=True))
    os.chdir(Path(__file__).resolve().parent)
    Path('work').mkdir(exist_ok=True)
    Path('outputs').mkdir(exist_ok=True)
    check = c.VideoCapture(src)
    if [round(check.get(i)) for i in (3, 4, 5, 7)] != [576, 1024, 30, 363]:
        raise ValueError('Preset khusus video 576 × 1024, 30 fps, 363 frame')
    check.release()
    if not args.reuse_masks:
        extract_masks(src)
    render(src)
    print('Selesai', Path('outputs').resolve())
