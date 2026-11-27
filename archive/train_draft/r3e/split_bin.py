# split a gen .bin (+ .ids) into shards of N sequences: OUT_k.bin / OUT_k.bin.ids
import sys, struct
inp, outp, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
ids = [l for l in open(inp + '.ids') if l.strip()]
f = open(inp, 'rb'); k = 0; i = 0; fo = fi = None
while True:
    h = f.read(4)
    if not h: break
    n, = struct.unpack('<i', h); body = f.read(4 * n)
    if i % N == 0:
        if fo: fo.close(); fi.close()
        fo = open(f'{outp}_{k}.bin', 'wb'); fi = open(f'{outp}_{k}.bin.ids', 'w'); print(f'{outp}_{k}.bin'); k += 1
    fo.write(h + body); fi.write(ids[i]); i += 1
fo.close(); fi.close()
