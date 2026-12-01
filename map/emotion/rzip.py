"""Read members of a remote zip via HTTP Range requests (no full download). Runs on CPU.
python rzip.py list URL OUT.json
python rzip.py get URL OUT_DIR NAME_SUBSTR [MAX]   (extract members whose name contains NAME_SUBSTR)
"""
import sys, io, os, json, zipfile, urllib.request


class HTTPFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url; self.pos = 0
        r = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60)
        self.size = int(r.headers["Content-Length"]); self.cache = {}
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off); return self.pos
    def read(self, n=-1):
        if n is None or n < 0: n = self.size - self.pos
        if n == 0 or self.pos >= self.size: return b""
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        for k in range(5):
            try:
                data = urllib.request.urlopen(req, timeout=120).read(); break
            except Exception:
                if k == 4: raise
        self.pos += len(data); return data
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)


if __name__ == "__main__":
    cmd, url = sys.argv[1], sys.argv[2]
    z = zipfile.ZipFile(io.BufferedReader(HTTPFile(url), buffer_size=1 << 20))
    if cmd == "list":
        info = [(i.filename, i.file_size, i.compress_size) for i in z.infolist()]
        json.dump(info, open(sys.argv[3], "w")); print(len(info), "members"); print("\n".join(f"{a} {b}" for a, b, c in info[:40]))
    else:
        out, sub = sys.argv[3], sys.argv[4]; mx = int(sys.argv[5]) if len(sys.argv) > 5 else 10 ** 9
        os.makedirs(out, exist_ok=True); n = 0
        for i in z.infolist():
            if sub in i.filename and not i.is_dir():
                dst = os.path.join(out, i.filename.replace("/", "__"))
                if not os.path.exists(dst):
                    with open(dst + ".part", "wb") as f: f.write(z.read(i))
                    os.rename(dst + ".part", dst)
                n += 1
                if n % 100 == 0: print(n, i.filename, flush=True)
                if n >= mx: break
        print("got", n)
