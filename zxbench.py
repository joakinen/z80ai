#!/usr/bin/env python3
"""
Minimal Z80 interpreter to test and time the ZX Spectrum build without an
emulator. It loads the CODE block of a .TAP, stubs the ROM calls the chat
uses (RST 10h, KEY-INPUT, CLS, CHAN-OPEN), types the given questions and
counts T-states from ENTER to the next prompt. Timings assume a 3.5 MHz
48K without memory contention, so a real machine is somewhat slower.

    ./zxbench.py CHAT.TAP "hello" "are you a robot"
"""
import sys

SZ = [0] * 256
for i in range(256):
    SZ[i] = (i & 0xA8) | (0x40 if i == 0 else 0) | (0 if bin(i).count("1") & 1 else 4)

class CPU:
    def __init__(self, mem):
        self.m = mem
        self.a = self.f = self.b = self.c = self.d = self.e = self.h = self.l = 0
        self.ix = self.iy = 0
        self.sp = 0xFF00; self.pc = 0
        self.t = 0
        self.af_ = 0
        self.iff = 0
        self.salida = []
        self.teclas = []
        self.hooks = {}

    # 16-bit registers
    def g16(self, i):
        return [(self.b << 8) | self.c, (self.d << 8) | self.e, (self.h << 8) | self.l, self.sp][i]
    def s16(self, i, v):
        v &= 0xFFFF
        if i == 0: self.b, self.c = v >> 8, v & 255
        elif i == 1: self.d, self.e = v >> 8, v & 255
        elif i == 2: self.h, self.l = v >> 8, v & 255
        else: self.sp = v
    @property
    def hl(self): return (self.h << 8) | self.l
    def rb(self, a): return self.m[a & 0xFFFF]
    def wb(self, a, v):
        a &= 0xFFFF
        if a >= 0x4000: self.m[a] = v & 255
    def rw(self, a): return self.rb(a) | (self.rb(a + 1) << 8)
    def ww(self, a, v): self.wb(a, v & 255); self.wb(a + 1, v >> 8)
    def push(self, v): self.sp = (self.sp - 2) & 0xFFFF; self.ww(self.sp, v)
    def pop(self):
        v = self.rw(self.sp); self.sp = (self.sp + 2) & 0xFFFF; return v
    def n8(self):
        v = self.m[self.pc]; self.pc = (self.pc + 1) & 0xFFFF; return v
    def n16(self):
        v = self.rw(self.pc); self.pc = (self.pc + 2) & 0xFFFF; return v
    def d8(self):
        v = self.n8(); return v - 256 if v > 127 else v

    # 8-bit registers by index (6 = (HL) or (IX+d))
    def gr(self, i, ea=None):
        if i == 6: return self.rb(self.hl if ea is None else ea)
        return [self.b, self.c, self.d, self.e, self.h, self.l, None, self.a][i]
    def sr(self, i, v, ea=None):
        v &= 255
        if i == 0: self.b = v
        elif i == 1: self.c = v
        elif i == 2: self.d = v
        elif i == 3: self.e = v
        elif i == 4: self.h = v
        elif i == 5: self.l = v
        elif i == 6: self.wb(self.hl if ea is None else ea, v)
        else: self.a = v

    def alu(self, op, v):
        a = self.a; c = self.f & 1
        if op in (0, 1):  # ADD, ADC
            r = a + v + (c if op == 1 else 0)
            self.f = (SZ[r & 255] & ~4) | (1 if r > 255 else 0) | (4 if ((a ^ ~v) & (a ^ r) & 0x80) else 0) | ((a ^ v ^ r) & 0x10)
            self.a = r & 255
        elif op in (2, 3, 7):  # SUB, SBC, CP
            r = a - v - (c if op == 3 else 0)
            self.f = (SZ[r & 255] & ~4) | 2 | (1 if r < 0 else 0) | (4 if ((a ^ v) & (a ^ r) & 0x80) else 0) | ((a ^ v ^ r) & 0x10)
            if op != 7: self.a = r & 255
        elif op == 4: self.a = a & v; self.f = SZ[self.a] | 0x10
        elif op == 5: self.a = a ^ v; self.f = SZ[self.a]
        elif op == 6: self.a = a | v; self.f = SZ[self.a]

    def cond(self, cc):
        f = self.f
        return [not f & 0x40, f & 0x40, not f & 1, f & 1, not f & 4, f & 4, not f & 0x80, f & 0x80][cc]

    def run(self, limit=10**12):
        while self.t < limit:
            if self.pc in self.hooks:
                if self.hooks[self.pc](self) == "stop": return
                continue
            self.step()

    def step(self):
        op = self.n8()
        x, y, z = op >> 6, (op >> 3) & 7, op & 7
        p, q = y >> 1, y & 1
        if op == 0xCB: return self.cb(None)
        if op == 0xED: return self.ed()
        if op in (0xDD, 0xFD): return self.idx(op)
        if x == 1:
            if op == 0x76: raise RuntimeError("HALT")
            self.sr(y, self.gr(z)); self.t += 7 if (y == 6 or z == 6) else 4; return
        if x == 2:
            self.alu(y, self.gr(z)); self.t += 7 if z == 6 else 4; return
        if x == 0:
            if z == 0:
                if y == 0: self.t += 4
                elif y == 1: self.af_, self.a, self.f = (self.a << 8) | self.f, self.af_ >> 8, self.af_ & 255; self.t += 4
                elif y == 2:
                    d = self.d8(); self.b = (self.b - 1) & 255
                    if self.b: self.pc = (self.pc + d) & 0xFFFF; self.t += 13
                    else: self.t += 8
                elif y == 3: d = self.d8(); self.pc = (self.pc + d) & 0xFFFF; self.t += 12
                else:
                    d = self.d8()
                    if self.cond(y - 4): self.pc = (self.pc + d) & 0xFFFF; self.t += 12
                    else: self.t += 7
                return
            if z == 1:
                if q == 0: self.s16(p, self.n16()); self.t += 10
                else:
                    a, v = self.hl, self.g16(p); r = a + v
                    self.f = (self.f & 0xC4) | (1 if r > 0xFFFF else 0) | ((a ^ v ^ r) >> 8 & 0x10)
                    self.s16(2, r); self.t += 11
                return
            if z == 2:
                if op == 0x02: self.wb(self.g16(0), self.a); self.t += 7
                elif op == 0x12: self.wb(self.g16(1), self.a); self.t += 7
                elif op == 0x0A: self.a = self.rb(self.g16(0)); self.t += 7
                elif op == 0x1A: self.a = self.rb(self.g16(1)); self.t += 7
                elif op == 0x22: self.ww(self.n16(), self.hl); self.t += 16
                elif op == 0x2A: self.s16(2, self.rw(self.n16())); self.t += 16
                elif op == 0x32: self.wb(self.n16(), self.a); self.t += 13
                elif op == 0x3A: self.a = self.rb(self.n16()); self.t += 13
                return
            if z == 3:
                self.s16(p, self.g16(p) + (1 if q == 0 else -1)); self.t += 6; return
            if z in (4, 5):
                v = self.gr(y); r = (v + (1 if z == 4 else -1)) & 255
                self.sr(y, r)
                if z == 4: self.f = (self.f & 1) | (SZ[r] & ~4) | (4 if r == 0x80 else 0) | (0x10 if (r & 15) == 0 else 0)
                else: self.f = (self.f & 1) | (SZ[r] & ~4) | 2 | (4 if r == 0x7F else 0) | (0x10 if (r & 15) == 15 else 0)
                self.t += 11 if y == 6 else 4; return
            if z == 6: self.sr(y, self.n8()); self.t += 10 if y == 6 else 7; return
            if z == 7:
                a = self.a
                if y == 0: c = a >> 7; self.a = ((a << 1) | c) & 255; self.f = (self.f & 0xC4) | c
                elif y == 1: c = a & 1; self.a = (a >> 1) | (c << 7); self.f = (self.f & 0xC4) | c
                elif y == 2: c = a >> 7; self.a = ((a << 1) | (self.f & 1)) & 255; self.f = (self.f & 0xC4) | c
                elif y == 3: c = a & 1; self.a = (a >> 1) | ((self.f & 1) << 7); self.f = (self.f & 0xC4) | c
                elif y == 5: self.a = a ^ 255; self.f |= 0x12
                elif y == 6: self.f = (self.f & 0xC4) | 1
                elif y == 7: self.f = (self.f & 0xC4) | ((self.f & 1) << 4) | ((self.f & 1) ^ 1)
                else: raise RuntimeError("DAA")
                self.t += 4; return
        # x == 3
        if z == 0:
            if self.cond(y): self.pc = self.pop(); self.t += 11
            else: self.t += 5
            return
        if z == 1:
            if q == 0:
                v = self.pop()
                if p == 3: self.a, self.f = v >> 8, v & 255
                else: self.s16(p, v)
                self.t += 10
            elif p == 0: self.pc = self.pop(); self.t += 10
            elif p == 1:  # EXX
                raise RuntimeError("EXX")
            elif p == 2: self.pc = self.hl; self.t += 4
            else: self.sp = self.hl; self.t += 6
            return
        if z == 2:
            a = self.n16()
            if self.cond(y): self.pc = a
            self.t += 10; return
        if z == 3:
            if y == 0: self.pc = self.n16(); self.t += 10
            elif y == 2: self.n8(); self.t += 11
            elif y == 4:
                v = self.rw(self.sp); self.ww(self.sp, self.hl); self.s16(2, v); self.t += 19
            elif y == 5: d, h = self.g16(1), self.hl; self.s16(1, h); self.s16(2, d); self.t += 4
            elif y == 6: self.iff = 0; self.t += 4
            elif y == 7: self.iff = 1; self.t += 4
            else: raise RuntimeError(f"op {op:02X}")
            return
        if z == 4:
            a = self.n16()
            if self.cond(y): self.push(self.pc); self.pc = a; self.t += 17
            else: self.t += 10
            return
        if z == 5:
            if q == 0:
                v = (self.a << 8 | self.f) if p == 3 else self.g16(p)
                self.push(v); self.t += 11
            elif p == 0:
                a = self.n16(); self.push(self.pc); self.pc = a; self.t += 17
            else: raise RuntimeError(f"op {op:02X}")
            return
        if z == 6: self.alu(y, self.n8()); self.t += 7; return
        if z == 7: self.push(self.pc); self.pc = y * 8; self.t += 11; return

    def cb(self, ea, reg_idx=False):
        op = self.n8()
        x, y, z = op >> 6, (op >> 3) & 7, op & 7
        if ea is not None: z = 6
        v = self.gr(z, ea)
        if x == 0:
            c0 = self.f & 1
            if y == 0: c = v >> 7; r = (v << 1 | c) & 255
            elif y == 1: c = v & 1; r = v >> 1 | c << 7
            elif y == 2: c = v >> 7; r = (v << 1 | c0) & 255
            elif y == 3: c = v & 1; r = v >> 1 | c0 << 7
            elif y == 4: c = v >> 7; r = (v << 1) & 255
            elif y == 5: c = v & 1; r = v >> 1 | (v & 0x80)
            elif y == 6: c = v >> 7; r = (v << 1 | 1) & 255
            else: c = v & 1; r = v >> 1
            self.sr(z, r, ea); self.f = SZ[r] | c
        elif x == 1:
            self.f = (self.f & 1) | 0x10 | (0 if v >> y & 1 else 0x44) | (v & (0x80 if y == 7 else 0))
        elif x == 2: self.sr(z, v & ~(1 << y), ea)
        else: self.sr(z, v | (1 << y), ea)
        self.t += (20 if ea is not None else 15 if z == 6 else 8) - (4 if x == 1 and ea is None and z == 6 else 0)

    def ed(self):
        op = self.n8()
        x, y, z = op >> 6, (op >> 3) & 7, op & 7
        p, q = y >> 1, y & 1
        if x == 1 and z == 2:
            a, v, c = self.hl, self.g16(p), self.f & 1
            if q == 0:
                r = a - v - c
                self.f = 2 | (1 if r < 0 else 0) | ((r >> 8) & 0xA8) | (0x40 if (r & 0xFFFF) == 0 else 0) | (4 if ((a ^ v) & (a ^ r) & 0x8000) else 0) | ((a ^ v ^ r) >> 8 & 0x10)
            else:
                r = a + v + c
                self.f = (1 if r > 0xFFFF else 0) | ((r >> 8) & 0xA8) | (0x40 if (r & 0xFFFF) == 0 else 0) | (4 if ((a ^ ~v) & (a ^ r) & 0x8000) else 0) | ((a ^ v ^ r) >> 8 & 0x10)
            self.s16(2, r); self.t += 15; return
        if x == 1 and z == 3:
            a = self.n16()
            if q == 0: self.ww(a, self.g16(p))
            else: self.s16(p, self.rw(a))
            self.t += 20; return
        if op == 0x44:
            v = self.a; self.a = 0; self.alu(2, v); self.t += 8; return
        if op == 0xB0:  # LDIR
            while True:
                self.wb(self.g16(1), self.rb(self.hl))
                self.s16(2, self.hl + 1); self.s16(1, self.g16(1) + 1); self.s16(0, self.g16(0) - 1)
                if self.g16(0) == 0: self.t += 16; break
                self.t += 21
            self.f &= ~0x16; return
        if op == 0xB8:  # LDDR
            while True:
                self.wb(self.g16(1), self.rb(self.hl))
                self.s16(2, self.hl - 1); self.s16(1, self.g16(1) - 1); self.s16(0, self.g16(0) - 1)
                if self.g16(0) == 0: self.t += 16; break
                self.t += 21
            self.f &= ~0x16; return
        raise RuntimeError(f"ED {op:02X} at {self.pc-2:04X}")

    def idx(self, pre):
        nom = "ix" if pre == 0xDD else "iy"
        op = self.n8()
        R = getattr(self, nom)
        def S(v): setattr(self, nom, v & 0xFFFF)
        if op == 0x21: S(self.n16()); self.t += 14; return
        if op == 0x2A: S(self.rw(self.n16())); self.t += 20; return
        if op == 0x22: self.ww(self.n16(), R); self.t += 20; return
        if op == 0x23: S(R + 1); self.t += 10; return
        if op == 0x2B: S(R - 1); self.t += 10; return
        if op == 0xE5: self.push(R); self.t += 15; return
        if op == 0xE1: S(self.pop()); self.t += 14; return
        if op == 0xE9: self.pc = R; self.t += 8; return
        if op == 0xF9: self.sp = R; self.t += 10; return
        if op == 0xE3: v = self.rw(self.sp); self.ww(self.sp, R); S(v); self.t += 23; return
        if op in (0x09, 0x19, 0x29, 0x39):
            v = R if op == 0x29 else self.g16(op >> 4)
            r = R + v; self.f = (self.f & 0xC4) | (1 if r > 0xFFFF else 0); S(r); self.t += 15; return
        if op == 0xCB:
            d = self.d8(); return self.cb((R + d) & 0xFFFF)
        x, y, z = op >> 6, (op >> 3) & 7, op & 7
        if x == 1 and (y == 6) != (z == 6):
            ea = (R + self.d8()) & 0xFFFF
            if z == 6: self.sr(y, self.rb(ea))
            else: self.wb(ea, self.gr(z))
            self.t += 19; return
        if x == 2 and z == 6:
            self.alu(y, self.rb((R + self.d8()) & 0xFFFF)); self.t += 19; return
        if op == 0x36:
            ea = (R + self.d8()) & 0xFFFF; self.wb(ea, self.n8()); self.t += 19; return
        if op in (0x34, 0x35):
            ea = (R + self.d8()) & 0xFFFF; v = (self.rb(ea) + (1 if op == 0x34 else -1)) & 255
            self.wb(ea, v); self.f = (self.f & 1) | (SZ[v] & ~4); self.t += 23; return
        raise RuntimeError(f"{nom} {op:02X} at {self.pc-2:04X}")


def load_tap(path):
    d = open(path, "rb").read(); i = 0; blocks = []
    while i < len(d):
        n = d[i] | d[i + 1] << 8; blocks.append(d[i + 2:i + 2 + n]); i += 2 + n
    hdr = [b for b in blocks if b[0] == 0 and b[1] == 3][-1]
    start = hdr[14] | hdr[15] << 8
    data = blocks[blocks.index(hdr) + 1][1:-1]
    return start, data


def converse(path, questions, verbose=True):
    start, data = load_tap(path)
    mem = bytearray(65536)
    if start + len(data) > 65536:
        print(f"WARNING: {len(data)} bytes from {start:04X} run past 0xFFFF; truncated")
        data = data[:65536 - start]
    mem[start:start + len(data)] = data
    cpu = CPU(mem); cpu.pc = start; cpu.sp = start - 2; cpu.iy = 0x5C3A
    mem[start - 2] = 0; mem[start - 1] = 0  # returning to 0 ends the run
    for i in range(0x4000): mem[i] = 0xC9
    queue = []
    for p in questions: queue += [ord(c) for c in p] + [13]
    marks = {}
    state = {"question": 0, "t0": None, "letras": 0, "results": [], "current": ""}
    def ret(c): c.pc = c.pop(); c.t += 10
    def rst10(c):
        ch = c.a
        if state["t0"] is not None and not state.get("closed"):
            if ch == 13 and state["current"]:
                state["closed"] = True; state["t1"] = c.t
            elif ch != 13:
                state["current"] += chr(ch)
        if c.iy != 0x5C3A: raise RuntimeError(f"RST 10 with IY={c.iy:04X}")
        ret(c)
    def key_input(c):
        if state["t0"] is not None:
            end = state.get("t1") or c.t
            state["results"].append((questions[state["question"]], state["current"], end - state["t0"]))
            state["question"] += 1; state["t0"] = None; state["current"] = ""
            state["closed"] = False; state["t1"] = None
        if not queue: return "stop"
        if c.iy != 0x5C3A: raise RuntimeError(f"KEY-INPUT with IY={c.iy:04X}")
        k = queue.pop(0); c.a = k; c.f |= 1
        if k == 13: state["t0"] = c.t  # timing starts at ENTER
        ret(c)
    cpu.hooks = {0x10: rst10, 0x10A8: key_input, 0x0DAF: ret, 0x1601: ret, 0: lambda c: "stop"}
    cpu.run()
    for q, answer, t in state["results"]:
        n = max(len(answer), 1)
        if verbose:
            print(f"{q!r:34} -> {answer!r:12} {t/3.5e6:6.1f} s  ({t/3.5e6/(n+1):.2f} s per step)")
    return state["results"]


if __name__ == "__main__":
    converse(sys.argv[1], sys.argv[2:])
