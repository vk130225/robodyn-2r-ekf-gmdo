"""
hw_link.py - hardware side of RoboDyn Studio's "Live hardware" tab.

 * XInput gamepad reader (Xbox 360-compatible pad, slot 0)
 * JointMap      : motor steps  <->  joint angles (steps/rev, microstepping, gear ratio, direction, zero pose)
 * SerialLink    : background thread talking to nema17_arm.ino (or a built-in virtual Nano), keeps a history
                   for live plots, repeats jog commands, streams trajectories (T packets) and ends with G = hold.
"""
import collections
import ctypes
import math
import threading
import time

import numpy as np

VIRTUAL = 'VIRTUAL (no hardware)'
ENC_COUNTS = 1024            # AS5600 analog OUT -> Nano 10-bit ADC
HARD_MAX = 1200.0            # firmware absolute speed cap [steps/s]

# ---------------------------------------------------------------- gamepad (XInput)
BTN = dict(UP=0x0001, DOWN=0x0002, LEFT=0x0004, RIGHT=0x0008, START=0x0010, BACK=0x0020,
           LS=0x0040, RS=0x0080, LB=0x0100, RB=0x0200, A=0x1000, B=0x2000, X=0x4000, Y=0x8000)


class _GP(ctypes.Structure):
    _fields_ = [('b', ctypes.c_ushort), ('lt', ctypes.c_ubyte), ('rt', ctypes.c_ubyte),
                ('lx', ctypes.c_short), ('ly', ctypes.c_short), ('rx', ctypes.c_short), ('ry', ctypes.c_short)]


class _ST(ctypes.Structure):
    _fields_ = [('pkt', ctypes.c_uint), ('g', _GP)]


_xinput = None
for _dll in ('xinput1_4', 'xinput9_1_0', 'xinput1_3'):
    try:
        _xinput = getattr(ctypes.windll, _dll)
        break
    except (OSError, AttributeError):
        continue


def read_pad(slot=0):
    """Returns the raw XInput gamepad struct, or None if no controller."""
    if _xinput is None:
        return None
    s = _ST()
    return s.g if _xinput.XInputGetState(slot, ctypes.byref(s)) == 0 else None


def stick(v, dead=8000):
    """-32768..32767 -> -1..1 with dead zone and rescale."""
    if abs(v) < dead:
        return 0.0
    return max(-1.0, min(1.0, (abs(v) - dead) / (32767 - dead))) * (1 if v > 0 else -1)


def trigger(v, dead=15):
    return 0.0 if v < dead else (v - dead) / (255 - dead)


# ---------------------------------------------------------------- joint mapping
class JointMap:
    def __init__(self, steps_rev=200, micro=(1, 1), gear=(1.0, 1.0), sign=(1, 1), q_zero=(0.0, 0.0), enc_sign=(1, 1)):
        self.steps_rev = steps_rev
        self.micro = np.array(micro, float)
        self.gear = np.array(gear, float)
        self.sign = np.array(sign, float)
        self.q_zero = np.array(q_zero, float)      # joint angles [rad] when step counters read 0
        self.enc_sign = np.array(enc_sign, float)

    @property
    def spr(self):
        """motor steps per joint revolution."""
        return self.steps_rev * self.micro * self.gear

    def steps_to_q(self, p):
        return self.q_zero + self.sign * np.asarray(p, float) * 2 * np.pi / self.spr

    def q_to_steps(self, q):
        return (np.asarray(q, float) - self.q_zero) * self.spr / (2 * np.pi) * self.sign

    def qd_to_sps(self, qd):
        return np.asarray(qd, float) * self.spr / (2 * np.pi) * self.sign

    def enc_to_q(self, enc_acc, enc_zero):
        """encoders measure the joint (output) angle directly."""
        return self.q_zero + self.enc_sign * (np.asarray(enc_acc, float) - enc_zero) * 2 * np.pi / ENC_COUNTS


# ---------------------------------------------------------------- virtual Nano (same protocol as nema17_arm.ino)
class VirtualNano:
    """Line-level emulation of nema17_arm.ino so the whole tab works without hardware."""

    def __init__(self):
        self.pos = np.zeros(2); self.cur = np.zeros(2); self.mode = 0
        self.tgtV = np.zeros(2); self.trkP = np.zeros(2); self.trkV = np.zeros(2); self.tgtP = np.zeros(2)
        self.vmax, self.acc = 800.0, 1500.0
        self.last_cmd = 0.0; self.t = time.time(); self.t_rep = 0.0
        self.out = 'READY ARM (virtual)\n'; self.inbuf = ''
        self.in_waiting = 0
        self.enc_off = np.array([311.0, 742.0])          # arbitrary magnet mounting offsets

    def write(self, data):
        self.inbuf += data.decode(errors='ignore')
        while '\n' in self.inbuf:
            ln, self.inbuf = self.inbuf.split('\n', 1)
            self._handle(ln.strip())

    def _nums(self, s):
        try:
            return [float(x) for x in s.split(',') if x.strip()]
        except ValueError:
            return []

    def _handle(self, ln):
        if not ln:
            return
        c, v = ln[0], self._nums(ln[1:])
        now = time.time()
        if c == 'V' and v:
            self.mode = 0; self.tgtV = np.clip(np.array((v + [0])[:2]), -HARD_MAX, HARD_MAX); self.last_cmd = now
        elif c == 'G' and len(v) >= 2:
            if self.mode != 1:
                self.cur[:] = 0; self.tgtP = np.round(self.pos)
            self.mode = 1; self.tgtP = np.array(v[:2])
        elif c == 'M' and len(v) >= 2:
            if self.mode != 1:
                self.cur[:] = 0; self.tgtP = np.round(self.pos)
            self.mode = 1; self.tgtP = self.tgtP + np.array(v[:2])
        elif c == 'T' and len(v) >= 4:
            self.mode = 2; self.trkP = np.array(v[:2]); self.trkV = np.array(v[2:4]); self.last_cmd = now
        elif c == 'S':
            self.mode = 0; self.tgtV[:] = 0; self.last_cmd = 0
        elif c == 'Z':
            idx = [0] if ln[1:2] == '1' else [1] if ln[1:2] == '2' else [0, 1]
            for i in idx:
                self.pos[i] = 0; self.tgtP[i] = 0
        elif c == 'R' and len(v) >= 2:
            self.pos = np.array(v[:2]); self.tgtP = np.round(self.pos)
        elif c == 'F' and len(v) >= 2:
            self.vmax, self.acc = min(max(v[0], 10), HARD_MAX), min(max(v[1], 10), 20000)

    def _update(self):
        now = time.time(); dt = min(now - self.t, 0.1); self.t = now
        if self.mode != 1 and self.last_cmd and now - self.last_cmd > 0.3:
            self.mode = 0; self.tgtV[:] = 0; self.last_cmd = 0
        if self.mode == 0:
            tgt = self.tgtV if self.last_cmd else np.zeros(2); acc = self.acc
        elif self.mode == 2:
            pref = self.trkP + self.trkV * (now - self.last_cmd)
            tgt = np.clip(self.trkV + 8.0 * (pref - self.pos), -HARD_MAX, HARD_MAX); acc = 4000.0
        else:
            d = self.tgtP - self.pos
            tgt = np.sign(d) * np.minimum(self.vmax, np.sqrt(2 * self.acc * np.abs(d))); acc = self.acc
        self.cur += np.clip(tgt - self.cur, -acc * dt, acc * dt)
        self.pos += self.cur * dt
        if self.mode == 1:
            done = np.abs(self.tgtP - self.pos) < 0.5
            self.pos[done] = self.tgtP[done]; self.cur[done] = 0
        if now - self.t_rep >= 0.05:
            self.t_rep = now
            p = np.round(self.pos).astype(int)
            e = np.mod(np.round(self.enc_off + self.pos * ENC_COUNTS / 200 + np.random.normal(0, 0.6, 2)), ENC_COUNTS).astype(int)
            self.out += f'P{p[0]},{p[1]} S{int(self.cur[0])},{int(self.cur[1])} E{e[0]},{e[1]} M{self.mode}\n'
        self.in_waiting = len(self.out)

    def read(self, n):
        s, self.out = self.out[:n], self.out[n:]
        return s.encode()

    def poll(self):
        self._update()

    def close(self):
        pass


# ---------------------------------------------------------------- serial link (background thread)
class SerialLink:
    HIST_S = 30.0

    def __init__(self):
        self.lock = threading.Lock()
        self.ser = None
        self.port = None
        self.virtual = False
        self.alive = False
        self.thread = None
        self.error = ''
        self.ready_at = 0.0
        self.last_rx = 0.0
        self.rx = ''
        self.outq = collections.deque()
        self.pos = np.zeros(2, int); self.spd = np.zeros(2, int); self.enc_raw = np.zeros(2, int); self.mode = 0
        self.enc_acc = np.zeros(2); self.enc_last = None
        self.jog = np.zeros(2); self.jog_zero_sends = 0
        self.cmd_steps = np.full(2, np.nan)
        self.play_plan = None; self.play_t0 = 0.0; self.play_done_cb = None; self.play_last = 0.0
        self.hist = collections.deque(maxlen=int(self.HIST_S * 20) + 50)
        self.t0 = time.time()

    # ------------------------------------------------ connection
    @staticmethod
    def ports():
        out = []
        try:
            from serial.tools import list_ports
            out = [f'{p.device} - {p.description}' for p in list_ports.comports()]
        except Exception:
            pass
        return out + [VIRTUAL]

    @property
    def connected(self):
        return self.alive and (self.virtual or self.ser is not None)

    @property
    def nano_ok(self):
        return self.connected and time.time() - self.last_rx < 1.0

    def connect(self, port):
        self.disconnect()
        self.error = ''
        self.virtual = port.startswith('VIRTUAL')
        if self.virtual:
            self.ser = VirtualNano(); self.ready_at = time.time() + 0.2
        else:
            import serial
            dev = port.split(' - ')[0].strip()
            self.ser = serial.Serial(dev, 115200, timeout=0)
            self.ready_at = time.time() + 2.0               # Nano auto-resets when the port opens
        self.port = port
        self.rx = ''; self.enc_last = None; self.enc_acc[:] = 0; self.last_rx = 0
        self.hist.clear(); self.t0 = time.time()
        self.alive = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def disconnect(self):
        if not self.alive:
            return
        try:
            self._write('S\n')
        except Exception:
            pass
        self.alive = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        try:
            self.ser.close()
        except Exception:
            pass
        self.ser = None; self.port = None; self.play_plan = None

    # ------------------------------------------------ commands (UI thread)
    def send(self, line):
        self.outq.append(line if line.endswith('\n') else line + '\n')

    def set_jog(self, v1, v2):
        v = np.array([v1, v2], float)
        with self.lock:
            if np.any(v != 0):
                self.play_plan = None
                self.cmd_steps[:] = np.nan
                self.jog_zero_sends = 3
            self.jog = v

    def goto(self, p1, p2):
        self.stop_play()
        self.cmd_steps = np.array([p1, p2], float)
        self.send(f'G{int(round(p1))},{int(round(p2))}')

    def move_rel(self, d1, d2):
        self.stop_play()
        base = np.where(np.isnan(self.cmd_steps), self.pos, self.cmd_steps)
        self.cmd_steps = base + np.array([d1, d2], float)
        self.send(f'M{int(round(d1))},{int(round(d2))}')

    def stop(self):
        with self.lock:
            self.play_plan = None; self.jog[:] = 0; self.jog_zero_sends = 0
            self.cmd_steps[:] = np.nan
        self.outq.clear()
        self.send('S')

    def stop_play(self):
        with self.lock:
            self.play_plan = None

    def zero(self, which=0):
        self.send('Z' if which == 0 else f'Z{which}')

    def resync(self, p1, p2):
        self.send(f'R{int(round(p1))},{int(round(p2))}')

    def set_p2p(self, vmax, acc):
        self.send(f'F{vmax:g},{acc:g}')

    def play(self, t, P, V, done_cb=None):
        """Stream a trajectory: t (N,), P steps (N,2), V steps/s (N,2). Ends with G final -> hold."""
        with self.lock:
            self.jog[:] = 0; self.jog_zero_sends = 0
            self.play_plan = (np.asarray(t, float), np.asarray(P, float), np.asarray(V, float))
            self.play_t0 = time.time(); self.play_done_cb = done_cb; self.play_last = 0.0

    @property
    def playing(self):
        return self.play_plan is not None

    def play_progress(self):
        pl = self.play_plan
        if pl is None:
            return None
        return min(1.0, (time.time() - self.play_t0) / max(pl[0][-1], 1e-6))

    def history(self):
        with self.lock:
            return np.array(self.hist) if self.hist else np.zeros((0, 11))

    # ------------------------------------------------ thread
    def _write(self, s):
        if self.ser is not None:
            self.ser.write(s.encode())

    def _parse(self, ln):
        try:
            parts = ln.split()
            p = [int(x) for x in parts[0][1:].split(',')]
            s = [int(x) for x in parts[1][1:].split(',')]
            e = [int(x) for x in parts[2][1:].split(',')] if len(parts) > 2 else [0, 0]
            m = int(parts[3][1:]) if len(parts) > 3 else 0
        except (ValueError, IndexError):
            return
        e = np.array(e, float)
        if self.enc_last is None:
            self.enc_acc = e.copy()
        else:
            d = e - self.enc_last
            d[d > ENC_COUNTS / 2] -= ENC_COUNTS; d[d < -ENC_COUNTS / 2] += ENC_COUNTS
            self.enc_acc = self.enc_acc + d
        self.enc_last = e
        with self.lock:
            self.pos = np.array(p); self.spd = np.array(s); self.enc_raw = e.astype(int); self.mode = m
            self.last_rx = time.time()
            c = self.cmd_steps
            self.hist.append((self.last_rx - self.t0, p[0], p[1], s[0], s[1], self.enc_acc[0], self.enc_acc[1], m,
                              c[0], c[1], 1.0 if self.play_plan is not None else 0.0))

    def _run(self):
        last_jog = 0.0
        while self.alive:
            now = time.time()
            try:
                if self.virtual:
                    self.ser.poll()
                n = self.ser.in_waiting
                if n:
                    self.rx += self.ser.read(n).decode(errors='ignore')
                    *lines, self.rx = self.rx.split('\n')
                    for ln in lines:
                        ln = ln.strip()
                        if ln.startswith('P'):
                            self._parse(ln)
                if now >= self.ready_at:
                    while self.outq:
                        self._write(self.outq.popleft())
                    done_cb = None
                    with self.lock:
                        pl = self.play_plan
                        if pl is not None:
                            t, P, V = pl
                            tp = now - self.play_t0
                            if tp >= t[-1]:
                                self.play_plan = None
                                self.cmd_steps = P[-1].copy()
                                self._write(f'G{int(round(P[-1, 0]))},{int(round(P[-1, 1]))}\n')
                                done_cb = self.play_done_cb
                            elif now - self.play_last >= 0.025:
                                self.play_last = now
                                p = [np.interp(tp, t, P[:, j]) for j in range(2)]
                                v = [np.interp(tp, t, V[:, j]) for j in range(2)]
                                self.cmd_steps = np.array(p)
                                self._write(f'T{p[0]:.1f},{p[1]:.1f},{v[0]:.1f},{v[1]:.1f}\n')
                        elif now - last_jog >= 0.04:
                            if np.any(self.jog != 0):
                                self._write(f'V{int(self.jog[0])},{int(self.jog[1])}\n'); last_jog = now
                            elif self.jog_zero_sends > 0:
                                self._write('V0,0\n'); self.jog_zero_sends -= 1; last_jog = now
                    if done_cb is not None:
                        try:
                            done_cb()
                        except Exception:
                            pass
            except Exception as ex:  # noqa  (unplugged cable etc.)
                self.error = str(ex)
                self.alive = False
                try:
                    self.ser.close()
                except Exception:
                    pass
                self.ser = None
                break
            time.sleep(0.01)
