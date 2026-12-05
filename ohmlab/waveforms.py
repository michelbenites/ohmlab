import math

MAX_BREAKPOINTS = 200_000


class Sine:
    name = "sin"

    def __init__(self, args):
        if not 3 <= len(args) <= 6:
            raise ValueError("sin needs 3 to 6 values: vo va freq [td [theta [phase]]]")
        args = list(args) + [0.0] * (6 - len(args))
        self.offset, self.amplitude, self.freq, self.delay, self.damping, self.phase = args
        if self.freq < 0 or self.delay < 0:
            raise ValueError("sin frequency and delay can not be negative")

    def value(self, time):
        phase = math.radians(self.phase)
        if time <= self.delay:
            return self.offset + self.amplitude * math.sin(phase)
        t = time - self.delay
        decay = math.exp(-self.damping * t)
        return self.offset + self.amplitude * decay * math.sin(2 * math.pi * self.freq * t + phase)

    def breakpoints(self, tstop):
        return [self.delay] if 0 < self.delay < tstop else []


class Pulse:
    name = "pulse"

    def __init__(self, args):
        if not 2 <= len(args) <= 7:
            raise ValueError("pulse needs 2 to 7 values: v1 v2 [td [tr [tf [pw [per]]]]]")
        defaults = [0.0, 0.0, 0.0, 0.0, 0.0, math.inf, math.inf]
        values = list(args) + defaults[len(args):]
        self.v1, self.v2, self.delay, self.rise, self.fall, self.width, self.period = values
        if min(self.delay, self.rise, self.fall, self.width) < 0:
            raise ValueError("pulse times can not be negative")
        if self.period <= 0:
            raise ValueError("pulse period must be above zero")
        if self.rise + self.width + self.fall > self.period:
            raise ValueError("pulse rise + width + fall is longer than the period")

    def value(self, time):
        if time < self.delay:
            return self.v1
        t = time - self.delay
        if math.isfinite(self.period):
            t = math.fmod(t, self.period)
        if t < self.rise:
            return self.v1 + (self.v2 - self.v1) * t / self.rise
        t -= self.rise
        if t < self.width:
            return self.v2
        t -= self.width
        if t < self.fall:
            return self.v2 + (self.v1 - self.v2) * t / self.fall
        return self.v1

    def breakpoints(self, tstop):
        corners = [0.0, self.rise, self.rise + self.width, self.rise + self.width + self.fall]
        points = []
        start = self.delay
        while start < tstop and len(points) < MAX_BREAKPOINTS:
            points.extend(start + c for c in corners if 0 < start + c < tstop)
            if not math.isfinite(self.period):
                break
            start += self.period
        return points


class Pwl:
    name = "pwl"

    def __init__(self, args):
        if len(args) < 2 or len(args) % 2:
            raise ValueError("pwl needs pairs of values: t1 v1 t2 v2 ...")
        self.times = list(args[0::2])
        self.values = list(args[1::2])
        if self.times[0] < 0:
            raise ValueError("pwl times can not be negative")
        if any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise ValueError("pwl times must go up")

    def value(self, time):
        if time <= self.times[0]:
            return self.values[0]
        for k in range(1, len(self.times)):
            if time <= self.times[k]:
                t0, t1 = self.times[k - 1], self.times[k]
                v0, v1 = self.values[k - 1], self.values[k]
                return v0 + (v1 - v0) * (time - t0) / (t1 - t0)
        return self.values[-1]

    def breakpoints(self, tstop):
        return [t for t in self.times if 0 < t < tstop]


class Exp:
    name = "exp"

    def __init__(self, args):
        if not 4 <= len(args) <= 6:
            raise ValueError("exp needs 4 to 6 values: v1 v2 td1 tau1 [td2 [tau2]]")
        self.v1, self.v2, self.rise_delay, self.rise_tau = args[:4]
        self.fall_delay = args[4] if len(args) > 4 else math.inf
        self.fall_tau = args[5] if len(args) > 5 else self.rise_tau
        if self.rise_tau <= 0 or self.fall_tau <= 0:
            raise ValueError("exp time constants must be above zero")
        if self.rise_delay < 0 or self.fall_delay < self.rise_delay:
            raise ValueError("exp delays must be positive and td2 not before td1")

    def value(self, time):
        level = self.v1
        if time > self.rise_delay:
            level += (self.v2 - self.v1) * (1 - math.exp(-(time - self.rise_delay) / self.rise_tau))
        if time > self.fall_delay:
            level += (self.v1 - self.v2) * (1 - math.exp(-(time - self.fall_delay) / self.fall_tau))
        return level

    def breakpoints(self, tstop):
        return [t for t in (self.rise_delay, self.fall_delay) if 0 < t < tstop]


class Sffm:
    name = "sffm"

    def __init__(self, args):
        if len(args) != 5:
            raise ValueError("sffm needs 5 values: vo va fc mdi fs")
        self.offset, self.amplitude, self.carrier, self.index, self.signal = args
        if self.carrier < 0 or self.signal < 0:
            raise ValueError("sffm frequencies can not be negative")

    def value(self, time):
        inner = self.index * math.sin(2 * math.pi * self.signal * time)
        return self.offset + self.amplitude * math.sin(2 * math.pi * self.carrier * time + inner)

    def breakpoints(self, tstop):
        return []


WAVEFORMS = {cls.name: cls for cls in (Sine, Pulse, Pwl, Exp, Sffm)}
