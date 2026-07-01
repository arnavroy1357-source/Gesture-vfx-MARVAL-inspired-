"""
vfx_engine.py  
"""

import cv2
import numpy as np
import math
import time
import random
from collections import deque


# Colour palette
COLORS = {
    "cyan":       (255, 230,  50),
    "electric":   (255, 200,  30),
    "gold":       ( 20, 180, 255),
    "scarlet":    ( 30,  30, 220),
    "violet":     (200,  60, 180),
    "green":      ( 30, 220,  80),
    "white":      (255, 255, 255),
    "orange":     (  0, 140, 255),
    "repulsor":   (255, 220, 120),
    "web":        (210, 210, 210),
    "cosmic":     (255,  80, 200),
    "plasma":     ( 60, 255, 220),
    "ice":        (255, 220, 180),
    "fire":       (  0,  80, 255),
    "dark":       (120,   0, 180),
    "teal":       (200, 220,  20),
    "pink":       (200,  80, 255),
    "lime":       ( 30, 255, 100),
    "void":       ( 90,   0,  60),   # Loki / dark magic
    "nature":     ( 40, 180,  40),   # Groot bark-green
    "circuit":    (255, 140,   0),   # Ultron blue-orange accent
    "corrupt":    ( 60,  10, 140),   # corrupted-Wanda deep violet
    "amber":      ( 10, 150, 230),   # warm amber accent
}


# Utility


def lerp(a, b, t):
    return a + (b - a) * t

def lerp2(a, b, t):
    return (lerp(a[0], b[0], t), lerp(a[1], b[1], t))

def dist(a, b):
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def angle_between(a, b):
    return math.atan2(b[1]-a[1], b[0]-a[0])

def _col(c, alpha):
    return (int(c[0]*alpha), int(c[1]*alpha), int(c[2]*alpha))

def _add(c1, c2):
    return (min(255,c1[0]+c2[0]), min(255,c1[1]+c2[1]), min(255,c1[2]+c2[2]))



# Particle & Pool


class Particle:
    __slots__ = ["x","y","vx","vy","life","max_life","size","max_size",
                 "color","color_end","alpha","rotation","rot_speed",
                 "gravity","active","drag","glow_mult"]

    def __init__(self):
        self.active = False
        self.x = self.y = self.vx = self.vy = 0.0
        self.life = self.max_life = 1.0
        self.size = self.max_size = 4.0
        self.color = self.color_end = (255,255,255)
        self.alpha = 1.0
        self.rotation = self.rot_speed = 0.0
        self.gravity = 0.0
        self.drag = 0.0
        self.glow_mult = 1.0

    def reset(self, x, y, vx, vy, life, size, color,
              color_end=None, gravity=0.0, rot_speed=0.0,
              drag=0.0, glow_mult=1.0):
        self.active = True
        self.x, self.y = float(x), float(y)
        self.vx, self.vy = float(vx), float(vy)
        self.life = self.max_life = float(life)
        self.size = self.max_size = float(size)
        self.color = color
        self.color_end = color_end if color_end else color
        self.alpha = 1.0
        self.rotation = random.uniform(0, math.tau)
        self.rot_speed = rot_speed
        self.gravity = gravity
        self.drag = drag
        self.glow_mult = glow_mult

    def update(self, dt):
        if not self.active:
            return False
        self.life -= dt
        if self.life <= 0:
            self.active = False
            return False
        t = 1.0 - (self.life / self.max_life)
        self.vx *= (1.0 - self.drag * dt)
        self.vy *= (1.0 - self.drag * dt)
        self.vy += self.gravity * dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.rotation += self.rot_speed * dt
        self.alpha = clamp(self.life / self.max_life, 0.0, 1.0)
        self.size = max(0.5, self.max_size * (1.0 - t * 0.65))
        r = int(lerp(self.color[0], self.color_end[0], t))
        g = int(lerp(self.color[1], self.color_end[1], t))
        b = int(lerp(self.color[2], self.color_end[2], t))
        self.color = (clamp(r,0,255), clamp(g,0,255), clamp(b,0,255))
        return True

    def draw(self, frame, glow):
        ix, iy = int(self.x), int(self.y)
        r = max(1, int(self.size))
        a = self.alpha
        gm = self.glow_mult
        col = self.color
        # Core on glow layer
        cv2.circle(glow, (ix,iy), r, _col(col, a*gm), -1, cv2.LINE_AA)
        # Soft halo
        if r > 1:
            cv2.circle(glow, (ix,iy), r*2, _col(col, a*0.25*gm), -1, cv2.LINE_AA)
        # Dim on main frame
        cv2.circle(frame, (ix,iy), max(1,r-1), _col(col, a*0.18), -1, cv2.LINE_AA)


class ParticlePool:
    def __init__(self, capacity=2000):
        self.pool = [Particle() for _ in range(capacity)]
        self.capacity = capacity
        self._cursor = 0   # rolling index – avoids O(n) scan from start

    def acquire(self):
        """O(1) average acquisition via rolling cursor."""
        cap = self.capacity
        start = self._cursor
        for i in range(cap):
            idx = (start + i) % cap
            p = self.pool[idx]
            if not p.active:
                self._cursor = (idx + 1) % cap
                return p
        return None

    def emit(self, x, y, count, speed, life, size, color,
             color_end=None, spread=math.pi, angle_bias=0.0,
             gravity=0.0, drag=0.0, glow_mult=1.0):
        for _ in range(count):
            p = self.acquire()
            if p is None:
                break
            ang = angle_bias + random.uniform(-spread, spread)
            spd = speed * random.uniform(0.5, 1.5)
            p.reset(x, y, math.cos(ang)*spd, math.sin(ang)*spd,
                    life*random.uniform(0.7,1.3),
                    size*random.uniform(0.6,1.4),
                    color, color_end, gravity, 0.0, drag, glow_mult)

    def update_and_draw(self, frame, glow, dt):
        count = 0
        for p in self.pool:
            if p.active:
                if p.update(dt):
                    p.draw(frame, glow)
                    count += 1
        self._active_count = count

    @property
    def active_count(self):
        return getattr(self, "_active_count", 0)



# Trail


class Trail:
    def __init__(self, max_len=35, color=COLORS["cyan"],
                 thickness=3, glow=True, taper=True):
        self.points = deque(maxlen=max_len)
        self.color = color
        self.thickness = thickness
        self.glow = glow
        self.taper = taper

    def add(self, pt):
        self.points.append((float(pt[0]), float(pt[1])))

    def clear(self):
        self.points.clear()

    def draw(self, frame, glow_layer):
        pts = list(self.points)
        n = len(pts)
        if n < 2:
            return
        for i in range(1, n):
            t = i / (n - 1)
            alpha = t ** 1.8
            thick = max(1, int(self.thickness * t)) if self.taper else self.thickness
            col = _col(self.color, alpha)
            p1 = (int(pts[i-1][0]), int(pts[i-1][1]))
            p2 = (int(pts[i][0]),   int(pts[i][1]))
            cv2.line(frame, p1, p2, _col(self.color, alpha*0.25), thick, cv2.LINE_AA)
            if self.glow:
                cv2.line(glow_layer, p1, p2, col, thick+2, cv2.LINE_AA)
                cv2.line(glow_layer, p1, p2, COLORS["white"] if t>0.85 else col,
                         max(1,thick-1), cv2.LINE_AA)



# Advanced Lightning


class LightningBolt:
    def __init__(self, color=COLORS["electric"], segments=14,
                 jitter=30.0, branch_prob=0.35, intensity=1.0,
                 flicker=True):
        self.color = color
        self.segments = segments
        self.jitter = jitter
        self.branch_prob = branch_prob
        self.intensity = intensity
        self.flicker = flicker
        self._segs = []
        self._branches = []
        self._timer = 0.0
        self._interval = 0.035
        self._alpha = 1.0

    def _build(self, start, end):
        pts = [start]
        dx = end[0]-start[0]; dy = end[1]-start[1]
        n = self.segments
        for i in range(1, n):
            t = i/n
            bx = start[0] + dx*t
            by = start[1] + dy*t
            length = math.sqrt(dx*dx+dy*dy) + 0.001
            perp_x = -dy/length
            perp_y =  dx/length
            off = random.gauss(0, self.jitter) * (1.0 - abs(t-0.5)*1.6 + 0.4)
            pts.append((bx+perp_x*off, by+perp_y*off))
        pts.append(end)
        return pts

    def update(self, start, end, dt):
        self._timer += dt
        self._alpha = 0.7 + math.sin(time.time()*25)*0.3 if self.flicker else 1.0
        if self._timer >= self._interval:
            self._timer = 0.0
            self._segs = self._build(start, end)
            self._branches = []
            for i in range(1, len(self._segs)-1):
                if random.random() < self.branch_prob:
                    mid = self._segs[i]
                    blen = random.uniform(20, 70)*self.intensity
                    ang = math.atan2(end[1]-start[1], end[0]-start[0])
                    ang += random.uniform(-1.2, 1.2)
                    bend = (mid[0]+math.cos(ang)*blen, mid[1]+math.sin(ang)*blen)
                    self._branches.append(self._build(mid, bend))

    def draw(self, frame, glow):
        if not self._segs:
            return
        a = self._alpha
        col = self.color
        bright = (min(255,int(col[0]*1.6)), min(255,int(col[1]*1.6)), min(255,int(col[2]*1.6)))
        for i in range(1, len(self._segs)):
            p1 = (int(self._segs[i-1][0]), int(self._segs[i-1][1]))
            p2 = (int(self._segs[i][0]),   int(self._segs[i][1]))
            cv2.line(glow, p1, p2, _col(bright, a), 3, cv2.LINE_AA)
            cv2.line(glow, p1, p2, _col(COLORS["white"], a*0.5), 1, cv2.LINE_AA)
            cv2.line(frame, p1, p2, _col(col, a*0.4), 1, cv2.LINE_AA)
        for branch in self._branches:
            for i in range(1, len(branch)):
                p1 = (int(branch[i-1][0]), int(branch[i-1][1]))
                p2 = (int(branch[i][0]),   int(branch[i][1]))
                cv2.line(glow, p1, p2, _col(col, a*0.55), 2, cv2.LINE_AA)



# Shockwave


class Shockwave:
    def __init__(self, x, y, color, max_radius=220, speed=380,
                 ring_count=3, strength=1.0):
        self.x = x; self.y = y
        self.color = color
        self.max_radius = max_radius * strength
        self.speed = speed * strength
        self.ring_count = ring_count
        self.radii = [0.0] * ring_count
        self.offsets = [i * 20.0 for i in range(ring_count)]
        self.active = True
        self.alpha = 1.0

    def update(self, dt):
        all_done = True
        for i in range(self.ring_count):
            self.radii[i] += self.speed * dt
            if self.radii[i] - self.offsets[i] < self.max_radius:
                all_done = False
        self.alpha = max(0.0, 1.0 - max(self.radii) / self.max_radius)
        if all_done:
            self.active = False

    def draw(self, frame, glow):
        if not self.active:
            return
        cx, cy = int(self.x), int(self.y)
        for i in range(self.ring_count):
            r = self.radii[i] - self.offsets[i]
            if r <= 0:
                continue
            ra = self.alpha * (1.0 - i*0.25)
            col = _col(self.color, ra)
            if col == (0,0,0):
                continue
            thick = max(1, 3-i)
            cv2.circle(glow, (cx,cy), int(r), col, thick, cv2.LINE_AA)
            # Inner bright ring
            cv2.circle(glow, (cx,cy), max(1, int(r)-2),
                       _col(COLORS["white"], ra*0.3), 1, cv2.LINE_AA)
            cv2.circle(frame, (cx,cy), int(r), _col(self.color, ra*0.2), 1, cv2.LINE_AA)



# Energy Orb  


class EnergyOrb:
    def __init__(self, color, radius=30, pulse_speed=3.0, rot_speed=2.0):
        self.color = color
        self.base_radius = radius
        self.radius = radius
        self.pulse_speed = pulse_speed
        self.rot_speed = rot_speed
        self.angle = 0.0
        self.time = 0.0

    def update(self, dt, pool, x, y):
        self.time += dt
        self.angle += self.rot_speed * dt
        self.radius = self.base_radius + math.sin(self.time*self.pulse_speed)*6
        # Emit corona
        if random.random() < 0.3:   # reduced from 0.45
            ang = random.uniform(0, math.tau)
            px = x + math.cos(ang)*self.radius
            py = y + math.sin(ang)*self.radius
            pool.emit(px, py, 1, 35, 0.5, 3, self.color,
                      _col(self.color, 0.4), spread=0.5,
                      angle_bias=ang, gravity=-15, glow_mult=1.5)

    def draw(self, frame, glow, x, y):
        cx, cy = int(x), int(y)
        r = int(self.radius)
        # Multi-layer glow
        for rad, a in [(r+20,0.08),(r+12,0.18),(r+6,0.38),(r,0.75)]:
            cv2.circle(glow, (cx,cy), rad, _col(self.color,a), -1, cv2.LINE_AA)
        # Chromatic split
        offset = 4
        cv2.circle(glow, (cx-offset,cy), r//3,
                   (0,0,min(255,self.color[2])), -1, cv2.LINE_AA)
        cv2.circle(glow, (cx+offset,cy), r//3,
                   (min(255,self.color[0]),0,0), -1, cv2.LINE_AA)
        cv2.circle(glow, (cx,cy), r//3+1, COLORS["white"], -1, cv2.LINE_AA)
        # 6 rotating energy spokes
        for k in range(6):
            ang = self.angle + k*(math.tau/6)
            ax = int(cx + math.cos(ang)*r)
            ay = int(cy + math.sin(ang)*r)
            bx = int(cx + math.cos(ang+0.5)*(r+10))
            by = int(cy + math.sin(ang+0.5)*(r+10))
            cv2.line(glow, (ax,ay), (bx,by), self.color, 2, cv2.LINE_AA)
        cv2.circle(frame, (cx,cy), r, _col(self.color,0.2), 1, cv2.LINE_AA)



# Magic Glyph  


class MagicGlyph:
    def __init__(self, color=COLORS["orange"], radius=80, layers=3):
        self.color = color
        self.radius = radius
        self.layers = layers
        self.angles = [0.0]*layers
        self.speeds = [1.4*((-1)**i)*(0.5+i*0.45) for i in range(layers)]
        self.time = 0.0
        self.inner_angle = 0.0

    def update(self, dt):
        self.time += dt
        self.inner_angle += 0.9*dt
        for i in range(self.layers):
            self.angles[i] += self.speeds[i]*dt

    def draw(self, frame, glow, cx, cy, alpha=1.0):
        icx, icy = int(cx), int(cy)
        col = _col(self.color, alpha)
        pulse = 0.75 + math.sin(self.time*4)*0.25

        for i, angle in enumerate(self.angles):
            r = int(self.radius*(0.42+i*0.3))
            segs = 8+i*6
            for j in range(segs):
                a0 = angle + j*(math.tau/segs)
                a1 = a0 + (math.tau/segs)*0.55
                arc = []
                for s in range(5):  
                    a = a0+(a1-a0)*s/4
                    arc.append((int(icx+math.cos(a)*r), int(icy+math.sin(a)*r)))
                for k in range(1,len(arc)):
                    cv2.line(glow, arc[k-1], arc[k],
                             _col(self.color, alpha*pulse), 2, cv2.LINE_AA)
            # Radial ticks
            tick_n = segs//2
            for j in range(tick_n):
                ta = angle+j*(math.tau/tick_n)
                ox = int(icx+math.cos(ta)*r)
                oy = int(icy+math.sin(ta)*r)
                ix2 = int(icx+math.cos(ta)*(r-10))
                iy2 = int(icy+math.sin(ta)*(r-10))
                cv2.line(glow,(ix2,iy2),(ox,oy),col,2,cv2.LINE_AA)

        # Inner Star hexagram
        inner_r = int(self.radius*0.28)
        for k in range(2):
            base_ang = self.inner_angle + k*(math.pi/3)
            pts = []
            for j in range(3):
                ang = base_ang + j*(math.tau/3)
                pts.append((int(icx+math.cos(ang)*inner_r),
                             int(icy+math.sin(ang)*inner_r)))
            for j in range(3):
                p1 = pts[j]; p2 = pts[(j+1)%3]
                cv2.line(glow, p1, p2, _col(self.color,alpha*0.9), 2, cv2.LINE_AA)

        # Central dot
        cv2.circle(glow, (icx,icy), 5, _col(self.color,alpha), -1, cv2.LINE_AA)
        cv2.circle(glow, (icx,icy), 2, COLORS["white"], -1, cv2.LINE_AA)



# Bloom

def apply_bloom(frame, glow_layer, strength=0.55, ksize=21):
    """Single-pass Gaussian bloom – fast enough for 30+ FPS on integrated GPU."""
    if ksize % 2 == 0:
        ksize += 1
    # Downsample → blur → upsample for much cheaper bloom
    small = cv2.resize(glow_layer, (glow_layer.shape[1]//2, glow_layer.shape[0]//2),
                       interpolation=cv2.INTER_LINEAR)
    blurred_small = cv2.GaussianBlur(small, (ksize, ksize), 0)
    blurred = cv2.resize(blurred_small,
                         (glow_layer.shape[1], glow_layer.shape[0]),
                         interpolation=cv2.INTER_LINEAR)
    return cv2.addWeighted(frame, 1.0, blurred, strength, 0)



# Laser Beam  

class LaserBeam:
    def __init__(self, color=COLORS["cyan"], width=2, glow_width=10):
        self.color = color
        self.width = width
        self.glow_width = glow_width
        self.trail = Trail(max_len=28, color=color, thickness=width+2, glow=True)

    def draw(self, frame, glow, tip, trail_pts):
        for pt in trail_pts:
            self.trail.add(pt)
        self.trail.draw(frame, glow)
        cx, cy = int(tip[0]), int(tip[1])
      
        for r in range(self.glow_width, 0, -2):
            a = r/self.glow_width
            cv2.circle(glow, (cx,cy), r*3, _col(self.color,a*0.4), -1, cv2.LINE_AA)
        cv2.circle(glow, (cx,cy), 6, self.color, -1, cv2.LINE_AA)
        cv2.circle(glow, (cx,cy), 3, COLORS["white"], -1, cv2.LINE_AA)
       
        for ang in [0, math.pi/4, math.pi/2, 3*math.pi/4]:
            ex = int(cx+math.cos(ang)*18)
            ey = int(cy+math.sin(ang)*18)
            ex2 = int(cx-math.cos(ang)*18)
            ey2 = int(cy-math.sin(ang)*18)
            cv2.line(glow,(ex2,ey2),(ex,ey),_col(self.color,0.5),1,cv2.LINE_AA)



# Web Strand

class WebStrand:
    def __init__(self, start, angle, speed=900, color=COLORS["web"]):
        self.x = float(start[0]); self.y = float(start[1])
        self.vx = math.cos(angle)*speed
        self.vy = math.sin(angle)*speed
        self.color = color
        self.trail = [(self.x, self.y)]
        self.active = True
        self.age = 0.0
        self.max_age = 0.9

    def update(self, dt, pool):
        if not self.active:
            return
        self.age += dt
        if self.age > self.max_age:
            self.active = False
            return
        self.x += self.vx*dt
        self.y += self.vy*dt
        self.trail.append((self.x, self.y))
        if len(self.trail) > 28:
            self.trail.pop(0)
        if random.random() < 0.18:
            pool.emit(self.x, self.y, 2, 60, 0.2, 2,
                      self.color, (180,180,140), spread=0.8)

    def draw(self, frame, glow):
        if not self.active or len(self.trail) < 2:
            return
        fade = 1.0 - self.age/self.max_age
        n = len(self.trail)
       
        for i in range(1, n, 2):
            ta = (i/n)*fade
            col = _col(self.color, ta)
            p1 = (int(self.trail[i-1][0]), int(self.trail[i-1][1]))
            p2 = (int(self.trail[i][0]),   int(self.trail[i][1]))
            cv2.line(frame, p1, p2, col, 2, cv2.LINE_AA)
          
            if i%10==0:
                cl = 5
                mid = ((p1[0]+p2[0])//2, (p1[1]+p2[1])//2)
                ang = math.atan2(p2[1]-p1[1],p2[0]-p1[0])+math.pi/2
                cp1 = (int(mid[0]+math.cos(ang)*cl), int(mid[1]+math.sin(ang)*cl))
                cp2 = (int(mid[0]-math.cos(ang)*cl), int(mid[1]-math.sin(ang)*cl))
                cv2.line(frame, cp1, cp2, col, 1, cv2.LINE_AA)
        cv2.circle(glow, (int(self.x),int(self.y)), 6,
                   _col(self.color, fade), -1, cv2.LINE_AA)



# Repulsor Blast

class RepulsorBlast:
    def __init__(self, start, angle, speed=1100, color=COLORS["repulsor"], strength=1.0):
        self.x = float(start[0]); self.y = float(start[1])
        self.vx = math.cos(angle)*speed
        self.vy = math.sin(angle)*speed
        self.color = color
        self.active = True
        self.age = 0.0
        self.max_age = 0.65
        self.trail = []
        self.strength = strength

    def update(self, dt, pool, fw, fh):
        if not self.active:
            return
        self.age += dt
        if self.age > self.max_age or not (0<=self.x<=fw and 0<=self.y<=fh):
            self._explode(pool)
            return
        self.x += self.vx*dt; self.y += self.vy*dt
        self.trail.append((self.x, self.y))
        if len(self.trail) > 18:
            self.trail.pop(0)

    def _explode(self, pool):
        self.active = False
        n = int(50*self.strength)
        pool.emit(self.x, self.y, n, 280, 0.6, 9,
                  self.color, (60,60,200), spread=math.pi,
                  gravity=60, glow_mult=2.0)
        # Secondary burst ring
        pool.emit(self.x, self.y, 20, 180, 0.35, 5,
                  COLORS["white"], self.color, spread=math.pi)

    def draw(self, frame, glow):
        if not self.active:
            return
        n = len(self.trail)
        for i in range(1, n):
            a = i/n
            p1 = (int(self.trail[i-1][0]), int(self.trail[i-1][1]))
            p2 = (int(self.trail[i][0]),   int(self.trail[i][1]))
            cv2.line(glow, p1, p2, _col(self.color,a), max(1,int(6*a)), cv2.LINE_AA)
        ix, iy = int(self.x), int(self.y)
        cv2.circle(glow, (ix,iy), 14, self.color, -1, cv2.LINE_AA)
        cv2.circle(glow, (ix,iy), 7, COLORS["white"], -1, cv2.LINE_AA)



# Portal  

class Portal:
    def __init__(self, x, y, color=COLORS["orange"], radius=90):
        self.x = x; self.y = y
        self.color = color
        self.radius = radius
        self.angle = 0.0
        self.active = True
        self.age = 0.0
        self.max_age = 3.5
        self.spark_angle = 0.0
        self.inner_rot = 0.0

    def update(self, dt, pool):
        if not self.active:
            return
        self.age += dt
        if self.age > self.max_age:
            self.active = False
            return
        self.angle += 3.5*dt
        self.spark_angle += 9.0*dt
        self.inner_rot += 1.2*dt
        if random.random() < 0.45:  
            sa = self.spark_angle + random.uniform(-0.4,0.4)
            px = self.x + math.cos(sa)*self.radius
            py = self.y + math.sin(sa)*self.radius
            pool.emit(px, py, 1, 55, 0.45, 3, self.color,
                      _col(self.color,0.4), spread=0.35,
                      angle_bias=sa-math.pi*0.5)

    def draw(self, frame, glow):
        if not self.active:
            return
        cx, cy = int(self.x), int(self.y)
        la = 1.0 - self.age/self.max_age
        col = _col(self.color, la)
        r = int(self.radius)

        # Outer ring arcs
        for k in range(8):
            a0 = self.angle + k*(math.tau/8)
            a1 = a0 + math.tau/12
            pts = [(int(cx+math.cos(a0+(a1-a0)*s/10)*r),
                    int(cy+math.sin(a0+(a1-a0)*s/10)*r)) for s in range(11)]
            for i in range(1, len(pts)):
                cv2.line(glow, pts[i-1], pts[i], col, 3, cv2.LINE_AA)

        # Inner concentric spiral
        for ring in range(3):
            ri = int(r*(0.35 + ring*0.22))
            ring_col = _col(self.color, la*(0.7-ring*0.2))
            for k in range(6):
                a0 = -self.inner_rot + k*(math.tau/6)
                a1 = a0 + math.tau/10
                pts = [(int(cx+math.cos(a0+(a1-a0)*s/5)*ri),
                        int(cy+math.sin(a0+(a1-a0)*s/5)*ri)) for s in range(6)]   # reduced from 9
                for i in range(1,len(pts)):
                    cv2.line(glow, pts[i-1], pts[i], ring_col, 2, cv2.LINE_AA)

        # Glowing centre
        for rad in [20,12,6]:
            cv2.circle(glow,(cx,cy),rad,_col(self.color,la*(20/rad)*0.08),-1,cv2.LINE_AA)
        cv2.circle(glow,(cx,cy),5,COLORS["white"],-1,cv2.LINE_AA)



# Energy Sword

class EnergySword:
    def __init__(self, color=COLORS["plasma"], length=160):
        self.color = color
        self.length = length
        self.time = 0.0

    def update(self, dt):
        self.time += dt

    def draw(self, frame, glow, base, tip):
        bx,by = int(base[0]),int(base[1])
        tx,ty = int(tip[0]),int(tip[1])
        flicker = 0.82 + math.sin(self.time*22)*0.18
        col = _col(self.color, flicker)
        for width, alpha in [(14,0.12),(9,0.28),(5,0.6),(2,1.0)]:
            cv2.line(glow,(bx,by),(tx,ty),_col(col,alpha),width,cv2.LINE_AA)
        cv2.line(glow,(bx,by),(tx,ty),COLORS["white"],1,cv2.LINE_AA)
        cv2.line(frame,(bx,by),(tx,ty),_col(col,0.2),1,cv2.LINE_AA)
        # Tip flare
        cv2.circle(glow,(tx,ty),8,col,-1,cv2.LINE_AA)
        cv2.circle(glow,(tx,ty),3,COLORS["white"],-1,cv2.LINE_AA)



# Plasma Whip

class PlasmaWhip:
    def __init__(self, color=COLORS["scarlet"], segments=20):
        self.color = color
        self.lightning = LightningBolt(color, segments, jitter=18,
                                        branch_prob=0.12, flicker=True)

    def update(self, dt, base, tip):
        self.lightning.update(base, tip, dt)

    def draw(self, frame, glow, base, tip):
        self.lightning.draw(frame, glow)
        bx,by = int(base[0]),int(base[1])
        for rad in [14,8,4]:
            cv2.circle(glow,(bx,by),rad,_col(self.color,rad/14),-1,cv2.LINE_AA)
        tx,ty = int(tip[0]),int(tip[1])
        for rad in [10,5]:
            cv2.circle(glow,(tx,ty),rad,_col(self.color,rad/10),-1,cv2.LINE_AA)



# Force Field

class ForceField:
    def __init__(self, color=COLORS["repulsor"], radius=100):
        self.color = color
        self.radius = radius
        self.time = 0.0

    def update(self, dt):
        self.time += dt

    def draw(self, frame, glow, cx, cy):
        icx, icy = int(cx), int(cy)
        r = int(self.radius)
        pulse = 0.55 + math.sin(self.time*5)*0.45
        col = _col(self.color, pulse)
        # Outer shell
        cv2.circle(glow,(icx,icy),r,col,3,cv2.LINE_AA)
        cv2.circle(glow,(icx,icy),r+4,_col(self.color,pulse*0.3),1,cv2.LINE_AA)
        # Hexagonal lattice
        for layer in range(2):
            lr = r//(2-layer)
            for i in range(6):
                a = i*(math.tau/6)+self.time*0.25
                hx = int(icx+math.cos(a)*lr)
                hy = int(icy+math.sin(a)*lr)
                na = ((i+1)%6)*(math.tau/6)+self.time*0.25
                nhx = int(icx+math.cos(na)*lr)
                nhy = int(icy+math.sin(na)*lr)
                dc = _col(self.color, pulse*0.35)
                cv2.line(glow,(hx,hy),(nhx,nhy),dc,1,cv2.LINE_AA)
                cv2.line(glow,(icx,icy),(hx,hy),dc,1,cv2.LINE_AA)
        # Fill tint
        cv2.circle(glow,(icx,icy),r-2,_col(self.color,0.04*pulse),1,cv2.LINE_AA)



# Cosmic Beam

class CosmicBeam:
    def __init__(self, color=COLORS["cosmic"]):
        self.color = color
        self.time = 0.0

    def update(self, dt):
        self.time += dt

    def draw(self, frame, glow, origin, direction, length=620):
        ox,oy = int(origin[0]),int(origin[1])
        ex = int(origin[0]+math.cos(direction)*length)
        ey = int(origin[1]+math.sin(direction)*length)
        flicker = 0.78+math.sin(self.time*35)*0.22
        col = _col(self.color, flicker)
        for width, alpha in [(24,0.08),(16,0.2),(8,0.55),(3,1.0)]:
            cv2.line(glow,(ox,oy),(ex,ey),_col(col,alpha),width,cv2.LINE_AA)
        cv2.line(glow,(ox,oy),(ex,ey),COLORS["white"],1,cv2.LINE_AA)
        cv2.circle(glow,(ox,oy),22,col,-1,cv2.LINE_AA)
        cv2.circle(glow,(ox,oy),10,COLORS["white"],-1,cv2.LINE_AA)



# Telekinesis Aura

class TelekinesisAura:
    def __init__(self, color=COLORS["scarlet"]):
        self.color = color
        self.time = 0.0
        self.ring_angles = [0.0, math.pi/3, math.tau/3]
        self.ring_speeds = [0.9,-1.2,1.6]

    def update(self, dt):
        self.time += dt
        for i in range(3):
            self.ring_angles[i] += self.ring_speeds[i]*dt

    def draw(self, frame, glow, cx, cy, radius=65):
        icx, icy = int(cx), int(cy)
        pulse = 0.65+math.sin(self.time*4)*0.35
        for i, angle in enumerate(self.ring_angles):
            r = int(radius*(0.55+i*0.28))
            col = _col(self.color, pulse*(1.0-i*0.22))
            wobble = 1.0+math.sin(self.time*3+i)*0.12
            pts = []
            for s in range(10):   # reduced from 16 for performance   # reduced from 28 for performance
                a = angle+s*(math.tau/28)
                rx = int(r*wobble); ry = int(r/wobble)
                px = int(icx+math.cos(a)*rx*math.cos(angle)-math.sin(a)*ry*math.sin(angle))
                py = int(icy+math.cos(a)*rx*math.sin(angle)+math.sin(a)*ry*math.cos(angle))
                pts.append((px,py))
            for j in range(len(pts)):
                cv2.line(glow,pts[j],pts[(j+1)%len(pts)],col,2,cv2.LINE_AA)



# Lightning Storm


class LightningStorm:
    def __init__(self, color=COLORS["electric"], bolt_count=6):
        self.color = color
        self.bolts = [LightningBolt(color,8,28,0.25) for _ in range(bolt_count)]
        self.time = 0.0
        self.bolt_count = bolt_count

    def update(self, dt, cx, cy, radius=130):
        self.time += dt
        for i, bolt in enumerate(self.bolts):
            ang = self.time*0.55+i*(math.tau/self.bolt_count)
            ex = cx+math.cos(ang)*radius
            ey = cy+math.sin(ang)*radius
            bolt.update((cx,cy),(ex,ey),dt)

    def draw(self, frame, glow):
        for b in self.bolts:
            b.draw(frame,glow)


# Dual-Hand Doctor Strange Portal Bridge


class StrangePortalBridge:
    """
    Spinning portal rings on each hand with an energy bridge between them.
    Triggered when both palms face the camera simultaneously.
    """
    def __init__(self):
        self.time = 0.0
        self.angle_L = 0.0
        self.angle_R = 0.0
        self.bridge_bolt = LightningBolt(COLORS["orange"],18,22,0.4,1.4)
        self.active = True

    def update(self, dt, pool, lx, ly, rx, ry):
        self.time += dt
        self.angle_L += 4.0*dt
        self.angle_R -= 4.0*dt
        self.bridge_bolt.update((lx,ly),(rx,ry),dt)
        # Particles along bridge midpoint
        if random.random() < 0.35: 
            mx = (lx+rx)/2 + random.gauss(0,20)
            my = (ly+ry)/2 + random.gauss(0,20)
            pool.emit(mx,my,1,40,0.4,4,COLORS["orange"],
                      COLORS["gold"],spread=0.6,gravity=-20)

    def _draw_ring(self, glow, cx, cy, radius, angle, col, arcs=10):
        r = int(radius)
        for k in range(arcs):
            a0 = angle+k*(math.tau/arcs)
            a1 = a0+math.tau/(arcs*1.8)
            pts=[(int(cx+math.cos(a0+(a1-a0)*s/5)*r),
                  int(cy+math.sin(a0+(a1-a0)*s/5)*r)) for s in range(6)]   # reduced from 10
            for i in range(1,len(pts)):
                cv2.line(glow,pts[i-1],pts[i],col,3,cv2.LINE_AA)

    def draw(self, frame, glow, lx, ly, rx, ry):
        col = COLORS["orange"]
        self._draw_ring(glow,lx,ly,55,self.angle_L,col,10)
        self._draw_ring(glow,lx,ly,38,-self.angle_L*1.5,
                        _col(COLORS["gold"],0.8),6)
        self._draw_ring(glow,rx,ry,55,self.angle_R,col,10)
        self._draw_ring(glow,rx,ry,38,-self.angle_R*1.5,
                        _col(COLORS["gold"],0.8),6)
        self.bridge_bolt.draw(frame,glow)
        # Glowing centres
        for cx,cy in [(lx,ly),(rx,ry)]:
            cv2.circle(glow,(int(cx),int(cy)),18,COLORS["orange"],-1,cv2.LINE_AA)
            cv2.circle(glow,(int(cx),int(cy)),8,COLORS["white"],-1,cv2.LINE_AA)



# Dual-Hand Spider-Man Web Pull


class SpiderWebPull:
    """
    Web strands that connect both hands. Pulling hands apart stretches the web.
    """
    def __init__(self):
        self.time = 0.0
        self.strands = 6

    def update(self, dt):
        self.time += dt

    def draw(self, frame, glow, lx, ly, rx, ry, pool):
        col = COLORS["web"]
        
        for i in range(self.strands):
            t = i/(self.strands-1)
            # catenary shape
            sag = math.sin(t*math.pi)*30 + math.sin(self.time*8+i)*5
            p1 = (int(lx), int(ly))
            mid = (int(lerp(lx,rx,0.5)), int(lerp(ly,ry,0.5)+sag))
            p2 = (int(rx), int(ry))
            # Draw bezier 
            pts = []
            for s in range(16):
                u = s/15
                # Quadratic bezier
                bx = (1-u)**2*lx + 2*(1-u)*u*mid[0] + u**2*rx
                by = (1-u)**2*ly + 2*(1-u)*u*mid[1] + u**2*ry
                pts.append((int(bx),int(by)))
            for j in range(1,len(pts)):
                cv2.line(frame,pts[j-1],pts[j],col,1,cv2.LINE_AA)
                if j%4==0:
                    cv2.line(glow,pts[j-1],pts[j],_col(col,0.4),1,cv2.LINE_AA)
        # Hand glow anchors
        for cx,cy in [(lx,ly),(rx,ry)]:
            cv2.circle(glow,(int(cx),int(cy)),12,col,-1,cv2.LINE_AA)
            cv2.circle(glow,(int(cx),int(cy)),5,COLORS["white"],-1,cv2.LINE_AA)
        # Particles hands pulled apart
        d = dist((lx,ly),(rx,ry))
        if d > 200 and random.random()<0.4:
            mx=(lx+rx)/2; my=(ly+ry)/2
            pool.emit(mx,my,2,60,0.3,3,col,COLORS["white"],spread=math.pi)



#  Dual-Hand Energy Clash  

class EnergyClash:
    """
    Two energy beams collide in the centre between both hands.
    """
    def __init__(self):
        self.time = 0.0
        self.clash_bolt_L = LightningBolt(COLORS["electric"],10,20,0.3)
        self.clash_bolt_R = LightningBolt(COLORS["scarlet"], 10,20,0.3)

    def update(self, dt, pool, lx, ly, rx, ry):
        self.time += dt
        mx = (lx+rx)/2 + random.gauss(0,10)
        my = (ly+ry)/2 + random.gauss(0,10)
        self.clash_bolt_L.update((lx,ly),(mx,my),dt)
        self.clash_bolt_R.update((rx,ry),(mx,my),dt)
        # Explosion at clash point
        if random.random()<0.45:  
            pool.emit(mx,my,2,120,0.3,6,
                      COLORS["electric"],COLORS["scarlet"],
                      spread=math.pi,gravity=-20,glow_mult=2.0)

    def draw(self, frame, glow, lx, ly, rx, ry):
        mx = int((lx+rx)/2); my = int((ly+ry)/2)
        self.clash_bolt_L.draw(frame,glow)
        self.clash_bolt_R.draw(frame,glow)
        # Clash shockwave
        pulse = 0.6+math.sin(self.time*20)*0.4
        for rad in [28,18,10]:
            cv2.circle(glow,(mx,my),int(rad*pulse),
                       _col(COLORS["gold"],pulse*0.8),-1,cv2.LINE_AA)


# Face Sticker System


class FaceStickerSystem:
    """
    Draws Marvel-inspired AR stickers anchored to face landmarks:
    - Iron Man mask overlay (eye glows + faceplate lines)
    - Scarlet Witch crown/headpiece
    - Doctor Strange facial rune tattoos
    - Spider-Man eye lenses
    - Thor lightning crown
    Press F to cycle through sticker modes.
    """
    MODES = ["none","iron_man","scarlet_witch","doctor_strange","spider_man","thor"]

    def __init__(self):
        self.mode_idx = 0
        self.time = 0.0
        self.mode = "none"

    def next_mode(self):
        self.mode_idx = (self.mode_idx+1)%len(self.MODES)
        self.mode = self.MODES[self.mode_idx]

    def update(self, dt):
        self.time += dt

    def _lm_px(self, face_lms, idx, fw, fh):
        """Convert normalised face landmark to pixel coords."""
        lm = face_lms[idx]
        return (int(lm.x*fw), int(lm.y*fh))

    def draw(self, frame, glow, face_lms, fw, fh):
        if self.mode == "none" or face_lms is None:
            return
        if   self.mode == "iron_man":       self._iron_man(frame,glow,face_lms,fw,fh)
        elif self.mode == "scarlet_witch":  self._scarlet_witch(frame,glow,face_lms,fw,fh)
        elif self.mode == "doctor_strange": self._doctor_strange(frame,glow,face_lms,fw,fh)
        elif self.mode == "spider_man":     self._spider_man(frame,glow,face_lms,fw,fh)
        elif self.mode == "thor":           self._thor(frame,glow,face_lms,fw,fh)

    # Iron Man 
    def _iron_man(self, frame, glow, lms, fw, fh):
        t = self.time
        # Eye glow positions
        le  = self._lm_px(lms,468,fw,fh) if len(lms)>468 else self._lm_px(lms,33,fw,fh)
        re  = self._lm_px(lms,473,fw,fh) if len(lms)>473 else self._lm_px(lms,362,fw,fh)
        nose = self._lm_px(lms,1,fw,fh)
        chin = self._lm_px(lms,152,fw,fh)
        fore = self._lm_px(lms,10,fw,fh)
        lec  = self._lm_px(lms,33,fw,fh)
        rec  = self._lm_px(lms,362,fw,fh)
        lco  = self._lm_px(lms,234,fw,fh)
        rco  = self._lm_px(lms,454,fw,fh)

        pulse = 0.7+math.sin(t*6)*0.3
        eye_col  = _col(COLORS["repulsor"], pulse)
        eye_col2 = _col(COLORS["cyan"], pulse*0.6)

        # Eye lens glow
        eye_r = max(8, abs(lec[0]-self._lm_px(lms,133,fw,fh)[0]))
        for radius, alpha in [(eye_r+10,0.15),(eye_r+5,0.35),(eye_r,0.8)]:
            cv2.ellipse(glow, le, (radius,radius//2), 0, 0, 360,
                        _col(eye_col,alpha), -1, cv2.LINE_AA)
            cv2.ellipse(glow, re, (radius,radius//2), 0, 0, 360,
                        _col(eye_col,alpha), -1, cv2.LINE_AA)
        cv2.ellipse(glow, le, (4,3), 0, 0, 360, COLORS["white"], -1, cv2.LINE_AA)
        cv2.ellipse(glow, re, (4,3), 0, 0, 360, COLORS["white"], -1, cv2.LINE_AA)

        # Faceplate panel lines
        face_col = _col((80,130,180), 0.7)
        # Cheek lines
        cv2.line(frame, lec, lco, face_col, 1, cv2.LINE_AA)
        cv2.line(frame, rec, rco, face_col, 1, cv2.LINE_AA)
        # Nose bridge
        cv2.line(frame, fore, nose, face_col, 1, cv2.LINE_AA)
        # Jaw line
        cv2.line(frame, lco, chin, face_col, 1, cv2.LINE_AA)
        cv2.line(frame, rco, chin, face_col, 1, cv2.LINE_AA)

        # Arc reactor 
        ar_col = _col(COLORS["cyan"], pulse)
        cv2.circle(glow, fore, 10, ar_col, -1, cv2.LINE_AA)
        cv2.circle(glow, fore, 5, COLORS["white"], -1, cv2.LINE_AA)
        cv2.circle(frame, fore, 10, _col(COLORS["repulsor"],0.3), 1, cv2.LINE_AA)

    # Scarlet Witch 
    def _scarlet_witch(self, frame, glow, lms, fw, fh):
        t = self.time
        fore  = self._lm_px(lms,10,fw,fh)
        ltmp  = self._lm_px(lms,127,fw,fh)
        rtmp  = self._lm_px(lms,356,fw,fh)
        le    = self._lm_px(lms,33,fw,fh)
        re    = self._lm_px(lms,362,fw,fh)
        pulse = 0.65+math.sin(t*5)*0.35
        col   = _col(COLORS["scarlet"], pulse)
        red2  = _col(COLORS["pink"], pulse*0.7)

        # Crown headpiece 
        crown_cx = fore[0]
        crown_cy = fore[1] - 18
        crown_r  = abs(ltmp[0]-rtmp[0])//3
        for k in range(3):
            off = (k-1)*crown_r//2
            cv2.ellipse(glow,(crown_cx+off, crown_cy),
                        (crown_r//2, crown_r//2+8),
                        0, 200, 340, col, 2, cv2.LINE_AA)

        # Crown spires
        for dx in [-crown_r//2, 0, crown_r//2]:
            base = (crown_cx+dx, crown_cy+4)
            tip  = (crown_cx+dx, crown_cy-crown_r//2-12+abs(dx)//2)
            cv2.line(glow, base, tip, col, 2, cv2.LINE_AA)
            cv2.circle(glow, tip, 4, COLORS["scarlet"], -1, cv2.LINE_AA)

        # Eye glow
        eye_r = abs(le[0]-self._lm_px(lms,133,fw,fh)[0])
        for ept in [le,re]:
            for rr,aa in [(eye_r+8,0.12),(eye_r+4,0.3),(eye_r,0.6)]:
                cv2.ellipse(glow,ept,(rr,rr//2),0,0,360,_col(col,aa),-1,cv2.LINE_AA)
            cv2.ellipse(glow,ept,(3,2),0,0,360,COLORS["white"],-1,cv2.LINE_AA)

        # Cheek rune marks
        for side, lm_idx in [(-1, 234), (1, 454)]:
            cx2 = self._lm_px(lms,lm_idx,fw,fh)
            # vertical line 
            cv2.line(frame,(cx2[0],cx2[1]-8),(cx2[0],cx2[1]+8),col,1,cv2.LINE_AA)
            cv2.line(frame,(cx2[0]-4,cx2[1]-3),(cx2[0]+4,cx2[1]-3),col,1,cv2.LINE_AA)
            cv2.line(frame,(cx2[0]-4,cx2[1]+3),(cx2[0]+4,cx2[1]+3),col,1,cv2.LINE_AA)
            cv2.circle(glow,cx2,5,col,-1,cv2.LINE_AA)

        # Floating energy 
        for i in range(4):
            ang = t*1.2+i*(math.tau/4)
            r = abs(ltmp[0]-rtmp[0])//2+10
            wx = int(crown_cx+math.cos(ang)*r)
            wy = int(crown_cy+math.sin(ang)*r*0.55)
            wisp_r = int(4+math.sin(t*4+i)*2)
            cv2.circle(glow,(wx,wy),wisp_r,col,-1,cv2.LINE_AA)

    #  Doctor Strange 
    def _doctor_strange(self, frame, glow, lms, fw, fh):
        t = self.time
        fore  = self._lm_px(lms,10,fw,fh)
        le    = self._lm_px(lms,33,fw,fh)
        re    = self._lm_px(lms,362,fw,fh)
        lche  = self._lm_px(lms,234,fw,fh)
        rche  = self._lm_px(lms,454,fw,fh)
        nose  = self._lm_px(lms,1,fw,fh)
        chin  = self._lm_px(lms,152,fw,fh)
        col   = COLORS["orange"]
        pulse = 0.7+math.sin(t*3)*0.3

        # Eye of Agamotto glow on forehead
        r_ag = 14
        cv2.circle(glow, fore, r_ag+6, _col(col,0.1*pulse), -1, cv2.LINE_AA)
        cv2.circle(glow, fore, r_ag+2, _col(col,0.3*pulse), -1, cv2.LINE_AA)
        cv2.circle(glow, fore, r_ag,   _col(col,0.7*pulse), 2, cv2.LINE_AA)
        # Inner vertical slit eye
        cv2.ellipse(glow, fore, (r_ag-4,3), 0, 0, 360,
                    _col(COLORS["gold"],pulse), -1, cv2.LINE_AA)
        cv2.circle(glow, fore, 3, COLORS["white"], -1, cv2.LINE_AA)

        # tattoo 
        for cx2 in [lche, rche]:
            for i in range(3):
                ry = cx2[1]-10+i*10
                cv2.line(frame,(cx2[0]-5,ry),(cx2[0]+5,ry),_col(col,0.5*pulse),1,cv2.LINE_AA)
            cv2.circle(glow,cx2,4,_col(col,pulse*0.6),-1,cv2.LINE_AA)

        # Rotating mini
        ltmp = self._lm_px(lms,127,fw,fh)
        rtmp = self._lm_px(lms,356,fw,fh)
        for tp in [ltmp, rtmp]:
            for k in range(5):
                a0 = t*2+k*(math.tau/5)
                a1 = a0+math.tau/8
                pts=[(int(tp[0]+math.cos(a0+(a1-a0)*s/6)*12),
                      int(tp[1]+math.sin(a0+(a1-a0)*s/6)*12)) for s in range(7)]
                for j in range(1,len(pts)):
                    cv2.line(glow,pts[j-1],pts[j],_col(col,pulse*0.8),1,cv2.LINE_AA)

        # beard outline
        mouth_l = self._lm_px(lms,61,fw,fh)
        mouth_r = self._lm_px(lms,291,fw,fh)
        cv2.line(frame,mouth_l,chin,_col(col,0.35),1,cv2.LINE_AA)
        cv2.line(frame,mouth_r,chin,_col(col,0.35),1,cv2.LINE_AA)

    #  Spider-Man 
    def _spider_man(self, frame, glow, lms, fw, fh):
        t = self.time
        le   = self._lm_px(lms,33,fw,fh)
        re   = self._lm_px(lms,362,fw,fh)
        lc   = self._lm_px(lms,133,fw,fh)
        rc   = self._lm_px(lms,263,fw,fh)
        col  = COLORS["scarlet"]
        col2 = COLORS["electric"]
        pulse = 0.8+math.sin(t*8)*0.2

        # Left eye lens
        eye_w_L = abs(le[0]-lc[0])+8
        eye_h_L = eye_w_L//2
        # White reflective lens
        cv2.ellipse(frame, le, (eye_w_L,eye_h_L), 0, 0, 360,
                    (220,220,220), -1, cv2.LINE_AA)
        # Black web lines on lens
        for i in range(5):
            ang = i*math.pi/5
            ex = int(le[0]+math.cos(ang)*eye_w_L)
            ey = int(le[1]+math.sin(ang)*eye_h_L)
            ex2= int(le[0]-math.cos(ang)*eye_w_L)
            ey2= int(le[1]-math.sin(ang)*eye_h_L)
            cv2.line(frame,(ex,ey),(ex2,ey2),(20,20,20),1,cv2.LINE_AA)
        # Outer red border
        cv2.ellipse(frame, le, (eye_w_L+2,eye_h_L+2), 0, 0, 360,
                    col, 2, cv2.LINE_AA)
        # Glow
        cv2.ellipse(glow, le, (eye_w_L+6,eye_h_L+6), 0, 0, 360,
                    _col(col,pulse*0.4), 2, cv2.LINE_AA)

        # Right eye 
        eye_w_R = abs(re[0]-rc[0])+8
        eye_h_R = eye_w_R//2
        cv2.ellipse(frame, re, (eye_w_R,eye_h_R), 0, 0, 360,
                    (220,220,220), -1, cv2.LINE_AA)
        for i in range(5):
            ang = i*math.pi/5
            ex = int(re[0]+math.cos(ang)*eye_w_R)
            ey = int(re[1]+math.sin(ang)*eye_h_R)
            ex2= int(re[0]-math.cos(ang)*eye_w_R)
            ey2= int(re[1]-math.sin(ang)*eye_h_R)
            cv2.line(frame,(ex,ey),(ex2,ey2),(20,20,20),1,cv2.LINE_AA)
        cv2.ellipse(frame, re, (eye_w_R+2,eye_h_R+2), 0, 0, 360,
                    col, 2, cv2.LINE_AA)
        cv2.ellipse(glow, re, (eye_w_R+6,eye_h_R+6), 0, 0, 360,
                    _col(col,pulse*0.4), 2, cv2.LINE_AA)

    #  Thor 
    def _thor(self, frame, glow, lms, fw, fh):
        t = self.time
        fore  = self._lm_px(lms,10,fw,fh)
        ltmp  = self._lm_px(lms,127,fw,fh)
        rtmp  = self._lm_px(lms,356,fw,fh)
        le    = self._lm_px(lms,33,fw,fh)
        re    = self._lm_px(lms,362,fw,fh)
        col   = COLORS["electric"]
        gold  = COLORS["gold"]
        pulse = 0.7+math.sin(t*6)*0.3

        # Lightning crown arcs above head
        crown_cx = fore[0]
        crown_cy = fore[1]-25
        for k in range(5):
            ang = math.pi+k*(math.pi/4)-math.pi/2
            length = 35+k%2*15
            ex = int(crown_cx+math.cos(ang)*length)
            ey = int(crown_cy+math.sin(ang)*length)
            # Jagged lightning
            mid_x = int((crown_cx+ex)//2 + random.randint(-8,8))
            mid_y = int((crown_cy+ey)//2 + random.randint(-8,8))
            cv2.line(glow,(crown_cx,crown_cy),(mid_x,mid_y),
                     _col(col,pulse),2,cv2.LINE_AA)
            cv2.line(glow,(mid_x,mid_y),(ex,ey),
                     _col(col,pulse*0.7),2,cv2.LINE_AA)
            cv2.circle(glow,(ex,ey),3,gold,-1,cv2.LINE_AA)

        # Golden winged helmet lines 
        for tmp, side in [(ltmp,-1),(rtmp,1)]:
            wing_tip = (tmp[0]+side*28, tmp[1]-20)
            wing_tip2= (tmp[0]+side*35, tmp[1]+5)
            cv2.line(glow, tmp, wing_tip,  _col(gold,0.8),3,cv2.LINE_AA)
            cv2.line(glow, tmp, wing_tip2, _col(gold,0.6),2,cv2.LINE_AA)
            cv2.circle(glow,wing_tip,4,gold,-1,cv2.LINE_AA)

        # Eye lightning 
        for ep in [le,re]:
            cv2.ellipse(glow,ep,(10,5),0,0,360,_col(col,pulse*0.7),-1,cv2.LINE_AA)
            cv2.ellipse(glow,ep,(4,2),0,0,360,COLORS["white"],-1,cv2.LINE_AA)

        # Forehead Mjolnir rune (simplified)
        r_w = 8
        cv2.rectangle(frame,
                      (fore[0]-r_w,fore[1]-r_w),
                      (fore[0]+r_w,fore[1]+r_w),
                      _col(gold,0.6), 1, cv2.LINE_AA)
        cv2.line(frame,(fore[0],fore[1]-r_w),(fore[0],fore[1]+r_w),
                 _col(gold,0.5),1,cv2.LINE_AA)
        cv2.circle(glow,fore,r_w+4,_col(col,pulse*0.3),-1,cv2.LINE_AA)



# Screen Shake  

class ScreenShake:
    """
    Tracks a decaying shake magnitude and produces a per-frame (dx, dy)
    pixel offset. Call kick() on big impacts, sample() every frame to get
    the offset, then use cv2.warpAffine or simple ROI shift to apply it.
    Decays exponentially so it never needs manual reset logic.
    """

    def __init__(self, decay=6.0):
        self.magnitude = 0.0
        self.decay     = decay
        self.t         = 0.0

    def kick(self, amount):
        """Add shake. Multiple kicks in one frame stack additively, capped."""
        self.magnitude = min(40.0, self.magnitude + amount)

    def update(self, dt):
        self.t += dt
        self.magnitude *= math.exp(-self.decay * dt)
        if self.magnitude < 0.05:
            self.magnitude = 0.0

    def sample(self):
        """Returns (dx, dy) integer pixel offset for this frame."""
        if self.magnitude <= 0:
            return 0, 0
        ang = random.uniform(0, math.tau)
        r   = self.magnitude * random.uniform(0.3, 1.0)
        return int(math.cos(ang) * r), int(math.sin(ang) * r)

    @staticmethod
    def apply(frame, dx, dy):
        """Shift frame contents by (dx, dy), reusing the same buffer (no copy)."""
        if dx == 0 and dy == 0:
            return frame
        h, w = frame.shape[:2]
        shifted = np.zeros_like(frame)
        x1_src, x2_src = max(0, -dx), min(w, w - dx)
        y1_src, y2_src = max(0, -dy), min(h, h - dy)
        x1_dst, y1_dst = max(0, dx), max(0, dy)
        sw = x2_src - x1_src
        sh = y2_src - y1_src
        if sw > 0 and sh > 0:
            shifted[y1_dst:y1_dst+sh, x1_dst:x1_dst+sw] = \
                frame[y1_src:y1_src+sh, x1_src:x1_src+sw]
        return shifted



# Ribbon Beam  


class RibbonBeam:
    """
    A flexible energy ribbon defined by an arbitrary list of control points
    (not just two endpoints like LaserBeam). Used by new gestures that need
    a curved or multi-jointed beam (e.g. along several knuckles at once).
    Width tapers from base_width at the start to tip_width at the end.
    """

    def __init__(self, color=COLORS["plasma"], base_width=10, tip_width=2):
        self.color      = color
        self.base_width = base_width
        self.tip_width  = tip_width
        self.time       = 0.0

    def update(self, dt):
        self.time += dt

    def draw(self, frame, glow, points, flicker=True):
        """points: list of (x, y) tuples, at least 2 entries."""
        n = len(points)
        if n < 2:
            return
        f = 0.85 + math.sin(self.time * 24) * 0.15 if flicker else 1.0
        for i in range(1, n):
            prog  = i / (n - 1)
            width = max(1, int(lerp(self.base_width, self.tip_width, prog)))
            col   = _col(self.color, f)
            p1 = (int(points[i-1][0]), int(points[i-1][1]))
            p2 = (int(points[i][0]),   int(points[i][1]))
            cv2.line(glow,  p1, p2, _col(self.color, 0.3*f), width + 4, cv2.LINE_AA)
            cv2.line(glow,  p1, p2, col,                      width,     cv2.LINE_AA)
            cv2.line(glow,  p1, p2, _col(COLORS["white"], 0.5*f), max(1, width//3), cv2.LINE_AA)
            cv2.line(frame, p1, p2, _col(self.color, 0.15*f), 1, cv2.LINE_AA)



# HUD Renderer  

class HUDRenderer:
    FONT  = cv2.FONT_HERSHEY_DUPLEX
    FONTS = cv2.FONT_HERSHEY_SIMPLEX

    def __init__(self):
        self.fps_history = deque(maxlen=30)
        self.anim = 0.0

    def _brackets(self, frame, x, y, w, h, col, size=16):
        for cx, cy in [(x,y),(x+w,y),(x,y+h),(x+w,y+h)]:
            sx = 1 if cx==x else -1
            sy = 1 if cy==y else -1
            cv2.line(frame,(cx,cy),(cx+sx*size,cy),col,2)
            cv2.line(frame,(cx,cy),(cx,cy+sy*size),col,2)

    def draw(self, frame, fps, gesture, power, confidence,
             hand_detected, particle_count,
             dual_active, face_mode, hands_count):
        h, w = frame.shape[:2]
        self.fps_history.append(fps)
        avg_fps = sum(self.fps_history)/len(self.fps_history)
        self.anim += 0.05

        hud   = (0, 220, 180)
        alert = (0, 80, 255)
        good  = (0, 255, 120)
        dim   = (0, 100, 80)

        # --- Left panel ---
        px, py, pw, ph = 12, 12, 275, 165
        # Dark panel background without frame.copy – draw semi-transparent rect
        # via direct pixel blend on a pre-sliced ROI
        roi = frame[py:py+ph, px:px+pw]
        dark = np.zeros_like(roi)
        dark[:] = (10, 10, 20)
        cv2.addWeighted(dark, 0.52, roi, 0.48, 0, roi)
        cv2.rectangle(frame,(px,py),(px+pw,py+ph),dim,1)
        self._brackets(frame,px,py,pw,ph,hud,14)

        fps_col = good if avg_fps>=25 else alert
        cv2.putText(frame,f"FPS  {avg_fps:5.1f}",(px+10,py+26),self.FONT,0.5,fps_col,1,cv2.LINE_AA)

        cv2.putText(frame,"GESTURE",(px+10,py+52),self.FONTS,0.38,dim,1,cv2.LINE_AA)
        cv2.putText(frame,gesture.upper() if gesture else "NONE",
                    (px+10,py+68),self.FONT,0.52,hud,1,cv2.LINE_AA)

        cv2.putText(frame,"POWER",(px+10,py+90),self.FONTS,0.38,dim,1,cv2.LINE_AA)
        cv2.putText(frame,(power or "STANDBY").upper(),
                    (px+10,py+106),self.FONT,0.44,good,1,cv2.LINE_AA)

        # Confidence bar
        conf_y = py+124
        bar_w  = pw-20
        cv2.rectangle(frame,(px+10,conf_y),(px+10+bar_w,conf_y+6),dim,-1)
        fw2 = int(bar_w*confidence)
        bc = good if confidence>0.7 else (0,200,255)
        cv2.rectangle(frame,(px+10,conf_y),(px+10+fw2,conf_y+6),bc,-1)
        cv2.putText(frame,f"CONF {confidence*100:.0f}%",
                    (px+10,conf_y-2),self.FONTS,0.32,dim,1,cv2.LINE_AA)

        # Hands count badge
        hc_col = good if hands_count==2 else (0,200,255) if hands_count==1 else alert
        cv2.putText(frame,f"HANDS: {hands_count}",
                    (px+10,py+150),self.FONTS,0.42,hc_col,1,cv2.LINE_AA)

        # Top-right status 
        sx = w-200; sy = 12
        status = "LOCKED ON" if hand_detected else "SCANNING.."
        sc = good if hand_detected else alert
        cv2.putText(frame,status,(sx,sy+22),self.FONT,0.5,sc,1,cv2.LINE_AA)
        if not hand_detected:
            scan_y = int(sy+30+(math.sin(self.anim*3)*0.5+0.5)*60)
            cv2.line(frame,(sx,scan_y),(sx+180,scan_y),alert,1)

        # Dual-hand badge
        if dual_active:
            pulse = int(180+math.sin(self.anim*6)*75)
            dual_col = (0,pulse,255)
            cv2.putText(frame,"⚡ DUAL ACTIVE",(sx,sy+46),self.FONTS,0.44,dual_col,1,cv2.LINE_AA)

        # Face sticker badge
        if face_mode != "none":
            cv2.putText(frame,f"FACE: {face_mode.upper().replace('_',' ')}",
                        (sx,sy+68),self.FONTS,0.4,(255,180,100),1,cv2.LINE_AA)

        cv2.putText(frame,f"PTL {particle_count:4d}",
                    (sx,sy+90),self.FONTS,0.38,dim,1,cv2.LINE_AA)

    
        # Key hints bottom-right
        hints = ["[Q] QUIT","[R] RESET","[B] BLOOM","[F] FACE"]
        for i,hint in enumerate(hints):
            cv2.putText(frame,hint,(w-105,h-12-i*16),self.FONTS,0.3,dim,1,cv2.LINE_AA)