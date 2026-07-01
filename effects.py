"""
effects.py  
"""

import cv2
import numpy as np
import math
import time
import random
from collections import deque
from vfx_engine import (
    COLORS, clamp, lerp, dist, _col, ParticlePool,
    LightningBolt, Trail, Shockwave
)

# Extra colours for new effects
EXTRA_COLORS = {
    "mind":    ( 50, 220, 255),  
    "soul":    (  0, 100, 255),   
    "time":    ( 30, 200,  60),  
    "space":   (220,  50,  50),   
    "power":   (180,  20, 200),   
    "reality": ( 30,  30, 220),   
    "frost":   (255, 230, 180),  
    "quantum": (200, 255, 150),   
    "photon":  (255, 240, 200),
}



# AdvancedLaser  

class AdvancedLaser:
    """
    Full-featured laser beam:
    - Smooth Catmull-Rom spline through recent tip positions
    - Prismatic colour fringe (RGB split along beam width)
    - Animated heat-shimmer perpendicular oscillation
    - Charge-up pulse at origin (palm)
    - Sparks emitted along full beam length, not just tip
    - Auto brightness flicker simulating energy fluctuation
    """

    def __init__(self, color=COLORS["cyan"]):
        self.color   = color
        self.history = deque(maxlen=20)   # tip position history
        self.time    = 0.0
        self.charge  = 0.0               # ramps 0→1 in first 0.4 s

    def update(self, dt, tip, pool, origin):
        self.time  += dt
        self.charge = min(1.0, self.charge + dt * 2.5)
        self.history.append((float(tip[0]), float(tip[1])))

        # Emit sparks along beam every frame
        pts = list(self.history)
        if len(pts) > 3 and random.random() < 0.7:
            # Pick a random point along the beam
            idx = random.randint(0, len(pts)-1)
            px, py = pts[idx]
            pool.emit(px, py, 1, 60, 0.25, 2, self.color,
                      COLORS["white"], spread=0.6, gravity=-10, glow_mult=1.5)

        # Origin charge sparks
        if random.random() < 0.5:
            pool.emit(origin[0], origin[1], 1, 50, 0.2, 2,
                      self.color, COLORS["white"], spread=math.pi,
                      angle_bias=-math.pi/2)

    def _catmull(self, pts, steps=6):
        """Generate smooth Catmull-Rom spline through pts."""
        result = []
        n = len(pts)
        if n < 4:
            return pts
        for i in range(1, n - 2):
            p0, p1, p2, p3 = pts[i-1], pts[i], pts[i+1], pts[i+2]
            for s in range(steps):
                t = s / steps
                t2, t3 = t*t, t*t*t
                x = 0.5*((2*p1[0]) + (-p0[0]+p2[0])*t +
                          (2*p0[0]-5*p1[0]+4*p2[0]-p3[0])*t2 +
                          (-p0[0]+3*p1[0]-3*p2[0]+p3[0])*t3)
                y = 0.5*((2*p1[1]) + (-p0[1]+p2[1])*t +
                          (2*p0[1]-5*p1[1]+4*p2[1]-p3[1])*t2 +
                          (-p0[1]+3*p1[1]-3*p2[1]+p3[1])*t3)
                result.append((int(x), int(y)))
        return result

    def draw(self, frame, glow, tip, origin):
        pts = list(self.history)
        if len(pts) < 2:
            return

        t       = self.time
        flicker = 0.82 + math.sin(t * 28) * 0.18
        charge  = self.charge

        # Build smooth spline
        spline = self._catmull(pts) if len(pts) >= 4 else pts
        n = len(spline)

        # Draw layered beam along spline
        for i in range(1, n):
            prog  = i / n                         # 0 → 1 along beam
            alpha = prog * flicker * charge
            p1    = spline[i-1]
            p2    = spline[i]

            # Heat shimmer 
            shimmer = 0
            if 0.2 < prog < 0.8:
                shimmer = int(math.sin(t * 40 + prog * 15) * 1.5)

            sp1 = (p1[0], p1[1] + shimmer)
            sp2 = (p2[0], p2[1] + shimmer)

            # Prismatic layers: wide purple → mid cyan → narrow white
            cv2.line(glow, sp1, sp2, _col(COLORS["violet"], alpha * 0.4), 7, cv2.LINE_AA)
            cv2.line(glow, sp1, sp2, _col(self.color,       alpha * 0.8), 4, cv2.LINE_AA)
            cv2.line(glow, sp1, sp2, _col(COLORS["white"],  alpha * 0.6), 2, cv2.LINE_AA)
            cv2.line(frame, sp1, sp2, _col(self.color, alpha * 0.15), 1, cv2.LINE_AA)

        # Tip flare
        cx, cy = int(tip[0]), int(tip[1])
        tip_r   = int(8 * charge)
        cv2.circle(glow, (cx, cy), tip_r + 8,  _col(self.color, 0.25 * flicker), -1, cv2.LINE_AA)
        cv2.circle(glow, (cx, cy), tip_r + 3,  _col(self.color, 0.6  * flicker), -1, cv2.LINE_AA)
        cv2.circle(glow, (cx, cy), tip_r,       self.color, -1, cv2.LINE_AA)
        cv2.circle(glow, (cx, cy), max(2, tip_r-3), COLORS["white"], -1, cv2.LINE_AA)

        # 4-point star cross flare
        star_len = int(20 * charge * flicker)
        for ang in [0, math.pi/4, math.pi/2, 3*math.pi/4]:
            for sign in [1, -1]:
                ex = int(cx + math.cos(ang + sign * 0.01) * star_len)
                ey = int(cy + math.sin(ang + sign * 0.01) * star_len)
                cv2.line(glow, (cx, cy), (ex, ey), _col(self.color, 0.7 * flicker), 1, cv2.LINE_AA)

        # Origin glow ring (charge indicator)
        ox, oy = int(origin[0]), int(origin[1])
        ring_r  = int(10 + 6 * math.sin(t * 8))
        cv2.circle(glow, (ox, oy), ring_r, _col(self.color, 0.4 * charge), 2, cv2.LINE_AA)
        cv2.circle(glow, (ox, oy), 5,       _col(self.color, 0.8 * charge), -1, cv2.LINE_AA)

    def reset(self):
        self.history.clear()
        self.charge = 0.0



# NeonTrailSystem 

class NeonTrailSystem:
    """
    Records hand positions over ~2 seconds and draws a glowing colour-cycling
    ribbon — like leaving a neon light painting in the air.
    """

    def __init__(self, color=COLORS["cyan"]):
        self.segments = deque(maxlen=80)   
        self.time     = 0.0
        self.hue_t    = 0.0
        self.trail_life = 2.0

    @staticmethod
    def _hsv_to_bgr(h, s=1.0, v=1.0):
        h = h % 1.0
        i = int(h * 6)
        f = h * 6 - i
        p, q, x_ = v*(1-s), v*(1-s*f), v*(1-s*(1-f))
        bgr = [(v,x_,p),(q,v,p),(p,v,x_),(p,q,v),(x_,p,v),(v,p,q)][i%6]
        return (int(bgr[2]*255), int(bgr[1]*255), int(bgr[0]*255))

    def add(self, pt, dt):
        self.time  += dt
        self.hue_t += dt * 0.4
        col = self._hsv_to_bgr(self.hue_t % 1.0)
        self.segments.append((float(pt[0]), float(pt[1]), self.time, col))

    def draw(self, frame, glow):
        now  = self.time
        segs = list(self.segments)
        for i in range(1, len(segs)):
            x1, y1, t1, c1 = segs[i-1]
            x2, y2, t2, c2 = segs[i]
            age   = now - t2
            if age > self.trail_life:
                continue
            alpha = max(0.0, 1.0 - age / self.trail_life)
            alpha = alpha ** 1.5          # non-linear fade
            thick = max(1, int(3 * alpha))
            p1 = (int(x1), int(y1))
            p2 = (int(x2), int(y2))
            cv2.line(glow,  p1, p2, _col(c2, alpha * 0.9), thick + 2, cv2.LINE_AA)
            cv2.line(frame, p1, p2, _col(c2, alpha * 0.2), 1,         cv2.LINE_AA)

    def clear(self):
        self.segments.clear()



# PlasmaOrb  

class PlasmaOrb:
    """
    A glowing plasma sphere with random internal lightning arcs,
    pulsating outer shell, and particle corona.
    Inspired by Thor/Loki energy orbs.
    """

    def __init__(self, color=COLORS["electric"], radius=38):
        self.color   = color
        self.radius  = radius
        self.time    = 0.0
        self.bolts   = [LightningBolt(color, 6, 18, 0.0, 0.8) for _ in range(4)]
        self.bolt_endpoints = [(0, 0, 0, 0)] * 4
        self._regen_timer = 0.0

    def update(self, dt, pool, cx, cy):
        self.time += dt
        self._regen_timer += dt
        r = self.radius

        # Regenerate bolt endpoints periodically
        if self._regen_timer > 0.12:
            self._regen_timer = 0.0
            for i in range(4):
                a1 = random.uniform(0, math.tau)
                a2 = a1 + random.uniform(math.pi * 0.5, math.pi * 1.5)
                x1 = cx + math.cos(a1) * r * 0.7
                y1 = cy + math.sin(a1) * r * 0.7
                x2 = cx + math.cos(a2) * r * 0.7
                y2 = cy + math.sin(a2) * r * 0.7
                self.bolt_endpoints[i] = (x1, y1, x2, y2)

        for i, bolt in enumerate(self.bolts):
            x1, y1, x2, y2 = self.bolt_endpoints[i]
            bolt.update((x1, y1), (x2, y2), dt)

        # Corona particles
        if random.random() < 0.4:
            ang = random.uniform(0, math.tau)
            px = cx + math.cos(ang) * r
            py = cy + math.sin(ang) * r
            pool.emit(px, py, 1, 40, 0.4, 2, self.color,
                      COLORS["white"], spread=0.4, angle_bias=ang, glow_mult=1.8)

    def draw(self, frame, glow, cx, cy):
        icx, icy = int(cx), int(cy)
        r        = self.radius
        t        = self.time
        pulse    = 0.7 + math.sin(t * 7) * 0.3

        # Outer glow shells
        for rad, a in [(r+18, 0.07), (r+10, 0.18), (r+4, 0.40), (r, 0.70)]:
            cv2.circle(glow, (icx, icy), rad, _col(self.color, a * pulse), -1, cv2.LINE_AA)

        # White hot core
        cv2.circle(glow, (icx, icy), max(2, r // 4), COLORS["white"], -1, cv2.LINE_AA)

        # Internal arcs
        for bolt in self.bolts:
            bolt.draw(frame, glow)

        # Outer ring crackle
        cv2.circle(frame, (icx, icy), r + 1, _col(self.color, 0.3), 1, cv2.LINE_AA)



# FrostEffect  

class FrostEffect:
    """
    Crystalline ice spikes radiate from the hand centre.
    Crystals grow over time and particles drift downward like snowflakes.
    """

    def __init__(self):
        self.time        = 0.0
        self.growth      = 0.0
        self.max_growth  = 1.0
        self.color       = EXTRA_COLORS["frost"]
        self.crystal_ang = [i * (math.tau / 6) for i in range(6)]

    def update(self, dt, pool, cx, cy):
        self.time   += dt
        self.growth  = min(self.max_growth, self.growth + dt * 0.8)
        r = 30 + 50 * self.growth

        # Snowflake particles
        if random.random() < 0.6:
            ang = random.uniform(0, math.tau)
            px  = cx + math.cos(ang) * random.uniform(0, r)
            py  = cy + math.sin(ang) * random.uniform(0, r)
            pool.emit(px, py, 1, 20, 1.2, 2, self.color,
                      (200, 240, 255), spread=0.2, gravity=18, drag=0.8)

    def draw(self, frame, glow, cx, cy):
        icx, icy = int(cx), int(cy)
        t        = self.time
        g        = self.growth
        r_outer  = int((30 + 55 * g))
        col      = self.color
        pulse    = 0.7 + math.sin(t * 5) * 0.3

        # 6 main ice spikes
        for i, base_ang in enumerate(self.crystal_ang):
            ang    = base_ang + math.sin(t * 0.5 + i) * 0.08
            length = int(r_outer * (0.6 + math.sin(t * 2 + i * 1.2) * 0.4))
            tip_x  = int(icx + math.cos(ang) * length)
            tip_y  = int(icy + math.sin(ang) * length)
            # Main spike
            cv2.line(glow, (icx, icy), (tip_x, tip_y),
                     _col(col, pulse * 0.9), 2, cv2.LINE_AA)
            # Sub-spikes
            for sub in [-0.35, 0.35]:
                sub_len = length * 0.45
                sa      = ang + sub
                sx = int(icx + math.cos(ang) * length * 0.5 + math.cos(sa) * sub_len * 0.5)
                sy = int(icy + math.sin(ang) * length * 0.5 + math.sin(sa) * sub_len * 0.5)
                cv2.line(glow, (int(icx + math.cos(ang)*length*0.4),
                                int(icy + math.sin(ang)*length*0.4)),
                         (sx, sy), _col(col, pulse * 0.55), 1, cv2.LINE_AA)

        # Frost ring
        cv2.circle(glow, (icx, icy), r_outer, _col(col, pulse * 0.5), 1, cv2.LINE_AA)
        cv2.circle(glow, (icx, icy), max(1, r_outer - 8), _col(col, pulse * 0.2), 1, cv2.LINE_AA)

        # Inner glow
        for rad, a in [(18, 0.12), (10, 0.35), (5, 0.7)]:
            cv2.circle(glow, (icx, icy), rad, _col(col, a * pulse), -1, cv2.LINE_AA)

    def reset(self):
        self.growth = 0.0



# InfinityGauntlet

class InfinityGauntlet:
    """
    Powers up the hand with all six Infinity Stone colours cycling through,
    golden armour lines along finger bones, and a massive power aura.
    """

    GEM_COLORS = [
        EXTRA_COLORS["space"],   
        EXTRA_COLORS["mind"],    
        EXTRA_COLORS["reality"], 
        EXTRA_COLORS["power"],   
        EXTRA_COLORS["time"],    
        EXTRA_COLORS["soul"],    
    ]

    def __init__(self):
        self.time      = 0.0
        self.gem_idx   = 0
        self.gem_timer = 0.0
        self.current_gem_color = self.GEM_COLORS[0]
        self.power_level = 0.0

    def update(self, dt, pool, cx, cy):
        self.time       += dt
        self.gem_timer  += dt
        self.power_level = min(1.0, self.power_level + dt * 0.6)

        # Cycle gem colour every 
        if self.gem_timer > 0.5:
            self.gem_timer = 0.0
            self.gem_idx   = (self.gem_idx + 1) % 6
            self.current_gem_color = self.GEM_COLORS[self.gem_idx]

        # Emit powerful particles
        if random.random() < 0.7 * self.power_level:
            ang = random.uniform(0, math.tau)
            r   = 30 + 40 * self.power_level
            px  = cx + math.cos(ang) * random.uniform(0, r)
            py  = cy + math.sin(ang) * random.uniform(0, r)
            pool.emit(px, py, 2, 100, 0.5, 4,
                      self.current_gem_color, COLORS["gold"],
                      spread=0.5, gravity=-30, glow_mult=2.0)

    def draw(self, frame, glow, cx, cy, lm):
        icx, icy = int(cx), int(cy)
        t        = self.time
        p        = self.power_level
        col      = self.current_gem_color
        gold     = COLORS["gold"]
        pulse    = 0.65 + math.sin(t * 9) * 0.35

        # Golden aura shells
        for r, a in [(70, 0.06), (50, 0.14), (34, 0.28), (20, 0.55)]:
            cv2.circle(glow, (icx, icy), int(r * p), _col(gold, a * pulse * p), -1, cv2.LINE_AA)

        # Gem-coloured outer crackle ring
        cv2.circle(glow, (icx, icy), int(72 * p), _col(col, pulse * 0.7 * p), 3, cv2.LINE_AA)

        # Rotating gem arc segments
        for k in range(6):
            gem_col = self.GEM_COLORS[k]
            ang     = t * 2.5 + k * (math.tau / 6)
            a0, a1  = ang, ang + math.tau / 10
            pts     = [(int(icx + math.cos(a0 + (a1-a0)*s/5) * 65 * p),
                        int(icy + math.sin(a0 + (a1-a0)*s/5) * 65 * p))
                       for s in range(6)]
            for i in range(1, len(pts)):
                cv2.line(glow, pts[i-1], pts[i], _col(gem_col, pulse * p), 2, cv2.LINE_AA)

        # Gold lines along knuckles
        knuckle_pairs = [(5, 8), (9, 12), (13, 16), (17, 20)]
        for mcp_i, tip_i in knuckle_pairs:
            if len(lm) > tip_i:
                mp  = (int(lm[mcp_i][0]), int(lm[mcp_i][1]))
                tip = (int(lm[tip_i][0]),  int(lm[tip_i][1]))
                cv2.line(glow, mp, tip, _col(gold, pulse * 0.6), 2, cv2.LINE_AA)

        # Centre gem
        cv2.circle(glow, (icx, icy), 10, col,             -1, cv2.LINE_AA)
        cv2.circle(glow, (icx, icy), 5,  COLORS["white"], -1, cv2.LINE_AA)



# GravityWell  

class GravityWell:
    """
    Draws a spiralling gravity distortion field. Particles spiral inward.
    Inspired by Strange's time stone / dimensional effects.
    """

    def __init__(self, color=EXTRA_COLORS["time"]):
        self.color = color
        self.time  = 0.0
        self.arms  = 3

    def update(self, dt, pool, cx, cy):
        self.time += dt
        # Emit particles in spiral arms
        for arm in range(self.arms):
            if random.random() < 0.4:
                base_ang = self.time * 3 + arm * (math.tau / self.arms)
                r        = random.uniform(55, 95)
                px       = cx + math.cos(base_ang) * r
                py       = cy + math.sin(base_ang) * r
                # Velocity directed inward and tangentially
                inward_ang = math.atan2(cy - py, cx - px)
                vx = math.cos(inward_ang + 0.5) * 80
                vy = math.sin(inward_ang + 0.5) * 80
                p = pool.acquire()
                if p:
                    p.reset(px, py, vx, vy, 0.9, 3, self.color,
                            COLORS["white"], gravity=0, drag=0.3, glow_mult=1.5)

    def draw(self, frame, glow, cx, cy):
        icx, icy = int(cx), int(cy)
        t        = self.time
        col      = self.color

        # Spiral arm lines
        for arm in range(self.arms):
            pts = []
            for step in range(24):
                ang = t * 3 + arm * (math.tau / self.arms) - step * 0.28
                r   = max(0, 90 - step * 4)
                pts.append((int(icx + math.cos(ang) * r),
                             int(icy + math.sin(ang) * r)))
            for i in range(1, len(pts)):
                a = 1.0 - i / len(pts)
                cv2.line(glow, pts[i-1], pts[i], _col(col, a * 0.8), 2, cv2.LINE_AA)

        # Event horizon ring
        for r, a in [(22, 0.5), (14, 0.7), (7, 0.9)]:
            cv2.circle(glow, (icx, icy), r, _col(col, a), -1, cv2.LINE_AA)
        cv2.circle(glow, (icx, icy), 4, COLORS["white"], -1, cv2.LINE_AA)



# Captain Marvel Burst 

class CaptainMarvelBurst:
    """
    Full-body photon energy nova expanding outward from the hand,
    with golden-white rays and cosmic particle shockwave.
    Triggers once, lasts ~1.2 seconds.
    """

    def __init__(self, cx, cy, pool):
        self.cx      = cx
        self.cy      = cy
        self.time    = 0.0
        self.max_age = 1.2
        self.active  = True
        self.ray_count = 16
        self.ray_angles = [i * (math.tau / self.ray_count) for i in range(self.ray_count)]
        # Burst particles
        pool.emit(cx, cy, 60, 350, 0.8, 8,
                  EXTRA_COLORS["photon"], COLORS["gold"],
                  spread=math.pi, gravity=-20, glow_mult=2.5)
        pool.emit(cx, cy, 30, 200, 0.5, 5,
                  COLORS["white"], EXTRA_COLORS["photon"],
                  spread=math.pi, glow_mult=2.0)

    def update(self, dt):
        self.time += dt
        if self.time > self.max_age:
            self.active = False

    def draw(self, frame, glow):
        if not self.active:
            return
        t     = self.time
        prog  = t / self.max_age          
        alpha = max(0.0, 1.0 - prog)
        icx, icy = int(self.cx), int(self.cy)
        col      = EXTRA_COLORS["photon"]

        # Expanding ring
        r_ring = int(prog * 280)
        cv2.circle(glow, (icx, icy), r_ring, _col(col, alpha * 0.8), 3, cv2.LINE_AA)
        cv2.circle(glow, (icx, icy), max(1, r_ring - 6), _col(COLORS["gold"], alpha * 0.4), 1, cv2.LINE_AA)

        # Rays
        ray_len = int(prog * 320)
        for ang in self.ray_angles:
            w = 0.5 + 0.5 * math.sin(t * 20 + ang * 3)
            ex = int(icx + math.cos(ang) * ray_len)
            ey = int(icy + math.sin(ang) * ray_len)
            cv2.line(glow, (icx, icy), (ex, ey), _col(col, alpha * w * 0.7), 2, cv2.LINE_AA)

        # Core
        core_r = int(max(4, 40 * (1 - prog)))
        cv2.circle(glow, (icx, icy), core_r, _col(col, alpha), -1, cv2.LINE_AA)
        cv2.circle(glow, (icx, icy), max(2, core_r - 4), COLORS["white"], -1, cv2.LINE_AA)



# Dual Aura System  

class DualAuraSystem:
    """
    Fills the space between two hands with flowing energy particles,
    oscillating field lines, and a central focal glow.
    Used for generic dual-hand ambient effects.
    """

    def __init__(self, color1, color2):
        self.color1 = color1
        self.color2 = color2
        self.time   = 0.0
        self.field_phase = 0.0

    def update(self, dt, pool, lx, ly, rx, ry):
        self.time       += dt
        self.field_phase += dt * 4.0

        # Emit particles along the axis between hands
        count = 3
        for _ in range(count):
            t2  = random.random()
            px  = lerp(lx, rx, t2) + random.gauss(0, 12)
            py  = lerp(ly, ry, t2) + random.gauss(0, 12)
            col = (int(lerp(self.color1[0], self.color2[0], t2)),
                   int(lerp(self.color1[1], self.color2[1], t2)),
                   int(lerp(self.color1[2], self.color2[2], t2)))
            pool.emit(px, py, 1, 30, 0.6, 3, col, COLORS["white"],
                      spread=0.4, gravity=-15, glow_mult=1.5)

    def draw(self, frame, glow, lx, ly, rx, ry):
        t    = self.time
        axis = dist((lx, ly), (rx, ry))
        if axis < 1:
            return

        # Field lines perpendicular to hand axis
        steps = 10
        for i in range(steps):
            prog = i / (steps - 1)
            px   = lerp(lx, rx, prog)
            py   = lerp(ly, ry, prog)
            # Perpendicular oscillation
            perp_ang = math.atan2(ry - ly, rx - lx) + math.pi / 2
            osc      = math.sin(self.field_phase + prog * math.pi * 2) * 18
            fx = px + math.cos(perp_ang) * osc
            fy = py + math.sin(perp_ang) * osc

            col = (int(lerp(self.color1[0], self.color2[0], prog)),
                   int(lerp(self.color1[1], self.color2[1], prog)),
                   int(lerp(self.color1[2], self.color2[2], prog)))
            cv2.circle(glow, (int(fx), int(fy)), 3, col, -1, cv2.LINE_AA)

        # Central focal glow
        mx, my = int((lx + rx) / 2), int((ly + ry) / 2)
        pulse  = 0.6 + math.sin(t * 6) * 0.4
        mid_col = (int((self.color1[0] + self.color2[0]) / 2),
                   int((self.color1[1] + self.color2[1]) / 2),
                   int((self.color1[2] + self.color2[2]) / 2))
        for r, a in [(20, 0.15), (12, 0.35), (6, 0.7)]:
            cv2.circle(glow, (mx, my), r, _col(mid_col, a * pulse), -1, cv2.LINE_AA)



# SynergyBeam  

class SynergyBeam:
    """
    A tight, focused energy beam connecting both hands.
    Multiple layered lines with oscillating width for a living beam feel.
    """

    def __init__(self, color=COLORS["cosmic"]):
        self.color = color
        self.time  = 0.0
        self.bolt  = LightningBolt(color, 10, 8, 0.1, 1.0)

    def update(self, dt, lx, ly, rx, ry):
        self.time += dt
        self.bolt.update((lx, ly), (rx, ry), dt)

    def draw(self, frame, glow, lx, ly, rx, ry):
        t   = self.time
        col = self.color
        ox, oy = int(lx), int(ly)
        ex, ey = int(rx), int(ry)

        flicker = 0.8 + math.sin(t * 25) * 0.2

        # Wide outer glow
        cv2.line(glow, (ox,oy), (ex,ey), _col(col, 0.15*flicker), 14, cv2.LINE_AA)
        cv2.line(glow, (ox,oy), (ex,ey), _col(col, 0.35*flicker),  8, cv2.LINE_AA)
        cv2.line(glow, (ox,oy), (ex,ey), _col(col, 0.70*flicker),  4, cv2.LINE_AA)
        cv2.line(glow, (ox,oy), (ex,ey), _col(COLORS["white"], 0.5*flicker), 1, cv2.LINE_AA)

        # Lightning overlay
        self.bolt.draw(frame, glow)

        # Endpoint bursts
        for cx, cy in [(ox, oy), (ex, ey)]:
            cv2.circle(glow, (cx, cy), 12, _col(col, 0.6*flicker), -1, cv2.LINE_AA)
            cv2.circle(glow, (cx, cy),  5, COLORS["white"], -1, cv2.LINE_AA)



# QuantumTunnel 

class QuantumTunnel:
    """
    Particles emerge from one hand, travel in a wave through a tunnel,
    and arrive at the other hand. Gives a quantum entanglement feel.
    """

    def __init__(self):
        self.time    = 0.0
        self.color   = EXTRA_COLORS["quantum"]
        self.travellers = []   # (t, side) where t is 0→1 progress

    def update(self, dt, pool, lx, ly, rx, ry):
        self.time += dt

        # Spawn new travellers
        if random.random() < 0.5:
            side = random.choice([0, 1])
            self.travellers.append([0.0, side])

        # Update travellers
        alive = []
        for trav in self.travellers:
            trav[0] += dt * 1.8
            if trav[0] >= 1.0:
                # Arrived – burst
                side = trav[1]
                ax = rx if side == 0 else lx
                ay = ry if side == 0 else ly
                pool.emit(ax, ay, 3, 80, 0.3, 3, self.color,
                          COLORS["white"], spread=0.8, glow_mult=1.5)
                continue
            alive.append(trav)
        self.travellers = alive[:20]   # cap travellers

    def draw(self, frame, glow, lx, ly, rx, ry):
        t   = self.time
        col = self.color

        # Tunnel outline
        steps = 14
        for i in range(1, steps):
            prog  = i / steps
            tx    = lerp(lx, rx, prog)
            ty    = lerp(ly, ry, prog)
            osc   = math.sin(t * 8 + prog * math.pi * 2) * 12
            perp  = math.atan2(ry - ly, rx - lx) + math.pi / 2
            wall1 = (int(tx + math.cos(perp) * (10 + osc)),
                     int(ty + math.sin(perp) * (10 + osc)))
            wall2 = (int(tx - math.cos(perp) * (10 + osc)),
                     int(ty - math.sin(perp) * (10 + osc)))
            cv2.circle(glow, wall1, 2, _col(col, 0.4), -1, cv2.LINE_AA)
            cv2.circle(glow, wall2, 2, _col(col, 0.4), -1, cv2.LINE_AA)

        # Draw travellers
        for trav in self.travellers:
            prog = trav[0]
            side = trav[1]
            start_x = lx if side == 0 else rx
            start_y = ly if side == 0 else ry
            end_x   = rx if side == 0 else lx
            end_y   = ry if side == 0 else ly
            px = int(lerp(start_x, end_x, prog))
            py = int(lerp(start_y, end_y, prog))
            r  = max(2, int(5 * (1 - abs(prog - 0.5) * 2)))
            cv2.circle(glow, (px, py), r, col, -1, cv2.LINE_AA)
            cv2.circle(glow, (px, py), r + 3, _col(col, 0.3), -1, cv2.LINE_AA)



# ArcReactorCharge 

class ArcReactorCharge:
    """
    Iron Man arc reactor style concentric rings that emerge from
    the palm and compress inward, building up charge energy.
    """

    def __init__(self, color=COLORS["repulsor"]):
        self.color    = color
        self.time     = 0.0
        self.rings    = []   # each: [radius, alpha]
        self._timer   = 0.0

    def update(self, dt, pool, cx, cy):
        self.time    += dt
        self._timer  += dt

        # Spawn new ring every 0.35 s
        if self._timer > 0.35:
            self._timer = 0.0
            self.rings.append([80.0, 1.0])

        # Contract rings toward centre
        alive = []
        for ring in self.rings:
            ring[0] -= dt * 120   # radius shrinks inward
            ring[1] -= dt * 1.2   # fades
            if ring[0] > 5 and ring[1] > 0:
                alive.append(ring)
            elif ring[0] <= 5:
                # Ring collapsed – energy burst
                pool.emit(cx, cy, 5, 120, 0.3, 4, self.color,
                          COLORS["white"], spread=math.pi, glow_mult=2.0)
        self.rings = alive

    def draw(self, frame, glow, cx, cy):
        icx, icy = int(cx), int(cy)
        t = self.time
        for ring in self.rings:
            r, a = int(ring[0]), ring[1]
            if r <= 0 or a <= 0:
                continue
            cv2.circle(glow, (icx, icy), r,     _col(self.color, a * 0.8), 2, cv2.LINE_AA)
            cv2.circle(glow, (icx, icy), r + 3, _col(self.color, a * 0.3), 1, cv2.LINE_AA)

        # Centre hex pattern
        pulse = 0.6 + math.sin(t * 8) * 0.4
        for k in range(6):
            ang  = t * 1.5 + k * (math.tau / 6)
            hex_r = 14
            hx = int(icx + math.cos(ang) * hex_r)
            hy = int(icy + math.sin(ang) * hex_r)
            nh_ang = ang + math.tau / 6
            nhx = int(icx + math.cos(nh_ang) * hex_r)
            nhy = int(icy + math.sin(nh_ang) * hex_r)
            cv2.line(glow, (hx, hy), (nhx, nhy), _col(self.color, pulse * 0.7), 1, cv2.LINE_AA)

        cv2.circle(glow, (icx, icy), 6,  self.color,     -1, cv2.LINE_AA)
        cv2.circle(glow, (icx, icy), 3,  COLORS["white"],-1, cv2.LINE_AA)



# Advanced Face System  

class AdvancedFaceSystem:
    """
    Extends FaceStickerSystem with:
    - Mouth-open reactive effects (energy breath, scream blast)
    - Eye-blink reactive effects (flash on blink)
    - Head-tilt reactive auras
    - Black Panther vibranium mask
    - Thanos full face overlay
    - Vision synthezoid face
    - Hela horns/headdress
    - Nick Fury eye patch + targeting HUD
    All overlays react to face movement via blendshapes.
    """

    MODES = [
        "none", "iron_man", "scarlet_witch", "doctor_strange",
        "spider_man", "thor", "black_panther", "thanos",
        "hela", "vision", "nick_fury",
        "loki", "groot", "ultron", "corrupted_wanda",
    ]

    def __init__(self):
        self.mode_idx = 0
        self.time     = 0.0
        self.mode     = "none"
        # Blendshape state 
        self.mouth_open  = 0.0
        self.left_blink  = 0.0
        self.right_blink = 0.0
        self.blink_flash = 0.0
        self._breath_bolts = [LightningBolt(COLORS["electric"], 6, 12, 0.1) for _ in range(3)]

    def next_mode(self):
        self.mode_idx = (self.mode_idx + 1) % len(self.MODES)
        self.mode     = self.MODES[self.mode_idx]

    def update(self, dt, blendshapes=None):
        self.time += dt
        self.blink_flash = max(0.0, self.blink_flash - dt * 4)

        if blendshapes:
            bs_dict = {b.category_name: b.score for b in blendshapes}
            self.mouth_open  = bs_dict.get("jawOpen", 0.0)
            lb = bs_dict.get("eyeBlinkLeft", 0.0)
            rb = bs_dict.get("eyeBlinkRight", 0.0)
            # Detect blink event
            if (lb > 0.7 or rb > 0.7) and self.left_blink < 0.7 and self.right_blink < 0.7:
                self.blink_flash = 1.0
            self.left_blink  = lb
            self.right_blink = rb

    def _lm(self, face_lms, idx, fw, fh):
        lm = face_lms[idx]
        return (int(lm.x * fw), int(lm.y * fh))

    def draw(self, frame, glow, face_lms, fw, fh, pool=None):
        if self.mode == "none" or face_lms is None:
            return
        m = self.mode
        if   m == "iron_man":       self._iron_man(frame, glow, face_lms, fw, fh)
        elif m == "scarlet_witch":  self._scarlet_witch(frame, glow, face_lms, fw, fh)
        elif m == "doctor_strange": self._doctor_strange(frame, glow, face_lms, fw, fh)
        elif m == "spider_man":     self._spider_man(frame, glow, face_lms, fw, fh)
        elif m == "thor":           self._thor(frame, glow, face_lms, fw, fh)
        elif m == "black_panther":  self._black_panther(frame, glow, face_lms, fw, fh)
        elif m == "thanos":         self._thanos(frame, glow, face_lms, fw, fh)
        elif m == "hela":           self._hela(frame, glow, face_lms, fw, fh)
        elif m == "vision":         self._vision(frame, glow, face_lms, fw, fh)
        elif m == "nick_fury":      self._nick_fury(frame, glow, face_lms, fw, fh)
        elif m == "loki":           self._loki(frame, glow, face_lms, fw, fh)
        elif m == "groot":          self._groot(frame, glow, face_lms, fw, fh)
        elif m == "ultron":         self._ultron(frame, glow, face_lms, fw, fh)
        elif m == "corrupted_wanda":self._corrupted_wanda(frame, glow, face_lms, fw, fh)

        # Universal blink flash
        if self.blink_flash > 0.05:
            flash_overlay = np.zeros_like(frame)
            flash_overlay[:] = (255, 255, 255)
            cv2.addWeighted(frame, 1.0, flash_overlay, self.blink_flash * 0.25, 0, frame)

    #  helpers 
    def _face_width(self, lms, fw, fh):
        l = self._lm(lms, 234, fw, fh)
        r = self._lm(lms, 454, fw, fh)
        return max(1, abs(r[0] - l[0]))

    def _eye_radius(self, lms, fw, fh, side="left"):
        if side == "left":
            a, b = self._lm(lms, 33, fw, fh), self._lm(lms, 133, fw, fh)
        else:
            a, b = self._lm(lms, 362, fw, fh), self._lm(lms, 263, fw, fh)
        return max(6, abs(b[0] - a[0]) // 2 + 4)

    #  Iron Man 
    def _iron_man(self, frame, glow, lms, fw, fh):
        t = self.time
        le   = self._lm(lms, 33, fw, fh)
        re   = self._lm(lms, 362, fw, fh)
        fore = self._lm(lms, 10, fw, fh)
        chin = self._lm(lms, 152, fw, fh)
        lco  = self._lm(lms, 234, fw, fh)
        rco  = self._lm(lms, 454, fw, fh)
        nose = self._lm(lms, 1, fw, fh)
        mouth_c = self._lm(lms, 13, fw, fh)
        pulse = 0.7 + math.sin(t * 6) * 0.3
        er_L  = self._eye_radius(lms, fw, fh, "left")
        er_R  = self._eye_radius(lms, fw, fh, "right")
        col   = COLORS["repulsor"]

        # Eye glow 
        for r, a in [(er_L+10, 0.1), (er_L+5, 0.3), (er_L, 0.8)]:
            cv2.ellipse(glow, le, (r, r//2+2), 0, 0, 360, _col(col, a*pulse), -1, cv2.LINE_AA)
        for r, a in [(er_R+10, 0.1), (er_R+5, 0.3), (er_R, 0.8)]:
            cv2.ellipse(glow, re, (r, r//2+2), 0, 0, 360, _col(col, a*pulse), -1, cv2.LINE_AA)
        cv2.ellipse(glow, le, (4, 3), 0, 0, 360, COLORS["white"], -1, cv2.LINE_AA)
        cv2.ellipse(glow, re, (4, 3), 0, 0, 360, COLORS["white"], -1, cv2.LINE_AA)

        # Faceplate lines
        fc = (80, 130, 180)
        cv2.line(frame, le,   lco,  fc, 1, cv2.LINE_AA)
        cv2.line(frame, re,   rco,  fc, 1, cv2.LINE_AA)
        cv2.line(frame, fore, nose, fc, 1, cv2.LINE_AA)
        cv2.line(frame, lco,  chin, fc, 1, cv2.LINE_AA)
        cv2.line(frame, rco,  chin, fc, 1, cv2.LINE_AA)

        # Arc reactor on forehead
        cv2.circle(glow, fore, 12, _col(COLORS["cyan"], pulse * 0.9), -1, cv2.LINE_AA)
        cv2.circle(glow, fore, 6,  COLORS["white"], -1, cv2.LINE_AA)
        # Hex ring around arc reactor
        for k in range(6):
            a = t * 1.5 + k * (math.tau / 6)
            hx = int(fore[0] + math.cos(a) * 12)
            hy = int(fore[1] + math.sin(a) * 12)
            cv2.circle(glow, (hx, hy), 2, _col(COLORS["cyan"], pulse * 0.5), -1, cv2.LINE_AA)

        # MOUTH OPEN 
        if self.mouth_open > 0.3:
            power = (self.mouth_open - 0.3) / 0.7
            for width, a in [(16, 0.1), (10, 0.25), (5, 0.6), (2, 1.0)]:
                c = _col(col, a * pulse * power)
                mx, my = mouth_c
                cv2.line(glow, (mx, my), (mx, my + 300), c, width, cv2.LINE_AA)
            cv2.circle(glow, mouth_c, int(10 * power), col, -1, cv2.LINE_AA)

    # Scarlet Witch 
    def _scarlet_witch(self, frame, glow, lms, fw, fh):
        t     = self.time
        fore  = self._lm(lms, 10, fw, fh)
        ltmp  = self._lm(lms, 127, fw, fh)
        rtmp  = self._lm(lms, 356, fw, fh)
        le    = self._lm(lms, 33, fw, fh)
        re    = self._lm(lms, 362, fw, fh)
        lche  = self._lm(lms, 234, fw, fh)
        rche  = self._lm(lms, 454, fw, fh)
        mouth = self._lm(lms, 13, fw, fh)
        fw2   = self._face_width(lms, fw, fh)
        er_L  = self._eye_radius(lms, fw, fh, "left")
        er_R  = self._eye_radius(lms, fw, fh, "right")
        pulse = 0.65 + math.sin(t * 5) * 0.35
        col   = COLORS["scarlet"]
        crown_r = fw2 // 3

        # Eye glow
        for ep, er in [(le, er_L), (re, er_R)]:
            for r, a in [(er+8, 0.12), (er+4, 0.3), (er, 0.65)]:
                cv2.ellipse(glow, ep, (r, r//2+2), 0, 0, 360, _col(col, a*pulse), -1, cv2.LINE_AA)
            cv2.ellipse(glow, ep, (3, 2), 0, 0, 360, COLORS["white"], -1, cv2.LINE_AA)

        # Crown spires (3 main + 2 side)
        crown_cy = fore[1] - 20
        for dx, height in [(-crown_r//2, crown_r//2), (0, crown_r//2+10), (crown_r//2, crown_r//2)]:
            base = (fore[0]+dx, crown_cy+4)
            tip  = (fore[0]+dx, crown_cy-height)
            cv2.line(glow, base, tip, _col(col, pulse), 2, cv2.LINE_AA)
            cv2.circle(glow, tip, 4, col, -1, cv2.LINE_AA)
            # Gem glow at each tip
            cv2.circle(glow, tip, 8, _col(col, pulse*0.3), -1, cv2.LINE_AA)

        # Crown base arc
        cv2.ellipse(glow, (fore[0], crown_cy),
                    (crown_r, crown_r // 3), 0, 200, 340,
                    _col(col, pulse * 0.7), 2, cv2.LINE_AA)

        # Cheek runes (more detailed)
        for cx2, side in [(lche, -1), (rche, 1)]:
            for i, (dy, w) in enumerate([(-8, 10), (-2, 6), (4, 8), (10, 5)]):
                cv2.line(frame,
                         (cx2[0]-w, cx2[1]+dy),
                         (cx2[0]+w, cx2[1]+dy),
                         _col(col, pulse*0.6), 1, cv2.LINE_AA)
            cv2.circle(glow, cx2, 5, _col(col, pulse*0.5), -1, cv2.LINE_AA)

        # Orbiting wisps (6 instead of 4)
        for i in range(6):
            ang = t * 1.3 + i * (math.tau / 6)
            r   = fw2 // 2 + 10
            wx  = int(fore[0] + math.cos(ang) * r)
            wy  = int(fore[1] - 10 + math.sin(ang) * r * 0.55)
            wisp_r = int(4 + math.sin(t * 4 + i) * 2)
            cv2.circle(glow, (wx, wy), wisp_r, _col(col, pulse), -1, cv2.LINE_AA)
            cv2.circle(glow, (wx, wy), wisp_r+4, _col(col, pulse*0.2), -1, cv2.LINE_AA)

        # Mouth open → chaos energy scream
        if self.mouth_open > 0.35:
            power = (self.mouth_open - 0.35) / 0.65
            for _ in range(3):
                ang = random.uniform(-0.6, 0.6) + math.pi / 2
                ex  = int(mouth[0] + math.cos(ang) * 120 * power)
                ey  = int(mouth[1] + math.sin(ang) * 120 * power)
                cv2.line(glow, mouth, (ex, ey), _col(col, pulse * power * 0.8), 3, cv2.LINE_AA)
            cv2.circle(glow, mouth, int(14 * power), _col(col, pulse * power * 0.6), -1, cv2.LINE_AA)

    # Doctor Strange
    def _doctor_strange(self, frame, glow, lms, fw, fh):
        t     = self.time
        fore  = self._lm(lms, 10, fw, fh)
        le    = self._lm(lms, 33, fw, fh)
        re    = self._lm(lms, 362, fw, fh)
        lche  = self._lm(lms, 234, fw, fh)
        rche  = self._lm(lms, 454, fw, fh)
        ltmp  = self._lm(lms, 127, fw, fh)
        rtmp  = self._lm(lms, 356, fw, fh)
        mouth_l = self._lm(lms, 61, fw, fh)
        mouth_r = self._lm(lms, 291, fw, fh)
        chin    = self._lm(lms, 152, fw, fh)
        col     = COLORS["orange"]
        er_L    = self._eye_radius(lms, fw, fh, "left")
        er_R    = self._eye_radius(lms, fw, fh, "right")
        pulse   = 0.7 + math.sin(t * 3) * 0.3

        # Eye of Agamotto (forehead)
        r_ag = 16
        cv2.circle(glow, fore, r_ag + 6, _col(col, 0.1*pulse), -1, cv2.LINE_AA)
        cv2.circle(glow, fore, r_ag + 2, _col(col, 0.3*pulse), -1, cv2.LINE_AA)
        cv2.circle(glow, fore, r_ag,     _col(col, 0.7*pulse),  2, cv2.LINE_AA)
        # Vertical slit pupil
        cv2.ellipse(glow, fore, (r_ag-4, 3), 0, 0, 360, _col(COLORS["gold"], pulse), -1, cv2.LINE_AA)
        cv2.circle(glow, fore, 3, COLORS["white"], -1, cv2.LINE_AA)
        # Rotating arcs around Eye
        for k in range(6):
            a0 = t * 2.5 + k * (math.tau / 6)
            a1 = a0 + math.tau / 10
            pts = [(int(fore[0]+math.cos(a0+(a1-a0)*s/5)*r_ag),
                    int(fore[1]+math.sin(a0+(a1-a0)*s/5)*r_ag)) for s in range(6)]
            for i in range(1, len(pts)):
                cv2.line(glow, pts[i-1], pts[i], _col(col, pulse*0.6), 1, cv2.LINE_AA)

        # Eye glow
        for ep, er in [(le, er_L), (re, er_R)]:
            for r, a in [(er+6, 0.1), (er+3, 0.25), (er, 0.55)]:
                cv2.ellipse(glow, ep, (r, r//2+1), 0, 0, 360, _col(col, a*pulse), -1, cv2.LINE_AA)

        # Temple rotating mini-glyphs
        for tp in [ltmp, rtmp]:
            for k in range(5):
                a0 = t * 2.2 + k * (math.tau / 5)
                a1 = a0 + math.tau / 8
                pts = [(int(tp[0]+math.cos(a0+(a1-a0)*s/4)*12),
                        int(tp[1]+math.sin(a0+(a1-a0)*s/4)*12)) for s in range(5)]
                for j in range(1, len(pts)):
                    cv2.line(glow, pts[j-1], pts[j], _col(col, pulse*0.7), 1, cv2.LINE_AA)

        # Cheek tattoos (detailed rune sets)
        for cx2 in [lche, rche]:
            for dy in range(-9, 12, 6):
                cv2.line(frame, (cx2[0]-5, cx2[1]+dy), (cx2[0]+5, cx2[1]+dy),
                         _col(col, pulse*0.5), 1, cv2.LINE_AA)
            cv2.line(frame, (cx2[0], cx2[1]-9), (cx2[0], cx2[1]+9),
                     _col(col, pulse*0.5), 1, cv2.LINE_AA)
            cv2.circle(glow, cx2, 5, _col(col, pulse*0.4), -1, cv2.LINE_AA)

        # Beard glow lines
        cv2.line(frame, mouth_l, chin, _col(col, 0.4*pulse), 1, cv2.LINE_AA)
        cv2.line(frame, mouth_r, chin, _col(col, 0.4*pulse), 1, cv2.LINE_AA)

    # Spider-Man 
    def _spider_man(self, frame, glow, lms, fw, fh):
        t   = self.time
        le  = self._lm(lms, 33, fw, fh)
        re  = self._lm(lms, 362, fw, fh)
        col = COLORS["scarlet"]
        er_L = self._eye_radius(lms, fw, fh, "left")
        er_R = self._eye_radius(lms, fw, fh, "right")
        pulse = 0.8 + math.sin(t * 8) * 0.2

        for ep, er in [(le, er_L), (re, er_R)]:
            # White lens
            cv2.ellipse(frame, ep, (er, er//2+2), 0, 0, 360, (220, 220, 220), -1, cv2.LINE_AA)
            # Web lines
            for i in range(6):
                ang = i * math.pi / 6
                ex1 = int(ep[0] + math.cos(ang) * er)
                ey1 = int(ep[1] + math.sin(ang) * er//2)
                ex2 = int(ep[0] - math.cos(ang) * er)
                ey2 = int(ep[1] - math.sin(ang) * er//2)
                cv2.line(frame, (ex1, ey1), (ex2, ey2), (30, 30, 30), 1, cv2.LINE_AA)
            # Concentric web rings
            for ring_r in range(er//3, er+1, er//3):
                cv2.ellipse(frame, ep, (ring_r, ring_r//2+1), 0, 0, 360,
                            (40, 40, 40), 1, cv2.LINE_AA)
            # Red border
            cv2.ellipse(frame, ep, (er+2, er//2+4), 0, 0, 360, col, 2, cv2.LINE_AA)
            # Glow
            cv2.ellipse(glow, ep, (er+8, er//2+8), 0, 0, 360, _col(col, pulse*0.35), 2, cv2.LINE_AA)

    # Thor 
    def _thor(self, frame, glow, lms, fw, fh):
        t    = self.time
        fore = self._lm(lms, 10, fw, fh)
        ltmp = self._lm(lms, 127, fw, fh)
        rtmp = self._lm(lms, 356, fw, fh)
        le   = self._lm(lms, 33, fw, fh)
        re   = self._lm(lms, 362, fw, fh)
        mouth = self._lm(lms, 13, fw, fh)
        col  = COLORS["electric"]
        gold = COLORS["gold"]
        fw2  = self._face_width(lms, fw, fh)
        er_L = self._eye_radius(lms, fw, fh, "left")
        er_R = self._eye_radius(lms, fw, fh, "right")
        pulse = 0.7 + math.sin(t * 6) * 0.3

        # Eye glow
        for ep, er in [(le, er_L), (re, er_R)]:
            cv2.ellipse(glow, ep, (er+8, er//2+4), 0, 0, 360, _col(col, pulse*0.6), -1, cv2.LINE_AA)
            cv2.ellipse(glow, ep, (3, 2), 0, 0, 360, COLORS["white"], -1, cv2.LINE_AA)

        # Lightning crown 
        for k in range(5):
            ang    = math.pi + k * (math.pi / 4) - math.pi / 2
            length = 38 + k % 2 * 18
            ex     = int(fore[0] + math.cos(ang) * length)
            ey     = int(fore[1] + math.sin(ang) * length)
            jag_x  = int((fore[0] + ex) // 2 + math.sin(t * 15 + k) * 8)
            jag_y  = int((fore[1] + ey) // 2 + math.cos(t * 15 + k) * 8)
            cv2.line(glow, fore, (jag_x, jag_y),  _col(col, pulse), 2, cv2.LINE_AA)
            cv2.line(glow, (jag_x, jag_y), (ex, ey), _col(col, pulse * 0.7), 2, cv2.LINE_AA)
            cv2.circle(glow, (ex, ey), 4, gold, -1, cv2.LINE_AA)

        # Golden winged helmet
        for tmp, side in [(ltmp, -1), (rtmp, 1)]:
            wing1 = (tmp[0] + side * 30, tmp[1] - 22)
            wing2 = (tmp[0] + side * 38, tmp[1] + 6)
            cv2.line(glow, tmp, wing1, _col(gold, 0.8), 3, cv2.LINE_AA)
            cv2.line(glow, tmp, wing2, _col(gold, 0.6), 2, cv2.LINE_AA)
            cv2.circle(glow, wing1, 5, gold, -1, cv2.LINE_AA)

        # Mouth open → Mjolnir lightning breath
        if self.mouth_open > 0.3:
            power = (self.mouth_open - 0.3) / 0.7
            for i, bolt in enumerate(self._breath_bolts):
                ang = math.pi / 2 + (i - 1) * 0.3
                ex  = int(mouth[0] + math.cos(ang) * 140 * power)
                ey  = int(mouth[1] + math.sin(ang) * 140 * power)
                bolt.update(mouth, (ex, ey), 1/30)
                bolt.draw(frame, glow)

    #  Black Panther
    def _black_panther(self, frame, glow, lms, fw, fh):
        t     = self.time
        fore  = self._lm(lms, 10, fw, fh)
        le    = self._lm(lms, 33, fw, fh)
        re    = self._lm(lms, 362, fw, fh)
        nose  = self._lm(lms, 1, fw, fh)
        chin  = self._lm(lms, 152, fw, fh)
        lco   = self._lm(lms, 234, fw, fh)
        rco   = self._lm(lms, 454, fw, fh)
        ltmp  = self._lm(lms, 127, fw, fh)
        rtmp  = self._lm(lms, 356, fw, fh)
        fw2   = self._face_width(lms, fw, fh)
        col   = EXTRA_COLORS["space"]    # vibranium blue-purple
        gold  = (60, 180, 220)           # Wakandan gold (BGR)
        pulse = 0.7 + math.sin(t * 4) * 0.3
        er_L  = self._eye_radius(lms, fw, fh, "left")
        er_R  = self._eye_radius(lms, fw, fh, "right")

        # Vibranium eye lenses (angled slits)
        for ep, er in [(le, er_L), (re, er_R)]:
            cv2.ellipse(glow, ep, (er+6, er//3), 0, 0, 360, _col(col, 0.7*pulse), -1, cv2.LINE_AA)
            cv2.ellipse(glow, ep, (er,   er//4), 0, 0, 360, _col(col, pulse),     -1, cv2.LINE_AA)
            cv2.ellipse(glow, ep, (3, 1),        0, 0, 360, COLORS["white"],      -1, cv2.LINE_AA)

        # Panther mask outline (face contour lines)
        for pt_a, pt_b in [(fore, ltmp), (fore, rtmp),
                           (ltmp, lco),  (rtmp, rco),
                           (lco, chin),  (rco, chin),
                           (nose, chin)]:
            cv2.line(frame, pt_a, pt_b, _col(gold, pulse*0.5), 1, cv2.LINE_AA)

        # Ear panel triangles
        for tmp, side in [(ltmp, -1), (rtmp, 1)]:
            ear_tip = (tmp[0] + side * 18, tmp[1] - 30)
            ear_l   = (tmp[0] + side * 5,  tmp[1] - 5)
            ear_r   = (tmp[0] + side * 25, tmp[1] - 5)
            pts = np.array([ear_tip, ear_l, ear_r], np.int32)
            cv2.polylines(glow, [pts], True, _col(col, pulse*0.7), 2, cv2.LINE_AA)
            cv2.fillPoly(glow, [pts], _col(col, 0.15*pulse))

        # Vibranium forehead gem
        cv2.circle(glow, fore, 10, _col(col, pulse*0.8), -1, cv2.LINE_AA)
        cv2.circle(glow, fore, 4,  COLORS["white"],      -1, cv2.LINE_AA)
        # Gem inner pattern
        for k in range(4):
            a  = t * 2 + k * (math.tau / 4)
            gx = int(fore[0] + math.cos(a) * 6)
            gy = int(fore[1] + math.sin(a) * 6)
            cv2.circle(glow, (gx, gy), 2, _col(gold, pulse*0.6), -1, cv2.LINE_AA)

        # Vibranium energy lines along cheeks
        for cx2 in [lco, rco]:
            cv2.circle(glow, cx2, 8, _col(col, pulse*0.5), -1, cv2.LINE_AA)

    # Thanos 
    def _thanos(self, frame, glow, lms, fw, fh):
        t     = self.time
        fore  = self._lm(lms, 10, fw, fh)
        le    = self._lm(lms, 33, fw, fh)
        re    = self._lm(lms, 362, fw, fh)
        chin  = self._lm(lms, 152, fw, fh)
        lco   = self._lm(lms, 234, fw, fh)
        rco   = self._lm(lms, 454, fw, fh)
        ltmp  = self._lm(lms, 127, fw, fh)
        rtmp  = self._lm(lms, 356, fw, fh)
        fw2   = self._face_width(lms, fw, fh)
        col   = EXTRA_COLORS["power"]    # purple
        gold  = COLORS["gold"]
        pulse = 0.7 + math.sin(t * 3) * 0.3
        er_L  = self._eye_radius(lms, fw, fh, "left")
        er_R  = self._eye_radius(lms, fw, fh, "right")

        # Purple face tint overlay
        overlay = frame.copy()
        roi = frame[max(0,fore[1]-30):min(fh,chin[1]+20),
                    max(0,lco[0]-10):min(fw,rco[0]+10)]
        if roi.size > 0:
            purple_tint = np.zeros_like(roi)
            purple_tint[:] = (80, 10, 60)
            cv2.addWeighted(purple_tint, 0.25, roi, 0.75, 0, roi)

        # Eye glow
        for ep, er in [(le, er_L), (re, er_R)]:
            cv2.ellipse(glow, ep, (er+8, er//2+3), 0, 0, 360, _col(col, 0.5*pulse), -1, cv2.LINE_AA)
            cv2.ellipse(glow, ep, (er,   er//2),   0, 0, 360, _col(col, pulse*0.8), -1, cv2.LINE_AA)
            cv2.ellipse(glow, ep, (3, 2), 0, 0, 360, COLORS["white"], -1, cv2.LINE_AA)

        # Chin ridge lines
        for dy in [0, 8, 16]:
            lp = (lco[0], chin[1] - dy)
            rp = (rco[0], chin[1] - dy)
            cv2.line(frame, lp, rp, _col(col, 0.35*pulse), 1, cv2.LINE_AA)

        # Helmet line at top of head
        cv2.line(glow, ltmp, rtmp, _col(gold, pulse*0.6), 2, cv2.LINE_AA)
        cv2.circle(glow, ltmp, 5, _col(gold, pulse*0.7), -1, cv2.LINE_AA)
        cv2.circle(glow, rtmp, 5, _col(gold, pulse*0.7), -1, cv2.LINE_AA)

        # Gauntlet gem glow on forehead (all 6 colours cycling)
        gem_col = AdvancedFaceSystem._thanos_gem_col(t)
        cv2.circle(glow, fore, 12, _col(gem_col, pulse*0.8), -1, cv2.LINE_AA)
        cv2.circle(glow, fore, 5,  COLORS["white"],          -1, cv2.LINE_AA)

    @staticmethod
    def _thanos_gem_col(t):
        gems = [EXTRA_COLORS["space"], EXTRA_COLORS["mind"], EXTRA_COLORS["reality"],
                EXTRA_COLORS["power"], EXTRA_COLORS["time"], EXTRA_COLORS["soul"]]
        return gems[int(t * 2) % 6]

    #  Hela
    def _hela(self, frame, glow, lms, fw, fh):
        t     = self.time
        fore  = self._lm(lms, 10, fw, fh)
        le    = self._lm(lms, 33, fw, fh)
        re    = self._lm(lms, 362, fw, fh)
        ltmp  = self._lm(lms, 127, fw, fh)
        rtmp  = self._lm(lms, 356, fw, fh)
        fw2   = self._face_width(lms, fw, fh)
        col   = (20, 20, 20)          # black antler
        glow_col = COLORS["lime"]     # death green glow
        pulse = 0.65 + math.sin(t * 4) * 0.35
        er_L  = self._eye_radius(lms, fw, fh, "left")
        er_R  = self._eye_radius(lms, fw, fh, "right")

        # Eye black makeup + green glow
        for ep, er in [(le, er_L), (re, er_R)]:
            cv2.ellipse(frame, ep, (er+3, er//2+3), 0, 0, 360, (10, 10, 10), -1, cv2.LINE_AA)
            cv2.ellipse(glow,  ep, (er+8, er//2+5), 0, 0, 360, _col(glow_col, pulse*0.6), -1, cv2.LINE_AA)
            cv2.ellipse(glow,  ep, (3, 2), 0, 0, 360, COLORS["white"], -1, cv2.LINE_AA)

        # Antler/headdress (large branching structure)
        crown_base = (fore[0], fore[1] - 10)
        branches = [
            # (angle, length, sub_branches)
            (-math.pi/2 - 0.5, 55,  [(-0.4, 25), (0.4, 20)]),
            (-math.pi/2,       70,  [(-0.3, 30), (0.3, 30), (0.0, 20)]),
            (-math.pi/2 + 0.5, 55,  [(-0.4, 20), (0.4, 25)]),
        ]
        for base_ang, length, subs in branches:
            tip_x = int(crown_base[0] + math.cos(base_ang) * length)
            tip_y = int(crown_base[1] + math.sin(base_ang) * length)
            cv2.line(glow, crown_base, (tip_x, tip_y), _col(glow_col, pulse*0.7), 3, cv2.LINE_AA)
            cv2.line(frame, crown_base, (tip_x, tip_y), col, 2, cv2.LINE_AA)
            for sub_ang_off, sub_len in subs:
                sa   = base_ang + sub_ang_off
                stx  = int(tip_x + math.cos(sa) * sub_len)
                sty  = int(tip_y + math.sin(sa) * sub_len)
                cv2.line(glow,  (tip_x, tip_y), (stx, sty), _col(glow_col, pulse*0.5), 2, cv2.LINE_AA)
                cv2.line(frame, (tip_x, tip_y), (stx, sty), col, 1, cv2.LINE_AA)
                cv2.circle(glow, (stx, sty), 3, glow_col, -1, cv2.LINE_AA)

    #  Vision 
    def _vision(self, frame, glow, lms, fw, fh):
        t     = self.time
        fore  = self._lm(lms, 10, fw, fh)
        le    = self._lm(lms, 33, fw, fh)
        re    = self._lm(lms, 362, fw, fh)
        nose  = self._lm(lms, 1, fw, fh)
        chin  = self._lm(lms, 152, fw, fh)
        lco   = self._lm(lms, 234, fw, fh)
        rco   = self._lm(lms, 454, fw, fh)
        col   = EXTRA_COLORS["mind"]    # yellow mind stone
        col2  = COLORS["scarlet"]
        pulse = 0.7 + math.sin(t * 5) * 0.3
        er_L  = self._eye_radius(lms, fw, fh, "left")
        er_R  = self._eye_radius(lms, fw, fh, "right")

        # Yellow eye glow
        for ep, er in [(le, er_L), (re, er_R)]:
            cv2.ellipse(glow, ep, (er+8, er//2+4), 0, 0, 360, _col(col, 0.4*pulse), -1, cv2.LINE_AA)
            cv2.ellipse(glow, ep, (er,   er//2),   0, 0, 360, _col(col, pulse*0.8), -1, cv2.LINE_AA)
            cv2.ellipse(glow, ep, (3, 2), 0, 0, 360, COLORS["white"], -1, cv2.LINE_AA)

        # Mind stone diamond on forehead
        stone_pts = np.array([
            [fore[0],    fore[1]-14],
            [fore[0]+10, fore[1]   ],
            [fore[0],    fore[1]+14],
            [fore[0]-10, fore[1]   ],
        ], np.int32)
        cv2.fillPoly(glow, [stone_pts], _col(col, pulse*0.7))
        cv2.polylines(glow, [stone_pts], True, col, 2, cv2.LINE_AA)
        cv2.circle(glow, fore, 4, COLORS["white"], -1, cv2.LINE_AA)

        # Circuit lines across face
        for pt_a, pt_b in [(fore, le), (fore, re), (le, lco), (re, rco),
                           (nose, chin), (lco, chin), (rco, chin)]:
            cv2.line(frame, pt_a, pt_b, _col(col2, pulse*0.4), 1, cv2.LINE_AA)
            # Circuit dots
            mid = ((pt_a[0]+pt_b[0])//2, (pt_a[1]+pt_b[1])//2)
            cv2.circle(frame, mid, 2, _col(col, pulse*0.5), -1, cv2.LINE_AA)

        # Scanning grid overlay
        scan_y = int(lco[1] + (chin[1]-lco[1]) * ((t*0.5) % 1.0))
        cv2.line(glow, (lco[0]-5, scan_y), (rco[0]+5, scan_y), _col(col, 0.3*pulse), 1, cv2.LINE_AA)

    #  Nick Fury 
    def _nick_fury(self, frame, glow, lms, fw, fh):
        t     = self.time
        le    = self._lm(lms, 33, fw, fh)
        re    = self._lm(lms, 362, fw, fh)
        fore  = self._lm(lms, 10, fw, fh)
        lco   = self._lm(lms, 234, fw, fh)
        rco   = self._lm(lms, 454, fw, fh)
        chin  = self._lm(lms, 152, fw, fh)
        er_L  = self._eye_radius(lms, fw, fh, "left")
        er_R  = self._eye_radius(lms, fw, fh, "right")
        col   = (0, 80, 255)       # SHIELD orange
        hud_c = COLORS["lime"]
        pulse = 0.7 + math.sin(t * 3) * 0.3

        # Right eye patch (solid black ellipse)
        cv2.ellipse(frame, re, (er_R+6, er_R//2+5), 0, 0, 360, (10, 10, 10), -1, cv2.LINE_AA)
        cv2.ellipse(frame, re, (er_R+8, er_R//2+7), 0, 0, 360, (40, 40, 40),  2, cv2.LINE_AA)
        # Eye patch strap lines
        strap_r = (rco[0]+5, re[1])
        cv2.line(frame, (re[0], re[1]-er_R//2-5), (fore[0]+5, fore[1]+10), (40,40,40), 2, cv2.LINE_AA)
        cv2.line(frame, re, strap_r, (40, 40, 40), 2, cv2.LINE_AA)

        # Left eye – targeting HUD overlay
        cv2.ellipse(glow, le, (er_L+8, er_L//2+5), 0, 0, 360, _col(hud_c, 0.3*pulse), -1, cv2.LINE_AA)
        # Crosshair
        cv2.line(glow, (le[0]-er_L-2, le[1]), (le[0]+er_L+2, le[1]), _col(hud_c, pulse*0.7), 1, cv2.LINE_AA)
        cv2.line(glow, (le[0], le[1]-er_L//2-2), (le[0], le[1]+er_L//2+2), _col(hud_c, pulse*0.7), 1, cv2.LINE_AA)
        cv2.ellipse(glow, le, (er_L, er_L//2+2), 0, 0, 360, _col(hud_c, pulse*0.6), 1, cv2.LINE_AA)
        # HUD readout text
        cv2.putText(frame, "TARGET", (le[0]+er_L+3, le[1]-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (0, 200, 80), 1, cv2.LINE_AA)
        cv2.putText(frame, "LOCK", (le[0]+er_L+3, le[1]+8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (0, 200, 80), 1, cv2.LINE_AA)

        # Scanning bar
        scan_x = int(lco[0] + (rco[0]-lco[0]) * ((t*0.8) % 1.0))
        cv2.line(glow, (scan_x, fore[1]), (scan_x, chin[1]), _col(hud_c, 0.25*pulse), 1, cv2.LINE_AA)

        # SHIELD logo reference on forehead
        cv2.circle(frame, fore, 8, col, 1, cv2.LINE_AA)
        cv2.circle(glow,  fore, 6, _col(col, pulse*0.4), -1, cv2.LINE_AA)

    # Loki 
    def _loki(self, frame, glow, lms, fw, fh):
        t     = self.time
        fore  = self._lm(lms, 10, fw, fh)
        le    = self._lm(lms, 33, fw, fh)
        re    = self._lm(lms, 362, fw, fh)
        ltmp  = self._lm(lms, 127, fw, fh)
        rtmp  = self._lm(lms, 356, fw, fh)
        chin  = self._lm(lms, 152, fw, fh)
        lco   = self._lm(lms, 234, fw, fh)
        rco   = self._lm(lms, 454, fw, fh)
        fw2   = self._face_width(lms, fw, fh)
        col   = COLORS["void"]
        gold  = COLORS["gold"]
        pulse = 0.65 + math.sin(t * 4.5) * 0.35
        er_L  = self._eye_radius(lms, fw, fh, "left")
        er_R  = self._eye_radius(lms, fw, fh, "right")

        # Emerald eye glow with vertical mischief glint
        for ep, er in [(le, er_L), (re, er_R)]:
            cv2.ellipse(glow, ep, (er+8, er//2+4), 0, 0, 360, _col(COLORS["lime"], 0.4*pulse), -1, cv2.LINE_AA)
            cv2.ellipse(glow, ep, (er,   er//2),   0, 0, 360, _col(COLORS["lime"], pulse*0.8), -1, cv2.LINE_AA)
            cv2.ellipse(glow, ep, (2, 4), 0, 0, 360, COLORS["white"], -1, cv2.LINE_AA)

        # Golden horned headdress (curved, sweeping back)
        crown_cy = fore[1] - 14
        for tmp, side in [(ltmp, -1), (rtmp, 1)]:
            base = (tmp[0], crown_cy)
            pts  = []
            for s in range(8):
                u = s / 7
                cx_h = tmp[0] + side * (10 + u * 30)
                cy_h = crown_cy - 6 - u * 38 + math.sin(u * math.pi) * 6
                pts.append((int(cx_h), int(cy_h)))
            for i in range(1, len(pts)):
                cv2.line(glow, pts[i-1], pts[i], _col(gold, pulse * (1 - i*0.05)), 3, cv2.LINE_AA)
            cv2.line(frame, base, pts[0], _col(gold, 0.5), 2, cv2.LINE_AA)

        # Illusion duplicate – faint offset mirror face outline (deception motif)
        offset = int(10 * math.sin(t * 2))
        ghost_col = _col(col, 0.25 * pulse)
        for pt_a, pt_b in [(le, re), (lco, rco), (ltmp, rtmp)]:
            ga = (pt_a[0] + offset, pt_a[1])
            gb = (pt_b[0] + offset, pt_b[1])
            cv2.line(glow, ga, gb, ghost_col, 1, cv2.LINE_AA)

        # Smirking cheek shimmer (subtle scepter-blue accent)
        for cx2 in [lco, rco]:
            cv2.circle(glow, cx2, 5, _col(COLORS["electric"], pulse * 0.3), -1, cv2.LINE_AA)

        # Sceptre-blue forehead rune
        cv2.circle(glow, fore, 7, _col(COLORS["electric"], pulse * 0.6), -1, cv2.LINE_AA)
        cv2.circle(glow, fore, 3, COLORS["white"], -1, cv2.LINE_AA)

    # Groot
    def _groot(self, frame, glow, lms, fw, fh):
        t     = self.time
        fore  = self._lm(lms, 10, fw, fh)
        le    = self._lm(lms, 33, fw, fh)
        re    = self._lm(lms, 362, fw, fh)
        nose  = self._lm(lms, 1, fw, fh)
        chin  = self._lm(lms, 152, fw, fh)
        lco   = self._lm(lms, 234, fw, fh)
        rco   = self._lm(lms, 454, fw, fh)
        ltmp  = self._lm(lms, 127, fw, fh)
        rtmp  = self._lm(lms, 356, fw, fh)
        col   = COLORS["nature"]
        glow_col = COLORS["lime"]
        pulse = 0.6 + math.sin(t * 2.5) * 0.4
        er_L  = self._eye_radius(lms, fw, fh, "left")
        er_R  = self._eye_radius(lms, fw, fh, "right")

        # Bark texture: irregular cracked lines across cheeks/forehead
        random.seed(42)  # deterministic bark pattern, doesn't change every frame
        bark_lines = [
            (lco, (lco[0]+15, lco[1]-10)), (lco, (lco[0]+8, lco[1]+18)),
            (rco, (rco[0]-15, rco[1]-10)), (rco, (rco[0]-8, rco[1]+18)),
            (fore, (fore[0]-12, fore[1]+20)), (fore, (fore[0]+10, fore[1]+22)),
            (nose, (nose[0]-10, nose[1]+15)), (nose, (nose[0]+10, nose[1]+12)),
        ]
        for a, b in bark_lines:
            cv2.line(frame, a, b, (25, 55, 35), 1, cv2.LINE_AA)
        random.seed()  # restore randomness for everything else

        # Mossy glowing eyes
        for ep, er in [(le, er_L), (re, er_R)]:
            cv2.ellipse(glow, ep, (er+6, er//2+3), 0, 0, 360, _col(glow_col, 0.5*pulse), -1, cv2.LINE_AA)
            cv2.ellipse(frame, ep, (er, er//2), 0, 0, 360, (20, 45, 25), -1, cv2.LINE_AA)
            cv2.circle(glow, ep, 2, glow_col, -1, cv2.LINE_AA)

        # Twig/branch crown sprouting from forehead
        crown_base = (fore[0], fore[1] - 8)
        branch_specs = [(-0.9, 30), (-0.4, 42), (0.0, 48), (0.4, 42), (0.9, 30)]
        for ang_off, length in branch_specs:
            ang = -math.pi/2 + ang_off
            sway = math.sin(t * 1.2 + ang_off) * 4
            tip_x = int(crown_base[0] + math.cos(ang) * length + sway)
            tip_y = int(crown_base[1] + math.sin(ang) * length)
            cv2.line(frame, crown_base, (tip_x, tip_y), (20, 70, 30), 3, cv2.LINE_AA)
            cv2.line(glow,  crown_base, (tip_x, tip_y), _col(col, pulse*0.4), 1, cv2.LINE_AA)
            # small leaf bud at tip
            cv2.circle(glow, (tip_x, tip_y), 4, _col(glow_col, pulse*0.6), -1, cv2.LINE_AA)
            cv2.circle(frame, (tip_x, tip_y), 3, (30, 120, 50), -1, cv2.LINE_AA)

        # Root-like jaw texture
        cv2.line(frame, lco, chin, (25, 55, 35), 1, cv2.LINE_AA)
        cv2.line(frame, rco, chin, (25, 55, 35), 1, cv2.LINE_AA)

    #  Ultron
    def _ultron(self, frame, glow, lms, fw, fh):
        t     = self.time
        fore  = self._lm(lms, 10, fw, fh)
        le    = self._lm(lms, 33, fw, fh)
        re    = self._lm(lms, 362, fw, fh)
        nose  = self._lm(lms, 1, fw, fh)
        chin  = self._lm(lms, 152, fw, fh)
        lco   = self._lm(lms, 234, fw, fh)
        rco   = self._lm(lms, 454, fw, fh)
        ltmp  = self._lm(lms, 127, fw, fh)
        rtmp  = self._lm(lms, 356, fw, fh)
        col   = COLORS["circuit"]
        red   = (30, 30, 220)
        pulse = 0.6 + math.sin(t * 7) * 0.4
        er_L  = self._eye_radius(lms, fw, fh, "left")
        er_R  = self._eye_radius(lms, fw, fh, "right")

        # Single glowing red optic band across both eyes (Ultron has a visor-style optic)
        band_y = (le[1] + re[1]) // 2
        cv2.line(glow, (le[0]-er_L-4, band_y), (re[0]+er_R+4, band_y),
                 _col(red, pulse), 4, cv2.LINE_AA)
        cv2.line(glow, (le[0]-er_L-4, band_y), (re[0]+er_R+4, band_y),
                 _col(COLORS["white"], pulse*0.5), 1, cv2.LINE_AA)
        for ep in [le, re]:
            cv2.circle(glow, (ep[0], band_y), 5, red, -1, cv2.LINE_AA)
            cv2.circle(glow, (ep[0], band_y), 2, COLORS["white"], -1, cv2.LINE_AA)

        # Chrome plating seam lines (angular, mechanical)
        plate_col = (180, 180, 190)
        seams = [
            (fore, ltmp), (fore, rtmp), (ltmp, lco), (rtmp, rco),
            (lco, nose), (rco, nose), (nose, chin),
            (le, nose), (re, nose),
        ]
        for a, b in seams:
            cv2.line(frame, a, b, plate_col, 1, cv2.LINE_AA)
            # Tiny rivet dot at midpoint
            mid = ((a[0]+b[0])//2, (a[1]+b[1])//2)
            cv2.circle(frame, mid, 1, (210, 210, 215), -1, cv2.LINE_AA)

        # Circuit pulse travelling along jaw
        prog = (t * 0.6) % 1.0
        jaw_x = int(lerp(lco[0], rco[0], prog))
        jaw_y = int(lerp(lco[1], rco[1], prog) + 4)
        cv2.circle(glow, (jaw_x, jaw_y), 4, _col(col, pulse), -1, cv2.LINE_AA)

        # Forehead core light
        cv2.circle(glow, fore, 9, _col(col, pulse*0.7), -1, cv2.LINE_AA)
        cv2.circle(glow, fore, 4, _col(red, pulse), -1, cv2.LINE_AA)

    #  Corrupted Wanda 
    def _corrupted_wanda(self, frame, glow, lms, fw, fh):
        t     = self.time
        fore  = self._lm(lms, 10, fw, fh)
        le    = self._lm(lms, 33, fw, fh)
        re    = self._lm(lms, 362, fw, fh)
        lche  = self._lm(lms, 234, fw, fh)
        rche  = self._lm(lms, 454, fw, fh)
        chin  = self._lm(lms, 152, fw, fh)
        ltmp  = self._lm(lms, 127, fw, fh)
        rtmp  = self._lm(lms, 356, fw, fh)
        fw2   = self._face_width(lms, fw, fh)
        col   = COLORS["corrupt"]
        crack = COLORS["lime"]      # reality-crack accent, contrasts the violet
        pulse = 0.55 + math.sin(t * 6) * 0.45
        er_L  = self._eye_radius(lms, fw, fh, "left")
        er_R  = self._eye_radius(lms, fw, fh, "right")

        # Fractured violet eye glow (jagged ellipse, not smooth like base Scarlet Witch)
        for ep, er in [(le, er_L), (re, er_R)]:
            cv2.ellipse(glow, ep, (er+10, er//2+5), 0, 0, 360, _col(col, 0.35*pulse), -1, cv2.LINE_AA)
            cv2.ellipse(glow, ep, (er, er//2), 0, 0, 360, _col(col, pulse), -1, cv2.LINE_AA)
            # Crack lines radiating from pupil
            for k in range(4):
                ang = k * (math.pi/2) + t * 0.5
                ex = int(ep[0] + math.cos(ang) * (er+6))
                ey = int(ep[1] + math.sin(ang) * (er//2+4))
                cv2.line(glow, ep, (ex, ey), _col(crack, pulse*0.6), 1, cv2.LINE_AA)
            cv2.ellipse(glow, ep, (2, 3), 0, 0, 360, COLORS["white"], -1, cv2.LINE_AA)

        # Broken halo crown – fragmented arcs instead of solid spires
        crown_r = fw2 // 3
        crown_cy = fore[1] - 18
        for k in range(5):
            a0 = k * (math.tau/5) + math.sin(t*3)*0.05
            a1 = a0 + math.tau/9
            # Random gap to sell the "broken" look, re-seeded per segment for stability
            if k % 2 == 0:
                pts = [(int(fore[0]+math.cos(a0+(a1-a0)*s/5)*crown_r),
                        int(crown_cy+math.sin(a0+(a1-a0)*s/5)*crown_r*0.5)) for s in range(6)]
                for i in range(1, len(pts)):
                    cv2.line(glow, pts[i-1], pts[i], _col(col, pulse*0.8), 2, cv2.LINE_AA)

        # Reality-crack lines across cheeks (lime accent, looks like the world is tearing)
        for cx2 in [lche, rche]:
            for k in range(3):
                ang = random.uniform(0, math.tau) if False else (k * 2.1 + t*0.3)
                ex = int(cx2[0] + math.cos(ang) * 14)
                ey = int(cx2[1] + math.sin(ang) * 14)
                cv2.line(frame, cx2, (ex, ey), _col(crack, pulse*0.5), 1, cv2.LINE_AA)
            cv2.circle(glow, cx2, 4, _col(col, pulse*0.4), -1, cv2.LINE_AA)

        # Void tear beneath each eye (small dark fissure with glow rim)
        for ep, er in [(le, er_L), (re, er_R)]:
            tear_y = ep[1] + er//2 + 6
            cv2.line(frame, (ep[0], tear_y), (ep[0], tear_y+10), (5, 0, 10), 2, cv2.LINE_AA)
            cv2.line(glow,  (ep[0], tear_y), (ep[0], tear_y+10), _col(crack, pulse*0.4), 1, cv2.LINE_AA)