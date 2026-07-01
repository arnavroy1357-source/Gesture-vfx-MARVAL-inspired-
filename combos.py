"""
combos.py 
"""

import cv2
import numpy as np
import math
import time
import random
from collections import deque
from vfx_engine import (
    COLORS, clamp, lerp, dist, _col,
    LightningBolt, RibbonBeam, ScreenShake,
)
from effects import EXTRA_COLORS



# Absorb Redirect  – one hand "catches" energy, the other "throws" it
# Fist (catch) + Open Palm (throw)


class AbsorbRedirect:
    """
    The fist hand pulls in a swirl of absorbed energy; the open-palm hand
    radiates it back out. A visible stream of particles flows from the
    fist side to the palm side, crossing the space between both hands.
    """

    def __init__(self):
        self.time = 0.0
        self.flow_phase = 0.0

    def update(self, dt, pool, fist_x, fist_y, palm_x, palm_y):
        self.time       += dt
        self.flow_phase += dt * 3.0

        # Inward spiral at the fist (absorbing)
        if random.random() < 0.5:
            ang = random.uniform(0, math.tau)
            r   = random.uniform(30, 60)
            px  = fist_x + math.cos(ang) * r
            py  = fist_y + math.sin(ang) * r
            inward = math.atan2(fist_y - py, fist_x - px)
            p = pool.acquire()
            if p:
                speed = 90
                p.reset(px, py, math.cos(inward)*speed, math.sin(inward)*speed,
                        0.5, 3, COLORS["violet"], COLORS["white"],
                        gravity=0, drag=0.2, glow_mult=1.4)

        # Outward burst at the palm (releasing)
        if random.random() < 0.5:
            ang = random.uniform(0, math.tau)
            pool.emit(palm_x, palm_y, 1, 110, 0.4, 3,
                      COLORS["cyan"], COLORS["white"],
                      spread=math.pi, angle_bias=ang, glow_mult=1.6)

        # Stream of particles flowing fist → palm
        if random.random() < 0.6:
            t2 = random.random()
            sx = lerp(fist_x, palm_x, t2)
            sy = lerp(fist_y, palm_y, t2)
            pool.emit(sx, sy, 1, 40, 0.3, 2, COLORS["violet"],
                      COLORS["cyan"], spread=0.3, glow_mult=1.3)

    def draw(self, frame, glow, fist_x, fist_y, palm_x, palm_y):
        t = self.time
        # Absorption swirl at fist hand
        for k in range(3):
            ang = -self.flow_phase + k * (math.tau/3)
            r   = 22 + k * 8
            px  = int(fist_x + math.cos(ang) * r)
            py  = int(fist_y + math.sin(ang) * r)
            cv2.circle(glow, (px, py), 4, _col(COLORS["violet"], 0.7), -1, cv2.LINE_AA)
        cv2.circle(glow, (int(fist_x), int(fist_y)), 14, _col(COLORS["violet"], 0.5), -1, cv2.LINE_AA)

        # Release halo at palm hand
        pulse = 0.6 + math.sin(t * 6) * 0.4
        for r, a in [(28, 0.1), (18, 0.25), (10, 0.55)]:
            cv2.circle(glow, (int(palm_x), int(palm_y)), r, _col(COLORS["cyan"], a*pulse), -1, cv2.LINE_AA)

        # Connecting flow line (faint, dashed)
        n = 10
        for i in range(n):
            t2 = i / n
            if i % 2 == 0:
                continue
            sx = int(lerp(fist_x, palm_x, t2))
            sy = int(lerp(fist_y, palm_y, t2))
            cv2.circle(glow, (sx, sy), 2, _col(COLORS["white"], 0.4), -1, cv2.LINE_AA)



# ChainLightning  – jumps between hands in alternating bursts
# Peace (left or right) + Rock On (other hand)


class ChainLightning:
    """
    A single bolt of lightning that "jumps" back and forth between the
    two hands on a timer, like a Tesla coil arcing between terminals.
    """

    def __init__(self):
        self.bolt        = LightningBolt(COLORS["electric"], 12, 22, 0.3, 1.3)
        self.time        = 0.0
        self.jump_timer  = 0.0
        self.active_side = 0   # 0 = currently arcing L->R, 1 = R->L (visual only, bolt is symmetric)

    def update(self, dt, pool, lx, ly, rx, ry):
        self.time       += dt
        self.jump_timer  += dt
        self.bolt.update((lx, ly), (rx, ry), dt)

        if self.jump_timer > 0.25:
            self.jump_timer  = 0.0
            self.active_side = 1 - self.active_side
            # Burst at the "receiving" end
            tx, ty = (rx, ry) if self.active_side == 0 else (lx, ly)
            pool.emit(tx, ty, 8, 140, 0.3, 4, COLORS["electric"],
                      COLORS["white"], spread=math.pi, glow_mult=1.8)

    def draw(self, frame, glow, lx, ly, rx, ry):
        self.bolt.draw(frame, glow)
        flicker = 0.7 + math.sin(self.time * 30) * 0.3
        for cx, cy in [(lx, ly), (rx, ry)]:
            cv2.circle(glow, (int(cx), int(cy)), 10, _col(COLORS["electric"], flicker), -1, cv2.LINE_AA)
            cv2.circle(glow, (int(cx), int(cy)), 4,  COLORS["white"], -1, cv2.LINE_AA)



# YinYangOrbit  – two opposing orbs slowly circling a shared centre
# Pinch (left) + Fist (right), either side


class YinYangOrbit:
    """
    A light orb and a dark orb orbit a midpoint between the hands,
    trailing soft particle wakes — a calm, balanced power rather than
    an explosive one.
    """

    def __init__(self):
        self.time = 0.0
        self.angle = 0.0

    def update(self, dt, pool, lx, ly, rx, ry):
        self.time  += dt
        self.angle += dt * 1.5
        mx, my = (lx+rx)/2, (ly+ry)/2
        r = dist((lx,ly),(rx,ry)) * 0.4 + 20

        light_x = mx + math.cos(self.angle) * r
        light_y = my + math.sin(self.angle) * r
        dark_x  = mx + math.cos(self.angle + math.pi) * r
        dark_y  = my + math.sin(self.angle + math.pi) * r

        if random.random() < 0.5:
            pool.emit(light_x, light_y, 1, 25, 0.6, 3, COLORS["white"],
                      COLORS["gold"], spread=0.3, glow_mult=1.3)
        if random.random() < 0.5:
            pool.emit(dark_x, dark_y, 1, 25, 0.6, 3, COLORS["void"],
                      COLORS["corrupt"], spread=0.3, glow_mult=1.3)

    def draw(self, frame, glow, lx, ly, rx, ry):
        mx, my = (lx+rx)/2, (ly+ry)/2
        r = dist((lx,ly),(rx,ry)) * 0.4 + 20
        light_x = mx + math.cos(self.angle) * r
        light_y = my + math.sin(self.angle) * r
        dark_x  = mx + math.cos(self.angle + math.pi) * r
        dark_y  = my + math.sin(self.angle + math.pi) * r

        # Connecting faint ring showing the orbit path
        cv2.circle(glow, (int(mx), int(my)), int(r), _col(COLORS["violet"], 0.15), 1, cv2.LINE_AA)

        for cx, cy, col in [(light_x, light_y, COLORS["white"]),
                             (dark_x,  dark_y,  COLORS["void"])]:
            for rad, a in [(16, 0.15), (10, 0.35), (5, 0.7)]:
                cv2.circle(glow, (int(cx), int(cy)), rad, _col(col, a), -1, cv2.LINE_AA)



# GauntletSnap  – one hand snaps (pinch) while the other holds steady (fist)
# Used as a dramatic one-shot "finality" effect, fires once on entry


class GauntletSnap:
    """
    A single dramatic dissolve-burst effect: triggers once when the pinch
    hand and fist hand combo is first detected, then cools down for a
    few seconds before it can fire again. Inspired by the Infinity
    Gauntlet snap — particles disperse outward and fade like ash.
    """

    def __init__(self):
        self.cooldown   = 0.0
        self.flash      = 0.0
        self.ash_pts    = []   # list of [x, y, vx, vy, life]

    def can_fire(self):
        return self.cooldown <= 0.0

    def fire(self, pool, cx, cy):
        self.cooldown = 4.0
        self.flash    = 1.0
        for _ in range(50):
            ang = random.uniform(0, math.tau)
            spd = random.uniform(20, 80)
            self.ash_pts.append([
                cx + random.uniform(-20, 20),
                cy + random.uniform(-20, 20),
                math.cos(ang) * spd,
                math.sin(ang) * spd - 40,   # slight upward drift like ash
                random.uniform(1.0, 2.0),
            ])
        pool.emit(cx, cy, 30, 150, 0.8, 5, COLORS["gold"],
                  EXTRA_COLORS["power"], spread=math.pi, gravity=-10, glow_mult=2.0)

    def update(self, dt):
        self.cooldown = max(0.0, self.cooldown - dt)
        self.flash     = max(0.0, self.flash - dt * 2)
        alive = []
        for pt in self.ash_pts:
            pt[4] -= dt
            if pt[4] > 0:
                pt[0] += pt[2] * dt
                pt[1] += pt[3] * dt
                pt[3] += 15 * dt   # gentle gravity on the ash
                alive.append(pt)
        self.ash_pts = alive

    def draw(self, frame, glow):
        for x, y, vx, vy, life in self.ash_pts:
            a = clamp(life / 2.0, 0, 1)
            col = (int(EXTRA_COLORS["power"][0]*a), int(EXTRA_COLORS["power"][1]*a),
                   int(EXTRA_COLORS["power"][2]*a))
            cv2.circle(glow, (int(x), int(y)), max(1, int(3*a)), col, -1, cv2.LINE_AA)

        if self.flash > 0.02:
            h, w = frame.shape[:2]
            overlay = np.zeros_like(frame)
            overlay[:] = COLORS["gold"]
            cv2.addWeighted(frame, 1.0, overlay, self.flash * 0.18, 0, frame)



# ElementalFusion  – frost hand (pinky_only) + plasma hand (rock_on)
# Steam/fusion burst where the two opposing elements meet


class ElementalFusion:
    """
    Cold (frost-blue) particles drift from one hand, hot (plasma-orange)
    particles drift from the other, and where their paths cross at the
    midpoint a turbulent steam/fusion cloud of mixed colour forms.
    """

    def __init__(self):
        self.time = 0.0

    def update(self, dt, pool, cold_x, cold_y, hot_x, hot_y):
        self.time += dt
        mx, my = (cold_x+hot_x)/2, (cold_y+hot_y)/2

        if random.random() < 0.5:
            t2 = random.uniform(0.3, 0.7)
            px = lerp(cold_x, hot_x, t2) + random.gauss(0, 8)
            py = lerp(cold_y, hot_y, t2) + random.gauss(0, 8)
            # Mixed colour: blend frost and plasma based on position
            mix = (int(lerp(EXTRA_COLORS["frost"][0], COLORS["electric"][0], t2)),
                   int(lerp(EXTRA_COLORS["frost"][1], COLORS["electric"][1], t2)),
                   int(lerp(EXTRA_COLORS["frost"][2], COLORS["electric"][2], t2)))
            pool.emit(px, py, 2, 50, 0.5, 3, mix, COLORS["white"],
                      spread=math.pi, gravity=-25, glow_mult=1.5)

    def draw(self, frame, glow, cold_x, cold_y, hot_x, hot_y):
        t = self.time
        mx, my = int((cold_x+hot_x)/2), int((cold_y+hot_y)/2)
        pulse = 0.6 + math.sin(t * 7) * 0.4

        # Turbulent core where elements meet
        for k in range(5):
            ang = t * 4 + k * (math.tau/5)
            r   = 14 + math.sin(t*5+k)*6
            px  = int(mx + math.cos(ang) * r)
            py  = int(my + math.sin(ang) * r)
            col = EXTRA_COLORS["frost"] if k % 2 == 0 else COLORS["electric"]
            cv2.circle(glow, (px, py), 5, _col(col, pulse), -1, cv2.LINE_AA)

        cv2.circle(glow, (mx, my), 18, _col(COLORS["white"], 0.3*pulse), -1, cv2.LINE_AA)



# VoidRift  – three_fingers (shield hand) + call_me (portal hand)
# A tear in space anchored between both hands, pulling in light


class VoidRift:
    """
    A dark, unstable rift forms between the shield hand and the portal
    hand. Unlike the bright StrangePortalBridge, this is a darker, more
    dangerous-feeling effect with inward-pulling particles.
    """

    def __init__(self):
        self.time = 0.0

    def update(self, dt, pool, ax, ay, bx, by):
        self.time += dt
        mx, my = (ax+bx)/2, (ay+by)/2

        if random.random() < 0.6:
            ang = random.uniform(0, math.tau)
            r   = random.uniform(40, 90)
            px  = mx + math.cos(ang) * r
            py  = my + math.sin(ang) * r
            inward = math.atan2(my - py, mx - px)
            speed  = 100
            p = pool.acquire()
            if p:
                p.reset(px, py, math.cos(inward)*speed, math.sin(inward)*speed,
                        0.6, 3, COLORS["void"], COLORS["dark"],
                        gravity=0, drag=0.1, glow_mult=1.2)

    def draw(self, frame, glow, ax, ay, bx, by):
        t = self.time
        mx, my = int((ax+bx)/2), int((ay+by)/2)
        pulse = 0.5 + math.sin(t * 3) * 0.5

        # Unstable dark core with thin bright rim
        for r, a in [(34, 0.06), (24, 0.14), (16, 0.3)]:
            cv2.circle(glow, (mx, my), r, _col(COLORS["void"], a*pulse), -1, cv2.LINE_AA)
        cv2.circle(glow, (mx, my), 8, _col(COLORS["dark"], pulse), -1, cv2.LINE_AA)
        cv2.circle(glow, (mx, my), 8, _col(COLORS["violet"], pulse*0.6), 1, cv2.LINE_AA)

        # Jagged unstable edge (irregular, not a clean circle)
        pts = []
        for k in range(10):
            ang = k * (math.tau/10) + t * 0.8
            jitter = math.sin(t*6 + k*2) * 6
            r = 16 + jitter
            pts.append((int(mx + math.cos(ang)*r), int(my + math.sin(ang)*r)))
        for i in range(len(pts)):
            cv2.line(glow, pts[i], pts[(i+1) % len(pts)], _col(COLORS["violet"], pulse*0.5), 1, cv2.LINE_AA)