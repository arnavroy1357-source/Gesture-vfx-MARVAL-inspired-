"""
main.py 

Controls:
  Q / ESC  – quit
  R        – reset all effects
  B        – toggle bloom
  H        – toggle HUD
  F        – cycle face sticker mode
  N        – cycle neon trail colour
  +/-      – bloom strength
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import math
import time
import random
from collections import deque

from vfx_engine import (
    ParticlePool, Trail, LightningBolt, Shockwave, EnergyOrb,
    MagicGlyph, LaserBeam, WebStrand, RepulsorBlast, Portal,
    EnergySword, PlasmaWhip, ForceField, CosmicBeam,
    TelekinesisAura, LightningStorm,
    StrangePortalBridge, SpiderWebPull, EnergyClash,
    HUDRenderer, apply_bloom, COLORS, clamp, lerp, dist,
    ScreenShake, RibbonBeam, _col,
)
from effects import (
    AdvancedLaser, NeonTrailSystem, PlasmaOrb, FrostEffect,
    InfinityGauntlet, GravityWell, CaptainMarvelBurst,
    DualAuraSystem, SynergyBeam, QuantumTunnel,
    ArcReactorCharge, AdvancedFaceSystem, EXTRA_COLORS,
)
from combos import (
    AbsorbRedirect, ChainLightning, YinYangOrbit,
    GauntletSnap, ElementalFusion, VoidRift,
)


# MediaPipe landmark indices
WRIST      = 0
THUMB_CMC  = 1;  THUMB_MCP  = 2;  THUMB_IP   = 3;  THUMB_TIP  = 4
INDEX_MCP  = 5;  INDEX_PIP  = 6;  INDEX_DIP  = 7;  INDEX_TIP  = 8
MIDDLE_MCP = 9;  MIDDLE_PIP = 10; MIDDLE_DIP = 11; MIDDLE_TIP = 12
RING_MCP   = 13; RING_PIP   = 14; RING_DIP   = 15; RING_TIP   = 16
PINKY_MCP  = 17; PINKY_PIP  = 18; PINKY_DIP  = 19; PINKY_TIP  = 20



# Landmark Smoother

class LandmarkSmoother:
    """Per-landmark EMA with velocity-adaptive alpha."""
    def __init__(self, alpha_slow=0.22, alpha_fast=0.55, vel_thresh=16.0):
        self.alpha_slow  = alpha_slow
        self.alpha_fast  = alpha_fast
        self.vel_thresh  = vel_thresh
        self.smoothed    = []

    def smooth(self, raw):
        if not self.smoothed:
            self.smoothed = [[float(x), float(y)] for x, y in raw]
            return raw
        result = []
        for i, (rx, ry) in enumerate(raw):
            sx, sy = self.smoothed[i]
            vel = math.sqrt((rx-sx)**2 + (ry-sy)**2)
            a   = self.alpha_fast if vel > self.vel_thresh else self.alpha_slow
            sx += a*(rx-sx);  sy += a*(ry-sy)
            self.smoothed[i] = [sx, sy]
            result.append((sx, sy))
        return result

    def reset(self):
        self.smoothed = []



# Gesture Recogniser

class GestureRecogniser:
    """Rule-based gesture recognition with 3-frame debounce."""
    CONFIRM_FRAMES = 3

    def __init__(self):
        self._candidate = None
        self._count     = 0
        self.current    = "none"

    @staticmethod
    def _ext(lm, tip, pip):
        return lm[tip][1] < lm[pip][1]

    @staticmethod
    def _thumb_ext(lm):
        return dist(lm[THUMB_TIP], lm[WRIST]) > dist(lm[THUMB_IP], lm[WRIST])

    @staticmethod
    def _pinch(lm, ratio=0.09):
        hand_size = dist(lm[WRIST], lm[MIDDLE_MCP])
        return dist(lm[THUMB_TIP], lm[INDEX_TIP]) < hand_size * ratio

    def _raw(self, lm):
        idx   = self._ext(lm, INDEX_TIP,  INDEX_PIP)
        mid   = self._ext(lm, MIDDLE_TIP, MIDDLE_PIP)
        ring  = self._ext(lm, RING_TIP,   RING_PIP)
        pinky = self._ext(lm, PINKY_TIP,  PINKY_PIP)
        thumb = self._thumb_ext(lm)
        pinch = self._pinch(lm)

        if not idx and not mid and not ring and not pinky and not thumb: return "fist"
        if idx and mid and ring and pinky and thumb:                     return "open_palm"
        if pinch and mid and ring and pinky:                             return "pinch"
        if idx and mid and ring and not pinky and not thumb:             return "three_fingers"
        if idx and mid and not ring and not pinky:                       return "peace"
        if idx and not mid and not ring and pinky:                       return "rock_on"
        if thumb and idx and not mid and not ring and pinky:             return "spider"
        if thumb and idx and not mid and not ring and not pinky:         return "finger_gun"
        if thumb and not idx and not mid and not ring and not pinky:     return "thumbs_up"
        if idx and not mid and not ring and not pinky:                   return "pointing"
        if idx and mid and ring and pinky and not thumb:                 return "four_fingers"
        if thumb and not idx and not mid and not ring and pinky:         return "call_me"
        if not idx and mid and ring and not pinky:                       return "inner_two"
        if not idx and not mid and not ring and pinky and not thumb:     return "pinky_only"
        if not idx and mid and not ring and not pinky and not thumb:     return "middle_only"
        if not idx and not mid and ring and not pinky and not thumb:     return "ring_only"
        if thumb and not idx and not mid and ring and not pinky:         return "thumb_ring"
        if thumb and not idx and mid and ring and pinky:                 return "claw"
        if thumb and idx and mid and not ring and not pinky:             return "gun_peace"
        return "none"

    def update(self, lm):
        raw = self._raw(lm)
        if raw == self._candidate:
            self._count += 1
        else:
            self._candidate = raw
            self._count     = 1
        if self._count >= self.CONFIRM_FRAMES:
            self.current = raw
        return self.current



# Single-hand VFX Controller

class HandVFXController:
    """Manages all VFX for one hand. Each hand gets its own instance."""

    def __init__(self, pool, frame_w, frame_h, hand_id=0):
        self.pool    = pool
        self.frame_w = frame_w
        self.frame_h = frame_h
        self.hand_id = hand_id

        # Per-hand colour themes
        if hand_id == 0:
            self.theme_color  = COLORS["cyan"]
            self.theme_color2 = COLORS["electric"]
            self.bolt_color   = COLORS["electric"]
        else:
            self.theme_color  = COLORS["scarlet"]
            self.theme_color2 = COLORS["violet"]
            self.bolt_color   = COLORS["scarlet"]

        # Existing effects 
        self.peace_bolt_A = LightningBolt(self.bolt_color, 14, 28, 0.35, 1.2)
        self.peace_bolt_B = LightningBolt(self.bolt_color, 14, 28, 0.35, 1.2)
        self.energy_orb   = EnergyOrb(COLORS["violet"], 32, 4.0, 2.5)
        self.magic_glyph  = MagicGlyph(COLORS["orange"], 80, 3)
        self.rock_bolt_L  = LightningBolt(self.bolt_color, 10, 20, 0.25)
        self.rock_bolt_R  = LightningBolt(self.bolt_color, 10, 20, 0.25)
        self.energy_sword = EnergySword(COLORS["plasma"], 160)
        self.plasma_whip  = PlasmaWhip(self.theme_color2, 18)
        self.force_field  = ForceField(COLORS["repulsor"], 90)
        self.cosmic_beam  = CosmicBeam(COLORS["cosmic"])
        self.telekinesis  = TelekinesisAura(self.theme_color2)
        self.storm        = LightningStorm(self.bolt_color, 5)

        
        self.adv_laser    = AdvancedLaser(self.theme_color)
        self.neon_trail   = NeonTrailSystem(self.theme_color)
        self.plasma_orb   = PlasmaOrb(self.bolt_color, 38)
        self.frost        = FrostEffect()
        self.gauntlet     = InfinityGauntlet()
        self.gravity_well = GravityWell(EXTRA_COLORS["time"])
        self.arc_reactor  = ArcReactorCharge(COLORS["repulsor"])
        self.burst_events = []   # list of CaptainMarvelBurst
        self.precision_ribbon  = RibbonBeam(COLORS["cyan"], base_width=2, tip_width=8)
        self.precision_history = []

        #  Fist charge state 
        self.fist_charge_time  = 0.0
        self.fist_was_charging = False
        self.charge_orb_radius = 12.0

        # One-shot flags 
        self.palm_fired     = False
        self.frost_active   = False

        #  Projectile / event lists 
        self.shockwaves = []
        self.web_strands = []
        self.repulsors   = []
        self.portals     = []

        # Cooldowns 
        self.cooldowns = {
            "spider": 0.0, "finger_gun": 0.0, "call_me": 0.5,
            "open_palm_burst": 0.0, "pinky_burst": 0.0,
        }
        self.cd_dur = {
            "spider": 0.35, "finger_gun": 0.5, "call_me": 0.6,
            "open_palm_burst": 0.0, "pinky_burst": 1.5,
        }

        self.active_power = "Standby"
        self.prev_gesture = "none"

    #  helpers 
    def _tick_cd(self, dt):
        for k in self.cooldowns:
            self.cooldowns[k] = max(0.0, self.cooldowns[k]-dt)

    def _can(self, k):  return self.cooldowns.get(k, 0.0) <= 0.0
    def _arm(self, k):  self.cooldowns[k] = self.cd_dur.get(k, 0.3)

    #  gesture effects 

    def _do_pointing(self, lm, dt, frame, glow):
        """Advanced prismatic laser with spline trail. Holding steady for 1.2s
        escalates into a gravity well at the fingertip as a charge-up bonus."""
        tip    = lm[INDEX_TIP]
        origin = lm[INDEX_MCP]
        self._pointing_hold_t = getattr(self, "_pointing_hold_t", 0.0) + dt
        self.adv_laser.update(dt, tip, self.pool, origin)
        self.adv_laser.draw(frame, glow, tip, origin)
        if self._pointing_hold_t > 1.2:
            self.active_power = "GRAVITY WELL"
            self._do_gravity_well(lm, dt, frame, glow)
        else:
            self.active_power = "PRISMATIC LASER"

    def _do_peace(self, lm, dt, frame, glow):
        self.active_power = "LIGHTNING ARC"
        it = lm[INDEX_TIP];  mt = lm[MIDDLE_TIP]
        self.peace_bolt_A.update(it, mt, dt)
        self.peace_bolt_B.update((it[0]+2, it[1]+2), (mt[0]-2, mt[1]-2), dt)
        self.peace_bolt_A.draw(frame, glow)
        self.peace_bolt_B.draw(frame, glow)
        for tip in [it, mt]:
            if random.random() < 0.5:
                self.pool.emit(tip[0], tip[1], 2, 65, 0.3, 3,
                               self.bolt_color, COLORS["white"], spread=0.9)

    def _do_open_palm(self, lm, dt, is_entry, frame, glow):
        self.active_power = "SHOCKWAVE"
        if is_entry and not self.palm_fired:
            self.palm_fired = True
            cx = lm[WRIST][0];  cy = lm[WRIST][1]
            self.shockwaves.append(Shockwave(cx, cy, self.theme_color, 250, 420, 5, 1.0))
            self.pool.emit(cx, cy, 45, 220, 0.7, 7,
                           self.theme_color, COLORS["white"],
                           spread=math.pi, gravity=-25)

    def _do_pinch(self, lm, dt, frame, glow):
        self.active_power = "ENERGY ORB"
        cx = (lm[THUMB_TIP][0]+lm[INDEX_TIP][0])/2
        cy = (lm[THUMB_TIP][1]+lm[INDEX_TIP][1])/2
        self.energy_orb.update(dt, self.pool, cx, cy)
        self.magic_glyph.update(dt)
        self.energy_orb.draw(frame, glow, cx, cy)
        self.magic_glyph.draw(frame, glow, cx, cy, 0.75)

    def _do_fist_charge(self, lm, dt, frame, glow):
        self.active_power = "CHARGING..."
        self.fist_charge_time += dt
        self.fist_was_charging = True
        cx = lm[WRIST][0];  cy = lm[WRIST][1]-30
        self.charge_orb_radius = min(60, 12 + self.fist_charge_time*26)
        r = int(self.charge_orb_radius)
        pulse = 0.65 + math.sin(time.time()*9)*0.35
        color = COLORS["scarlet"] if self.hand_id==0 else COLORS["violet"]
        for rad, a in [(r+18, 0.08), (r+9, 0.22), (r, 0.55)]:
            col = (int(color[0]*a*pulse), int(color[1]*a*pulse), int(color[2]*a*pulse))
            cv2.circle(glow, (int(cx), int(cy)), rad, col, -1, cv2.LINE_AA)
        cv2.circle(glow, (int(cx), int(cy)), max(1, r//4), COLORS["white"], -1, cv2.LINE_AA)
        density = clamp(0.3 + self.fist_charge_time*0.5, 0, 1.0)
        if random.random() < density:
            ang = random.uniform(0, math.tau)
            px = cx + math.cos(ang)*r;  py = cy + math.sin(ang)*r
            self.pool.emit(px, py, 2, 45, 0.38, 3, color, COLORS["gold"],
                           spread=0.45, angle_bias=ang, glow_mult=1.8)

    def _do_fist_release(self, lm):
        if not self.fist_was_charging:
            return
        self.active_power = "POWER BLAST!"
        charge = clamp(self.fist_charge_time, 0, 2.8)
        cx = lm[WRIST][0];  cy = lm[WRIST][1]-30
        s  = 0.5 + charge/2.8
        color = COLORS["scarlet"] if self.hand_id==0 else COLORS["violet"]
        self.shockwaves.append(Shockwave(cx, cy, color, 320, 500, 6, s))
        self.pool.emit(cx, cy, int(70*s), 300, 0.9, 10,
                       color, COLORS["gold"],
                       spread=math.pi, gravity=-50, glow_mult=2.0)
        self.fist_charge_time  = 0.0
        self.fist_was_charging = False
        self.charge_orb_radius = 12.0

    def _do_rock_on(self, lm, dt, frame, glow):
        """Legacy handler, superseded by _do_plasma_orb (rock_on now shows
        the plasma ball + these lightning horns together). Kept for reuse."""
        self.active_power = "DUAL LIGHTNING"
        it = lm[INDEX_TIP];  pt = lm[PINKY_TIP]
        ie = (it[0]+random.randint(-55,55), it[1]-random.randint(70,150))
        pe = (pt[0]+random.randint(-55,55), pt[1]-random.randint(70,150))
        self.rock_bolt_L.update(it, ie, dt)
        self.rock_bolt_R.update(pt, pe, dt)
        self.rock_bolt_L.draw(frame, glow)
        self.rock_bolt_R.draw(frame, glow)
        for tip in [it, pt]:
            if random.random() < 0.55:
                self.pool.emit(tip[0], tip[1], 3, 95, 0.25, 3,
                               self.bolt_color, COLORS["white"], spread=0.8, gravity=-18)

    def _do_thumbs_up(self, lm, dt, frame, glow):
        self.active_power = "GOLDEN AURA"
        tip   = lm[THUMB_TIP]
        wrist = lm[WRIST]
        if random.random() < 0.75:
            ox = random.gauss(tip[0], 14)
            self.pool.emit(ox, tip[1]+random.uniform(0,22), 2, 58, 0.6, 5,
                           COLORS["gold"], (20,110,255),
                           spread=0.4, angle_bias=-math.pi/2, gravity=-110)
        if random.random() < 0.35:
            bx = (tip[0]+wrist[0])/2;  by = (tip[1]+wrist[1])/2
            self.pool.emit(bx, by, 1, 32, 0.9, 3,
                           COLORS["gold"], (10,70,200), spread=math.pi, gravity=-38)

    def _do_spider(self, lm, dt, frame, glow):
        self.active_power = "WEB SHOT"
        if not self._can("spider"):  return
        self._arm("spider")
        cx = (lm[THUMB_TIP][0]+lm[INDEX_TIP][0])/2
        cy = (lm[THUMB_TIP][1]+lm[INDEX_TIP][1])/2
        ang = -math.pi/2 + random.uniform(-0.35, 0.35)
        self.web_strands.append(WebStrand((cx, cy), ang))

    def _do_finger_gun(self, lm, dt, frame, glow):
        self.active_power = "REPULSOR BLAST"
        if not self._can("finger_gun"):  return
        self._arm("finger_gun")
        tip = lm[INDEX_TIP];  mcp = lm[INDEX_MCP]
        ang = math.atan2(tip[1]-mcp[1], tip[0]-mcp[0])
        self.repulsors.append(RepulsorBlast(tip, ang, 1050, COLORS["repulsor"]))
        self.pool.emit(tip[0], tip[1], 14, 200, 0.22, 5,
                       COLORS["repulsor"], COLORS["white"],
                       spread=0.4, angle_bias=ang+math.pi)

    def _do_three_fingers(self, lm, dt, frame, glow):
        self.active_power = "STRANGE SHIELD"
        cx = (lm[INDEX_TIP][0]+lm[RING_TIP][0])/2
        cy = (lm[INDEX_TIP][1]+lm[RING_TIP][1])/2
        self.magic_glyph.update(dt)
        self.magic_glyph.draw(frame, glow, cx, cy, 1.0)
        pulse = 0.6 + math.sin(time.time()*5)*0.4
        col   = (int(COLORS["orange"][0]*pulse), int(COLORS["orange"][1]*pulse),
                 int(COLORS["orange"][2]*pulse))
        cv2.circle(glow, (int(cx), int(cy)), 72, col, 2, cv2.LINE_AA)
        if random.random() < 0.4:
            ang = random.uniform(0, math.tau)
            self.pool.emit(cx+math.cos(ang)*72, cy+math.sin(ang)*72,
                           1, 20, 0.5, 3, COLORS["orange"], COLORS["gold"], spread=0.3)

    def _do_four_fingers(self, lm, dt, frame, glow):
        """Legacy handler, superseded by _do_gauntlet (four_fingers now shows
        the Infinity Gauntlet). Kept for reuse / fallback."""
        self.active_power = "TELEKINESIS"
        cx = (lm[INDEX_TIP][0]+lm[PINKY_TIP][0])/2
        cy = (lm[INDEX_TIP][1]+lm[PINKY_TIP][1])/2
        self.telekinesis.update(dt)
        self.telekinesis.draw(frame, glow, cx, cy, 70)
        if random.random() < 0.5:
            ang = random.uniform(0, math.tau);  r = random.uniform(42, 92)
            self.pool.emit(cx+math.cos(ang)*r, cy+math.sin(ang)*r,
                           1, 22, 1.3, 4, self.theme_color2, COLORS["violet"],
                           spread=0.3, angle_bias=ang+math.pi/2, gravity=0)

    def _do_call_me(self, lm, dt, frame, glow):
        self.active_power = "PORTAL"
        if not self._can("call_me"):  return
        self._arm("call_me")
        cx = lm[WRIST][0];  cy = lm[WRIST][1]-65
        self.portals.append(Portal(cx, cy, COLORS["orange"], 85))

    def _do_inner_two(self, lm, dt, frame, glow):
        self.active_power = "PLASMA WHIP"
        wrist  = lm[WRIST]
        mt     = lm[MIDDLE_TIP];  rt = lm[RING_TIP]
        tip_cx = (mt[0]+rt[0])/2;  tip_cy = (mt[1]+rt[1])/2
        self.plasma_whip.update(dt, wrist, (tip_cx, tip_cy))
        self.plasma_whip.draw(frame, glow, wrist, (tip_cx, tip_cy))

    

    def _do_neon_trail(self, lm, dt, frame, glow):
        """Open palm held: persistent rainbow neon light painting."""
        self.active_power = "NEON TRAIL"
        tip = lm[MIDDLE_TIP]
        self.neon_trail.add(tip, dt)
        self.neon_trail.draw(frame, glow)

    def _do_plasma_orb(self, lm, dt, frame, glow):
        """Rock-on: electric plasma ball at palm centre."""
        self.active_power = "PLASMA BALL"
        cx = lm[MIDDLE_MCP][0];  cy = lm[MIDDLE_MCP][1]
        self.plasma_orb.update(dt, self.pool, cx, cy)
        self.plasma_orb.draw(frame, glow, cx, cy)
        
        it = lm[INDEX_TIP];  pt = lm[PINKY_TIP]
        ie = (it[0]+random.randint(-55,55), it[1]-random.randint(70,150))
        pe = (pt[0]+random.randint(-55,55), pt[1]-random.randint(70,150))
        self.rock_bolt_L.update(it, ie, dt)
        self.rock_bolt_R.update(pt, pe, dt)
        self.rock_bolt_L.draw(frame, glow)
        self.rock_bolt_R.draw(frame, glow)

    def _do_frost(self, lm, dt, frame, glow):
        """Pinky only: ice crystal freeze aura from hand."""
        self.active_power = "FROST AURA"
        cx = lm[MIDDLE_MCP][0];  cy = lm[MIDDLE_MCP][1]
        self.frost.update(dt, self.pool, cx, cy)
        self.frost.draw(frame, glow, cx, cy)

    def _do_gauntlet(self, lm, dt, frame, glow):
        """Four fingers + thumb (open palm variant): Infinity Gauntlet."""
        self.active_power = "INFINITY GAUNTLET"
        cx = lm[MIDDLE_MCP][0];  cy = lm[MIDDLE_MCP][1]
        self.gauntlet.update(dt, self.pool, cx, cy)
        self.gauntlet.draw(frame, glow, cx, cy, lm)

    def _do_gravity_well(self, lm, dt, frame, glow):
        """Pointing (held long): gravity well spiral."""
        self.active_power = "GRAVITY WELL"
        cx = lm[INDEX_TIP][0];  cy = lm[INDEX_TIP][1]
        self.gravity_well.update(dt, self.pool, cx, cy)
        self.gravity_well.draw(frame, glow, cx, cy)

    def _do_arc_reactor(self, lm, dt, frame, glow):
        """Finger gun held: arc reactor charge rings."""
        self.active_power = "ARC REACTOR"
        cx = lm[INDEX_MCP][0];  cy = lm[INDEX_MCP][1]
        self.arc_reactor.update(dt, self.pool, cx, cy)
        self.arc_reactor.draw(frame, glow, cx, cy)

    def _do_photon_burst(self, lm, dt, frame, glow, is_entry):
        """Thumbs up entry: Captain Marvel photon nova."""
        self.active_power = "PHOTON BURST"
        if is_entry:
            cx = lm[WRIST][0];  cy = lm[WRIST][1]
            self.burst_events.append(CaptainMarvelBurst(cx, cy, self.pool))
        
        alive = []
        for burst in self.burst_events:
            burst.update(dt)
            if burst.active:
                burst.draw(frame, glow)
                alive.append(burst)
        self.burst_events = alive



    def _do_middle_only(self, lm, dt, frame, glow):
        """Middle finger only: a focused 'precision strike' beam — narrow, fast, ribbon-style."""
        self.active_power = "PRECISION STRIKE"
        tip = lm[MIDDLE_TIP];  base = lm[MIDDLE_MCP]
        self.precision_ribbon.update(dt)
        
        self.precision_history.append((tip[0], tip[1]))
        if len(self.precision_history) > 6:
            self.precision_history.pop(0)
        pts = [base] + list(self.precision_history)
        self.precision_ribbon.draw(frame, glow, pts)
        if random.random() < 0.5:
            self.pool.emit(tip[0], tip[1], 2, 70, 0.2, 2,
                           COLORS["white"], COLORS["cyan"], spread=0.3, glow_mult=1.6)

    def _do_ring_only(self, lm, dt, frame, glow):
        """Ring finger only: a slow-orbiting single mote of light — a 'focus' gesture."""
        self.active_power = "FOCUS MOTE"
        cx = lm[RING_TIP][0];  cy = lm[RING_TIP][1]
        self._ring_only_t = getattr(self, "_ring_only_t", 0.0) + dt
        ang = self._ring_only_t * 2.2
        ox = cx + math.cos(ang) * 18
        oy = cy + math.sin(ang) * 18
        pulse = 0.6 + math.sin(self._ring_only_t * 5) * 0.4
        for r, a in [(10, 0.15), (6, 0.4), (3, 0.8)]:
            cv2.circle(glow, (int(ox), int(oy)), r, _col(COLORS["amber"], a*pulse), -1, cv2.LINE_AA)
        if random.random() < 0.2:
            self.pool.emit(ox, oy, 1, 15, 0.5, 2, COLORS["amber"],
                           COLORS["white"], spread=math.pi, glow_mult=1.2)

    def _do_thumb_ring(self, lm, dt, frame, glow):
        """Thumb + ring: a small spinning blade disc — quick melee-style power."""
        self.active_power = "SPIN BLADE"
        cx = (lm[THUMB_TIP][0]+lm[RING_TIP][0])/2
        cy = (lm[THUMB_TIP][1]+lm[RING_TIP][1])/2
        self._blade_angle = getattr(self, "_blade_angle", 0.0) + dt * 14
        r = 26
        col = COLORS["plasma"]
        for k in range(3):
            a0 = self._blade_angle + k * (math.tau/3)
            x1 = int(cx + math.cos(a0) * r);          y1 = int(cy + math.sin(a0) * r)
            x2 = int(cx + math.cos(a0+0.5) * (r*0.3)); y2 = int(cy + math.sin(a0+0.5) * (r*0.3))
            cv2.line(glow, (x2, y2), (x1, y1), _col(col, 0.85), 3, cv2.LINE_AA)
        cv2.circle(glow, (int(cx), int(cy)), 6, _col(col, 0.9), -1, cv2.LINE_AA)
        if random.random() < 0.3:
            self.pool.emit(cx, cy, 1, 60, 0.2, 2, col, COLORS["white"],
                           spread=math.pi, glow_mult=1.3)

    def _do_claw(self, lm, dt, frame, glow):
        """Thumb + middle + ring + pinky (claw shape): raking energy slash trails."""
        self.active_power = "CLAW SLASH"
        tips = [lm[MIDDLE_TIP], lm[RING_TIP], lm[PINKY_TIP]]
        wrist = lm[WRIST]
        for i, tip in enumerate(tips):
            col = COLORS["scarlet"] if self.hand_id == 0 else COLORS["violet"]
            cv2.line(glow, (int(wrist[0]), int(wrist[1])), (int(tip[0]), int(tip[1])),
                     _col(col, 0.5), 2, cv2.LINE_AA)
            if random.random() < 0.4:
                self.pool.emit(tip[0], tip[1], 1, 50, 0.2, 2, col,
                               COLORS["white"], spread=0.4, glow_mult=1.3)

    def _do_gun_peace(self, lm, dt, frame, glow):
        """Thumb + index + middle: twin tracer shots, faster/weaker than finger_gun."""
        self.active_power = "TWIN TRACERS"
        for tip_idx, mcp_idx in [(INDEX_TIP, INDEX_MCP), (MIDDLE_TIP, MIDDLE_MCP)]:
            tip = lm[tip_idx];  mcp = lm[mcp_idx]
            ang = math.atan2(tip[1]-mcp[1], tip[0]-mcp[0])
            if random.random() < 0.35:
                self.pool.emit(tip[0], tip[1], 3, 260, 0.18, 2,
                               COLORS["repulsor"], COLORS["white"],
                               spread=0.1, angle_bias=ang, glow_mult=1.4)
            cv2.circle(glow, (int(tip[0]), int(tip[1])), 5, _col(COLORS["repulsor"], 0.6), -1, cv2.LINE_AA)

    def update(self, gesture, lm, dt, frame, glow):
        self._tick_cd(dt)
        is_entry = (gesture != self.prev_gesture)

        # Reset laser when leaving pointing
        if self.prev_gesture == "pointing" and gesture != "pointing":
            self.adv_laser.reset()
            self._pointing_hold_t = 0.0
        # Reset frost when leaving pinky_only
        if self.prev_gesture == "pinky_only" and gesture != "pinky_only":
            self.frost.reset()
        # Reset precision trail when leaving middle_only
        if self.prev_gesture == "middle_only" and gesture != "middle_only":
            self.precision_history.clear()
        # Fist release check
        if self.prev_gesture == "fist" and gesture != "fist":
            self._do_fist_release(lm)
        # Palm fired reset
        if self.prev_gesture == "open_palm" and gesture != "open_palm":
            self.palm_fired = False
        # Neon trail only draws when in open_palm – clear otherwise
        if self.prev_gesture != "open_palm" and gesture != "open_palm":
            pass   # neon trail persists intentionally for 2 s

        #  Dispatch 
        if   gesture == "pointing":      self._do_pointing(lm, dt, frame, glow)
        elif gesture == "peace":         self._do_peace(lm, dt, frame, glow)
        elif gesture == "open_palm":
            self._do_open_palm(lm, dt, is_entry, frame, glow)
            self._do_neon_trail(lm, dt, frame, glow)
        elif gesture == "pinch":         self._do_pinch(lm, dt, frame, glow)
        elif gesture == "fist":          self._do_fist_charge(lm, dt, frame, glow)
        elif gesture == "rock_on":       self._do_plasma_orb(lm, dt, frame, glow)
        elif gesture == "thumbs_up":
            self._do_photon_burst(lm, dt, frame, glow, is_entry)
            self._do_thumbs_up(lm, dt, frame, glow)
        elif gesture == "spider":        self._do_spider(lm, dt, frame, glow)
        elif gesture == "finger_gun":
            self._do_finger_gun(lm, dt, frame, glow)
            self._do_arc_reactor(lm, dt, frame, glow)
        elif gesture == "three_fingers": self._do_three_fingers(lm, dt, frame, glow)
        elif gesture == "four_fingers":  self._do_gauntlet(lm, dt, frame, glow)
        elif gesture == "call_me":       self._do_call_me(lm, dt, frame, glow)
        elif gesture == "inner_two":     self._do_inner_two(lm, dt, frame, glow)
        elif gesture == "pinky_only":    self._do_frost(lm, dt, frame, glow)
        elif gesture == "middle_only":   self._do_middle_only(lm, dt, frame, glow)
        elif gesture == "ring_only":     self._do_ring_only(lm, dt, frame, glow)
        elif gesture == "thumb_ring":    self._do_thumb_ring(lm, dt, frame, glow)
        elif gesture == "claw":          self._do_claw(lm, dt, frame, glow)
        elif gesture == "gun_peace":     self._do_gun_peace(lm, dt, frame, glow)
        elif gesture == "none":
            self.active_power = "Standby"
            self.palm_fired   = False

        # Draw neon trail decay even when gesture changes
        self.neon_trail.draw(frame, glow)

        # Projectile / event updates 
        alive = []
        for sw in self.shockwaves:
            sw.update(dt)
            if sw.active: sw.draw(frame, glow); alive.append(sw)
        self.shockwaves = alive

        alive = []
        for ws in self.web_strands:
            ws.update(dt, self.pool)
            if ws.active: ws.draw(frame, glow); alive.append(ws)
        self.web_strands = alive

        alive = []
        for rb in self.repulsors:
            rb.update(dt, self.pool, self.frame_w, self.frame_h)
            if rb.active: rb.draw(frame, glow); alive.append(rb)
        self.repulsors = alive

        alive = []
        for p in self.portals:
            p.update(dt, self.pool)
            if p.active: p.draw(frame, glow); alive.append(p)
        self.portals = alive

        # Burst events already handled in _do_photon_burst
        # but we still need to tick them if gesture changed
        if gesture != "thumbs_up":
            alive = []
            for burst in self.burst_events:
                burst.update(dt)
                if burst.active:
                    burst.draw(frame, glow)
                    alive.append(burst)
            self.burst_events = alive

        self.prev_gesture = gesture



# Dual-Hand Coordinator 
class DualHandCoordinator:
    """Detects dual-hand gesture combinations and fires special effects."""

    def __init__(self, pool, frame_w, frame_h):
        self.pool    = pool
        self.frame_w = frame_w
        self.frame_h = frame_h

       
        self.strange_bridge = StrangePortalBridge()
        self.web_pull       = SpiderWebPull()
        self.energy_clash   = EnergyClash()

        
        self.dual_aura      = DualAuraSystem(COLORS["cyan"],    COLORS["scarlet"])
        self.synergy_beam   = SynergyBeam(COLORS["cosmic"])
        self.quantum_tunnel = QuantumTunnel()
        self.dual_frost_L   = FrostEffect()
        self.dual_frost_R   = FrostEffect()

        
        self.absorb_redirect  = AbsorbRedirect()
        self.chain_lightning  = ChainLightning()
        self.yin_yang          = YinYangOrbit()
        self.gauntlet_snap    = GauntletSnap()
        self.elemental_fusion = ElementalFusion()
        self.void_rift        = VoidRift()
        self.shake             = ScreenShake(decay=6.0)

        self.active_dual_power = None
        self._cooldown = 0.0

    def _palm_centre(self, lm):
        return ((lm[WRIST][0]+lm[MIDDLE_MCP][0])/2,
                (lm[WRIST][1]+lm[MIDDLE_MCP][1])/2)

    def update(self, dt, lm_L, lm_R, g_L, g_R, frame, glow):
        self._cooldown = max(0.0, self._cooldown - dt)
        self.shake.update(dt)
        self.active_dual_power = None

        if lm_L is None or lm_R is None:
            return

        lx, ly = self._palm_centre(lm_L)
        rx, ry = self._palm_centre(lm_R)
        t      = time.time()

        # 1. Doctor Strange Portal Bridge: both open palms 
        if g_L == "open_palm" and g_R == "open_palm":
            self.active_dual_power = "STRANGE PORTAL BRIDGE"
            self.strange_bridge.update(dt, self.pool, lx, ly, rx, ry)
            self.strange_bridge.draw(frame, glow, lx, ly, rx, ry)
            return

        #  2. Spider-Man Web Pull: both spider gestures 
        if g_L == "spider" and g_R == "spider":
            self.active_dual_power = "SPIDER WEB PULL"
            self.web_pull.update(dt)
            self.web_pull.draw(frame, glow, lx, ly, rx, ry, self.pool)
            return

        #  3. Energy Clash: both fists 
        if g_L == "fist" and g_R == "fist":
            self.active_dual_power = "ENERGY CLASH"
            self.energy_clash.update(dt, self.pool, lx, ly, rx, ry)
            self.energy_clash.draw(frame, glow, lx, ly, rx, ry)
            return

        #  4. Mjolnir Summon: thumbs_up + rock_on 
        if (g_L == "thumbs_up" and g_R == "rock_on") or \
           (g_L == "rock_on"   and g_R == "thumbs_up"):
            self.active_dual_power = "MJOLNIR SUMMON"
            mid_x = (lx+rx)/2;  mid_y = (ly+ry)/2
            if random.random() < 0.7:
                ang = random.uniform(0, math.tau)
                ex  = mid_x + math.cos(ang)*random.uniform(60,160)
                ey  = mid_y + math.sin(ang)*random.uniform(60,160)
                bolt = LightningBolt(COLORS["electric"], 8, 30, 0.4)
                bolt.update((mid_x, mid_y), (ex, ey), dt)
                bolt.draw(frame, glow)
            self.pool.emit(mid_x, mid_y, 5, 150, 0.4, 6,
                           COLORS["electric"], COLORS["gold"],
                           spread=math.pi, gravity=-30, glow_mult=2.0)
            for r in [30, 55, 80]:
                pulse = 0.4 + math.sin(t*8)*0.4
                col   = (int(COLORS["gold"][0]*pulse), int(COLORS["gold"][1]*pulse),
                         int(COLORS["gold"][2]*pulse))
                cv2.circle(glow, (int(mid_x), int(mid_y)), r, col, 2, cv2.LINE_AA)
            return

        # 5. Scarlet Witch Reality Warp: both pinch 
        if g_L == "pinch" and g_R == "pinch":
            self.active_dual_power = "REALITY WARP"
            mid_x = (lx+rx)/2;  mid_y = (ly+ry)/2
            for i in range(3):
                r     = int(50+i*40+math.sin(t*4+i)*15)
                pulse = 0.5+math.sin(t*6+i)*0.5
                col   = (int(COLORS["scarlet"][0]*pulse), int(COLORS["scarlet"][1]*pulse),
                         int(COLORS["scarlet"][2]*pulse))
                cv2.circle(glow, (int(mid_x), int(mid_y)), r, col, 1, cv2.LINE_AA)
            self.pool.emit(mid_x, mid_y, 4, 90, 0.55, 5,
                           COLORS["scarlet"], COLORS["violet"],
                           spread=math.pi, glow_mult=1.8)
            for i in range(8):
                t2 = i/7
                warp_x = int(lerp(lx, rx, t2) + math.sin(t*10+t2*math.pi)*20)
                warp_y = int(lerp(ly, ry, t2) + math.cos(t*10+t2*math.pi)*20)
                cv2.circle(glow, (warp_x, warp_y), 4,
                           (int(COLORS["scarlet"][0]*0.7),
                            int(COLORS["scarlet"][1]*0.7),
                            int(COLORS["scarlet"][2]*0.7)), -1, cv2.LINE_AA)
            return

        # 6. Iron Man Unibeam: both finger guns 
        if g_L == "finger_gun" and g_R == "finger_gun":
            self.active_dual_power = "UNIBEAM"
            mid_x = (lx+rx)/2;  mid_y = (ly+ry)/2
            direction = math.pi/2
            flicker   = 0.8 + math.sin(t*30)*0.2
            for width, a in [(30, 0.06), (20, 0.15), (10, 0.4), (4, 0.9)]:
                col = (int(COLORS["repulsor"][0]*a*flicker),
                       int(COLORS["repulsor"][1]*a*flicker),
                       int(COLORS["repulsor"][2]*a*flicker))
                ex = int(mid_x + math.cos(direction)*700)
                ey = int(mid_y + math.sin(direction)*700)
                cv2.line(glow, (int(mid_x), int(mid_y)), (ex, ey), col, width, cv2.LINE_AA)
            cv2.circle(glow, (int(mid_x), int(mid_y)), 22, COLORS["repulsor"], -1, cv2.LINE_AA)
            cv2.circle(glow, (int(mid_x), int(mid_y)), 10, COLORS["white"],    -1, cv2.LINE_AA)
            if random.random() < 0.5:
                self.pool.emit(mid_x, mid_y, 5, 200, 0.3, 7,
                               COLORS["repulsor"], COLORS["white"],
                               spread=0.3, angle_bias=direction, glow_mult=2.0)
            return

        #  7.  Dual Aura Field: pointing + pointing 
        if g_L == "pointing" and g_R == "pointing":
            self.active_dual_power = "DUAL AURA FIELD"
            self.dual_aura.update(dt, self.pool, lx, ly, rx, ry)
            self.dual_aura.draw(frame, glow, lx, ly, rx, ry)
            return

        #  8. Synergy Beam: peace + peace 
        if g_L == "peace" and g_R == "peace":
            self.active_dual_power = "SYNERGY BEAM"
            self.synergy_beam.update(dt, lx, ly, rx, ry)
            self.synergy_beam.draw(frame, glow, lx, ly, rx, ry)
            return

        #  9 Quantum Tunnel: three_fingers + three_fingers 
        if g_L == "three_fingers" and g_R == "three_fingers":
            self.active_dual_power = "QUANTUM TUNNEL"
            self.quantum_tunnel.update(dt, self.pool, lx, ly, rx, ry)
            self.quantum_tunnel.draw(frame, glow, lx, ly, rx, ry)
            return

        # 10.  Dual Frost: inner_two + inner_two 
        if g_L == "inner_two" and g_R == "inner_two":
            self.active_dual_power = "DEEP FREEZE"
            self.dual_frost_L.update(dt, self.pool, lx, ly)
            self.dual_frost_R.update(dt, self.pool, rx, ry)
            self.dual_frost_L.draw(frame, glow, lx, ly)
            self.dual_frost_R.draw(frame, glow, rx, ry)
            # Connect hands with ice beam
            col = EXTRA_COLORS["frost"]
            pulse = 0.7 + math.sin(t*4)*0.3
            cv2.line(glow, (int(lx), int(ly)), (int(rx), int(ry)),
                     (int(col[0]*pulse), int(col[1]*pulse), int(col[2]*pulse)),
                     3, cv2.LINE_AA)
            return

        # 11.  Mirror Blast: thumbs_up + thumbs_up 
        if g_L == "thumbs_up" and g_R == "thumbs_up":
            self.active_dual_power = "PHOTON MIRROR BLAST"
            mid_x = (lx+rx)/2;  mid_y = (ly+ry)/2
            flicker = 0.8 + math.sin(t*20)*0.2
            col = EXTRA_COLORS["photon"]
            # Rays outward in all directions from midpoint
            for k in range(12):
                ang    = k*(math.tau/12) + t*0.5
                ray_len = int(200 * flicker)
                ex = int(mid_x + math.cos(ang)*ray_len)
                ey = int(mid_y + math.sin(ang)*ray_len)
                cv2.line(glow, (int(mid_x), int(mid_y)), (ex, ey),
                         (int(col[0]*flicker*0.6), int(col[1]*flicker*0.6),
                          int(col[2]*flicker*0.6)), 2, cv2.LINE_AA)
            cv2.circle(glow, (int(mid_x), int(mid_y)), 24, col, -1, cv2.LINE_AA)
            cv2.circle(glow, (int(mid_x), int(mid_y)), 10, COLORS["white"], -1, cv2.LINE_AA)
            self.pool.emit(mid_x, mid_y, 4, 180, 0.5, 6,
                           col, COLORS["gold"], spread=math.pi, glow_mult=2.5)
            return

        # 12.  Absorb & Redirect: fist (catch) + open_palm (throw) 
        if (g_L == "fist" and g_R == "open_palm") or \
           (g_L == "open_palm" and g_R == "fist"):
            self.active_dual_power = "ABSORB & REDIRECT"
            fist_x, fist_y = (lx, ly) if g_L == "fist" else (rx, ry)
            palm_x, palm_y = (rx, ry) if g_L == "fist" else (lx, ly)
            self.absorb_redirect.update(dt, self.pool, fist_x, fist_y, palm_x, palm_y)
            self.absorb_redirect.draw(frame, glow, fist_x, fist_y, palm_x, palm_y)
            return

        # 13. Chain Lightning: peace + rock_on, either side 
        if (g_L == "peace" and g_R == "rock_on") or \
           (g_L == "rock_on" and g_R == "peace"):
            self.active_dual_power = "CHAIN LIGHTNING"
            self.chain_lightning.update(dt, self.pool, lx, ly, rx, ry)
            self.chain_lightning.draw(frame, glow, lx, ly, rx, ry)
            return

        # 14.  Yin Yang Orbit: pinch + fist, either side 
        if (g_L == "pinch" and g_R == "fist") or \
           (g_L == "fist" and g_R == "pinch"):
            self.active_dual_power = "YIN YANG ORBIT"
            self.yin_yang.update(dt, self.pool, lx, ly, rx, ry)
            self.yin_yang.draw(frame, glow, lx, ly, rx, ry)
            return

        # 15. Gauntlet Snap: pinch + fist held distinctly close 
        # (separate trigger pose: pinch + claw, fires once with cooldown)
        if (g_L == "pinch" and g_R == "claw") or \
           (g_L == "claw" and g_R == "pinch"):
            self.active_dual_power = "GAUNTLET SNAP"
            mid_x = (lx+rx)/2;  mid_y = (ly+ry)/2
            if self.gauntlet_snap.can_fire():
                self.gauntlet_snap.fire(self.pool, mid_x, mid_y)
                self.shake.kick(18)
            self.gauntlet_snap.update(dt)
            self.gauntlet_snap.draw(frame, glow)
            return

        #  16.  Elemental Fusion: pinky_only (frost) + rock_on (plasma) 
        if (g_L == "pinky_only" and g_R == "rock_on") or \
           (g_L == "rock_on" and g_R == "pinky_only"):
            self.active_dual_power = "ELEMENTAL FUSION"
            cold_x, cold_y = (lx, ly) if g_L == "pinky_only" else (rx, ry)
            hot_x,  hot_y  = (rx, ry) if g_L == "pinky_only" else (lx, ly)
            self.elemental_fusion.update(dt, self.pool, cold_x, cold_y, hot_x, hot_y)
            self.elemental_fusion.draw(frame, glow, cold_x, cold_y, hot_x, hot_y)
            return

        #  17. Void Rift: three_fingers (shield) + call_me (portal) 
        if (g_L == "three_fingers" and g_R == "call_me") or \
           (g_L == "call_me" and g_R == "three_fingers"):
            self.active_dual_power = "VOID RIFT"
            self.void_rift.update(dt, self.pool, lx, ly, rx, ry)
            self.void_rift.draw(frame, glow, lx, ly, rx, ry)
            return



# Main Application 
class MarvelVFXApp:
    CAM_W = 640
    CAM_H = 480

    def __init__(self):
        self._model_path      = self._ensure_model("hand")
        self._face_model_path = self._ensure_model("face")

        # Hand landmarker – 2 hands, blendshapes for face
        base_opts = mp_python.BaseOptions(model_asset_path=self._model_path)
        hand_opts = mp_vision.HandLandmarkerOptions(
            base_options=base_opts,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.55,
            min_tracking_confidence=0.55,
        )
        self.hands = mp_vision.HandLandmarker.create_from_options(hand_opts)

        # Face landmarker with blendshapes enabled
        face_base = mp_python.BaseOptions(model_asset_path=self._face_model_path)
        face_opts = mp_vision.FaceLandmarkerOptions(
            base_options=face_base,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,     # enables mouth/eye reactivity
        )
        self.face_detector = mp_vision.FaceLandmarker.create_from_options(face_opts)

        # Camera
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.CAM_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.CAM_H)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Subsystems
        self.pool         = ParticlePool(1400)
        self.smoother_L   = LandmarkSmoother(0.22, 0.55, 16)
        self.smoother_R   = LandmarkSmoother(0.22, 0.55, 16)
        self.recogniser_L = GestureRecogniser()
        self.recogniser_R = GestureRecogniser()
        self.vfx_L        = HandVFXController(self.pool, self.frame_w, self.frame_h, 0)
        self.vfx_R        = HandVFXController(self.pool, self.frame_w, self.frame_h, 1)
        self.dual         = DualHandCoordinator(self.pool, self.frame_w, self.frame_h)
        self.face_fx      = AdvancedFaceSystem()   # v3 face system
        self.hud          = HUDRenderer()

        # State
        self.bloom_enabled      = True
        self.hud_enabled        = True
        self.bloom_strength     = 0.55
        self.prev_time          = time.perf_counter()
        self._ts_ms             = 0
        self._face_frame_skip   = 0
        self._cached_face_lms   = None
        self._cached_blendshapes= None
        self.glow_layer         = np.zeros((self.frame_h, self.frame_w, 3), dtype=np.uint8)

    @staticmethod
    def _ensure_model(kind="hand"):
        import urllib.request, os
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
        os.makedirs(cache_dir, exist_ok=True)
        if kind == "hand":
            fname = "hand_landmarker.task"
            url   = ("https://storage.googleapis.com/mediapipe-models/"
                     "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
        else:
            fname = "face_landmarker.task"
            url   = ("https://storage.googleapis.com/mediapipe-models/"
                     "face_landmarker/face_landmarker/float16/1/face_landmarker.task")
        path = os.path.join(cache_dir, fname)
        if not os.path.exists(path):
            print(f"[MarvelVFX] Downloading {fname}…")
            urllib.request.urlretrieve(url, path)
            print(f"[MarvelVFX] Saved → {path}")
        return path

    def _extract_hands(self, results):
        out = {}
        if not results.hand_landmarks:
            return out
        for lm_list, handedness in zip(results.hand_landmarks, results.handedness):
            label = handedness[0].category_name
            conf  = handedness[0].score
            lm_px = [(lm.x*self.frame_w, lm.y*self.frame_h) for lm in lm_list]
            out[label] = (lm_px, conf)
        return out

    def _extract_face(self, results):
        lms        = results.face_landmarks[0]   if results.face_landmarks   else None
        blendshapes= results.face_blendshapes[0] if results.face_blendshapes else None
        return lms, blendshapes

    def _handle_keys(self, key):
        if key in (ord('q'), ord('Q'), 27):  return True
        if key in (ord('r'), ord('R')):
            self.vfx_L = HandVFXController(self.pool, self.frame_w, self.frame_h, 0)
            self.vfx_R = HandVFXController(self.pool, self.frame_w, self.frame_h, 1)
            self.dual  = DualHandCoordinator(self.pool, self.frame_w, self.frame_h)
            self.smoother_L.reset();  self.smoother_R.reset()
        if key in (ord('b'), ord('B')):  self.bloom_enabled = not self.bloom_enabled
        if key in (ord('h'), ord('H')):  self.hud_enabled   = not self.hud_enabled
        if key in (ord('f'), ord('F')):  self.face_fx.next_mode()
        if key in (ord('+'), ord('=')):  self.bloom_strength = min(1.0, self.bloom_strength+0.05)
        if key == ord('-'):              self.bloom_strength = max(0.1, self.bloom_strength-0.05)
        return False

    def run(self):
        print("[Gesture-VFX]  Q=quit  R=reset  B=bloom  F=face  H=HUD  +/-=bloom")

        while True:
            now = time.perf_counter()
            dt  = clamp(now - self.prev_time, 0.001, 0.033)
            self.prev_time = now
            fps = 1.0 / dt

            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.05);  continue
            frame = cv2.flip(frame, 1)

            # Half-res for MediaPipe inference
            small  = cv2.resize(frame, (self.frame_w//2, self.frame_h//2),
                                interpolation=cv2.INTER_LINEAR)
            rgb    = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            self._ts_ms += int(dt * 1000)

            hand_results = self.hands.detect_for_video(mp_img, self._ts_ms)

            # Face detection every 3rd frame
            self._face_frame_skip = (self._face_frame_skip + 1) % 3
            if self._face_frame_skip == 0:
                face_results = self.face_detector.detect_for_video(mp_img, self._ts_ms)
                self._cached_face_lms, self._cached_blendshapes = self._extract_face(face_results)

            self.glow_layer[:] = 0

            # Hand data
            hands_data  = self._extract_hands(hand_results)
            face_lms    = self._cached_face_lms
            blendshapes = self._cached_blendshapes
            self.face_fx.update(dt, blendshapes)

            lm_L = lm_R = None
            g_L  = g_R  = "none"
            conf_L = conf_R = 0.0
            hands_count = len(hands_data)

            if "Left" in hands_data:
                raw_L, conf_L = hands_data["Left"]
                lm_L = self.smoother_L.smooth(raw_L)
                g_L  = self.recogniser_L.update(lm_L)
                self.vfx_L.update(g_L, lm_L, dt, frame, self.glow_layer)
            else:
                self.smoother_L.reset()

            if "Right" in hands_data:
                raw_R, conf_R = hands_data["Right"]
                lm_R = self.smoother_R.smooth(raw_R)
                g_R  = self.recogniser_R.update(lm_R)
                self.vfx_R.update(g_R, lm_R, dt, frame, self.glow_layer)
            else:
                self.smoother_R.reset()

            # Dual-hand coordinator
            self.dual.update(dt, lm_L, lm_R, g_L, g_R, frame, self.glow_layer)

            # Face stickers (AdvancedFaceSystem v3)
            self.face_fx.draw(frame, self.glow_layer, face_lms,
                              self.frame_w, self.frame_h,
                              pool=self.pool)

            # Particle pool
            self.pool.update_and_draw(frame, self.glow_layer, dt)

            # Bloom
            if self.bloom_enabled:
                frame = apply_bloom(frame, self.glow_layer, self.bloom_strength, 15)
            else:
                cv2.addWeighted(frame, 1.0, self.glow_layer, 0.28, 0, frame)

            # Screen shake (from GauntletSnap and other future big-impact events)
            sdx, sdy = self.dual.shake.sample()
            if sdx or sdy:
                frame = ScreenShake.apply(frame, sdx, sdy)

            # HUD
            if self.hud_enabled:
                gesture_str = f"L:{g_L}  R:{g_R}" if hands_count == 2 else (g_L or g_R)
                power_str   = (self.dual.active_dual_power or
                               (self.vfx_L.active_power if lm_L else "") or
                               (self.vfx_R.active_power if lm_R else ""))
                confidence  = max(conf_L, conf_R)
                self.hud.draw(
                    frame, fps, gesture_str, power_str,
                    confidence, hands_count > 0,
                    self.pool.active_count,
                    self.dual.active_dual_power is not None,
                    self.face_fx.mode,
                    hands_count,
                )

            cv2.imshow("Marvel Hand VFX System v3.0", frame)
            key = cv2.waitKey(1) & 0xFF
            if self._handle_keys(key):
                break

        self.cap.release()
        self.hands.close()
        self.face_detector.close()
        cv2.destroyAllWindows()
        print("[MarvelVFX] Session ended.")


if __name__ == "__main__":
    app = MarvelVFXApp()
    app.run()