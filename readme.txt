#  Marvel-Inspired Gesture VFX System

> Real-time superhero VFX powered entirely by your webcam, your hands, and OpenCV.
> No controllers, no sensors, no green screen — just MediaPipe hand/face tracking
> and a from-scratch particle and lightning engine rendered live on every frame.

---

## What This Is

A four-file Python application that:

- Tracks **both hands simultaneously** and your **face** in real time via MediaPipe
- Recognises **19 single-hand gestures**, each triggering a distinct power
- Recognises **17 two-hand combos** — effects that only fire when *both* hands show specific shapes together
- Overlays **15 face AR skins** (Iron Man, Thanos, Loki, Groot, and more) that react to your mouth and eyes
- Renders everything itself: particles, lightning, portals, beams, bloom, screen shake — no external rendering engine

## Quick Start

```bash
pip install opencv-python mediapipe numpy
create a venv enviornment/file
venv\Scripts\Activate


```

First run downloads two small MediaPipe model files automatically (hand + face landmarkers) into a local `models/` folder.

---

## Keyboard Controls

| Key          | Action 
|--------------|-------------------------------
| `Q` or `Esc` | Quit 
| `R`          | Reset all hand/dual effect state 
| `B`          | Toggle bloom (glow post-processing) on/off 
| `H`          | Toggle the HUD overlay 
| `F`          | Cycle to the next face AR skin 
| `+` / `=`    | Increase bloom strength 
| `-`          | Decrease bloom strength 

---

## Single-Hand Gestures (19 total)

Each works independently on either hand. Finger state is read as **extended** or **curled** for thumb, index, middle, ring, and pinky.

| Gesture                    | Finger Shape            | Power Name                   | 
|----------------------------|-------------------------|------------------------------|
| **Pointing**               | Index only              | Prismatic Laser              | 
| **Peace**                  | Index + Middle          | Lightning Arc                | 
| **Open Palm**              | All five                | Shockwave + Neon Trail       |
| **Pinch**                  | pinch gesture           | Energy Orb                   | 
| **Fist (hold)**            | All curled              | Charging...                  | 
| **Fist (release)**         | —                       | Power Blast!                 | 
| **Rock On**                | Index + Pinky           | Plasma Ball                  | 
| **Spider**                 | Thumb + Index + Pinky   | Web Shot                     | 
| **Finger Gun**             | Thumb + Index           | Repulsor Blast + Arc Reactor | 
| **Thumbs Up**              | Thumb only              | Golden Aura + Photon Burst   | 
| **Three Fingers**          | Index + Middle + Ring   | Strange Shield               | 
| **Four Fingers**           | 4 finger (no thumb)     | Infinity Gauntlet            | 
| **Call Me**                | Thumb + Pinky           | Portal                       | 
| **Inner Two**              | Middle + Ring only      | Plasma Whip                  |
| **Pinky Only**             | Pinky only              | Frost Aura                   |
| **Middle Only**            | Middle only             | Precision Strike             | 
| **Ring Only**              | Ring only               | Focus Mote                   | 
| **Thumb + Ring**           | Thumb + Ring only       | Spin Blade                   | 
| **Claw**                   | 4finger (no index)      | Claw Slash                   | 
| **Thumb + Index + Middle** | —                       | Twin Tracers                 |  
---

## Two-Hand Combos (17 total)

These only activate when **both hands are visible** and showing the required shapes at the same time. Combos marked "either order" work no matter which hand (left or right) makes which gesture.

### Matching-Pair Combos (both hands show the *same* gesture)

| Left Hand     | Right Hand    | Power                     |
|---------------|---------------|---------------------------|
| Open Palm     | Open Palm     | **Strange Portal Bridge** | 
| Spider        | Spider        | **Spider Web Pull**       | 
| Fist          | Fist          | **Energy Clash**          | 
| Pinch         | Pinch         | **Reality Warp**          |
| Finger Gun    | Finger Gun    | **Unibeam**               |
| Pointing      | Pointing      | **Dual Aura Field**       |
| Peace         | Peace         | **Synergy Beam**          |
| Three Fingers | Three Fingers | **Quantum Tunnel**        | 
| Inner Two     | Inner Two     | **Deep Freeze**           | 
| Thumbs Up     | Thumbs Up     | **Photon Mirror Blast**   | 

### Mixed-Pair Combos (each hand shows a *different* gesture — either order)

| Hand A        | Hand B    | Power                 | Effect 
|---------------|-----------|-----------------------|----------------------------------
| Thumbs Up     | Rock On   | **Mjolnir Summon**    | Calls down a lightning strike, Thor-style 
| Fist          | Open Palm | **Absorb & Redirect** | The fist hand "catches" energy, the open palm "throws" it back outward 
| Peace         | Rock On   | **Chain Lightning**   | Lightning leaps and chains between the two gesture points 
| Pinch         | Fist      | **Yin Yang Orbit**    | A light orb and dark orb orbit a shared centre point between your hands 
| Pinch         | Claw      | **Gauntlet Snap**     | A dramatic one-shot dissolve burst with screen shake — the "snap" effect 
| Pinky Only    | Rock On   | **Elemental Fusion**  | Frost and plasma streams collide and fuse into a turbulent steam cloud 
| Three Fingers | Call Me   | **Void Rift**         | A dark, unstable rift tears open between the shield and portal gestures 

---

## Face AR Skins (15 total)

Press **`F`** to cycle through. Each overlay tracks your real facial landmarks live, and several react to mouth movement or blinking.

| # | Skin              | Highlights 
|---|-------------------|--------------
| 1 | **None**          | Face tracking active, no overlay drawn 
| 2 | **Iron Man**      | Glowing eye lenses, faceplate seam lines, arc reactor on the forehead — opening your mouth fires a repulsor blast from it 
| 3 | **Scarlet Witch** | Crimson eye glow, floating energy wisps, a crown silhouette — mouth-reactive chaos magic burst 
| 4 | **Doctor Strange**| Orange mystical eye glow, rotating rune circles near the temples 
| 5 | **Spider-Man**    | Full white reflective eye lenses with the classic web pattern 
| 6 | **Thor**          | Electric-blue eye glow, lightning crackling near the temples — mouth-reactive lightning breath 
| 7 | **Black Panther** | Vibranium-purple eye glow with angular mask geometry 
| 8 | **Thanos**        | Heavy violet skin tone shift, glowing Infinity Gauntlet-colour cycling on the forehead 
| 9 | **Hela**          | Deep void-green eye glow with a jagged crown silhouette 
| 10 | **Vision**       | Solid gold/amber glow across the entire face, synthetic circuit-line texture 
| 11 | **Nick Fury**    | One eye in shadow, the other sharp and alert — subtle tactical colour grading 
| 12 | **Loki**         | Emerald-green mischief glow with shifting shadow accents 
| 13 | **Groot**        | Bark-textured brown overlay with mossy glowing eye accents 
| 14 | **Ultron**       | Cold metallic blue-orange circuitry glow across the face 
| 15 | **Corrupted Wanda**| Cracked, fractured deep-violet overlay — a darker variant of Scarlet Witch 

---

## Performance Notes

- Capture resolution defaults to **640x480** for smooth real-time performance
- Particle pool capped at **1,400** particles, reused (not reallocated) every frame
- Bloom is applied on a downsampled buffer with a 15px kernel for speed
- Face detection runs the model every 3rd frame and caches the result in between
- Frame delta-time is capped at 33ms so nothing "jumps" if a frame briefly lags

If you experience lag, lowering the capture resolution further (`CAM_W` / `CAM_H` near the top of `main.py`) is the single biggest lever, followed by reducing the particle pool size.

---

## Requirements

```
opencv-python
mediapipe
numpy
```

Python 3.9+ recommended. Tested with a single standard USB or laptop webcam.

---

---

## Educational Purpose

This project was created as a learning and portfolio project focused on:

* Computer Vision
* Human-Computer Interaction
* Real-Time Graphics Programming
* Procedural Visual Effects
* Gesture Recognition Systems
* Augmented Reality Concepts

---


---

## AI Assistance Disclosure

During development, AI tools such as ChatGPT were occasionally used to:

* Brainstorm visual effect ideas
* Explore gesture interaction concepts
* Troubleshoot implementation issues
* Improve code structure and organization
* Refine algorithms and effect behavior

The project was not generated entirely by AI. Development, integration, customization, testing, and final implementation decisions were performed by the developer.

---

## Disclaimer

This project is a fan-inspired technical demonstration intended solely for educational and portfolio purposes.

Marvel, Iron Man, Doctor Strange, Spider-Man, Thor, Scarlet Witch, Thanos, Loki, Black Panther, and other related characters are trademarks and intellectual property of Marvel Entertainment and The Walt Disney Company.

This project is not affiliated with, endorsed by, or sponsored by Marvel Entertainment or Disney.

*Not affiliated with or endorsed by Marvel Studios or Disney. Built as a computer-vision and real-time graphics portfolio project.*

