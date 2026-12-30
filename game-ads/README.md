# Mobile game ads made in Blender

Seven game-ad concepts with real rigid-body physics. Each one comes in 9:16 (1080×1920) and 16:9 (1920×1080), at 30 fps, with sound.

<table>
<tr><td align="center" width="25%"><a href="videos/shred-it-916.mp4"><img src="previews/shred-it.gif" width="200" alt="Shred It"></a><br><b>Shred It</b><br><sub>6,094 rigid bodies</sub><br><a href="videos/shred-it-916.mp4">9:16</a> · <a href="videos/shred-it-169.mp4">16:9</a></td>
<td align="center" width="25%"><a href="videos/hole-city-small-916.mp4"><img src="previews/hole-city-small.gif" width="200" alt="Hole City"></a><br><b>Hole City</b><br><sub>12,403 rigid bodies, 8,148 swallowed</sub><br><a href="videos/hole-city-small-916.mp4">9:16</a> · <a href="videos/hole-city-small-169.mp4">16:9</a></td>
<td align="center" width="25%"><a href="videos/domino-dessert-916.mp4"><img src="previews/domino-dessert.gif" width="200" alt="Domino Dessert"></a><br><b>Domino Dessert</b><br><sub>21,730 rigid bodies</sub><br><a href="videos/domino-dessert-916.mp4">9:16</a> · <a href="videos/domino-dessert-169.mp4">16:9</a></td>
<td align="center" width="25%"><a href="videos/popcorn-premiere-916.mp4"><img src="previews/popcorn-premiere.gif" width="200" alt="Popcorn Premiere"></a><br><b>Popcorn Premiere</b><br><sub>8,016 rigid bodies</sub><br><a href="videos/popcorn-premiere-916.mp4">9:16</a> · <a href="videos/popcorn-premiere-169.mp4">16:9</a></td></tr>
<tr><td align="center" width="25%"><a href="videos/woolly-rush-916.mp4"><img src="previews/woolly-rush.gif" width="200" alt="Woolly Rush"></a><br><b>Woolly Rush</b><br><sub>2,400 sheep, 3,600 bricks</sub><br><a href="videos/woolly-rush-916.mp4">9:16</a> · <a href="videos/woolly-rush-169.mp4">16:9</a></td>
<td align="center" width="25%"><a href="videos/harvest-titan-916.mp4"><img src="previews/harvest-titan.gif" width="200" alt="Harvest Titan"></a><br><b>Harvest Titan</b><br><sub>650,000 wheat stalks</sub><br><a href="videos/harvest-titan-916.mp4">9:16</a> · <a href="videos/harvest-titan-169.mp4">16:9</a></td>
<td align="center" width="25%"><a href="videos/castle-cannon-916.mp4"><img src="previews/castle-cannon.gif" width="200" alt="Castle Cannon"></a><br><b>Castle Cannon</b><br><sub>3,222 rigid bodies</sub><br><a href="videos/castle-cannon-916.mp4">9:16</a> · <a href="videos/castle-cannon-169.mp4">16:9</a></td></tr>
</table>

Click a preview to open the full video with sound.

## What you get with every video

- **Both formats from one scene.** The simulation is shared. Camera, texts and hand are framed separately for 9:16 and 16:9, so nothing is cropped.
- **Fast changes.** Every scene is built by a Python script. Counts, colours, timing, upgrades and texts are settings, so a new version does not mean starting over.
- **Clean .blend files.** Finished physics is stored inside the file and played back through Geometry Nodes. It opens without a re-bake, with textures packed.
- **Footage that matches the numbers.** Counters, sounds and dust are driven by the simulation, not placed by hand.

## The videos

### Shred It
A shredder eats a gift, a melon and a planet. The core jams it, bursts into marbles, and the glass bin gives way. **6,094 rigid bodies, 26 s.**

Voxel clusters are handed over to Bullet cube by cube when a tooth or a crack reaches them. 112 moving teeth, breaking glass, volumetric haze.

[Vertical 9:16](videos/shred-it-916.mp4) · [Horizontal 16:9](videos/shred-it-169.mp4)

### Hole City
A hole eats a traffic jam and gets stuck at a tower. It eats its way through the city, grows four times and comes back for it. **12,403 rigid bodies, 8,148 swallowed, 29 s.**

The ground has a real, growing hole. Bodies wake up when it reaches them, so the whole city stays cheap to simulate. The size of the bricks is one setting, so both versions come from the same script.

[Vertical 9:16](videos/hole-city-small-916.mp4) · [Horizontal 16:9](videos/hole-city-small-169.mp4) · Version with big bricks: [9:16](videos/hole-city-916.mp4), [16:9](videos/hole-city-169.mp4)

### Domino Dessert
One tap draws a candy cane, a donut and an ice cream out of dominoes. **21,730 rigid bodies, 27 s.**

The picture is laid out by a script. Every fall is real physics, and each piece takes its colour when it falls.

[Vertical 9:16](videos/domino-dessert-916.mp4) · [Horizontal 16:9](videos/domino-dessert-169.mp4)

### Popcorn Premiere
One stubborn kernel fills a whole toy cinema until the roof goes. **8,016 rigid bodies, 28 s.**

Popcorn pops, pushes and piles up inside a building. Bullet is steered live from Python while it runs.

[Vertical 9:16](videos/popcorn-premiere-916.mp4) · [Horizontal 16:9](videos/popcorn-premiere-169.mp4)

### Woolly Rush
Multiplier gates turn 6 sheep into 2,400. One gentle boop brings down the wall. **2,400 sheep, 3,600 bricks, 30 s.**

The crowd is a numpy simulation played back through Geometry Nodes. The wall is rigid bodies.

[Vertical 9:16](videos/woolly-rush-916.mp4) · [Horizontal 16:9](videos/woolly-rush-169.mp4)

### Harvest Titan
A toy harvester is upgraded twice to finish the field before sunset. **650,000 wheat stalks, 28 s.**

Instanced wheat that knows when and by whom it is cut. 634 bales are rigid bodies; straw and dust are particle pools.

[Vertical 9:16](videos/harvest-titan-916.mp4) · [Horizontal 16:9](videos/harvest-titan-169.mp4)

### Castle Cannon
Three cannon upgrades against one castle. **3,222 rigid bodies, 20 s.**

Block castle with bricks that split into fragments. All shots, damage and counters come from one simulation.

[Vertical 9:16](videos/castle-cannon-916.mp4) · [Horizontal 16:9](videos/castle-cannon-169.mp4)

## Look inside

- `scenes/hole-city-916.blend` is a complete scene (the version with big bricks). Open it in Blender 5.2 or newer and press play.
- `code/shred_it.py` is a full scene script: layout, physics hand-over, materials, light and camera.
- `code/harvest_titan.py` is the wheat field: Geometry Nodes instancing, numpy timing and live-released rigid bodies.
- `code/kit.py` and the two `study_` files are the shared toolkit: physics runner, playback through Geometry Nodes, light, particles and camera.

## Workflow

1. Short storyboard with timing
2. Grey preview with final physics
3. Look test on key frames
4. Full preview with sound in both formats
5. Final render and packed .blend

You can comment after every step.

## Notes

These are my own concepts, not client work. All footage is simulated and rendered in Blender (EEVEE). I use AI tools to help write the scripts. The music and part of the sound effects are generated with Stable Audio; the rest are CC0 recordings listed in [SOUNDS.md](SOUNDS.md).
