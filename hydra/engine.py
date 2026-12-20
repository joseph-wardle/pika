"""Checks what a host sees of Pika through UsdImagingGL

    python3 hydra/engine.py <clay.usda> <painted.usda> <mipped.usda> <penumbra.usda> <trough.usda> \
        <floor.usda> <floors.usda> <box.usda> <lidless.usda> <partitions.usda> <sealed.usda> \
        <holed.usda> <glowing.usda> <sphere.usda> <rooms.usda> <wall.usda>

Needs a display and the delegate on PXR_PLUGINPATH_NAME.
"""

import glob
import math
import os
import struct
import sys
import tempfile
import time

import numpy as np

from PySide6.QtCore import QSize
from PySide6.QtGui import QOffscreenSurface, QOpenGLContext, QSurfaceFormat
from PySide6.QtOpenGL import QOpenGLFramebufferObject
from PySide6.QtWidgets import QApplication
from pxr import Gf, Sdf, Usd, UsdGeom, UsdImagingGL, UsdLux, UsdShade

import image

SIZE = 64
# Seconds a material's build may take before the check gives up.
PATIENCE = 60
# src/film.rs SAMPLES.
SAMPLES = 64
# src/surfel.rs PER_CELL and RESERVE.
PER_CELL = 4
RESERVE = 1 << 22
# Of the lidless box's mean visibility, for the lists' width and the few directions.
OPENING = 0.05
# The partitions' layers of probes, of the 40 cubed, within the box: the one past the single wall
# each moves 0.4 of a cell, and the enclosed one's moves don't count.
LAYER = 38 * 38
MOVED = LAYER * 0.4
MOVING = 0.01
# The sealed box's mean inside, in 8-bit levels. The probes' blend reaches a cell past its walls,
# for the dome and the bounce alike, and no screen-space occlusion inside hides it.
SEALED = 2.5
# The glowing box's walls' emission and diffuse colour.
GLOW = 1
ALBEDO = 0.8
# Of the glowing box's bounced light: the lists let a few rays out at its edges, and the probes
# gather over the second pass while the surfels still converge.
BOUNCED = 0.1
# src/light.rs THRESHOLD: a lamp's illuminance less it, so the light ends at its reach.
THRESHOLD = 0.01
# Of the sphere's lamp's bounce, as a share of the same sphere's bounce glowing with no lamp, so
# propagation's losses over the facets, which the glowing box checks, cancel.
LAMPED = 0.05
# Of a lamp's bounced light linked away from every wall, as a share of its bounce.
UNLINKED = 0.01
# Of the lamp's bounce in its own room, the share the room behind a wall may gather. It gathers
# 0.003, and 0.16 through a doorway or with the lamp's shadows off.
WALLED = 0.01
# Of the wall's mean bounce over a white floor, which lights all of it, the least any of it may
# gather. Light from the bright pool behind a probe once blacked out the wall before it.
LEAST = 0.05
# Of the wall's own pool's light, the most bounce it may gather over a black floor. A probe's texels
# near the wall's normal reach a few degrees behind the wall, where the pool lies.
SELF_LIT = 3e-3
# The sphere's lamp's intensity once changed, and how near its relit bounce must come to a fresh
# session's at it.
DIMMED = 20
RELIT = 1e-3
# src/grid.rs STEPS, a bake's steps.
STEPS = 512
# src/grid.rs PAUSED and MOVING, a bake's GPU budget a frame, in ms.
PAUSED_MS = 30
MOVING_MS = 4
# A slice's GPU time past its budget, since it is sized by the step timed a frame before.
OVER = 1.5
# Calls a converged still is rendered again, which must draw nothing.
STILL = 8
# Between the trough's crease's roughness converged (0.1) and its first sample (0.35), in 8-bit
# levels.
ROUGHNESS = 0.2
# The trough's occlusion distance, in scene units.
REACH = 1.5


def gl_context():
    """With a bound framebuffer for the engine's present task."""
    application = QApplication(sys.argv)
    surface = QOffscreenSurface()
    surface.setFormat(QSurfaceFormat())
    surface.create()
    context = QOpenGLContext()
    context.create()
    context.makeCurrent(surface)
    fbo = QOpenGLFramebufferObject(QSize(SIZE, SIZE))
    fbo.bind()
    return application, surface, context, fbo


def stats_hold_a_frame(stats):
    return (stats.get("frames", 0) >= 1 and "gpu_draw_ms" in stats
            and stats.get("gpuMemoryUsed", 0) > 0 and stats.get("drawn_triangles", 0) >= 1)


def centre(fbo):
    """As 8-bit (r, g, b)."""
    pixel = fbo.toImage().pixelColor(SIZE // 2, SIZE // 2)
    return pixel.red(), pixel.green(), pixel.blue()


def framing(stage):
    """As usdview frames a new stage."""
    bounds = UsdGeom.BBoxCache(1, [UsdGeom.Tokens.default_]).ComputeWorldBound(stage.GetPseudoRoot())
    frustum = Gf.Camera().frustum
    frustum.FitToSphere(bounds.ComputeAlignedRange().GetMidpoint(),
                        bounds.ComputeAlignedRange().GetSize().GetLength() / 2)
    return frustum


def scene(path):
    stage = Usd.Stage.Open(path)
    engine = UsdImagingGL.Engine()
    plugin = next(p for p in engine.GetRendererPlugins()
                  if engine.GetRendererDisplayName(p) == "Pika")
    if not engine.SetRendererPlugin(plugin):
        sys.exit("engine: cannot use the Pika renderer plugin")
    engine.SetRenderViewport(Gf.Vec4d(0, 0, SIZE, SIZE))
    engine.SetRendererAov("color")
    frustum = framing(stage)
    engine.SetCameraState(frustum.ComputeViewMatrix(), frustum.ComputeProjectionMatrix())
    params = UsdImagingGL.RenderParams()
    params.frame = Usd.TimeCode(1)
    return engine, stage, params


def frame(engine, stage, params, fbo):
    engine.Render(stage.GetPseudoRoot(), params)
    return centre(fbo)


def pixels(fbo):
    """As ARGB words."""
    image = fbo.toImage()
    return [image.pixel(x, y) for y in range(SIZE) for x in range(SIZE)]


def capped(path, cap, fbo):
    """In a session of its own under the texture cap `cap`, 0 for none."""
    engine, stage, params = scene(path)
    engine.SetRendererSetting("pika:textureCap", cap)
    converge(engine, stage, params, fbo)
    return pixels(fbo)


def recap(engine, stage, params, fbo, cap):
    """Fails on any frame that builds a material."""
    engine.SetRendererSetting("pika:textureCap", cap)
    deadline = time.monotonic() + PATIENCE
    frames = 0
    while True:
        frame(engine, stage, params, fbo)
        frames += 1
        stats = engine.GetRenderStats()
        building = {k: stats.get(k) for k in ("pending_materials", "compiled_surfaces", "baked_textures")}
        if any(building.values()):
            sys.exit(f"engine: the cap {cap} built a material again: {building}")
        if engine.IsConverged():
            return pixels(fbo), frames
        if time.monotonic() > deadline:
            sys.exit(f"engine: the cap {cap} did not converge in {PATIENCE} s")


def converge(engine, stage, params, fbo):
    pixels = []
    deadline = time.monotonic() + PATIENCE
    while True:
        pixels.append(frame(engine, stage, params, fbo))
        if engine.IsConverged():
            return pixels
        if time.monotonic() > deadline:
            sys.exit(f"engine: the scene did not converge in {PATIENCE} s")


def accumulate(engine, stage, params, fbo):
    """Each frame's image and sample index, from the first drawn with nothing changed."""
    frames = []
    deadline = time.monotonic() + PATIENCE
    while True:
        engine.Render(stage.GetPseudoRoot(), params)
        frames.append((pixels(fbo), engine.GetRenderStats().get("sample")))
        if engine.IsConverged():
            return frames
        if time.monotonic() > deadline:
            sys.exit(f"engine: the soft shadow did not converge in {PATIENCE} s")


def distance(a, b):
    return sum(abs((p >> s & 255) - (q >> s & 255)) for p, q in zip(a, b) for s in (0, 8, 16))


def accumulates(path, fbo):
    """A soft shadow accumulates while nothing changes, stays once converged and restarts when its
    caster moves."""
    engine, stage, params = scene(path)
    frames = accumulate(engine, stage, params, fbo)
    samples = [s for _, s in frames]
    if samples[-1] != SAMPLES - 1 or len(frames) < SAMPLES:
        sys.exit(f"engine: the soft shadow converged after {len(frames)} frames at sample {samples[-1]}, not {SAMPLES - 1}")
    # Each image is the frame placed a call after it was drawn.
    images = {s: image for image, s in frames}
    final = images[SAMPLES - 1]
    early, late = distance(images[3], final), distance(images[31], final)
    if not late < early:
        sys.exit(f"engine: the image at sample 31 is {late} from the converged one, not nearer than sample 3's {early}")
    drawn = engine.GetRenderStats()["frames"]
    for _ in range(4):
        engine.Render(stage.GetPseudoRoot(), params)
        if not engine.IsConverged() or pixels(fbo) != final:
            sys.exit("engine: a converged soft shadow changed with nothing moved")
    if engine.GetRenderStats()["frames"] != drawn:
        sys.exit("engine: a converged soft shadow drew frames with nothing moved")
    print(f"engine: the soft shadow converged in {len(frames)} frames, nearing it {early} then {late}, then stayed")
    caster = UsdGeom.Xformable(stage.GetPrimAtPath("/world/caster"))
    caster.GetOrderedXformOps()[0].Set(Gf.Vec3d(0.3, 0, 1))
    frames = accumulate(engine, stage, params, fbo)
    if len(frames) < SAMPLES or frames[-1][0] == final:
        sys.exit(f"engine: the moved caster converged in {len(frames)} frames to {'the same' if frames[-1][0] == final else 'its own'} image")
    print(f"engine: the moved caster started the samples again, converging in {len(frames)} frames")


def levels(image):
    return [[image[y * SIZE + x] >> 8 & 255 for x in range(SIZE)] for y in range(SIZE)]


def roughness(image, final):
    """Each pixel's mean distance from the 9 around it in its row, where `final` shows only the
    trough, whose occlusion is constant along the crease."""
    image, final = levels(image), levels(final)
    distances = [abs(image[y][x] - sum(image[y][x - 4:x + 5]) / 9)
                 for y in range(1, SIZE - 1) for x in range(4, SIZE - 4)
                 if max(max(final[y + d][x - 4:x + 5]) for d in (-1, 0, 1)) < 50]
    return sum(distances) / len(distances)


def settles(path, fbo):
    """Occlusion's noise averages out as a still accumulates."""
    engine, stage, params = scene(path)
    # On the crease, so a pixel is finer than a probe cell: where the probes resolve the trough,
    # their sky visibility is the lesser and hides occlusion's noise.
    frustum = framing(stage)
    frustum.window = Gf.Range2d(frustum.window.GetMin() / 4, frustum.window.GetMax() / 4)
    engine.SetCameraState(frustum.ComputeViewMatrix(), frustum.ComputeProjectionMatrix())
    # A reach the trough's walls fill, past the probe cell the default would take.
    engine.SetRendererSetting("pika:occlusionDistance", REACH)
    images = {s: image for image, s in accumulate(engine, stage, params, fbo)}
    final = images[SAMPLES - 1]
    first, last = roughness(images[0], final), roughness(final, final)
    if not first > ROUGHNESS:
        sys.exit(f"engine: the control failed: the trough's first sample is {first:.2f} rough, not over {ROUGHNESS}")
    if not last < ROUGHNESS:
        sys.exit(f"engine: the trough's occlusion converged {last:.2f} rough, not under {ROUGHNESS}")
    print(f"engine: the trough's occlusion went from {first:.2f} rough to {last:.2f}")


def cached(path, fbo):
    """A fresh cache compiles Pika's own shaders, a second session none, and one with an entry cut
    short only that one."""
    saved = os.environ.get("PIKA_CACHE")
    counts = []
    with tempfile.TemporaryDirectory() as cache:
        os.environ["PIKA_CACHE"] = cache
        for cut in (False, False, True):
            if cut:
                with open(sorted(glob.glob(f"{cache}/shaders/*/*.spv"))[0], "r+b") as spv:
                    spv.truncate(20)
            engine, stage, params = scene(path)
            frame(engine, stage, params, fbo)
            counts.append(int(engine.GetRenderStats().get("compiled_shaders", -1)))
    if saved is None:
        del os.environ["PIKA_CACHE"]
    else:
        os.environ["PIKA_CACHE"] = saved
    if not counts[0] or counts[1:] != [0, 1]:
        sys.exit(f"engine: sessions compiled {counts} shaders, not some, then 0, then 1 once cut")
    print(f"engine: a fresh cache compiled {counts[0]} shaders, a second session 0, a cut one 1")


def surfels(path, fbo):
    """The surfels held and their spacing uncoarsened, once a fresh session converges."""
    engine, stage, params = scene(path)
    converge(engine, stage, params, fbo)
    stats = engine.GetRenderStats()
    return stats["surfels"], stats["grid_cell"] / PER_CELL


def captures(floor, floors, fbo):
    """A unit floor takes one surfel per square of the spacing, and a stack of floors that would
    overflow the reserve is captured coarser to fit it."""
    held, spacing = surfels(floor, fbo)
    expected = 1 / spacing**2
    if abs(held / expected - 1) > 0.01:
        sys.exit(f"engine: the unit floor took {held} surfels, not {expected:.0f}")
    print(f"engine: the unit floor took {held} surfels, {expected:.0f} expected")
    held, spacing = surfels(floors, fbo)
    if 200 / spacing**2 <= RESERVE:
        sys.exit(f"engine: the control failed: 200 floors at {spacing} fit the reserve")
    if not RESERVE / 2 < held <= RESERVE:
        sys.exit(f"engine: the stacked floors took {held} surfels, not over half the reserve of {RESERVE}")
    print(f"engine: the stacked floors would take {200 / spacing**2:.0f} surfels, and took {held}")


def face(p, axis, at):
    """The fraction of the sphere a face of the unit box, on the plane p[axis] = at, fills."""
    h = abs(p[axis] - at)
    x, z = (p[a] for a in range(3) if a != axis)

    def corner(a, b):
        return math.atan(a * b / (h * math.sqrt(a * a + b * b + h * h)))

    x0, x1, z0, z1 = -x, 1 - x, -z, 1 - z
    return (corner(x1, z1) - corner(x0, z1) - corner(x1, z0) + corner(x0, z0)) / (4 * math.pi)


def seen(p, lidded):
    """The sky a point sees past the unit box, whose top, y = 1, is open unless `lidded`."""
    if all(0 < v < 1 for v in p):
        return 0 if lidded else face(p, 1, 1)
    # Outside, the faces turned toward the point make the box's outline, the open top's too.
    hidden = sum(face(p, axis, at) for axis in range(3) for at in (0, 1)
                 if (p[axis] - at) * (at - 0.5) > 0)
    return 1 - hidden


def sky(stats, cells, cell, lidded):
    """The probes' mean sky visibility, and the expected, with the grid a cell past the box."""
    centres = [[(1 - n * cell) / 2 + (i + 0.5) * cell for i in range(n)] for n in cells]
    expected = sum(seen((x, y, z), lidded) for x in centres[0] for y in centres[1] for z in centres[2])
    return stats["sky_visibility"], expected / (cells[0] * cells[1] * cells[2])


def probes(path, fbo):
    """The stats once a fresh session converges, and the grid."""
    engine, stage, params = scene(path)
    converge(engine, stage, params, fbo)
    stats = engine.GetRenderStats()
    return stats, [int(stats[k]) for k in ("grid_x", "grid_y", "grid_z")], stats["grid_cell"]


def sees(box, lidless, partitions, fbo):
    """The probes inside a closed box see no sky, and those inside an open box the opening's solid
    angle, while those a cell outside see past the box. Walls across the closed box enclose a layer
    of probes and move another out, where the box alone neither encloses nor moves any."""
    stats, cells, cell = probes(box, fbo)
    visibility, expected = sky(stats, cells, cell, True)
    if abs(visibility / expected - 1) > OPENING:
        sys.exit(f"engine: the closed box's probes see {visibility} of the sky, not {expected:.3f}")
    print(f"engine: the closed box's {cells} probes see {visibility} of the sky, {expected:.3f} expected")
    invalid, moves = stats["invalid_probes"], stats["probe_moves"]
    if invalid != 0 or moves >= 1:
        sys.exit(f"engine: the closed box has {invalid} invalid probes and moved them {moves} cells")
    print(f"engine: the closed box has no invalid probes and moved them {moves} cells")
    walled, _, _ = probes(partitions, fbo)
    invalid, moves = walled["invalid_probes"], walled["probe_moves"]
    if invalid != LAYER or abs(moves / MOVED - 1) > MOVING:
        sys.exit(f"engine: the walls left {invalid} probes invalid, not {LAYER}, "
                 f"and moved them {moves} cells, not {MOVED:.0f}")
    print(f"engine: the walls left {invalid} probes invalid and moved them {moves} cells, "
          f"{MOVED:.0f} expected")
    visibility, expected = sky(*probes(lidless, fbo), False)
    if abs(visibility / expected - 1) > OPENING:
        sys.exit(f"engine: the lidless box's probes see {visibility} of the sky, not {expected:.3f}")
    print(f"engine: the lidless box's probes see {visibility} of the sky, {expected:.3f} expected")


def mean_level(path, fbo):
    """The mean 8-bit green the scene's camera sees once a fresh session converges."""
    engine, stage, params = scene(path)
    frustum = UsdGeom.Camera(stage.GetPrimAtPath("/world/camera")).GetCamera(params.frame).frustum
    engine.SetCameraState(frustum.ComputeViewMatrix(), frustum.ComputeProjectionMatrix())
    converge(engine, stage, params, fbo)
    image = pixels(fbo)
    return sum(p >> 8 & 255 for p in image) / len(image)


def dark(sealed, holed, fbo):
    """A box a few cells across, sealed under a bright dome, is dark inside, and lit through a
    hole in the wall behind the camera. The probes' blend still reaches a cell past the walls
    there, so dark is a few levels of 255 on average, not black."""
    lit = mean_level(holed, fbo)
    if lit < 2 * SEALED:
        sys.exit(f"engine: the control failed: the holed box is {lit:.2f} of 255 inside")
    level = mean_level(sealed, fbo)
    if level >= SEALED:
        sys.exit(f"engine: the sealed box lets in light, {level:.2f} of 255 on average")
    print(f"engine: the sealed box is {level:.2f} of 255 inside, the holed one {lit:.2f}")


def baked(path, fbo, edit=None):
    """A fresh session's probes, as PIKA_PROBES writes them, with `edit(stage)` made first."""
    with tempfile.NamedTemporaryFile(suffix=".probes") as f:
        os.environ["PIKA_PROBES"] = f.name
        engine, stage, params = scene(path)
        if edit:
            edit(stage)
        converge(engine, stage, params, fbo)
        del engine
        del os.environ["PIKA_PROBES"]
        return f.read()


def glows(glowing, fbo):
    """The probes inside a closed box whose walls glow gather their light bounced to E/(1 − ρ),
    where one bounce gives E(1 + ρ)."""
    inside = valid(baked(glowing, fbo), lambda p: all(0 < x < 1 for x in p))
    if not inside:
        sys.exit("engine: the glowing box baked no valid probes inside it")
    bounced = mean_bounce(inside)
    expected, once = GLOW / (1 - ALBEDO), GLOW * (1 + ALBEDO)
    if abs(bounced / expected - 1) > BOUNCED:
        sys.exit(f"engine: the glowing box's probes gather {bounced:.3f}, not {expected:.3f}")
    if abs(once / expected - 1) <= BOUNCED:
        sys.exit(f"engine: the control failed: one bounce, {once:.3f}, reads as {expected:.3f}")
    print(f"engine: the glowing box's {len(inside)} probes gather {bounced:.3f}, {expected:.3f} "
          f"expected and {once:.3f} after one bounce")


def valid(probes, within):
    """The last bake's valid probes whose position is `within`."""
    rows = probes.decode().split("bake ")[-1].strip().split("\n")[1:]
    # Up to the bounce's mean, as the bounce per texel is ten times as long.
    heads = ([float(v) for v in r.split(maxsplit=11)[:11]] for r in rows)
    return [p for p in heads if p[3] and within(p[:3])]


def mean_bounce(probes):
    """Their bounce's mean L0 in red, which stands for all three in a grey scene."""
    return sum(p[8] for p in probes) / len(probes)


def area(mesh):
    """Of its faces, each a fan from its first point."""
    points = [Gf.Vec3d(p) for p in mesh.GetPointsAttr().Get()]
    indices, total, first = mesh.GetFaceVertexIndicesAttr().Get(), 0, 0
    for count in mesh.GetFaceVertexCountsAttr().Get():
        face = [points[i] for i in indices[first:first + count]]
        first += count
        total += sum(Gf.Cross(b - face[0], c - face[0]).GetLength() / 2
                     for b, c in zip(face[1:], face[2:]))
    return total


def unlink(stage):
    """The lamp linked to the walls' material alone, so it lights no mesh."""
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        link = UsdLux.LightAPI(stage.GetPrimAtPath("/world/lamp")).GetLightLinkCollectionAPI()
        link.CreateIncludeRootAttr(False)
        link.CreateIncludesRel().AddTarget("/world/wall")


def glowing(stage):
    """The walls glowing as the glowing box's do, and the lamp black."""
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        surface = UsdShade.Shader.Get(stage, "/world/wall/surface")
        surface.CreateInput("emission", Sdf.ValueTypeNames.Float).Set(GLOW)
        surface.CreateInput("emission_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1))
        UsdLux.SphereLight(stage.GetPrimAtPath("/world/lamp")).GetIntensityAttr().Set(0)


def lamp_bounces(sphere, fbo):
    """The probes inside a closed sphere round a lamp of power Φ gather its light bounced to
    ρΦ/(πA(1 − ρ)), as large a share of it as the same sphere glowing gathers of E/(1 − ρ). One
    bounce gives ρΦ/(πA), and a lamp linked away none."""
    stage = Usd.Stage.Open(sphere)
    walls = area(UsdGeom.Mesh(stage.GetPrimAtPath("/world/sphere")))
    # Lux at unit distance: normalized, the radiance spreads over the area 4πr², and a sphere of
    # radius r gives πr² of it. THRESHOLD comes off each wall's illuminance, all but face on.
    lux = UsdLux.SphereLight(stage.GetPrimAtPath("/world/lamp")).GetIntensityAttr().Get() / 4
    once = ALBEDO * (4 * math.pi * lux - THRESHOLD * walls) / (math.pi * walls)
    expected = once / (1 - ALBEDO)
    inside = valid(baked(sphere, fbo), centred)
    if not inside:
        sys.exit("engine: the sphere baked no valid probes inside it")
    bounced = mean_bounce(inside)
    share = mean_bounce(valid(baked(sphere, fbo, glowing), centred)) / (GLOW / (1 - ALBEDO))
    if abs(bounced / (share * expected) - 1) > LAMPED:
        sys.exit(f"engine: the sphere's probes gather {bounced:.3f} of its lamp, not {share:.3f} "
                 f"of {expected:.3f} as when glowing")
    if abs(bounced / (share * once) - 1) <= LAMPED:
        sys.exit(f"engine: the control failed: the lamp's bounce reads as one bounce, {once:.3f}")
    unlinked = mean_bounce(valid(baked(sphere, fbo, unlink), centred))
    if unlinked > UNLINKED * expected:
        sys.exit(f"engine: the sphere's lamp, linked away, still bounces {unlinked:.3f}")
    print(f"engine: the sphere's {len(inside)} probes gather {bounced:.3f} of its lamp, {share:.3f} "
          f"of {expected:.3f} as when glowing, {once:.3f} after one bounce and {unlinked:.3f} "
          "linked away")


def whitened(stage):
    """The wall's floor white, as the wall is."""
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        surface = UsdShade.Shader.Get(stage, "/world/black/surface")
        surface.GetInput("base_color").Set(Gf.Vec3f(0.8))


def wall_bounce(wall, fbo, edit=None):
    """The probes' bounce on the wall's face, in red, as frame.slang reads it."""
    probes = image.bake(wall, baked(wall, fbo, edit).decode().split("bake ")[-1])
    x, y = np.meshgrid(np.linspace(-1.8, 1.8, 19), np.linspace(-1.3, 1.3, 14))
    p = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], 1)
    n = np.tile((0.0, 0.0, 1.0), (len(p), 1))
    return image.bounced(image.probed(probes, p, n, n, None)[1], n)[:, 0]


def floor_lights(wall, fbo):
    """The wall over a white floor, which lights all of it, gathers bounce everywhere. Over a black
    floor nothing lights it, though the probes before it see its bright pool, so it gathers next to
    none."""
    stage = Usd.Stage.Open(wall)
    lamp = UsdLux.SphereLight(stage.GetPrimAtPath("/world/lamp"))
    distance = UsdGeom.Xformable(lamp).ComputeLocalToWorldTransform(1).ExtractTranslation()[2]
    # As lamp_bounces's lux, and the wall's diffuse colour.
    pool = ALBEDO * lamp.GetIntensityAttr().Get() / 4 / distance ** 2 / math.pi
    lit, alone = wall_bounce(wall, fbo, whitened), wall_bounce(wall, fbo)
    least = LEAST * lit.mean()
    if lit.min() < least:
        sys.exit(f"engine: the wall over a white floor gathers as little as {lit.min():.3f}, "
                 f"under {least:.3f}")
    if alone.max() > SELF_LIT * pool:
        sys.exit(f"engine: the wall lights itself, gathering up to {alone.max():.3f} of its pool's "
                 f"{pool:.1f}")
    if alone.min() >= least:
        sys.exit(f"engine: the control failed: over a black floor the wall gathers at least "
                 f"{alone.min():.3f}")
    print(f"engine: the wall gathers at least {lit.min():.3f} over a white floor, {least:.3f} "
          f"needed, and up to {alone.max():.3f} of its pool's {pool:.1f} over a black one")


def doorway(stage):
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        stage.GetPrimAtPath("/world/door").SetActive(False)


def unshadowed(stage):
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        UsdLux.ShadowAPI.Apply(stage.GetPrimAtPath("/world/lamp")).CreateShadowEnableAttr(False)


def walled(rooms, fbo, edit=None):
    """The share of the lamp's bounce in the first room that the second gathers."""
    probes = baked(rooms, fbo, edit)

    def room(lo):
        return mean_bounce(valid(probes, lambda p: lo < p[0] < lo + 1
                                 and all(0 < x < 1 for x in p[1:])))
    return room(1) / room(0)


def walls_hold(rooms, fbo):
    """A wall keeps a lamp's bounce in its room, which a doorway or the lamp's shadows off
    let through."""
    for name, edit in (("a doorway", doorway), ("the lamp's shadows off", unshadowed)):
        leak = walled(rooms, fbo, edit)
        if leak <= WALLED:
            sys.exit(f"engine: the control failed: with {name}, the room behind the wall gathers "
                     f"{leak:.4f} of the lamp's bounce")
        print(f"engine: with {name}, the room behind the wall gathers {leak:.4f} of the lamp's "
              "bounce")
    leak = walled(rooms, fbo)
    if leak > WALLED:
        sys.exit(f"engine: the room behind the wall gathers {leak:.4f} of the lamp's bounce, not "
                 f"under {WALLED}")
    print(f"engine: the room behind the wall gathers {leak:.4f} of the lamp's bounce")


def bakes(probes):
    """Each bake in a PIKA_PROBES file, as `valid` reads it."""
    return [b"bake " + b for b in probes.split(b"bake ")[1:]]


def centred(p):
    return sum(x * x for x in p) < 0.8 ** 2


def dimmed(stage):
    UsdLux.SphereLight(stage.GetPrimAtPath("/world/lamp")).GetIntensityAttr().Set(DIMMED)


def relights(sphere, fbo):
    """A lamp changed once leaves the bake, and rejoins it once the bake without it lands, from
    the same capture, bouncing as in a fresh session. Changed each frame, it stays out, and the bake
    without it lands once and stays until the lamp holds still and rejoins."""
    expected = mean_bounce(valid(baked(sphere, fbo, dimmed), centred))
    with tempfile.NamedTemporaryFile(suffix=".probes") as f:
        os.environ["PIKA_PROBES"] = f.name
        engine, stage, params = scene(sphere)
        del os.environ["PIKA_PROBES"]

        def landed():
            with open(f.name, "rb") as probes:
                return [mean_bounce(valid(b, centred)) for b in bakes(probes.read())]

        def count():
            with open(f.name, "rb") as probes:
                return probes.read().count(b"bake ")
        converge(engine, stage, params, fbo)
        lit = landed()[0]
        if abs(lit / expected - 1) <= RELIT:
            sys.exit(f"engine: the control failed: the lamp bounces {lit:.4f} before it changes")
        dimmed(stage)
        converge(engine, stage, params, fbo)
        once = landed()
        if len(once) != 3 or once[1] > UNLINKED * lit or abs(once[2] / expected - 1) > RELIT:
            sys.exit(f"engine: the lamp changed once baked {once}, not {lit:.4f}, then none and "
                     f"{expected:.4f}")
        intensity = UsdLux.SphereLight(stage.GetPrimAtPath("/world/lamp")).GetIntensityAttr()
        changes = 0
        # A bake records a step a frame at least, and the lamps' lighting takes a frame each.
        while count() < 4:
            changes += 1
            intensity.Set(DIMMED + changes % 2 + 1)
            frame(engine, stage, params, fbo)
            if changes > 2 * STEPS:
                sys.exit(f"engine: the bake without a lamp changed each frame did not land in "
                         f"{2 * STEPS} frames")
        for _ in range(STILL):
            changes += 1
            intensity.Set(DIMMED + changes % 2 + 1)
            frame(engine, stage, params, fbo)
        changing = landed()
        if len(changing) != 4 or changing[3] > UNLINKED * lit or engine.IsConverged():
            sys.exit(f"engine: the lamp changed each frame baked {changing[3:]}, not one bake "
                     "without it that stays")
        dimmed(stage)
        converge(engine, stage, params, fbo)
        still = landed()
        captured = engine.GetRenderStats()["captured"]
    if len(still) != 5 or abs(still[4] / expected - 1) > RELIT or captured != 1:
        sys.exit(f"engine: the lamp held still baked {still[4:]} from {captured:.0f} captures, "
                 f"not {expected:.4f} from 1")
    print(f"engine: the lamp changed once baked none then {once[2]:.4f}, {expected:.4f} fresh, "
          f"changed each frame for {changes} frames baked none once, then held still baked "
          f"{still[4]:.4f}, all from 1 capture")


def repeats(partitions, fbo):
    """Two sessions bake the same probes to the bit, though the surfels' order in a list is not."""
    first, second = baked(partitions, fbo), baked(partitions, fbo)
    if not first:
        sys.exit("engine: no probes were baked")
    if first != second:
        sys.exit("engine: two sessions baked different probes")
    head, row, rest = first.split(b"\n", 2)
    x, others = row.split(b" ", 1)
    step = struct.unpack("<f", struct.pack("<i", struct.unpack("<i", struct.pack("<f", float(x)))[0] + 1))[0]
    if b"\n".join([head, f"{step!r} ".encode() + others, rest]) == first:
        sys.exit("engine: the control failed: a probe moved a float step baked the same")
    print(f"engine: two sessions baked the same {len(first.splitlines()) - 1} probes")


def bake_steps(path, fbo, edit=None):
    """Each baking frame's steps and their GPU ms in a fresh session until it converges, with
    `edit(stage, params)` made after the first, and the session."""
    engine, stage, params = scene(path)
    steps = []
    deadline = time.monotonic() + PATIENCE
    while True:
        frame(engine, stage, params, fbo)
        stats = engine.GetRenderStats()
        if stats["probe_steps"]:
            steps.append((int(stats["probe_steps"]), stats["gpu_probes_ms"]))
        if edit and steps:
            edit(stage, params)
            edit = None
        if engine.IsConverged():
            return steps, (engine, stage, params)
        if time.monotonic() > deadline:
            sys.exit(f"engine: the bake did not converge in {PATIENCE} s")


def nudged(stage, params):
    attribute = UsdGeom.Mesh(stage.GetPrimAtPath("/world/walls")).GetPointsAttr()
    attribute.Set([p + Gf.Vec3f(0, 0, 0.01) for p in attribute.Get()])


def guides(stage, params):
    params.showGuides = True


def domed(stage, params):
    UsdLux.DomeLight.Define(stage, "/world/sky")


def slices(partitions, fbo):
    """A still view's bake runs once, one untimed step then the rest in slices of the still budget,
    not the moving one, and then draws nothing. A static mesh moved or the render tags changed
    mid-bake starts it again from a new capture, and a dome added from the same one."""
    steps, (engine, stage, params) = bake_steps(partitions, fbo)
    counts, spent = [s for s, _ in steps], max(ms for _, ms in steps[1:])
    if counts[0] != 1 or sum(counts) != STEPS or spent > OVER * PAUSED_MS:
        sys.exit(f"engine: a still bake took {steps} steps and GPU ms a frame, not 1 step then "
                 f"{STEPS - 1} within {OVER * PAUSED_MS} ms a frame")
    if spent <= OVER * MOVING_MS:
        sys.exit(f"engine: the control failed: the still bake's slices {steps} fit the moving budget")
    drawn = engine.GetRenderStats()["frames"]
    for _ in range(STILL):
        frame(engine, stage, params, fbo)
    if not engine.IsConverged() or engine.GetRenderStats()["frames"] != drawn:
        sys.exit("engine: a converged still bake drew again")
    edits = (("a static mesh moved", nudged, 2), ("guides shown", guides, 2),
             ("a dome added", domed, 1))
    for name, edit, captures in edits:
        restarted, (engine, _, _) = bake_steps(partitions, fbo, edit)
        total = sum(s for s, _ in restarted)
        captured = engine.GetRenderStats()["captured"]
        if total <= STEPS or captured != captures:
            sys.exit(f"engine: with {name} mid-bake, the bake took {total} steps from {captured:.0f} "
                     f"captures, not over {STEPS} from {captures}")
    print(f"engine: a still bake took 1 step then {counts[1:]}, at most {spent:.1f} GPU ms a frame, "
          "then drew nothing, and a dome added mid-bake relit it from the same capture")


def main(clay, painted, mipped, penumbra, trough, floor, floors, box, lidless, partitions, sealed, holed,
         glowing, sphere, rooms, wall):
    keep = gl_context()  # noqa: F841
    fbo = keep[3]
    engine, stage, params = scene(clay)
    before = engine.GetRenderStats()
    if stats_hold_a_frame(before):
        sys.exit(f"engine: the stats held a frame before one was drawn: {before}")
    pixels = converge(engine, stage, params, fbo)
    # Its hard shadow is the same each sample, but the pixel filter's jitter is not.
    if len(pixels) < SAMPLES:
        sys.exit(f"engine: the clay converged in {len(pixels)} frames, not {SAMPLES} samples")
    after = engine.GetRenderStats()
    if not stats_hold_a_frame(after):
        sys.exit(f"engine: the host does not see the frame in Pika's stats: {after}")
    print("engine: the host sees %d stats, %d frames, %.0f triangles drawn, gpuMemoryUsed %.0f" % (
        len(after), after["frames"], after["drawn_triangles"], after["gpuMemoryUsed"]))
    grey = pixels[-1]
    if max(grey) - min(grey) > 1 or grey[0] < 16:
        sys.exit(f"engine: the clay is not grey: {grey}")
    cached(clay, fbo)

    engine, stage, params = scene(painted)
    pixel = frame(engine, stage, params, fbo)
    first = engine.GetRenderStats()
    if engine.IsConverged() or first.get("pending_materials") != 1:
        sys.exit(f"engine: the painted cube's first frame did not wait for its material: {first}")
    if pixel != grey:
        sys.exit(f"engine: the painted cube is {pixel} while its material builds, not clay {grey}")
    pixels = converge(engine, stage, params, fbo)
    last = engine.GetRenderStats()
    if last.get("pending_materials") != 0 or pixels[-1] == grey:
        sys.exit(f"engine: the painted cube stayed clay {pixels[-1]} once built: {last}")
    print("engine: the painted cube was clay %s for %d frames, then %s" % (grey, len(pixels), pixels[-1]))

    # Connecting the diffuse colour to the green node changes the structure, so it is built again.
    red = pixels[-1]
    surface = UsdShade.Shader.Get(stage, "/world/mtl/paint/surface")
    green = UsdShade.Shader.Get(stage, "/world/mtl/paint/green")
    surface.GetInput("diffuseColor").ConnectToSource(green.ConnectableAPI(), "out")
    # While frames change, a render delivers the frame before and leaves its own on the GPU.
    frame(engine, stage, params, fbo)
    pixel = frame(engine, stage, params, fbo)
    edited = engine.GetRenderStats()
    if engine.IsConverged() or edited.get("pending_materials") != 1:
        sys.exit(f"engine: the edited cube's first frame did not wait for its material: {edited}")
    if pixel != red:
        sys.exit(f"engine: the edited cube is {pixel} while its material builds, not its {red}: {edited}")
    pixels = converge(engine, stage, params, fbo)
    last = engine.GetRenderStats()
    if last.get("pending_materials") != 0 or pixels[-1] == red or pixels[-1] == grey:
        sys.exit(f"engine: the edited cube stayed {pixels[-1]} once built: {last}")
    print("engine: the edited cube kept %s for %d frames, then %s" % (red, len(pixels), pixels[-1]))

    fresh = {cap: capped(mipped, cap, fbo) for cap in (0, 4, 2)}
    if len({tuple(image) for image in fresh.values()}) != 3:
        sys.exit("engine: the control failed: caps of none, 4 and 2 do not each draw their own image")
    engine, stage, params = scene(mipped)
    converge(engine, stage, params, fbo)
    for cap in (4, 2, 0):
        image, frames = recap(engine, stage, params, fbo, cap)
        if image != fresh[cap]:
            differ = sum(a != b for a, b in zip(image, fresh[cap]))
            sys.exit(f"engine: under the cap {cap}, {differ} pixels differ from a session started at it")
        print(f"engine: the cap changed to {cap} in {frames} frames, building nothing, as a session at it draws")
    recap(engine, stage, params, fbo, 2)
    # The file the raise back to every level reads, cut to its header.
    baked = glob.glob(os.path.join(os.environ["PIKA_CACHE"], "textures", "**", "mips.exr", "*"), recursive=True)
    if not baked:
        sys.exit("engine: mips.exr has no bake under PIKA_CACHE")
    whole = {}
    for path in baked:
        with open(path, "rb") as f:
            whole[path] = f.read()
        os.truncate(path, 40)
    image, frames = recap(engine, stage, params, fbo, 0)
    if image != fresh[2]:
        sys.exit("engine: a raise whose read failed did not keep the 2×2 levels")
    print(f"engine: a raise whose read failed kept the cap 2 image, converged in {frames} frames")
    # Written back in place, as the session reads the file it holds open.
    for path, data in whole.items():
        with open(path, "r+b") as f:
            f.write(data)
    image, frames = recap(engine, stage, params, fbo, 4)
    if image != fresh[4]:
        sys.exit("engine: the cap changing did not release the held raise")
    print(f"engine: the cap changed to 4 released the held raise in {frames} frames")
    accumulates(penumbra, fbo)
    settles(trough, fbo)
    captures(floor, floors, fbo)
    sees(box, lidless, partitions, fbo)
    dark(sealed, holed, fbo)
    glows(glowing, fbo)
    lamp_bounces(sphere, fbo)
    walls_hold(rooms, fbo)
    floor_lights(wall, fbo)
    relights(sphere, fbo)
    repeats(partitions, fbo)
    slices(partitions, fbo)


if __name__ == "__main__":
    if len(sys.argv) != 17:
        sys.exit(__doc__)
    main(*sys.argv[1:])
