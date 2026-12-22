# DH Parallelism

A Minecraft **Fabric 26.4** mod that offloads **Distant Horizons** LOD terrain generation to the GPU via **Vulkan Compute Shaders**, accelerating generation from ~100–300 chunks/s on CPU to **19,650–48,300+ chunks/s** at full `1×1` block resolution (and up to **3.94M chunks/s** equivalent at coarser LOD detail levels), with **bit-exact `Xoroshiro128++` deterministic GPU trees, icebergs, ice spikes, seabed/river disks & foliage/kelp**, **exact vanilla Frozen Ocean `SurfaceExtensions` icebergs**, **adaptive DH CPU-queue backpressure**, **low-priority GPU compute throttling**, **lazy/zoom-aware Detail-0 gating**, and an **auto-fading top-right HUD progress card**.

---

## Speed Comparisons (vs. Base Distant Horizons)

Benchmarked on **Minecraft 26.4 Overworld** using an **NVIDIA GeForce RTX 5070 Ti** (Vulkan 1.4, dedicated low-priority async compute queue) and **AMD Ryzen 7 9800X3D** (`VulkanLodGeneratorTest`, unthrottled / `UNLIMITED` GPU + readback harness), compared against base Distant Horizons' default CPU `FEATURES` world generator.

> **In-Game Pacing Note:** The tables below measure unthrottled (`UNLIMITED`) GPU compute + readback throughput. In normal gameplay, DH Parallelism defaults to the **`BALANCED`** throttle preset (`60%` GPU duty cycle + `dhCpuBackpressure = true`), which intentionally paces GPU dispatches to match what Distant Horizons' CPU meshing and SQLite threads can absorb without stuttering frame rates. Switch to `/dhp throttle unlimited` (or `fast`) when pre-generating.

### Mode-by-Mode Overview

| Generator / Mode | Typical Peak Speed (Detail 0) | Speedup vs. Base DH | Terrain & Biome Parity | Visual Parity (Trees / Ice / Features) | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Base Distant Horizons (CPU `FEATURES`)** | ~100–300 chunks/s *(up to ~500 on high-core CPUs)* | `1×` (baseline) | 100% vanilla noise & biomes | 100% vanilla surface features *(no structures)* | Reference baseline |
| **DH Parallelism — Parity Mode** (`parityMode = true`) | ~400–900 chunks/s *(CPU-bound by vanilla `StepFeatures`; coarse LODs still full GPU)* | **~2×–3×** (Detail 0), **100×+** (coarse LODs) | **100.00%** biomes, exact vanilla chunks | **~99–100%** *(exact vanilla trees, icebergs, snow, lakes; skips 69.1% invisible underground features)* | Exact tree & iceberg placement everywhere |
| **DH Parallelism — Fast GPU Mode** (`parityMode = false`, default) | **19,650–20,468 chunks/s** (multi-threaded DH pipeline) / **45,169–48,347 chunks/s** (batched GPU) | **~70×–150×** sustained *(up to **240×+** batched GPU)* | **100.00%** biomes, **0.06–0.13 block** mean height error | **~95–98%** *(deterministic vanilla `Xoroshiro128++` trees, giant mushrooms, icebergs, ice spikes & river/seabed disks, exact vanilla Frozen Ocean `SurfaceExtensions` icebergs, surface foliage/seagrass/kelp, snow/ice, sky lighting)* | Ultra-fast 256–512+ RD loading, low CPU load & multiplayer seed pre-gen |

### Measured GPU Throughput by Detail Level (Overworld, Fast GPU Mode, Unthrottled)

#### Batched GPU Dispatch (`16 sections/dispatch`, `64×64` columns/section)
| DH Detail Level | Block Grid | Chunks Generated | Wall Time (GPU Time) | Throughput | Equivalent Speedup vs. 200 ch/s CPU |
| :--- | :--- | ---: | :--- | ---: | ---: |
| **Detail 0** | `1×1` blocks/col | `4,096` | `90.7 ms` (`80.1 ms`) | **45,169 chunks/s** *(up to ~48.3k)* | **~226×** |
| **Detail 1** | `2×2` blocks/col | `16,384` | `139.2 ms` (`137.7 ms`) | **117,738 chunks/s** | **~589×** |
| **Detail 2** | `4×4` blocks/col | `65,536` | `211.9 ms` (`210.6 ms`) | **309,241 chunks/s** | **~1,546×** |
| **Detail 3** | `8×8` blocks/col | `262,144` | `204.6 ms` (`203.5 ms`) | **1,281,114 chunks/s** | **~6,406×** |
| **Detail 4** | `16×16` blocks/col | `1,048,576` | `265.9 ms` (`264.5 ms`) | **3,943,881 chunks/s** | **~19,719×** |

#### End-to-End Multi-Threaded Single-Section DH Pipeline (`8 threads`, `8 slots`, full GPU + host readback)
| DH Detail Level | Sections / Chunks | Wall Time | Throughput |
| :--- | :--- | :--- | ---: |
| **Detail 0** (`1×1`) | `256` sections (`4,096` chunks) | `208.5 ms` | **19,650 chunks/s** *(up to ~20.5k)* |
| **Detail 2** (`4×4`) | `256` sections (`65,536` chunks) | `581.4 ms` | **112,730 chunks/s** |

#### Parity-Mode GPU Chunk-Step Acceleration (`36`-chunk `6×6` DH batch)
| Vanilla Stage Offloaded to GPU | Batch Time | Raw GPU Throughput | Notes |
| :--- | :--- | ---: | :--- |
| **GPU `StepBiomes`** (full 3D quart grid) | `1.70 ms` | **~21,176 chunks/s** | vs. `13.26 ms` CPU for just 6 sparse chunks |
| **GPU `StepTerrain`** (`STEP_Y=2`, exact `MaterialRule` + `isSteep`) | `1.23 ms` | **29,219 chunks/s** | Feeds straight into vanilla CPU `StepFeatures` |
| **Underground Feature Filter** (LOD-only) | — | Skips **69.1%** of placed features | Skips `1,843 / 2,667` buried ores/dungeons/geodes/dripstone across 57 biomes; keeps all `824` surface features |

> **First-Time Shader Compilation:** Compiling the live Overworld worldgen AST (with SSBO `CubicSpline` table, deterministic `Xoroshiro128++` features, and 4× packed permutation tables) to SPIR-V takes **~77 ms** (~445 KB SPIR-V) plus a fast one-time GPU driver pipeline compile, with live progress shown on the loading screen and HUD card. Subsequent loads hit the in-memory + SHA-256 SPIR-V and Vulkan pipeline caches in `config/dh-parallelism-cache/` and initialize in milliseconds.

---

## Vanilla Parity Breakdown (vs. Vanilla & Base Distant Horizons)

All quantitative parity checks below are automated in `VulkanLodGeneratorTest` against Mojang's live CPU `RandomState`, `NoiseRouter`, and `NoiseBiomeResolver` (MC 26.4 Overworld, seed `123456789012345`):

### Quantitative Parity Metrics

| Worldgen Component | Base DH (`FEATURES`) | DH Parallelism (Parity Mode) | DH Parallelism (Fast GPU Mode) | Measured Result (`VulkanLodGeneratorTest`) |
| :--- | :--- | :--- | :--- | :--- |
| **3D Biome Classification** (`Climate.RTree` / End) | 100% | **100.00%** | **100.00%** *(quart-snapped `4×4×4`)* | **`2,304 / 2,304` exact (`100.00%`)** |
| **Terrain Shape — Near Spawn** `(0, 0)` | 100% | ~100% | **~99.9%** *(exact `4×8×4` trilinear cell grid)* | **`0.06` blocks** mean error, `max 1` block (`64/64` within 4) |
| **Terrain Shape — Far Coords** `(100k, -250k)` | 100% | ~100% | **~99.9%** *(double-precision mod-256 phase wrap)* | **`0.13` blocks** mean error (`63/64` within 4) |
| **Terrain Shape — Far Horizon LODs** (Detail 8 & 12) | Downsampled / coarse | Downsampled / coarse | **~99%** *(direct GPU evaluation)* | **`1.08` blocks** mean error (Detail 8), **`1.38` blocks** (Detail 12) |
| **Surface Materials (`MaterialRule`)** | 100% | 100% | **~99%** *(compiled live from world's `MaterialRule` tree)* | Grass, sand, snow, terracotta bands, deepslate, bedrock, Nether/End |
| **Snow & Frozen Ocean Rules** | 100% | 100% | **~99%** *(exact `Biome` temperature noise + `FROZEN` modifier)* | `0` dry-biome snow leaks; open water + ice patches match vanilla |
| **Lighting (Sky & Canopy Shade)** | 100% (`DhLightingEngine`) | 100% (`DhLightingEngine`) | **~95%** *(GPU sky light + canopy/underwater attenuation)* | `0` unlit exposed columns; soft shadow under canopies |
| **Trees, Mushrooms & Foliage** | 100% vanilla placement | 100% vanilla placement | **Deterministic GPU `Xoroshiro128++`** *(compiled from live biome `PlacedFeature`s)* | Matches biome density, trunk/canopy shapes (incl. 2×2 Dark/Pale Oak, Cherry, Giant Spruce/Jungle, Mushroom Island), surface foliage & seabed seagrass/kelp |
| **Icebergs & Ice Spikes** | 100% vanilla placement | 100% vanilla placement | **Exact `SurfaceExtensions` + deterministic `IcebergFeature`** *(toggleable in config)* | Seed-exact broad Frozen Ocean icebergs + carved/smoothed pillars & Ice Spikes |
| **Structures (Villages, Monuments, Outposts)** | Skipped *(unless `INTERNAL_SERVER`)* | Skipped *(same as base DH `FEATURES`)* | Skipped | Appear automatically once real chunks load |
| **Cave Carvers & Underground Ores** | Carvers yes, buried ores yes | Underground buried features skipped in LODs | Surface/noise caves yes; `WorldCarver` tunnels skipped | Not visible from the surface at LOD distances |

### What You'll Notice in Practice
- **Mountains, valleys, rivers, coastlines, and biome borders** match vanilla terrain closely even at hundreds of thousands of blocks from spawn (mean error `< 0.15` blocks, `100%` exact quart biomes).
- **In Fast GPU Mode (~95–98% overall visual parity):** Trees, giant mushrooms, Frozen Ocean icebergs, Ice Spikes, riverbed disks, surface foliage (grass, ferns, flowers, bamboo, sugar cane), and underwater seagrass/kelp are generated deterministically on the GPU from Minecraft's live biome registries and `Xoroshiro128++` / `SurfaceExtensions` rules. Exact individual tree branch/foliage blocks can still shift slightly when real chunks load, and structures (villages, monuments, etc.) / surface ponds appear once visited.
- **In Parity Mode (~99–100% visual parity):** Detail-0 LODs run real vanilla `StepFeatures` on top of GPU-computed biomes and terrain, matching base Distant Horizons' `FEATURES` generator on trees, icebergs, lakes, and snow while staying **~2×–3× faster** (and skipping `69.1%` of invisible underground features only inside temporary LOD chunks — never touching real saved chunks).
- **Automatic Upgrade on Fly-Over (Singleplayer & Multiplayer):** Whenever you fly near or load real chunks, Distant Horizons stores them at `LIGHT` priority (`9`), which automatically replaces GPU-generated LODs (`FEATURES`, `8`) with 100% real chunk data.

---

## How It Works

1. **Live Worldgen AST -> GLSL 450 JIT Compiler**: On `DhApiLevelLoadEvent`, DH Parallelism inspects the active `ServerLevel`'s live `NoiseBasedChunkGenerator` (`NoiseRouter`, `NormalNoise` / `BlendedNoise` / `SimplexNoise` permutation tables, `CubicSpline`s, 6D `Climate.RTree` / `TheEndBiomeSource`, and `MaterialRule` surface/bedrock/deepslate/Badlands terracotta rules) and compiles a dimension-specific GLSL 450 compute shader.
2. **Exact Shared-Memory `UpscaleFunction` Cell Grid & 2D Hoisting**: Replicates Mojang's `4×8×4` (Overworld/Nether) and `8×4×8` (End) `UpscaleFunction` trilinear interpolation in workgroup shared memory at `STEP_Y = 1` precision while hoisting 2D-only noise/splines once per column and applying double-precision mod-256 phase wrapping per dispatch.
3. **Standalone Headless Vulkan Compute Engine**: Uses Minecraft 26.4's bundled `lwjgl-vulkan` and `lwjgl-shaderc` on an independent Vulkan 1.1+ compute context (preferring a dedicated async compute queue on the discrete GPU), completely decoupled from Minecraft's render thread (works with both Vulkan and OpenGL Blaze3D backends).
4. **GPU-Side RLE & Concurrent Slot Pool**: Columns are evaluated vertically with material assignment, fluid fill, procedural 3D trees/icebergs, snow/ice, sky lighting, and top-down run-length encoding directly on the GPU, then unpacked via a pool of persistently mapped execution slots straight into Distant Horizons `IDhApiFullDataSource` (`EDhApiWorldGeneratorReturnType.API_DATA_SOURCES`).
5. **On-Disk SPIR-V Cache**: Compiled SPIR-V shaders are SHA-256 cached in `config/dh-parallelism-cache/` so repeat world loads initialize in milliseconds.

---

## Requirements

- **Minecraft**: `26.4`
- **Java**: `25+`
- **Fabric Loader**: `>=0.20.1`
- **Fabric API**: `0.169.3+26.4`
- **Distant Horizons**: `3.4.1-26.4` (or compatible 26.4 build)
- **GPU**: Any Vulkan 1.1+ capable GPU (gracefully falls back to DH's default CPU generator if unavailable or if a dimension uses a non-noise `ChunkGenerator`)
- **Mod Menu** *(optional)*: Enables the in-game configuration screen

## Building & Testing

```bash
./gradlew build
```

The built mod JAR is placed in `build/libs/dh-parallelism-3.0.0.jar`.

---

## Low-CPU Pacing, Zoom-Aware Detail-0 & In-Game Config

- **DH CPU-Queue Backpressure & Low-Priority GPU Throttling:** Requests `VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR` on the compute queue, runs all background threads at `Thread.MIN_PRIORITY`, and monitors Distant Horizons' own downstream CPU pools (`FileHandler`, `UpdatePropagator`, `RenderLoading`) so the GPU automatically paces itself instead of pegging CPU cores with meshing/SQLite backlogs.
- **Lazy / Zoom-Aware Detail-0 Gating (`lazyDetail0RadiusChunks`, default `16` ch):** Keeps distant LODs at fast Detail 1+ until you walk within the configured radius or zoom in with a spyglass / zoom mod (`CameraZoom` cone).
- **Upright 3D Trees & Craggy Icebergs Across All Details:** Fine LODs (Detail 0 & 1) use a 3×3 neighborhood gather anchored to each trunk's shared-memory ground height (`s_topY`) so canopies stay level on steep hillsides and Detail-1 trunks never vanish; Coarse LODs (Detail 2+) emit real wood trunks under leafy crowns with cliff-slope filtering instead of smeared leaf pillars.
- **Mod Menu & `/dhp config` Integration**: Open **Mods → DH Parallelism → Configure** (or run `/dhp config` directly in chat) to switch live between **Fast GPU Mode** and **Full Parity Mode**, choose **GPU Throttle** (`Smooth` / `Balanced` / `Fast` / `Unlimited`), toggle **CPU Backpressure**, set **Detail-0 Radius** (`Zoom Only` / `16 ch + Zoom` / `DH Default`), toggle **3D Trees**, **Icebergs & Spikes**, **Surface Foliage**, **Snow & Ice**, **Progress HUD** (`HUD Card` / `Actionbar` / `Chat` / `Log` / `Off`), and **Multiplayer Seed Mode**.
- **Multiplayer Seed Mode (No Server DH Required)**: When joining a server without Distant Horizons installed, DH Parallelism prompts once in chat to enter the world seed via `/dhparallelism seed <seed>` (alias `/dhp seed`), verifies the seed against currently rendered client chunks (biomes & terrain heights), and generates missing LODs on your GPU.

### Commands
- `/dhp config` *(client-side, alias `/dhparallelism config`)* — Open the in-game configuration screen directly without needing Mod Menu
- `/dhp clearlods [all]` *(client-side, alias `/dhparallelism clearlods [all]`)* — Clear Distant Horizons' LOD SQLite database for the current dimension (or all loaded dimensions) and regenerate fresh LODs immediately
- `/dhparallelism status` — Show active Vulkan GPU (with `low-prio` flag), mode, throttle preset, CPU backpressure & live DH backlog, and active dimensions
- `/dhparallelism mode fast|parity` — Switch live between Fast GPU mode and Full Parity mode
- `/dhparallelism throttle smooth|balanced|fast|unlimited` — Adjust GPU duty-cycle & DH CPU backpressure preset live
- `/dhparallelism detail0 zoom|default|<4..128>` — Set lazy/zoom-aware Detail-0 LOD radius live
- `/dhparallelism seed <seed> [force]` *(client-side, alias `/dhp seed`)* — Verify and save a multiplayer server's world seed for client-side GPU LOD generation (`seed status` / `seed clear` to manage)
- `/dhparallelism stats` — Show rolling & peak chunks/s throughput, GPU latency, and CPU unpack time
- `/dhparallelism toggle` — Enable/disable GPU LOD generation at runtime
- `/dhparallelism benchmark [detailLevel]` — Run a live GPU throughput benchmark (detail levels `0..4`)
- `/dhparallelism reset` — Reset throughput counters

---

## Configuration (`config/dh-parallelism.json`)

```json
{
  "configVersion": 7,
  "enabled": true,
  "preferredGpuIndex": -1,
  "maxDetailLevel": 12,
  "forceDetail0Everywhere": false,
  "lazyDetail0RadiusChunks": 16,
  "enableMultiplayerSeedGen": true,
  "lookaheadBufferChunks": 32,
  "highRenderDistanceWarningThreshold": 512,
  "verticalSampleStep": 4,
  "computeSlots": 8,
  "gpuThrottleMode": "BALANCED",
  "dhCpuBackpressure": true,
  "maxRunsPerColumn": 16,
  "enableMaterialRules": true,
  "parityMode": false,
  "gpuAccelerateChunkSteps": true,
  "skipInvisibleUndergroundFeatures": true,
  "enableSeaLevelFluid": true,
  "enableProceduralTrees": true,
  "enableProceduralIceFeatures": true,
  "enableSnowAndIce": true,
  "enableSurfaceFoliage": true,
  "progressDisplayMode": "HUD",
  "runDhApiValidation": false,
  "dumpGeneratedShaders": false
}
```
