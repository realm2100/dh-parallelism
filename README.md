# DH Parallelism

A Minecraft **Fabric 26.4** mod that offloads **Distant Horizons** LOD terrain generation to the GPU via **Vulkan Compute Shaders**, accelerating generation from ~100–300 chunks/s on CPU to **10,000–24,800+ chunks/s** at full `1×1` block resolution (and over **1.39M chunks/s** equivalent at coarser LOD detail levels).

---

## Speed Comparisons (vs. Base Distant Horizons)

Benchmarked on **Minecraft 26.4 Overworld** using an **NVIDIA GeForce RTX 5070 Ti** (Vulkan 1.4, dedicated async compute queue) and **AMD Ryzen 7 9800X3D** (`VulkanLodGeneratorTest`), compared against base Distant Horizons' default CPU `FEATURES` world generator.

### Mode-by-Mode Overview

| Generator / Mode | Typical Sustained Speed (Detail 0) | Speedup vs. Base DH | Terrain & Biome Parity | Visual Parity (Trees / Ice / Features) | Best For |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Base Distant Horizons (CPU `FEATURES`)** | ~100–300 chunks/s *(up to ~500 on high-core CPUs)* | `1×` (baseline) | 100% vanilla noise & biomes | 100% vanilla surface features *(no structures)* | Reference baseline |
| **DH Parallelism — Parity Mode** (`parityMode = true`) | ~400–900 chunks/s *(CPU-bound by vanilla `StepFeatures`; coarse LODs still full GPU)* | **~2×–3×** (Detail 0), **100×+** (coarse LODs) | **100.00%** biomes, exact vanilla chunks | **~99–100%** *(exact vanilla trees, icebergs, snow, lakes; skips 69.1% invisible underground features)* | Exact tree & iceberg placement everywhere |
| **DH Parallelism — Fast GPU Mode** (`parityMode = false`, default) | **10,088 chunks/s** (multi-threaded DH pipeline) / **24,807 chunks/s** (batched GPU) | **~35×–100×** sustained *(up to **250×** raw GPU)* | **100.00%** biomes, **0.06–0.13 block** mean height error | **~90–95%** *(GPU 3D trees incl. 2×2 giants, icebergs, ice spikes, snow/ice, sky lighting)* | Ultra-fast 256–512+ RD loading & multiplayer seed pre-gen |

### Measured GPU Throughput by Detail Level (Overworld, Fast GPU Mode)

#### Batched GPU Dispatch (`16 sections/dispatch`, `64×64` columns/section)
| DH Detail Level | Block Grid | Chunks Generated | Wall Time (GPU Time) | Throughput | Equivalent Speedup vs. 200 ch/s CPU |
| :--- | :--- | ---: | :--- | ---: | ---: |
| **Detail 0** | `1×1` blocks/col | `4,096` | `165.1 ms` (`155.5 ms`) | **24,807 chunks/s** | **~124×** |
| **Detail 1** | `2×2` blocks/col | `16,384` | `256.0 ms` (`255.1 ms`) | **63,994 chunks/s** | **~320×** |
| **Detail 2** | `4×4` blocks/col | `65,536` | `587.6 ms` (`586.4 ms`) | **111,535 chunks/s** | **~558×** |
| **Detail 3** | `8×8` blocks/col | `262,144` | `651.4 ms` (`649.8 ms`) | **402,441 chunks/s** | **~2,012×** |
| **Detail 4** | `16×16` blocks/col | `1,048,576` | `752.2 ms` (`751.2 ms`) | **1,393,931 chunks/s** | **~6,970×** |

#### End-to-End Multi-Threaded Single-Section DH Pipeline (`8 threads`, `8 slots`, full GPU + host readback)
| DH Detail Level | Sections / Chunks | Wall Time | Throughput |
| :--- | :--- | :--- | ---: |
| **Detail 0** (`1×1`) | `256` sections (`4,096` chunks) | `406.0 ms` | **10,088 chunks/s** |
| **Detail 2** (`4×4`) | `256` sections (`65,536` chunks) | `1,706.5 ms` | **38,405 chunks/s** |

#### Parity-Mode GPU Chunk-Step Acceleration (`36`-chunk `6×6` DH batch)
| Vanilla Stage Offloaded to GPU | Batch Time | Raw GPU Throughput | Notes |
| :--- | :--- | ---: | :--- |
| **GPU `StepBiomes`** (full 3D quart grid) | `3.62 ms` | **~9,945 chunks/s** | vs. `8.53 ms` CPU for just 6 sparse chunks |
| **GPU `StepTerrain`** (`STEP_Y=2`, exact `MaterialRule` + `isSteep`) | `1.68 ms` | **21,401 chunks/s** | Feeds straight into vanilla CPU `StepFeatures` |
| **Underground Feature Filter** (LOD-only) | — | Skips **69.1%** of placed features | Skips `1,843 / 2,667` buried ores/dungeons/geodes/dripstone across 57 biomes; keeps all `824` surface features |

> **First-Time Shader Compilation:** Compiling the live Overworld worldgen AST to SPIR-V takes ~0.1 s (~441 KB SPIR-V) plus a one-time GPU driver pipeline compile (~5–10 s Overworld, <1 s Nether/End), with live progress shown on the world loading screen. Subsequent loads hit the SHA-256 SPIR-V and Vulkan pipeline caches in `config/dh-parallelism-cache/` and initialize in milliseconds.

---

## Vanilla Parity Breakdown (vs. Vanilla & Base Distant Horizons)

All quantitative parity checks below are automated in `VulkanLodGeneratorTest` against Mojang's live CPU `RandomState`, `NoiseRouter`, and `NoiseBiomeResolver` (MC 26.4 Overworld, seed `123456789012345`):

### Quantitative Parity Metrics

| Worldgen Component | Base DH (`FEATURES`) | DH Parallelism (Parity Mode) | DH Parallelism (Fast GPU Mode) | Measured Result (`VulkanLodGeneratorTest`) |
| :--- | :--- | :--- | :--- | :--- |
| **3D Biome Classification** (`Climate.RTree` / End) | 100% | **100.00%** | **100.00%** *(quart-snapped `4×4×4`)* | **`2,304 / 2,304` exact (`100.00%`)** |
| **Terrain Shape — Near Spawn** `(0, 0)` | 100% | ~100% | **~99.9%** *(exact `4×8×4` trilinear cell grid)* | **`0.06` blocks** mean error, `max 1` block (`64/64` within 4) |
| **Terrain Shape — Far Coords** `(100k, -250k)` | 100% | ~100% | **~99.9%** *(double-precision mod-256 phase wrap)* | **`0.13` blocks** mean error (`63/64` within 4) |
| **Terrain Shape — Far Horizon LODs** (Detail 8 & 12) | Downsampled / coarse | Downsampled / coarse | **~99%** *(direct GPU evaluation)* | **`1.08` blocks** mean error (Detail 8), **`1.39` blocks** (Detail 12) |
| **Surface Materials (`MaterialRule`)** | 100% | 100% | **~99%** *(compiled live from world's `MaterialRule` tree)* | Grass, sand, snow, terracotta bands, deepslate, bedrock, Nether/End |
| **Snow & Frozen Ocean Rules** | 100% | 100% | **~99%** *(exact `Biome` temperature noise + `FROZEN` modifier)* | `0` dry-biome snow leaks; open water + ice patches match vanilla |
| **Lighting (Sky & Canopy Shade)** | 100% (`DhLightingEngine`) | 100% (`DhLightingEngine`) | **~95%** *(GPU sky light + canopy/underwater attenuation)* | `0` unlit exposed columns; soft shadow under canopies |
| **Trees & Vegetation** | 100% vanilla placement | 100% vanilla placement | **Procedural GPU 3D** *(biome-matched incl. 2×2 Dark/Pale Oak, Giant Spruce/Jungle)* | Matches biome density, height, & canopy silhouette — not exact coordinates |
| **Icebergs & Ice Spikes** | 100% vanilla placement | 100% vanilla placement | **Procedural GPU 3D** *(independently toggleable in Mod Menu)* | Matches Frozen Ocean crags & Ice Spikes feel — not exact coordinates |
| **Structures (Villages, Monuments, Outposts)** | Skipped *(unless `INTERNAL_SERVER`)* | Skipped *(same as base DH `FEATURES`)* | Skipped | Appear automatically once real chunks load |
| **Cave Carvers & Underground Ores** | Carvers yes, buried ores yes | Underground buried features skipped in LODs | Surface/noise caves yes; `WorldCarver` tunnels skipped | Not visible from the surface at LOD distances |

### What You'll Notice in Practice
- **Mountains, valleys, rivers, coastlines, and biome borders** match vanilla terrain closely even at hundreds of thousands of blocks from spawn (mean error `< 0.15` blocks, `100%` exact quart biomes).
- **In Fast GPU Mode (~90–95% overall visual parity):** Individual tree trunks/canopies, Frozen Ocean icebergs, and Ice Spikes are generated deterministically on the GPU to match each biome's density and silhouette (including true 2×2 Dark Oak, Pale Oak, Old-Growth Spruce/Pine, and Giant Jungle trees), so their exact block positions shift when real chunks load. Villages, structures, surface lava/water ponds, and tiny flowers/grass are absent until visited.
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

The built mod JAR is placed in `build/libs/dh-parallelism-2.1.0.jar`.

---

## In-Game Config Menu, HUD & Multiplayer Seed Mode

- **Mod Menu Integration**: Open **Mods → DH Parallelism → Configure** to switch live between **Fast GPU Mode** and **Full Parity Mode**, toggle **3D Trees**, **Icebergs & Spikes**, **Snow & Ice**, **Force Detail 0 Everywhere**, **Progress Display** (`Actionbar` / `Chat` / `Log` / `Off`, independent of DH's own progress setting), **Multiplayer Seed Mode**, lookahead buffer, and Vulkan performance settings without editing JSON files.
- **Decoupled Progress HUD & Loading Screen Status**: Displays clean generation progress (`[GPU: RTX 5070 Ti] ...`) without fighting Distant Horizons' own progress overlay, and updates the world loading screen (`DH Parallelism: Compiling Vulkan GPU shader (<Dimension>)...`) during first-time shader compilation.
- **Multiplayer Seed Mode (No Server DH Required)**: When joining a server without Distant Horizons installed, DH Parallelism prompts once in chat to enter the world seed via `/dhparallelism seed <seed>` (alias `/dhp seed`), verifies the seed against currently rendered client chunks (biomes & surface heights), and generates missing LODs on your GPU — plus an optional lookahead buffer beyond your DH render distance (automatically paused with a warning if DH RD exceeds `512`).

### Commands
- `/dhparallelism status` — Show active Vulkan GPU, mode, enabled state, active dimensions, and config
- `/dhparallelism mode fast|parity` — Switch live between Fast GPU mode and Full Parity mode
- `/dhparallelism seed <seed> [force]` *(client-side, alias `/dhp seed`)* — Verify and save a multiplayer server's world seed for client-side GPU LOD generation (`seed status` / `seed clear` to manage)
- `/dhparallelism stats` — Show rolling & peak chunks/s throughput, GPU latency, and CPU unpack time
- `/dhparallelism toggle` — Enable/disable GPU LOD generation at runtime
- `/dhparallelism benchmark [detailLevel]` — Run a live GPU throughput benchmark (detail levels `0..4`)
- `/dhparallelism reset` — Reset throughput counters

---

## Configuration (`config/dh-parallelism.json`)

```json
{
  "configVersion": 5,
  "enabled": true,
  "preferredGpuIndex": -1,
  "maxDetailLevel": 12,
  "forceDetail0Everywhere": false,
  "enableMultiplayerSeedGen": true,
  "lookaheadBufferChunks": 64,
  "highRenderDistanceWarningThreshold": 512,
  "verticalSampleStep": 4,
  "computeSlots": 8,
  "maxRunsPerColumn": 16,
  "enableMaterialRules": true,
  "parityMode": false,
  "gpuAccelerateChunkSteps": true,
  "skipInvisibleUndergroundFeatures": true,
  "enableSeaLevelFluid": true,
  "enableProceduralTrees": true,
  "enableProceduralIceFeatures": true,
  "enableSnowAndIce": true,
  "progressDisplayMode": "ACTIONBAR",
  "runDhApiValidation": false,
  "dumpGeneratedShaders": false
}
```
