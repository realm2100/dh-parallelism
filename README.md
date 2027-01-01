# DH Parallelism

A Minecraft **Fabric 26.4** mod that offloads **Distant Horizons 3.5.0** LOD world generation to the GPU via **Vulkan Compute Shaders** and **Stateless / Zero-SQLite Virtual LOD Streaming**.

Instead of grinding CPU cores for hours and filling gigabytes of SQLite files for unvisited terrain, DH Parallelism compiles your world's live noise router, biome tree, material rules, deterministic features, surface ravines, and landmark structures into GLSL 450 compute shaders and streams LOD sections straight from an LZ4-compressed in-memory GPU cache—accelerating generation from ~100–300 chunks/s on CPU to **105,000–138,000+ chunks/s** at full `1×1` block resolution (and up to **16M–19M chunks/s** equivalent at coarser LOD detail levels), while compositing real visited (`LIGHT`) chunks seamlessly on top.

---

## Key Features

- **Stateless / Zero-SQLite Virtual LOD Streaming**: Serves GPU-generated LOD sections on demand from a memory-bounded, LZ4-compressed immutable SoA cache (`~34 KB` per `64×64` section, `~5.2×` ratio, default `256 MB`, configurable `64–2048 MB`) with single-flight deduplication and active neighborhood pinning during meshing. Unvisited LOD terrain never bloats DH's SQLite database; real visited (`LIGHT`) chunks are tracked via a sparse `SqliteOverlayIndex` and composited over virtual sections seamlessly.
- **Seed-Accurate GPU Landmarks & Structures (All 3 Dimensions)**: Compiles live structure templates and procedural bakes into compact 4-level mipmapped VRAM voxel atlases (`~1.79 MB` total across all 3 dimensions) with zero extra workgroup shared memory:
  - **Overworld** (`354` templates, `~695 KB` VRAM): Villages, Ocean Monuments, Woodland Mansions, Desert Pyramids, Jungle Temples, Pillager Outposts.
  - **The Nether** (`174` templates, `~1,042 KB` VRAM): Exact Nether Fortresses & Bastion Remnants.
  - **The End** (`20` templates, `~50 KB` VRAM): Exact End Cities & floating End Ships (`100.00%` Detail-0 voxel parity) + bit-exact `Xoroshiro128++` Chorus Fruit at Detail 0 and slender root-aligned Chorus forests across Detail 1 (`2×2`) & Detail 2 (`4×4`).
- **Deterministic Vanilla-Matched Features, Lakes & Ravines**:
  - Bit-exact 64-bit GPU `Xoroshiro128++` / `LegacyRandomSource` compilation of live Minecraft 26.4 `PlacedFeature`s: biome trees (Oak, Fancy Oak, Birch, Spruce, Pine, Mega Spruce/Jungle, Acacia, Dark/Pale Oak, Cherry, Mangrove, Swamp Oak with vines, Giant Mushrooms, Nether Fungi), Frozen Ocean `SurfaceExtensions` + `IcebergFeature` icebergs, Ice Spikes, seabed/river disks, surface foliage, seagrass & kelp.
  - Deterministic surface lava lakes (with 8-point lower-basin rim validation rejecting hillside false positives) and Basalt Deltas lava/magma puddles.
  - Thread-safe `CanyonWorldCarver` surface-breaking ravines on Detail 0–2 with bare-rock walls and ocean-floor integrity.
- **Frame-Time Governor & Low-Priority Async Vulkan Compute**:
  - Requests `VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR` on an independent headless Vulkan 1.1+ compute context (compatible with both Vulkan and OpenGL Minecraft backends).
  - Automatic AIMD **Frame-Time Governor** auto-calibrates your baseline frame time (including VSync/FPS-capped displays), backs off smoothly during render spikes, and boosts while paused/idle—paired with `SMOOTH` / `BALANCED` / `FAST` / `UNLIMITED` presets.
- **Zoom-Safe Lazy Detail-0 Gating**: Keeps distant LODs at fast Detail 1+ until within `lazyDetail0RadiusChunks` (default `16` ch) or inspected inside a spyglass / zoom cone, without letting empty ungenerated children hide already-rendered coarse LODs.
- **Multiplayer Seed Mode (No Server DH Required)**: Join any server without Distant Horizons installed, run `/dhp seed <seed>` to verify against loaded client chunks (biomes & terrain heights), and stream GPU LODs client-side.
- **In-Game Config UI, HUD Card & Localization**: Native Minecraft 26.4 configuration screen accessible directly from **Options** (next to Distant Horizons' button), **Distant Horizons' config screen**, `/dhp config`, or Mod Menu (no Mod Menu required), plus an auto-fading top-right compile/streaming progress HUD card and full English (`en_us`) & Korean (`ko_kr`) localization.

---

## Performance Benchmarks

Benchmarked on **Minecraft 26.4 Overworld** (full shader with Overworld Landmarks, Villages, Surface Lakes, Ravines & Deterministic Features enabled) on an **NVIDIA GeForce RTX 5070 Ti** (Vulkan 1.4, low-priority async compute queue) and **AMD Ryzen 7 9800X3D** (`SectionPerformanceProfilerTest` clock-stabilized steady-state & `VulkanLodGeneratorTest`, unthrottled GPU + readback):

> **In-Game Pacing Note:** Benchmarks below measure unthrottled (`UNLIMITED`) GPU throughput. In normal gameplay, DH Parallelism defaults to **`BALANCED`** (`35%` Vulkan compute duty cycle + automatic Frame-Time Governor, leaving headroom for Minecraft + DH rendering) so GPU LOD streaming never stutters frame pacing.

### Batched GPU Dispatch (`16 sections/dispatch`, `64×64` columns/section, Overworld)

| DH Detail Level | Block Grid | Chunks Generated | GPU Time (256 sec) | Throughput | Speedup vs. ~200 ch/s CPU DH |
| :--- | :--- | ---: | :--- | ---: | ---: |
| **Detail 0** *(Fine)* | `1×1` blocks/col | `4,096` | `30.4 ms` (`29.7–38.8 ms`) | **134,800 chunks/s** *(up to ~138k)* | **~674×** |
| **Detail 1** *(Fine)* | `2×2` blocks/col | `16,384` | `51.1 ms` (`51.1–60.8 ms`) | **320,800 chunks/s** | **~1,604×** |
| **Detail 2** *(Fine)* | `4×4` blocks/col | `65,536` | `69.1 ms` (`69.0–77.6 ms`) | **949,100 chunks/s** | **~4,746×** |
| **Detail 3** *(Coarse)* | `8×8` blocks/col | `262,144` | `42.9 ms` (`42.4–50.0 ms`) | **6,118,000 chunks/s** | **~30,590×** |
| **Detail 4** *(Coarse)* | `16×16` blocks/col | `1,048,576` | `59.9 ms` (`54.7–65.8 ms`) | **17,517,000 chunks/s** *(up to ~19.2M)* | **~87,585×** |

### Multi-Threaded Single-Section Pipeline (`8 threads`, `8 compute slots`, GPU + host readback)

| DH Detail Level | Sections / Chunks | Wall Time | Throughput |
| :--- | :--- | ---: | ---: |
| **Detail 0** (`1×1`) | `256` sections (`4,096` chunks) | `137.0 ms` | **29,889 chunks/s** |
| **Detail 2** (`4×4`) | `256` sections (`65,536` chunks) | `318.2 ms` | **205,960 chunks/s** |

### Nether, End, Neighbor Unpack & Landmark Atlas Overhead

| Subsystem / Dimension | Landmark Atlas / Metric | Measured Performance (v4.2.0) | Notes |
| :--- | :--- | :--- | :--- |
| **Overworld Landmarks** | `354` templates, `694.8 KB` VRAM | Empty-terrain overhead: **`1.009×`** (`22.45 ms` vs `22.25 ms`) | Parallel Fine+Coarse `-O` cold compile: `~6.5 s` (cached on disk in ms) |
| **The Nether** | `174` templates, `1,041.9 KB` VRAM | D0: **`16.7 ms`** (256 sec) | Fortresses + Bastion Remnants |
| **The End** | `20` templates, `49.7 KB` VRAM | D0: **`75.7 ms`** (256 sec); Tower **`2.30 ms`**, Ship **`1.18 ms`** | End Cities + Ships + Bit-exact Chorus Fruit |
| **Virtual LOD Edge Unpack** | 4 cardinal borders (`N+S+E+W`) | **`53.6 µs`** total (`10.4–18.3 µs` / edge) | Compact LZ4 4-edge ring (**6.4×** faster neighbor feed) |

Subsequent world loads hit the SHA-256 atomic on-disk SPIR-V and Vulkan pipeline cache in `config/dh-parallelism-cache/` and initialize in milliseconds.

---

## Vanilla Parity Metrics

Verified automatically across **61 hardware Vulkan & unit tests** (`VanillaParityScorecardTest`, `VulkanLodGeneratorTest`, `LandmarkStructureTest`, `SurfaceLakesAndCarversTest`, `VirtualLodCacheTest`, `VisualParityAndShutdownTest`, `FrameTimeGovernorTest`, `DhRenderDistanceControllerTest`, `UpdateCheckerTest`) against Mojang's live MC 26.4 `NoiseChunk`, `ChunkTerrainBuilder`, `Biome`, `CanyonWorldCarver`, and `StructureSet` generators:

| Worldgen Component | Measured Parity |
| :--- | :--- |
| **3D Biome Classification** (Overworld / Nether / End) | **`100.00%` exact** quart-snapped `4×4×4` biomes across all 3 dimensions (`0 → 10M` blocks & 4 seeds) |
| **Overworld Multi-Biome Terrain** (8 biomes, `2,048` cols) | **`0.06` blocks** mean abs error (**97.1% exact**, `98.8% ≤ 1`, `99.8% ≤ 4`, `P95 = 0`) |
| **Overworld Surface Materials & Water** | **`98.3%` exact top block** (`98.4%` material), **`99.8%` water mask** |
| **Extreme Coordinate Drift** (`0 → 10,000,000` blocks) | **`0.42` blocks** mean error at `10M` blocks (`0.00` at `100k`, `0.02` at `1M`, `100.0%` biomes) |
| **Nether 3D Voxels, Cavities & Lava Sea** (All 5 biomes) | **`99.82%` 3D voxel agreement**, **`99.7%` cavity IoU**, **`100.0%` lava sea**, `96.5%` exposed floor material |
| **The End 3D Islands** (All 5 biomes) | **`99.77%` 3D voxel agreement**, **`97.57%` island IoU**, **`0.08` blocks** mean height error |
| **Snow, Sea Ice & Frozen Ocean Icebergs** | **`100.0%` snow (F1=100%, 0 dry leaks)**, **`100.0%` sea ice**, **`100.0%` `SurfaceExtensions` iceberg recall (`0.00` blk err)** |
| **Surface Ravine Carver** (vs. `CanyonWorldCarver`) | **`90.1%` carved surface IoU** (`99%` precision / `91%` recall) |
| **Landmarks & Structures** (All 9 families, 3 dims) | **`100.00%` (`441/441`)** region chunk parity; **`100.00%`** End City (`26,239/26,239` D0 voxels) & Nether Fortress piece layouts |
| **End Chorus Fruit** | **`25 / 25` (`100.00%`)** bit-exact D0 voxels + slender root-aligned D1 (`2×2`) & D2 (`4×4`) stalks |
| **Cross-Detail LOD Consistency** (`D1–D4` vs. `D0`) | **`0.55–0.93` blocks** mean height error, `98.8–100.0%` biome, `100.0%` water |
| **Virtual LOD LZ4 Round-Trip** | **`100%` bit-exact** RLE & 4-edge ring decompression (`~5.7×` compression, `~26.2 KB` / section) |

---

## Architecture Overview

1. **Live Worldgen AST -> GLSL 450 JIT Compiler** (`WorldShaderAssembler`, `DensityGlslCompiler`, `MaterialRuleGlslCompiler`, `BiomeTreeCompiler`, `NoiseLayerTable`): Inspects the live `NoiseBasedChunkGenerator` (`NoiseRouter`, `NormalNoise` / `BlendedNoise` / `SimplexNoise` permutation tables, `CubicSpline`s, 6D `Climate.RTree` / `TheEndBiomeSource`, and `MaterialRule` tree) and compiles a dimension-specific GLSL 450 compute shader.
2. **Shared-Memory Cell Grid & Double-Precision Phase Wrap**: Replicates Mojang's `4×8×4` (Overworld/Nether) and `8×4×8` (End) `UpscaleFunction` trilinear cell grid in workgroup shared memory with mod-256 double-precision octave phase wrapping per dispatch so far coordinates (`100k+`) remain drift-free.
3. **Landmark Atlas & Deterministic Feature Pipeline** (`LandmarkStructureCompiler`, `DeterministicFeatureCompiler`, `RavineCarverPlanner`): Packs structure templates into 4-level mipmapped VRAM atlases and evaluates `Xoroshiro128++` features, surface lakes, and ravines in workgroup-cooperative shared memory.
4. **Standalone Headless Vulkan Compute Engine** (`VulkanComputeContext`, `VulkanComputePipeline`, `GlslToSpirvCompiler`): Uses Minecraft 26.4's bundled `lwjgl-vulkan` and `lwjgl-shaderc` on a dedicated low-priority compute queue with an 8-slot persistently mapped ring buffer and atomic SPIR-V disk cache.
5. **Stateless Virtual LOD Layer** (`VirtualLodService`, `VirtualLodCache`, `SqliteOverlayIndex`): Intercepts DH's `FullDataSourceProviderV2` reads to serve LZ4-cached virtual sections composited with real `LIGHT` SQLite overlays, without writing generated LODs to disk.

---

## Requirements

- **Minecraft**: `26.4` (compatible with `26.4.x`)
- **Java**: `25+`
- **Fabric Loader**: `>=0.20.1`
- **Fabric API**: `0.169.3+26.4`
- **Distant Horizons**: `3.5.0` (`>=3.4.0 <3.7.0`)
- **GPU**: Any Vulkan 1.1+ capable GPU (gracefully falls back to DH's default CPU generator if unavailable or for non-noise dimensions)
- **Mod Menu** *(optional)*: Adds a Configure button in the Mods list (you can always open the screen directly via `/dhp config`)

---

## Commands

All client commands are available under both `/dhp` and `/dhparallelism`:

| Command | Scope | Description |
| :--- | :--- | :--- |
| `/dhp config` | Client | Open the in-game DH Parallelism configuration screen (no Mod Menu required) |
| `/dhp status` *(or `/dhp`)* | Client & Server | Show GPU status, active dimensions, Virtual LOD cache stats, rolling chunks/s, GPU latency, and Frame-Time Governor state |
| `/dhp toggle` | Client & Server | Enable or disable GPU LOD generation live |
| `/dhp clearcache` | Client & Server | Clear the in-memory Virtual LOD section cache (keeps real visited `LIGHT` chunks in SQLite) |
| `/dhp clearlods [dimension\|all]` | Client | Wipe DH's SQLite LOD database for the current dimension, a named dimension, or `all`, and immediately regenerate fresh LODs |
| `/dhp seed <seed> [force]` | Client | Verify and save a multiplayer server's world seed to enable client-side GPU LOD streaming |
| `/dhp seed status` / `/dhp seed clear` | Client | Check or remove the saved multiplayer seed for the current server |

---

## Configuration (`config/dh-parallelism.json`)

Configure everything in-game via **Mods → DH Parallelism → Configure** or `/dhp config`, or edit `config/dh-parallelism.json` directly (`configVersion = 14`, older configs migrate automatically):

```json
{
  "configVersion": 14,
  "enabled": true,
  "preferredGpuIndex": -1,
  "gpuThrottleMode": "BALANCED",
  "virtualLodCacheMemoryMb": 256,
  "lazyDetail0RadiusChunks": 16,
  "showProgressHud": true,
  "enableMultiplayerSeedGen": true,
  "enableProceduralTrees": true,
  "enableProceduralIceFeatures": true,
  "enableSnowAndIce": true,
  "enableSurfaceFoliage": true,
  "enableSurfaceLakes": true,
  "enableSurfaceRavines": true,
  "enableOverworldStructures": true,
  "enableVillageStructures": true,
  "enableNetherStructures": true,
  "enableEndStructures": true
}
```

- **`gpuThrottleMode`**: `"SMOOTH"` (`20%` Vulkan duty, max 2 tiles), `"BALANCED"` (`35%` Vulkan duty, max 4 tiles, default), `"FAST"` (`65%` Vulkan duty, max 8 tiles), or `"UNLIMITED"` (`100%`, max 16 tiles, bypasses Frame-Time Governor).
- **`lazyDetail0RadiusChunks`**: `> 0` generates Detail-0 LODs within that chunk radius or when zoomed in (`16` default); `0` = zoom / near-real-chunks only; `-1` = DH default.
- **`preferredGpuIndex`**: `-1` auto-selects the best discrete Vulkan GPU, or set an explicit physical device index (JSON-only).

---

## Building & Testing

```bash
./gradlew build
```

Run the full 61-test unit + Vulkan hardware suite (or `./gradlew test -Pbenchmark` for the 8-suite per-section performance profiler, or `--tests com.dhparallelism.VanillaParityScorecardTest` for the standalone parity scorecard):

```bash
./gradlew test
```

The built mod JAR is placed in `build/libs/dh-parallelism-4.2.0.jar`.
