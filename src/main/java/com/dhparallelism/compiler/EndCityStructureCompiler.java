package com.dhparallelism.compiler;

import com.dhparallelism.DhParallelismMod;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Holder;
import net.minecraft.core.QuartPos;
import net.minecraft.core.Vec3i;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.NbtAccounter;
import net.minecraft.nbt.NbtIo;
import net.minecraft.nbt.NbtUtils;
import net.minecraft.resources.Identifier;
import net.minecraft.tags.BiomeTags;
import net.minecraft.util.RandomSource;
import net.minecraft.util.datafix.DataFixTypes;
import net.minecraft.util.datafix.DataFixers;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.LevelHeightAccessor;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeSource;
import net.minecraft.world.level.biome.Biomes;
import net.minecraft.world.level.biome.NoiseBiomeResolver;
import net.minecraft.world.level.biome.TheEndBiomeSource;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.Mirror;
import net.minecraft.world.level.block.Rotation;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.level.levelgen.LegacyRandomSource;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.WorldgenRandom;
import net.minecraft.world.level.levelgen.structure.BoundingBox;
import net.minecraft.world.level.levelgen.structure.placement.RandomSpreadStructurePlacement;
import net.minecraft.world.level.levelgen.structure.placement.RandomSpreadType;
import net.minecraft.world.level.levelgen.structure.templatesystem.StructurePlaceSettings;
import net.minecraft.world.level.levelgen.structure.templatesystem.StructureTemplate;
import net.minecraft.world.level.levelgen.structure.templatesystem.StructureTemplateManager;

import java.io.InputStream;
import java.lang.reflect.Field;
import java.nio.IntBuffer;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.ToIntFunction;

/**
 * Compiles Minecraft 26.4 End Cities (all 20 vanilla/datapack {@code end_city/*.nbt} templates,
 * including floating End Ships) into:
 * <ol>
 *   <li>A compact static 3D-mipmapped voxel atlas SSBO ({@code binding = 5}, ~70 KB VRAM) for
 *       exact Detail-0 rasterization and hole-free coarse LOD rendering (Detail 1–4).</li>
 *   <li>A 100% thread-safe, region-cached exact port of {@code EndCityStructure} +
 *       {@code EndCityPieces} that never touches Mojang's non-thread-safe static
 *       {@code TOWER_BRIDGE_GENERATOR.shipCreated} field and works identically in singleplayer,
 *       dedicated servers, multiplayer seed mode, and headless tests.</li>
 * </ol>
 */
public final class EndCityStructureCompiler {
    /** Sentinel voxel value meaning "do not overwrite existing world/piece block" (e.g. structure_block). */
    public static final int VOXEL_KEEP = 0xFFFF;
    /** Number of mip levels per template (0=1x1x1, 1=2x2x2, 2=4x4x4, 3=8x8x8). */
    public static final int MIP_LEVELS = 4;
    /** Maximum active piece instances uploaded per batched Vulkan dispatch (4096 * 8 ints = 128 KB). */
    public static final int MAX_DISPATCH_PIECES = LandmarkStructureCompiler.MAX_DISPATCH_PIECES;
    public static final int INTS_PER_PIECE = LandmarkStructureCompiler.INTS_PER_PIECE;
    public static final int MAX_DISPATCH_PIECE_INTS = MAX_DISPATCH_PIECES * INTS_PER_PIECE;
    /** Maximum blockStep at which End Cities are rasterized (Detail 0..4 => blockStep 1..16). */
    public static final int MAX_END_CITY_BLOCK_STEP = 16;

    // Exact vanilla BuiltinStructureSets.END_CITIES parameters
    private static final int SPACING_CHUNKS = 20;
    private static final int SEPARATION_CHUNKS = 11;
    private static final int SALT = 10387313;
    private static final int CITY_MAX_REACH_BLOCKS = 176;
    private static final int MAX_REGION_CACHE_ENTRIES = 8192;

    static final String[] TEMPLATE_NAMES = {
            "base_floor",           // 0
            "base_roof",            // 1
            "second_floor_1",       // 2
            "second_floor_2",       // 3
            "second_roof",          // 4
            "third_floor_1",        // 5
            "third_floor_2",        // 6
            "third_roof",           // 7
            "tower_base",           // 8
            "tower_floor",          // 9
            "tower_piece",          // 10
            "tower_top",            // 11
            "fat_tower_base",       // 12
            "fat_tower_middle",     // 13
            "fat_tower_top",        // 14
            "bridge_end",           // 15
            "bridge_piece",         // 16
            "bridge_steep_stairs",  // 17
            "bridge_gentle_stairs", // 18
            "ship"                  // 19
    };
    public static final int TEMPLATE_COUNT = TEMPLATE_NAMES.length;

    private static final int T_BASE_FLOOR = 0;
    private static final int T_BASE_ROOF = 1;
    private static final int T_SECOND_FLOOR_1 = 2;
    private static final int T_SECOND_FLOOR_2 = 3;
    private static final int T_SECOND_ROOF = 4;
    private static final int T_THIRD_FLOOR_1 = 5;
    private static final int T_THIRD_FLOOR_2 = 6;
    private static final int T_THIRD_ROOF = 7;
    private static final int T_TOWER_BASE = 8;
    private static final int T_TOWER_PIECE = 10;
    private static final int T_TOWER_TOP = 11;
    private static final int T_FAT_TOWER_BASE = 12;
    private static final int T_FAT_TOWER_MIDDLE = 13;
    private static final int T_FAT_TOWER_TOP = 14;
    private static final int T_BRIDGE_END = 15;
    private static final int T_BRIDGE_PIECE = 16;
    private static final int T_BRIDGE_STEEP_STAIRS = 17;
    private static final int T_BRIDGE_GENTLE_STAIRS = 18;
    private static final int T_SHIP = 19;

    private record BridgeMount(Rotation rotation, BlockPos offset) {}

    private static final BridgeMount[] TOWER_BRIDGES = {
            new BridgeMount(Rotation.NONE, new BlockPos(1, -1, 0)),
            new BridgeMount(Rotation.CLOCKWISE_90, new BlockPos(6, -1, 1)),
            new BridgeMount(Rotation.COUNTERCLOCKWISE_90, new BlockPos(0, -1, 5)),
            new BridgeMount(Rotation.CLOCKWISE_180, new BlockPos(5, -1, 6))
    };

    private static final BridgeMount[] FAT_TOWER_BRIDGES = {
            new BridgeMount(Rotation.NONE, new BlockPos(4, -1, 0)),
            new BridgeMount(Rotation.CLOCKWISE_90, new BlockPos(12, -1, 4)),
            new BridgeMount(Rotation.COUNTERCLOCKWISE_90, new BlockPos(0, -1, 8)),
            new BridgeMount(Rotation.CLOCKWISE_180, new BlockPos(8, -1, 12))
    };

    private static final Field FIELD_TEMPLATE_PALETTES = findPalettesField();

    /** A single placed End City piece instance in world coordinates. */
    public record PlacedPiece(
            int templateId,
            BlockPos origin,
            Rotation rotation,
            boolean overwrite,
            BoundingBox boundingBox
    ) {}

    /**
     * Compiled static voxel atlas + live thread-safe End City layout solver for one End dimension.
     */
    public static final class CompiledEndCities {
        private final int[] atlasData;
        private final StructureTemplate[] templates;
        private final long worldSeed;
        private final NoiseBiomeResolver biomeResolver;
        private final RandomState randomState;
        private final NoiseBasedChunkGenerator heightGenerator;
        private final LevelHeightAccessor heightAccessor;
        private final RandomSpreadStructurePlacement placement;
        private final ConcurrentHashMap<Long, List<PlacedPiece>> regionCache = new ConcurrentHashMap<>();

        CompiledEndCities(
                int[] atlasData,
                StructureTemplate[] templates,
                long worldSeed,
                BiomeSource biomeSource,
                RandomState randomState,
                NoiseGeneratorSettings settings
        ) {
            this.atlasData = atlasData;
            this.templates = templates;
            this.worldSeed = worldSeed;
            this.biomeResolver = biomeSource.createUncachedResolver(randomState);
            this.randomState = randomState;
            this.heightGenerator = new NoiseBasedChunkGenerator(biomeSource, Holder.direct(settings));
            NoiseSettings ns = settings.noiseSettings();
            this.heightAccessor = LevelHeightAccessor.create(ns.minY(), ns.height());
            this.placement = new RandomSpreadStructurePlacement(
                    SPACING_CHUNKS, SEPARATION_CHUNKS, RandomSpreadType.TRIANGULAR, SALT);
        }

        public int[] atlasData() {
            return atlasData;
        }

        public int maxDispatchPieceInts() {
            return MAX_DISPATCH_PIECE_INTS;
        }

        public StructureTemplate getTemplate(int templateId) {
            return templates[templateId];
        }

        /**
         * Returns the exact list of End City pieces (if any) generated in the 20x20-chunk region
         * {@code (regionX, regionZ)}. Thread-safe and cached.
         */
        public List<PlacedPiece> getCityForRegion(int regionX, int regionZ) {
            long key = (((long) regionX) << 32) | (regionZ & 0xFFFFFFFFL);
            List<PlacedPiece> cached = regionCache.get(key);
            if (cached != null) {
                return cached;
            }
            if (regionCache.size() >= MAX_REGION_CACHE_ENTRIES) {
                int toEvict = MAX_REGION_CACHE_ENTRIES >>> 2;
                int evicted = 0;
                for (Long k : regionCache.keySet()) {
                    if (evicted++ >= toEvict) break;
                    regionCache.remove(k);
                }
            }
            return regionCache.computeIfAbsent(key, k -> computeCityForRegion(regionX, regionZ));
        }

        /**
         * Returns the potential structure chunk for region {@code (regionX, regionZ)}.
         */
        public ChunkPos getPotentialChunkForRegion(int regionX, int regionZ) {
            return placement.getPotentialStructureChunk(
                    worldSeed, regionX * SPACING_CHUNKS, regionZ * SPACING_CHUNKS);
        }

        private List<PlacedPiece> computeCityForRegion(int regionX, int regionZ) {
            ChunkPos chunkPos = placement.getPotentialStructureChunk(
                    worldSeed, regionX * SPACING_CHUNKS, regionZ * SPACING_CHUNKS);
            int cx = chunkPos.x();
            int cz = chunkPos.z();
            int startX = chunkPos.getBlockX(7);
            int startZ = chunkPos.getBlockZ(7);

            // 1. Biome check (exact EndCityStructure + Structure.isValidBiome)
            Holder<Biome> biome = biomeResolver.getNoiseBiome(
                    QuartPos.fromBlock(startX), 15, QuartPos.fromBlock(startZ));
            if (!isEndCityBiome(biome)) {
                return List.of();
            }

            // 2. Exact LegacyRandomSource(setLargeFeatureSeed) + Rotation.getRandom
            WorldgenRandom random = new WorldgenRandom(new LegacyRandomSource(0L));
            random.setLargeFeatureSeed(worldSeed, cx, cz);
            Rotation rotation = Rotation.getRandom(random);

            // 3. Exact getLowestYIn5by5Box using NoiseBasedChunkGenerator.getFirstOccupiedHeight
            int dx = 5;
            int dz = 5;
            if (rotation == Rotation.CLOCKWISE_90) {
                dx = -5;
            } else if (rotation == Rotation.CLOCKWISE_180) {
                dx = -5;
                dz = -5;
            } else if (rotation == Rotation.COUNTERCLOCKWISE_90) {
                dz = -5;
            }
            int h0 = heightGenerator.getFirstOccupiedHeight(startX, startZ, Heightmap.Types.WORLD_SURFACE_WG, heightAccessor, randomState);
            int h1 = heightGenerator.getFirstOccupiedHeight(startX, startZ + dz, Heightmap.Types.WORLD_SURFACE_WG, heightAccessor, randomState);
            int h2 = heightGenerator.getFirstOccupiedHeight(startX + dx, startZ, Heightmap.Types.WORLD_SURFACE_WG, heightAccessor, randomState);
            int h3 = heightGenerator.getFirstOccupiedHeight(startX + dx, startZ + dz, Heightmap.Types.WORLD_SURFACE_WG, heightAccessor, randomState);
            int lowestY = Math.min(Math.min(h0, h1), Math.min(h2, h3));
            if (lowestY < 60) {
                return List.of();
            }

            // 4. Thread-safe exact EndCityPieces.startHouseTower
            BlockPos startPos = new BlockPos(startX, lowestY, startZ);
            return generatePiecesThreadSafe(templates, startPos, rotation, random);
        }

        /**
         * Populates the per-dispatch {@code structurePieces} SSBO for a batch of tiles and writes
         * {@code (pieceStart & 0xFFFF) | ((pieceCount & 0xFFFF) << 16)} into {@code outTileMetaW[t]}.
         */
        public int writeBatchPieces(
                IntBuffer pieceBuf,
                int[] tileOriginX,
                int[] tileOriginZ,
                int[] tileBlockStep,
                int gridWidth,
                int tileCount,
                boolean enabled,
                int[] outTileMetaW
        ) {
            int totalPieces = 0;
            for (int t = 0; t < tileCount; t++) {
                int step = tileBlockStep[t];
                if (!enabled || step > MAX_END_CITY_BLOCK_STEP) {
                    outTileMetaW[t] = 0;
                    continue;
                }
                int tileMinX = tileOriginX[t];
                int tileMinZ = tileOriginZ[t];
                int tileSpan = gridWidth * step;
                int tileMaxX = tileMinX + tileSpan - 1;
                int tileMaxZ = tileMinZ + tileSpan - 1;

                int minRegX = Math.floorDiv(Math.floorDiv(tileMinX - CITY_MAX_REACH_BLOCKS, 16), SPACING_CHUNKS);
                int maxRegX = Math.floorDiv(Math.floorDiv(tileMaxX + CITY_MAX_REACH_BLOCKS, 16), SPACING_CHUNKS);
                int minRegZ = Math.floorDiv(Math.floorDiv(tileMinZ - CITY_MAX_REACH_BLOCKS, 16), SPACING_CHUNKS);
                int maxRegZ = Math.floorDiv(Math.floorDiv(tileMaxZ + CITY_MAX_REACH_BLOCKS, 16), SPACING_CHUNKS);

                if (totalPieces >= MAX_DISPATCH_PIECES) {
                    outTileMetaW[t] = 0;
                    continue;
                }
                int tilesLeft = Math.max(1, tileCount - t);
                int perTileCap = Math.max(64, (MAX_DISPATCH_PIECES - totalPieces) / tilesLeft);

                int tileStart = totalPieces;
                int tileAdded = 0;
                regionLoop:
                for (int rz = minRegZ; rz <= maxRegZ; rz++) {
                    for (int rx = minRegX; rx <= maxRegX; rx++) {
                        if (totalPieces >= MAX_DISPATCH_PIECES || tileAdded >= perTileCap) {
                            break regionLoop;
                        }
                        List<PlacedPiece> cityPieces = getCityForRegion(rx, rz);
                        if (cityPieces.isEmpty()) {
                            continue;
                        }
                        for (int i = 0; i < cityPieces.size(); i++) {
                            PlacedPiece p = cityPieces.get(i);
                            BoundingBox bb = p.boundingBox();
                            if (bb.maxX() < tileMinX || bb.minX() > tileMaxX
                                    || bb.maxZ() < tileMinZ || bb.minZ() > tileMaxZ) {
                                continue;
                            }
                            if (totalPieces >= MAX_DISPATCH_PIECES || tileAdded >= perTileCap) {
                                break regionLoop;
                            }
                            int base = totalPieces * INTS_PER_PIECE;
                            int rotIdx = rotationToIndex(p.rotation());
                            int flags = (p.templateId() & 0xFFF)
                                    | ((rotIdx & 3) << 12)
                                    | (p.overwrite() ? (1 << 16) : 0);
                            pieceBuf.put(base, p.origin().getX());
                            pieceBuf.put(base + 1, p.origin().getY());
                            pieceBuf.put(base + 2, p.origin().getZ());
                            pieceBuf.put(base + 3, flags);
                            pieceBuf.put(base + 4, bb.minX());
                            pieceBuf.put(base + 5, bb.minZ());
                            pieceBuf.put(base + 6, bb.maxX());
                            pieceBuf.put(base + 7, bb.maxZ());
                            totalPieces++;
                            tileAdded++;
                        }
                    }
                }
                int tileCountPieces = totalPieces - tileStart;
                outTileMetaW[t] = (tileStart & 0xFFFF) | ((tileCountPieces & 0xFFFF) << 16);
            }
            return totalPieces;
        }
    }

    private EndCityStructureCompiler() {}

    /**
     * Compiles the static End City voxel atlas + layout solver if this dimension uses
     * {@link TheEndBiomeSource}. Returns {@code null} for non-End dimensions or on load failure.
     */
    public static CompiledEndCities compileIfEnd(
            NoiseGeneratorSettings settings,
            RandomState randomState,
            BiomeSource biomeSource,
            StructureTemplateManager templateManager,
            ToIntFunction<BlockState> blockInterner,
            boolean isLodShader
    ) {
        if (!isLodShader || !(biomeSource instanceof TheEndBiomeSource)) {
            return null;
        }

        StructureTemplate[] templates = loadTemplates(templateManager);
        if (templates == null) {
            return null;
        }

        int[] atlasData = buildVoxelAtlas(templates, blockInterner);
        DhParallelismMod.LOGGER.info(
                "Compiled GPU End City voxel atlas ({} templates, {} mips, {} KB VRAM, seed={})",
                TEMPLATE_COUNT, MIP_LEVELS, (atlasData.length * 4) / 1024, randomState.seed());
        return new CompiledEndCities(
                atlasData,
                templates,
                randomState.seed(),
                biomeSource,
                randomState,
                settings
        );
    }

    /**
     * Thread-safe, exact port of Mojang's {@code EndCityPieces.startHouseTower}.
     * Public for direct parity verification in unit tests.
     */
    public static List<PlacedPiece> generatePiecesThreadSafe(
            StructureTemplate[] templates,
            BlockPos startPos,
            Rotation rotation,
            RandomSource random
    ) {
        CityBuilder builder = new CityBuilder(templates);
        List<MutablePiece> out = new ArrayList<>(48);

        MutablePiece p = builder.createRoot(T_BASE_FLOOR, startPos, rotation, true);
        out.add(p);
        p = builder.addConnected(p, new BlockPos(-1, 0, -1), T_SECOND_FLOOR_1, rotation, false);
        out.add(p);
        p = builder.addConnected(p, new BlockPos(-1, 4, -1), T_THIRD_FLOOR_1, rotation, false);
        out.add(p);
        p = builder.addConnected(p, new BlockPos(-1, 8, -1), T_THIRD_ROOF, rotation, true);
        out.add(p);

        builder.recursiveChildren(SectionKind.TOWER, 1, p, null, out, random);

        List<PlacedPiece> result = new ArrayList<>(out.size());
        for (MutablePiece mp : out) {
            result.add(new PlacedPiece(mp.templateId, mp.origin, mp.rotation, mp.overwrite, mp.boundingBox));
        }
        return List.copyOf(result);
    }

    private enum SectionKind {
        HOUSE_TOWER,
        TOWER,
        TOWER_BRIDGE,
        FAT_TOWER
    }

    private static final class MutablePiece {
        final int templateId;
        final BlockPos origin;
        final Rotation rotation;
        final boolean overwrite;
        final BoundingBox boundingBox;
        int genDepth;

        MutablePiece(int templateId, BlockPos origin, Rotation rotation, boolean overwrite, BoundingBox boundingBox) {
            this.templateId = templateId;
            this.origin = origin;
            this.rotation = rotation;
            this.overwrite = overwrite;
            this.boundingBox = boundingBox;
            this.genDepth = 0;
        }
    }

    private static final class CityBuilder {
        private final StructureTemplate[] templates;
        private boolean shipCreated = false;

        CityBuilder(StructureTemplate[] templates) {
            this.templates = templates;
        }

        MutablePiece createRoot(int templateId, BlockPos origin, Rotation rot, boolean overwrite) {
            BoundingBox bb = templates[templateId].getBoundingBox(origin, rot, BlockPos.ZERO, Mirror.NONE);
            return new MutablePiece(templateId, origin, rot, overwrite, bb);
        }

        MutablePiece addConnected(MutablePiece parent, BlockPos offset, int templateId, Rotation rot, boolean overwrite) {
            StructurePlaceSettings parentSettings = new StructurePlaceSettings().setRotation(parent.rotation);
            StructurePlaceSettings childSettings = new StructurePlaceSettings().setRotation(rot);
            BlockPos delta = templates[parent.templateId].calculateConnectedPosition(
                    parentSettings, offset, childSettings, BlockPos.ZERO);
            BlockPos childOrigin = parent.origin.offset(delta);
            BoundingBox bb = templates[templateId].getBoundingBox(childOrigin, rot, BlockPos.ZERO, Mirror.NONE);
            return new MutablePiece(templateId, childOrigin, rot, overwrite, bb);
        }

        boolean recursiveChildren(
                SectionKind kind,
                int depth,
                MutablePiece parent,
                BlockPos offset,
                List<MutablePiece> outPieces,
                RandomSource random
        ) {
            if (depth > 8) {
                return false;
            }
            List<MutablePiece> children = new ArrayList<>();
            boolean ok = switch (kind) {
                case HOUSE_TOWER -> genHouseTower(depth, parent, offset, children, random);
                case TOWER -> genTower(depth, parent, children, random);
                case TOWER_BRIDGE -> genTowerBridge(depth, parent, children, random);
                case FAT_TOWER -> genFatTower(depth, parent, children, random);
            };
            if (!ok) {
                return false;
            }
            boolean collided = false;
            int groupTag = random.nextInt();
            for (MutablePiece child : children) {
                child.genDepth = groupTag;
                MutablePiece hit = findCollisionPiece(outPieces, child.boundingBox);
                if (hit != null && hit.genDepth != parent.genDepth) {
                    collided = true;
                    break;
                }
            }
            if (!collided) {
                outPieces.addAll(children);
                return true;
            }
            return false;
        }

        private boolean genHouseTower(
                int depth,
                MutablePiece parent,
                BlockPos offset,
                List<MutablePiece> out,
                RandomSource random
        ) {
            if (depth > 8) {
                return false;
            }
            Rotation rot = parent.rotation;
            MutablePiece p = addConnected(parent, offset, T_BASE_FLOOR, rot, true);
            out.add(p);
            int floors = random.nextInt(3);
            if (floors == 0) {
                p = addConnected(p, new BlockPos(-1, 4, -1), T_BASE_ROOF, rot, true);
                out.add(p);
            } else if (floors == 1) {
                p = addConnected(p, new BlockPos(-1, 0, -1), T_SECOND_FLOOR_2, rot, false);
                out.add(p);
                p = addConnected(p, new BlockPos(-1, 8, -1), T_SECOND_ROOF, rot, false);
                out.add(p);
                recursiveChildren(SectionKind.TOWER, depth + 1, p, null, out, random);
            } else if (floors == 2) {
                p = addConnected(p, new BlockPos(-1, 0, -1), T_SECOND_FLOOR_2, rot, false);
                out.add(p);
                p = addConnected(p, new BlockPos(-1, 4, -1), T_THIRD_FLOOR_2, rot, false);
                out.add(p);
                p = addConnected(p, new BlockPos(-1, 8, -1), T_THIRD_ROOF, rot, true);
                out.add(p);
                recursiveChildren(SectionKind.TOWER, depth + 1, p, null, out, random);
            }
            return true;
        }

        private boolean genTower(
                int depth,
                MutablePiece parent,
                List<MutablePiece> out,
                RandomSource random
        ) {
            Rotation rot = parent.rotation;
            MutablePiece p = addConnected(
                    parent,
                    new BlockPos(3 + random.nextInt(2), -3, 3 + random.nextInt(2)),
                    T_TOWER_BASE,
                    rot,
                    true
            );
            out.add(p);
            p = addConnected(p, new BlockPos(0, 7, 0), T_TOWER_PIECE, rot, true);
            out.add(p);
            MutablePiece bridgeBase = (random.nextInt(3) == 0) ? p : null;
            int floors = 1 + random.nextInt(3);
            for (int i = 0; i < floors; i++) {
                p = addConnected(p, new BlockPos(0, 4, 0), T_TOWER_PIECE, rot, true);
                out.add(p);
                if (i < floors - 1 && random.nextBoolean()) {
                    bridgeBase = p;
                }
            }
            if (bridgeBase != null) {
                for (BridgeMount mount : TOWER_BRIDGES) {
                    if (random.nextBoolean()) {
                        MutablePiece be = addConnected(
                                bridgeBase, mount.offset(), T_BRIDGE_END, rot.getRotated(mount.rotation()), true);
                        out.add(be);
                        recursiveChildren(SectionKind.TOWER_BRIDGE, depth + 1, be, null, out, random);
                    }
                }
                p = addConnected(p, new BlockPos(-1, 4, -1), T_TOWER_TOP, rot, true);
                out.add(p);
            } else if (depth == 7) {
                p = addConnected(p, new BlockPos(-1, 4, -1), T_TOWER_TOP, rot, true);
                out.add(p);
            } else {
                return recursiveChildren(SectionKind.FAT_TOWER, depth + 1, p, null, out, random);
            }
            return true;
        }

        private boolean genTowerBridge(
                int depth,
                MutablePiece parent,
                List<MutablePiece> out,
                RandomSource random
        ) {
            Rotation rot = parent.rotation;
            int len = random.nextInt(4) + 1;
            MutablePiece p = addConnected(parent, new BlockPos(0, 0, -4), T_BRIDGE_PIECE, rot, true);
            out.add(p);
            p.genDepth = -1;
            int yOff = 0;
            for (int i = 0; i < len; i++) {
                if (random.nextBoolean()) {
                    p = addConnected(p, new BlockPos(0, yOff, -4), T_BRIDGE_PIECE, rot, true);
                    out.add(p);
                    yOff = 0;
                } else {
                    if (random.nextBoolean()) {
                        p = addConnected(p, new BlockPos(0, yOff, -4), T_BRIDGE_STEEP_STAIRS, rot, true);
                    } else {
                        p = addConnected(p, new BlockPos(0, yOff, -8), T_BRIDGE_GENTLE_STAIRS, rot, true);
                    }
                    out.add(p);
                    yOff = 4;
                }
            }
            if (!shipCreated && random.nextInt(10 - depth) == 0) {
                MutablePiece ship = addConnected(
                        p,
                        new BlockPos(-8 + random.nextInt(8), yOff, -70 + random.nextInt(10)),
                        T_SHIP,
                        rot,
                        true
                );
                out.add(ship);
                shipCreated = true;
            } else if (!recursiveChildren(
                    SectionKind.HOUSE_TOWER, depth + 1, p, new BlockPos(-3, yOff + 1, -11), out, random)) {
                return false;
            }
            p = addConnected(p, new BlockPos(4, yOff, 0), T_BRIDGE_END, rot.getRotated(Rotation.CLOCKWISE_180), true);
            out.add(p);
            p.genDepth = -1;
            return true;
        }

        private boolean genFatTower(
                int depth,
                MutablePiece parent,
                List<MutablePiece> out,
                RandomSource random
        ) {
            Rotation rot = parent.rotation;
            MutablePiece p = addConnected(parent, new BlockPos(-3, 4, -3), T_FAT_TOWER_BASE, rot, true);
            out.add(p);
            p = addConnected(p, new BlockPos(0, 4, 0), T_FAT_TOWER_MIDDLE, rot, true);
            out.add(p);
            for (int i = 0; i < 2; i++) {
                if (random.nextInt(3) == 0) {
                    break;
                }
                p = addConnected(p, new BlockPos(0, 8, 0), T_FAT_TOWER_MIDDLE, rot, true);
                out.add(p);
                for (BridgeMount mount : FAT_TOWER_BRIDGES) {
                    if (random.nextBoolean()) {
                        MutablePiece be = addConnected(
                                p, mount.offset(), T_BRIDGE_END, rot.getRotated(mount.rotation()), true);
                        out.add(be);
                        recursiveChildren(SectionKind.TOWER_BRIDGE, depth + 1, be, null, out, random);
                    }
                }
            }
            p = addConnected(p, new BlockPos(-2, 8, -2), T_FAT_TOWER_TOP, rot, true);
            out.add(p);
            return true;
        }

        private static MutablePiece findCollisionPiece(List<MutablePiece> list, BoundingBox bb) {
            for (int i = 0; i < list.size(); i++) {
                MutablePiece p = list.get(i);
                if (p.boundingBox.intersects(bb)) {
                    return p;
                }
            }
            return null;
        }
    }

    /**
     * Loads all 20 End City templates from {@code templateManager} when available (inheriting any
     * datapack overrides), falling back to Minecraft's bundled {@code data/minecraft/structure/end_city/*.nbt}
     * resources for Multiplayer Seed Mode and unit tests.
     */
    public static StructureTemplate[] loadTemplates(StructureTemplateManager templateManager) {
        StructureTemplate[] result = new StructureTemplate[TEMPLATE_COUNT];
        for (int i = 0; i < TEMPLATE_COUNT; i++) {
            String name = TEMPLATE_NAMES[i];
            StructureTemplate loaded = null;
            if (templateManager != null) {
                try {
                    loaded = templateManager.get(Identifier.withDefaultNamespace("end_city/" + name)).orElse(null);
                } catch (Throwable ignored) {
                }
            }
            if (loaded == null) {
                loaded = loadTemplateFromClasspath(name);
            }
            if (loaded == null || loaded.getSize().getX() <= 0 || loaded.getSize().getY() <= 0 || loaded.getSize().getZ() <= 0) {
                DhParallelismMod.LOGGER.warn("Failed to load End City template '{}'; disabling GPU End Cities", name);
                return null;
            }
            result[i] = loaded;
        }
        return result;
    }

    private static StructureTemplate loadTemplateFromClasspath(String name) {
        String resourcePath = "data/minecraft/structure/end_city/" + name + ".nbt";
        InputStream is = openResource(StructureTemplate.class.getClassLoader(), resourcePath);
        if (is == null) {
            is = openResource(EndCityStructureCompiler.class.getClassLoader(), resourcePath);
        }
        if (is == null) {
            is = openResource(Thread.currentThread().getContextClassLoader(), resourcePath);
        }
        if (is == null) {
            DhParallelismMod.LOGGER.warn("End City template resource not found on classpath: {}", resourcePath);
            return null;
        }
        try (InputStream stream = is) {
            CompoundTag rawTag = NbtIo.readCompressed(stream, NbtAccounter.unlimitedHeap());
            int dataVersion = NbtUtils.getDataVersion(rawTag, 500);
            CompoundTag fixedTag;
            try {
                fixedTag = DataFixTypes.STRUCTURE.updateToCurrentVersion(
                        DataFixers.getDataFixer(), rawTag, dataVersion);
            } catch (Throwable ignored) {
                fixedTag = rawTag;
            }
            return StructureTemplate.load(BuiltInRegistries.BLOCK, fixedTag);
        } catch (Throwable t) {
            DhParallelismMod.LOGGER.warn("Failed to read End City resource {}: {}", resourcePath, t.getMessage());
            return null;
        }
    }

    private static InputStream openResource(ClassLoader cl, String path) {
        return cl != null ? cl.getResourceAsStream(path) : null;
    }

    /**
     * Packs all 20 templates across 4 3D mip levels (1x1x1, 2x2x2, 4x4x4, 8x8x8) into a single
     * compact {@code int[]} SSBO:
     * <ul>
     *   <li>Header ({@code TEMPLATE_COUNT * MIP_LEVELS * 2 = 160} ints): for each {@code (templateId, mip)}:
     *       {@code w0 = sizeX | (sizeY << 8) | (sizeZ << 16)}, {@code w1 = voxelOffsetInU16}.</li>
     *   <li>Voxel stream: packed {@code uint16} block palette IDs (2 voxels per 32-bit int),
     *       indexed as {@code (ly * sizeZ + lz) * sizeX + lx}.</li>
     * </ul>
     */
    @SuppressWarnings("unchecked")
    private static int[] buildVoxelAtlas(StructureTemplate[] templates, ToIntFunction<BlockState> blockInterner) {
        int headerInts = TEMPLATE_COUNT * MIP_LEVELS * 2;
        int[] header = new int[headerInts];
        List<Integer> u16Voxels = new ArrayList<>(65536);

        for (int t = 0; t < TEMPLATE_COUNT; t++) {
            StructureTemplate tpl = templates[t];
            Vec3i sz = tpl.getSize();
            int sx = sz.getX();
            int sy = sz.getY();
            int szz = sz.getZ();

            // Extract mip 0 exact voxels
            int[] mip0 = new int[sx * sy * szz];
            Arrays.fill(mip0, VOXEL_KEEP);
            int maxBlockId = 255;

            List<StructureTemplate.Palette> palettes = getTemplatePalettes(tpl);
            if (palettes != null && !palettes.isEmpty()) {
                List<StructureTemplate.StructureBlockInfo> blocks = palettes.get(0).blocks();
                for (int i = 0; i < blocks.size(); i++) {
                    StructureTemplate.StructureBlockInfo info = blocks.get(i);
                    BlockPos bp = info.pos();
                    int lx = bp.getX();
                    int ly = bp.getY();
                    int lz = bp.getZ();
                    if (lx < 0 || lx >= sx || ly < 0 || ly >= sy || lz < 0 || lz >= szz) {
                        continue;
                    }
                    BlockState state = info.state();
                    int idx = (ly * szz + lz) * sx + lx;
                    if (state.is(Blocks.STRUCTURE_BLOCK)) {
                        mip0[idx] = VOXEL_KEEP;
                    } else if (state.isAir()) {
                        mip0[idx] = MaterialRuleGlslCompiler.BLOCK_ID_AIR;
                    } else {
                        // Canonicalize to defaultBlockState() so DH LOD cubes stay compact & orientation-clean
                        // while preserving exact block color, transparency, and light emission (e.g. END_ROD = 14)
                        BlockState canonical = canonicalizeLodBlock(state);
                        int id = blockInterner.applyAsInt(canonical);
                        if (id > maxBlockId) {
                            maxBlockId = id;
                        }
                        mip0[idx] = id;
                    }
                }
            }

            int[] hist = new int[Math.max(512, maxBlockId + 64)];
            int[] touched = new int[512];

            // Emit mip 0..3
            for (int mip = 0; mip < MIP_LEVELS; mip++) {
                int step = 1 << mip;
                int mx = (sx + step - 1) / step;
                int my = (sy + step - 1) / step;
                int mz = (szz + step - 1) / step;

                int hdrIdx = (t * MIP_LEVELS + mip) * 2;
                header[hdrIdx] = (mx & 0xFF) | ((my & 0xFF) << 8) | ((mz & 0xFF) << 16);
                header[hdrIdx + 1] = u16Voxels.size();

                if (mip == 0) {
                    for (int v : mip0) {
                        u16Voxels.add(v & 0xFFFF);
                    }
                } else {
                    for (int cy = 0; cy < my; cy++) {
                        int y0 = cy * step;
                        int y1 = Math.min(sy, y0 + step);
                        for (int cz = 0; cz < mz; cz++) {
                            int z0 = cz * step;
                            int z1 = Math.min(szz, z0 + step);
                            for (int cx = 0; cx < mx; cx++) {
                                int x0 = cx * step;
                                int x1 = Math.min(sx, x0 + step);
                                int touchedCount = 0;
                                int bestId = VOXEL_KEEP;
                                int bestScore = 0;
                                for (int ly = y0; ly < y1; ly++) {
                                    for (int lz = z0; lz < z1; lz++) {
                                        int row = (ly * szz + lz) * sx;
                                        for (int lx = x0; lx < x1; lx++) {
                                            int v = mip0[row + lx];
                                            if (v == VOXEL_KEEP || v == MaterialRuleGlslCompiler.BLOCK_ID_AIR) {
                                                continue;
                                            }
                                            if (v < hist.length) {
                                                if (hist[v] == 0 && touchedCount < touched.length) {
                                                    touched[touchedCount++] = v;
                                                }
                                                int c = ++hist[v];
                                                if (c > bestScore) {
                                                    bestScore = c;
                                                    bestId = v;
                                                }
                                            } else if (bestId == VOXEL_KEEP) {
                                                bestId = v;
                                                bestScore = 1;
                                            }
                                        }
                                    }
                                }
                                for (int k = 0; k < touchedCount; k++) {
                                    hist[touched[k]] = 0;
                                }
                                u16Voxels.add(bestId & 0xFFFF);
                            }
                        }
                    }
                }
            }
        }

        int voxelInts = (u16Voxels.size() + 1) / 2;
        int[] out = new int[headerInts + voxelInts];
        System.arraycopy(header, 0, out, 0, headerInts);
        for (int i = 0; i < u16Voxels.size(); i += 2) {
            int lo = u16Voxels.get(i) & 0xFFFF;
            int hi = (i + 1 < u16Voxels.size()) ? (u16Voxels.get(i + 1) & 0xFFFF) : VOXEL_KEEP;
            out[headerInts + (i >> 1)] = lo | (hi << 16);
        }
        return out;
    }

    private static BlockState canonicalizeLodBlock(BlockState state) {
        Block block = state.getBlock();
        return block.defaultBlockState();
    }

    private static boolean isEndCityBiome(Holder<Biome> biome) {
        if (biome == null) {
            return false;
        }
        if (biome.is(Biomes.END_HIGHLANDS) || biome.is(Biomes.END_MIDLANDS)) {
            return true;
        }
        try {
            return biome.is(BiomeTags.HAS_END_CITY);
        } catch (IllegalStateException ignored) {
            return false;
        }
    }

    private static int rotationToIndex(Rotation rot) {
        return switch (rot) {
            case NONE -> 0;
            case CLOCKWISE_90 -> 1;
            case CLOCKWISE_180 -> 2;
            case COUNTERCLOCKWISE_90 -> 3;
        };
    }

    @SuppressWarnings("unchecked")
    private static List<StructureTemplate.Palette> getTemplatePalettes(StructureTemplate tpl) {
        if (FIELD_TEMPLATE_PALETTES == null) {
            return null;
        }
        try {
            return (List<StructureTemplate.Palette>) FIELD_TEMPLATE_PALETTES.get(tpl);
        } catch (IllegalAccessException e) {
            return null;
        }
    }

    private static Field findPalettesField() {
        try {
            Field f = StructureTemplate.class.getDeclaredField("palettes");
            f.setAccessible(true);
            return f;
        } catch (NoSuchFieldException e) {
            for (Field f : StructureTemplate.class.getDeclaredFields()) {
                if (List.class.isAssignableFrom(f.getType())) {
                    f.setAccessible(true);
                    return f;
                }
            }
            return null;
        }
    }

    /**
     * Emits the unified GLSL 450 voxel-atlas lookup, piece AABB gather, and vertical block resolver.
     * Requires {@code structAtlas} ({@code binding = 5}) and {@code structPieces} ({@code binding = 6}).
     */
    public static String emitGlslHelpers() {
        return LandmarkStructureCompiler.emitGlslHelpers(TEMPLATE_COUNT);
    }
}
