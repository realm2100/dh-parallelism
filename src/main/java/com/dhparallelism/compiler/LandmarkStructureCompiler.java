package com.dhparallelism.compiler;

import com.dhparallelism.DhParallelismMod;
import com.dhparallelism.compiler.ProceduralStructureBaker.BakedVoxelTemplate;
import com.dhparallelism.compiler.ProceduralStructureBaker.FortressPieceKind;
import com.dhparallelism.compiler.ProceduralStructureBaker.PieceOrientation;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.mojang.datafixers.util.Pair;
import net.minecraft.SharedConstants;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.core.Holder;
import net.minecraft.core.HolderLookup;
import net.minecraft.core.HolderSet;
import net.minecraft.core.QuartPos;
import net.minecraft.core.Vec3i;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.core.registries.Registries;
import net.minecraft.data.registries.VanillaRegistries;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.NbtAccounter;
import net.minecraft.nbt.NbtIo;
import net.minecraft.nbt.NbtUtils;
import net.minecraft.resources.Identifier;
import net.minecraft.resources.ResourceKey;
import net.minecraft.server.packs.PackResources;
import net.minecraft.server.packs.resources.Resource;
import net.minecraft.server.packs.resources.ResourceManager;
import net.minecraft.tags.BiomeTags;
import net.minecraft.tags.TagKey;
import net.minecraft.util.datafix.DataFixTypes;
import net.minecraft.util.datafix.DataFixers;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.LevelHeightAccessor;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.biome.BiomeSource;
import net.minecraft.world.level.biome.Climate;
import net.minecraft.world.level.biome.NoiseBiomeResolver;
import net.minecraft.world.level.biome.TheEndBiomeSource;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.CrossCollisionBlock;
import net.minecraft.world.level.block.FenceBlock;
import net.minecraft.world.level.block.FenceGateBlock;
import net.minecraft.world.level.block.Mirror;
import net.minecraft.world.level.block.Rotation;
import net.minecraft.world.level.block.WallBlock;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.ChunkGeneratorStructureState;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.level.levelgen.LegacyRandomSource;
import net.minecraft.world.level.levelgen.NoiseBasedChunkGenerator;
import net.minecraft.world.level.levelgen.NoiseGeneratorSettings;
import net.minecraft.world.level.levelgen.NoiseSettings;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.WorldgenRandom;
import net.minecraft.world.level.levelgen.densityfunction.SamplerContext;
import net.minecraft.world.level.levelgen.structure.BoundingBox;
import net.minecraft.world.level.levelgen.structure.BuiltinStructureSets;
import net.minecraft.world.level.levelgen.structure.BuiltinStructures;
import net.minecraft.world.level.levelgen.structure.PoolElementStructurePiece;
import net.minecraft.world.level.levelgen.structure.Structure;
import net.minecraft.world.level.levelgen.structure.StructurePiece;
import net.minecraft.world.level.levelgen.structure.StructureSet;
import net.minecraft.world.level.levelgen.structure.TemplateStructurePiece;
import net.minecraft.world.level.levelgen.structure.pieces.PiecesContainer;
import net.minecraft.world.level.levelgen.structure.placement.RandomSpreadStructurePlacement;
import net.minecraft.world.level.levelgen.structure.placement.StructurePlacement;
import net.minecraft.world.level.levelgen.structure.pools.ListPoolElement;
import net.minecraft.world.level.levelgen.structure.pools.SinglePoolElement;
import net.minecraft.world.level.levelgen.structure.pools.StructurePoolElement;
import net.minecraft.world.level.levelgen.structure.pools.StructureTemplatePool;
import net.minecraft.world.level.levelgen.structure.structures.DesertPyramidPiece;
import net.minecraft.world.level.levelgen.structure.structures.EndCityStructure;
import net.minecraft.world.level.levelgen.structure.structures.JungleTemplePiece;
import net.minecraft.world.level.levelgen.structure.structures.NetherFortressStructure;
import net.minecraft.world.level.levelgen.structure.structures.OceanMonumentPieces;
import net.minecraft.world.level.levelgen.structure.structures.WoodlandMansionPieces;
import net.minecraft.world.level.levelgen.structure.templatesystem.StructureTemplate;
import net.minecraft.world.level.levelgen.structure.templatesystem.StructureTemplateManager;
import net.minecraft.world.level.storage.LevelStorageSource;

import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStream;
import java.lang.ref.SoftReference;
import java.lang.reflect.Field;
import java.nio.IntBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.ToIntFunction;
import java.util.stream.Stream;

/**
 * Unified Multi-Structure Landmark Compiler for Overworld, Nether, and End GPU LOD shaders.
 *
 * <p>Generalizes {@link EndCityStructureCompiler} into a dimension-aware architecture packing both:
 * <ol>
 *   <li><b>NBT Template Structures</b> (End Cities &amp; Ships, Woodland Mansions, Pillager Outposts,
 *       Villages, Bastion Remnants) loaded from {@link StructureTemplateManager} (inheriting any
 *       datapack template overrides) with classpath fallback for multiplayer seed mode &amp; tests.</li>
 *   <li><b>Procedural Java Structures</b> (Ocean Monuments, Desert Pyramids, Jungle Temples,
 *       Nether Fortresses) baked once via {@link ProceduralStructureBaker} into the exact same
 *       compact 3D-mipmapped voxel atlas SSBO ({@code binding = 5}).</li>
 * </ol>
 *
 * <p>Every structure family uses live {@code Registries.STRUCTURE_SET} placement math (spacing,
 * separation, spreadType, salt, frequency reduction, exclusion zones, weighted set selection)
 * whenever a {@link HolderLookup.Provider} is available, falling back seamlessly to vanilla 26.4
 * registries in multiplayer seed mode and headless tests. All runtime solvers are 100% thread-safe
 * (replacing Mojang's non-thread-safe {@code EndCityPieces} and {@code NetherFortressPieces} static
 * mutable state with clean per-call solvers).
 */
public final class LandmarkStructureCompiler {
    /** Sentinel voxel value meaning "do not overwrite existing world/piece block". */
    public static final int VOXEL_KEEP = 0xFFFF;
    /** Number of mip levels per template (0=1x1x1, 1=2x2x2, 2=4x4x4, 3=8x8x8). */
    public static final int MIP_LEVELS = 4;
    /** Maximum active piece instances uploaded per batched Vulkan dispatch (4096 * 8 ints = 128 KB). */
    public static final int MAX_DISPATCH_PIECES = 4096;
    public static final int INTS_PER_PIECE = 8;
    public static final int MAX_DISPATCH_PIECE_INTS = MAX_DISPATCH_PIECES * INTS_PER_PIECE;
    /** Maximum blockStep at which landmarks are rasterized (Detail 0..4 => blockStep 1..16). */
    public static final int MAX_STRUCTURE_BLOCK_STEP = 16;

    // Foundation depth codes packed into bits 30..31 of p0.w
    public static final int FOUNDATION_NONE = 0;
    public static final int FOUNDATION_SHORT = 1;  // 8 blocks (villages, outposts)
    public static final int FOUNDATION_MEDIUM = 2; // 20 blocks (mansions, pyramids, temples, bastions, monuments)
    public static final int FOUNDATION_DEEP = 3;   // 48 blocks (nether fortress pillars through lava)

    // Family enable bitmask bits (matches live runtime toggling without shader recompile)
    public static final int MASK_OVERWORLD_LANDMARKS = 1 << 0;
    public static final int MASK_VILLAGES = 1 << 1;
    public static final int MASK_NETHER_LANDMARKS = 1 << 2;
    public static final int MASK_END_LANDMARKS = 1 << 3;
    public static final int MASK_ALL = MASK_OVERWORLD_LANDMARKS | MASK_VILLAGES | MASK_NETHER_LANDMARKS | MASK_END_LANDMARKS;

    private static final int MAX_REGION_CACHE_ENTRIES = 1024;

    private static final String[] WOODLAND_MANSION_TEMPLATES = {
            "1x1_a1", "1x1_a2", "1x1_a3", "1x1_a4", "1x1_a5",
            "1x1_as1", "1x1_as2", "1x1_as3", "1x1_as4",
            "1x1_b1", "1x1_b2", "1x1_b3", "1x1_b4", "1x1_b5",
            "1x2_a1", "1x2_a2", "1x2_a3", "1x2_a4", "1x2_a5", "1x2_a6", "1x2_a7", "1x2_a8", "1x2_a9",
            "1x2_b1", "1x2_b2", "1x2_b3", "1x2_b4", "1x2_b5",
            "1x2_c1", "1x2_c2", "1x2_c3", "1x2_c4", "1x2_c_stairs",
            "1x2_d1", "1x2_d2", "1x2_d3", "1x2_d4", "1x2_d5", "1x2_d_stairs",
            "1x2_s1", "1x2_s2", "1x2_se1",
            "2x2_a1", "2x2_a2", "2x2_a3", "2x2_a4",
            "2x2_b1", "2x2_b2", "2x2_b3", "2x2_b4", "2x2_b5", "2x2_s1",
            "carpet_east", "carpet_north", "carpet_south_1", "carpet_south_2", "carpet_west_1", "carpet_west_2",
            "corridor_floor", "entrance", "indoors_door_1", "indoors_door_2", "indoors_wall_1", "indoors_wall_2",
            "roof", "roof_corner", "roof_front", "roof_inner_corner",
            "small_wall", "small_wall_corner", "wall_corner", "wall_flat", "wall_window"
    };

    private static final String[] PILLAGER_OUTPOST_TEMPLATES = {
            "base_plate", "feature_cage1", "feature_cage2", "feature_cage_with_allays",
            "feature_logs", "feature_plate", "feature_targets", "feature_tent1", "feature_tent2",
            "watchtower", "watchtower_overgrown"
    };

    public enum StructureFamily {
        END_CITY(MASK_END_LANDMARKS, 100),
        OCEAN_MONUMENT(MASK_OVERWORLD_LANDMARKS, 100),
        WOODLAND_MANSION(MASK_OVERWORLD_LANDMARKS, 95),
        DESERT_PYRAMID(MASK_OVERWORLD_LANDMARKS, 85),
        JUNGLE_TEMPLE(MASK_OVERWORLD_LANDMARKS, 85),
        PILLAGER_OUTPOST(MASK_OVERWORLD_LANDMARKS, 80),
        VILLAGE(MASK_VILLAGES, 50),
        NETHER_FORTRESS(MASK_NETHER_LANDMARKS, 100),
        BASTION_REMNANT(MASK_NETHER_LANDMARKS, 95);

        public final int enableBit;
        public final int priority;

        StructureFamily(int enableBit, int priority) {
            this.enableBit = enableBit;
            this.priority = priority;
        }
    }

    /** A single placed landmark piece instance in world coordinates. */
    public record PlacedLandmarkPiece(
            StructureFamily family,
            int templateId,
            BlockPos origin,
            Rotation rotation,
            Mirror mirror,
            boolean overwrite,
            BoundingBox boundingBox,
            int foundationBlockId,
            int foundationDepthCode,
            int priority,
            boolean terrainMatching
    ) {
        public PlacedLandmarkPiece(
                StructureFamily family,
                int templateId,
                BlockPos origin,
                Rotation rotation,
                Mirror mirror,
                boolean overwrite,
                BoundingBox boundingBox,
                int foundationBlockId,
                int foundationDepthCode,
                int priority
        ) {
            this(family, templateId, origin, rotation, mirror, overwrite, boundingBox,
                    foundationBlockId, foundationDepthCode, priority, false);
        }
    }

    private static final Field FIELD_TEMPLATE_PALETTES = findPalettesField();
    private static final ConcurrentHashMap<Identifier, SoftReference<StructureTemplate>> CLASSPATH_TEMPLATE_CACHE = new ConcurrentHashMap<>();
    private static volatile HolderLookup.Provider CACHED_VANILLA_LOOKUP;
    private static volatile StructureTemplateManager FALLBACK_TEMPLATE_MANAGER;

    private LandmarkStructureCompiler() {}

    public static HolderLookup.Provider getVanillaLookup() {
        HolderLookup.Provider cached = CACHED_VANILLA_LOOKUP;
        if (cached != null) {
            return cached;
        }
        synchronized (LandmarkStructureCompiler.class) {
            if (CACHED_VANILLA_LOOKUP == null) {
                CACHED_VANILLA_LOOKUP = VanillaRegistries.createWorldLookup();
            }
            return CACHED_VANILLA_LOOKUP;
        }
    }

    public static StructureTemplateManager getOrCreateFallbackTemplateManager() {
        StructureTemplateManager cached = FALLBACK_TEMPLATE_MANAGER;
        if (cached != null) {
            return cached;
        }
        synchronized (LandmarkStructureCompiler.class) {
            if (FALLBACK_TEMPLATE_MANAGER == null) {
                Path tmpDir = null;
                LevelStorageSource.LevelStorageAccess access = null;
                try {
                    tmpDir = Files.createTempDirectory("dhp_struct_templates_");
                    LevelStorageSource storage = LevelStorageSource.createDefault(tmpDir);
                    access = storage.createAccess("vanilla_templates");
                    ResourceManager cpResMgr = new ClasspathStructureResourceManager();
                    FALLBACK_TEMPLATE_MANAGER = new StructureTemplateManager(
                            cpResMgr, access, DataFixers.getDataFixer(), BuiltInRegistries.BLOCK);
                    final Path cleanupDir = tmpDir;
                    final LevelStorageSource.LevelStorageAccess cleanupAccess = access;
                    Runtime.getRuntime().addShutdownHook(new Thread(() -> {
                        try {
                            cleanupAccess.close();
                        } catch (Throwable ignored) {
                        }
                        deleteDirectoryRecursively(cleanupDir);
                    }, "DH-Parallelism-TempCleanup"));
                } catch (Throwable t) {
                    if (access != null) {
                        try {
                            access.close();
                        } catch (Throwable ignored) {
                        }
                    }
                    if (tmpDir != null) {
                        deleteDirectoryRecursively(tmpDir);
                    }
                    DhParallelismMod.LOGGER.warn("Failed to create fallback StructureTemplateManager: {}", t.getMessage());
                }
            }
            return FALLBACK_TEMPLATE_MANAGER;
        }
    }

    private static void deleteDirectoryRecursively(Path root) {
        if (root == null || !Files.exists(root)) {
            return;
        }
        try (var stream = Files.walk(root)) {
            stream.sorted(Comparator.reverseOrder()).forEach(p -> {
                try {
                    Files.deleteIfExists(p);
                } catch (Throwable ignored) {
                }
            });
        } catch (Throwable ignored) {
        }
    }

    /**
     * Compiles the unified dimension-appropriate landmark voxel atlas + thread-safe region-cached
     * layout solvers for Overworld, Nether, or End LOD shaders.
     */
    public static CompiledLandmarks compile(
            NoiseGeneratorSettings settings,
            RandomState randomState,
            BiomeSource biomeSource,
            BiomeTreeCompiler.CompiledBiomes compiledBiomes,
            HolderLookup.Provider registryAccess,
            StructureTemplateManager templateManager,
            ToIntFunction<BlockState> blockInterner,
            boolean isLodShader
    ) {
        if (!isLodShader) {
            return null;
        }

        HolderLookup.Provider lookup = registryAccess != null ? registryAccess : getVanillaLookup();
        StructureTemplateManager effectiveTm = templateManager != null
                ? templateManager : getOrCreateFallbackTemplateManager();

        // Detect dimension kind
        boolean isEnd = biomeSource instanceof TheEndBiomeSource
                || compiledBiomes.mode() == BiomeTreeCompiler.Mode.THE_END;
        boolean isNether = !isEnd && (settings.defaultFluid().is(Blocks.LAVA) || hasNetherBiomes(compiledBiomes));

        // Intern foundation blocks upfront so they always have valid IDs in the block palette
        int blkCobble = blockInterner.applyAsInt(Blocks.COBBLESTONE.defaultBlockState());
        int blkSandstone = blockInterner.applyAsInt(Blocks.SANDSTONE.defaultBlockState());
        int blkDarkOak = blockInterner.applyAsInt(Blocks.DARK_OAK_PLANKS.defaultBlockState());
        int blkPrismarine = blockInterner.applyAsInt(Blocks.PRISMARINE.defaultBlockState());
        int blkNetherBricks = blockInterner.applyAsInt(Blocks.NETHER_BRICKS.defaultBlockState());
        int blkBlackstone = blockInterner.applyAsInt(Blocks.BLACKSTONE.defaultBlockState());
        int blkDirt = blockInterner.applyAsInt(Blocks.DIRT.defaultBlockState());

        long seed = randomState.seed();
        NoiseSettings ns = settings.noiseSettings();
        LevelHeightAccessor heightAccessor = LevelHeightAccessor.create(ns.minY(), ns.height());
        NoiseBasedChunkGenerator heightGen = new NoiseBasedChunkGenerator(biomeSource, Holder.direct(settings));
        NoiseBiomeResolver biomeResolver = biomeSource.createUncachedResolver(randomState);

        HolderLookup<StructureSet> structureSetLookup = lookup.lookup(Registries.STRUCTURE_SET).orElse(null);
        if (structureSetLookup == null) {
            return null;
        }
        // Try live createForNormal first (bound tags on ServerLevel); fall back to createForFlat(Stream.empty())
        // when using VanillaRegistries.createWorldLookup() whose tag HolderSets are unbound placeholders.
        // Note: placement.isStructureChunk & exclusionZone.isPlacementForbidden only read levelSeed + the
        // exclusionZone's own Holder<StructureSet>, so Stream.empty() gives 100% identical results!
        ChunkGeneratorStructureState structureState;
        try {
            structureState = ChunkGeneratorStructureState.createForNormal(
                    randomState, seed, ChunkPos.ZERO, biomeSource, structureSetLookup);
        } catch (UnsupportedOperationException | IllegalStateException unbound) {
            structureState = ChunkGeneratorStructureState.createForFlat(
                    randomState, seed, ChunkPos.ZERO, biomeSource, Stream.empty());
        }

        AtlasBuilder atlas = new AtlasBuilder(effectiveTm, blockInterner);
        List<StructureSetProvider> providers = new ArrayList<>();
        EndCityStructureCompiler.CompiledEndCities legacyEndCities = null;

        if (isEnd) {
            // Register all 20 End City templates at IDs 0..19 (matching EndCityStructureCompiler exactly!)
            StructureTemplate[] endTemplates = EndCityStructureCompiler.loadTemplates(effectiveTm);
            if (endTemplates != null) {
                for (int i = 0; i < EndCityStructureCompiler.TEMPLATE_COUNT; i++) {
                    Identifier id = Identifier.withDefaultNamespace("end_city/" + EndCityStructureCompiler.TEMPLATE_NAMES[i]);
                    atlas.registerLoadedTemplate(id.toString(), endTemplates[i]);
                }
                Holder<StructureSet> endSetHolder = structureSetLookup.get(BuiltinStructureSets.END_CITIES).orElse(null);
                RandomSpreadStructurePlacement endPlacement = extractRandomSpread(endSetHolder,
                        new RandomSpreadStructurePlacement(20, 11,
                                net.minecraft.world.level.levelgen.structure.placement.RandomSpreadType.TRIANGULAR, 10387313));
                providers.add(new EndCityProvider(
                        endSetHolder, endPlacement, endTemplates, seed, biomeResolver, heightGen, heightAccessor,
                        randomState, structureState));
                // Build atlas now so legacy EndCityStructureCompiler wrapper shares the exact same int[]
                int[] atlasData = atlas.build();
                legacyEndCities = new EndCityStructureCompiler.CompiledEndCities(
                        atlasData, endTemplates, seed, biomeSource, randomState, settings);
                CompiledLandmarks compiled = new CompiledLandmarks(
                        atlasData, atlas.templateCount(), atlas.keyToIdView(), providers, legacyEndCities);
                DhParallelismMod.LOGGER.info(
                        "Compiled GPU End Landmark atlas ({} templates, {} mips, {} KB VRAM, seed={})",
                        atlas.templateCount(), MIP_LEVELS, (atlasData.length * 4) / 1024, seed);
                return compiled;
            }
            return null;
        }

        if (isNether) {
            Holder<StructureSet> netherSet = structureSetLookup.get(BuiltinStructureSets.NETHER_COMPLEXES).orElse(null);
            if (netherSet != null && netherSet.value().placement() instanceof RandomSpreadStructurePlacement placement) {
                // 1. Bake all 14 Nether Fortress procedural templates
                EnumMap<FortressPieceKind, Integer> fortressIds = new EnumMap<>(FortressPieceKind.class);
                Map<FortressPieceKind, BakedVoxelTemplate> bakedFortress = ProceduralStructureBaker.bakeAllNetherFortressPieces();
                for (FortressPieceKind kind : FortressPieceKind.values()) {
                    int tid = atlas.registerBakedTemplate("procedural/" + kind.key, bakedFortress.get(kind));
                    fortressIds.put(kind, tid);
                }

                // 2. Discover & register all Bastion Remnant .nbt templates from live template pools
                registerPoolTemplates(lookup, atlas, "bastion/", false);

                providers.add(new NetherComplexProvider(
                        netherSet, placement, fortressIds, atlas.keyToIdView(),
                        seed, lookup, heightGen, biomeSource, biomeResolver, randomState,
                        effectiveTm, heightAccessor, structureState,
                        blkNetherBricks, blkBlackstone));
            }
        } else {
            // Overworld landmarks
            // 1. Ocean Monuments
            Holder<StructureSet> monumentSet = structureSetLookup.get(BuiltinStructureSets.OCEAN_MONUMENTS).orElse(null);
            if (monumentSet != null && hasAnyMatchingBiome(monumentSet.value(), biomeSource)
                    && monumentSet.value().placement() instanceof RandomSpreadStructurePlacement placement) {
                int monumentTplId = atlas.registerBakedTemplate(
                        "procedural/ocean_monument", ProceduralStructureBaker.bakeOceanMonument());
                providers.add(new OceanMonumentProvider(
                        monumentSet, placement, monumentTplId, seed, lookup, heightGen, biomeSource,
                        biomeResolver, randomState, effectiveTm, heightAccessor, structureState, blkPrismarine));
            }

            // 2. Desert Pyramids
            Holder<StructureSet> pyramidSet = structureSetLookup.get(BuiltinStructureSets.DESERT_PYRAMIDS).orElse(null);
            if (pyramidSet != null && hasAnyMatchingBiome(pyramidSet.value(), biomeSource)
                    && pyramidSet.value().placement() instanceof RandomSpreadStructurePlacement placement) {
                int pyramidTplId = atlas.registerBakedTemplate(
                        "procedural/desert_pyramid", ProceduralStructureBaker.bakeDesertPyramid());
                providers.add(new ScatteredLandmarkProvider(
                        StructureFamily.DESERT_PYRAMID, pyramidSet, placement, pyramidTplId,
                        21, 15, 21, true, blkSandstone, FOUNDATION_MEDIUM,
                        seed, lookup, heightGen, biomeSource, biomeResolver, randomState,
                        effectiveTm, heightAccessor, structureState));
            }

            // 3. Jungle Temples
            Holder<StructureSet> jungleSet = structureSetLookup.get(BuiltinStructureSets.JUNGLE_TEMPLES).orElse(null);
            if (jungleSet != null && hasAnyMatchingBiome(jungleSet.value(), biomeSource)
                    && jungleSet.value().placement() instanceof RandomSpreadStructurePlacement placement) {
                int templeTplId = atlas.registerBakedTemplate(
                        "procedural/jungle_temple", ProceduralStructureBaker.bakeJungleTemple());
                providers.add(new ScatteredLandmarkProvider(
                        StructureFamily.JUNGLE_TEMPLE, jungleSet, placement, templeTplId,
                        12, 10, 15, false, blkCobble, FOUNDATION_MEDIUM,
                        seed, lookup, heightGen, biomeSource, biomeResolver, randomState,
                        effectiveTm, heightAccessor, structureState));
            }

            // 4. Woodland Mansions
            Holder<StructureSet> mansionSet = structureSetLookup.get(BuiltinStructureSets.WOODLAND_MANSIONS).orElse(null);
            if (mansionSet != null && hasAnyMatchingBiome(mansionSet.value(), biomeSource)
                    && mansionSet.value().placement() instanceof RandomSpreadStructurePlacement placement) {
                for (String name : WOODLAND_MANSION_TEMPLATES) {
                    atlas.registerNbtTemplate(Identifier.withDefaultNamespace("woodland_mansion/" + name));
                }
                providers.add(new WoodlandMansionProvider(
                        mansionSet, placement, atlas.keyToIdView(),
                        seed, lookup, heightGen, biomeSource, biomeResolver, randomState,
                        effectiveTm, heightAccessor, structureState, blkCobble));
            }

            // 5. Pillager Outposts
            Holder<StructureSet> outpostSet = structureSetLookup.get(BuiltinStructureSets.PILLAGER_OUTPOSTS).orElse(null);
            if (outpostSet != null && hasAnyMatchingBiome(outpostSet.value(), biomeSource)
                    && outpostSet.value().placement() instanceof RandomSpreadStructurePlacement placement) {
                for (String name : PILLAGER_OUTPOST_TEMPLATES) {
                    atlas.registerNbtTemplate(Identifier.withDefaultNamespace("pillager_outpost/" + name));
                }
                registerPoolTemplates(lookup, atlas, "pillager_outpost/", true);
                providers.add(new JigsawSetProvider(
                        StructureFamily.PILLAGER_OUTPOST, outpostSet, placement, atlas.keyToIdView(),
                        64, true, blkCobble, blkDarkOak, FOUNDATION_SHORT,
                        seed, lookup, heightGen, biomeSource, biomeResolver, randomState,
                        effectiveTm, heightAccessor, structureState));
            }

            // 6. Villages (Plains, Desert, Savanna, Snowy, Taiga) — includes terrain-draped streets & paths!
            Holder<StructureSet> villageSet = structureSetLookup.get(BuiltinStructureSets.VILLAGES).orElse(null);
            if (villageSet != null && hasAnyMatchingBiome(villageSet.value(), biomeSource)
                    && villageSet.value().placement() instanceof RandomSpreadStructurePlacement placement) {
                registerPoolTemplates(lookup, atlas, "village/", true);
                providers.add(new JigsawSetProvider(
                        StructureFamily.VILLAGE, villageSet, placement, atlas.keyToIdView(),
                        128, true, blkCobble, blkSandstone, FOUNDATION_SHORT,
                        seed, lookup, heightGen, biomeSource, biomeResolver, randomState,
                        effectiveTm, heightAccessor, structureState, blkDirt));
            }
        }

        if (providers.isEmpty() || atlas.templateCount() == 0) {
            return null;
        }

        int[] atlasData = atlas.build();
        CompiledLandmarks compiled = new CompiledLandmarks(
                atlasData, atlas.templateCount(), atlas.keyToIdView(), providers, legacyEndCities,
                atlas.fenceBaseIdsArray());
        DhParallelismMod.LOGGER.info(
                "Compiled GPU {} Landmark atlas ({} templates, {} families, {} mips, {} KB VRAM, seed={})",
                isNether ? "Nether" : "Overworld",
                atlas.templateCount(),
                compiled.activeFamilies(),
                MIP_LEVELS,
                (atlasData.length * 4) / 1024,
                seed);
        return compiled;
    }

    /**
     * Compiled static voxel atlas + thread-safe region-cached layout solvers for all active
     * landmark families in a dimension.
     */
    public static final class CompiledLandmarks {
        private final int[] atlasData;
        private final int templateCount;
        private final Map<String, Integer> templateKeyToId;
        private final List<StructureSetProvider> providers;
        private final EndCityStructureCompiler.CompiledEndCities legacyEndCities;
        private final int[] fenceBaseIds;

        CompiledLandmarks(
                int[] atlasData,
                int templateCount,
                Map<String, Integer> templateKeyToId,
                List<StructureSetProvider> providers,
                EndCityStructureCompiler.CompiledEndCities legacyEndCities
        ) {
            this(atlasData, templateCount, templateKeyToId, providers, legacyEndCities, new int[0]);
        }

        CompiledLandmarks(
                int[] atlasData,
                int templateCount,
                Map<String, Integer> templateKeyToId,
                List<StructureSetProvider> providers,
                EndCityStructureCompiler.CompiledEndCities legacyEndCities,
                int[] fenceBaseIds
        ) {
            this.atlasData = atlasData;
            this.templateCount = templateCount;
            this.templateKeyToId = Map.copyOf(templateKeyToId);
            this.providers = List.copyOf(providers);
            this.legacyEndCities = legacyEndCities;
            this.fenceBaseIds = fenceBaseIds != null ? fenceBaseIds : new int[0];
        }

        public int[] fenceBaseIds() {
            return fenceBaseIds;
        }

        public int[] atlasData() {
            return atlasData;
        }

        public int atlasSizeBytes() {
            return atlasData.length * Integer.BYTES;
        }

        public int templateCount() {
            return templateCount;
        }

        public int maxDispatchPieceInts() {
            return MAX_DISPATCH_PIECE_INTS;
        }

        public EndCityStructureCompiler.CompiledEndCities legacyEndCities() {
            return legacyEndCities;
        }

        public Integer getTemplateId(String key) {
            return templateKeyToId.get(key);
        }

        public Set<StructureFamily> activeFamilies() {
            EnumSet<StructureFamily> set = EnumSet.noneOf(StructureFamily.class);
            for (StructureSetProvider p : providers) {
                set.addAll(p.families());
            }
            return set;
        }

        /**
         * Returns the exact list of placed pieces for a specific {@code family} in region
         * {@code (regionX, regionZ)}. Thread-safe and cached.
         */
        public List<PlacedLandmarkPiece> getPiecesForRegion(StructureFamily family, int regionX, int regionZ) {
            for (StructureSetProvider p : providers) {
                if (p.families().contains(family)) {
                    List<PlacedLandmarkPiece> all = p.getForRegion(regionX, regionZ);
                    if (all.isEmpty() || p.families().size() == 1) {
                        return all;
                    }
                    List<PlacedLandmarkPiece> filtered = new ArrayList<>();
                    for (PlacedLandmarkPiece piece : all) {
                        if (piece.family() == family) {
                            filtered.add(piece);
                        }
                    }
                    return filtered;
                }
            }
            return List.of();
        }

        /**
         * Returns the placement spacing (in chunks) for the given structure family, or -1 if inactive.
         */
        public int getSpacingChunks(StructureFamily family) {
            for (StructureSetProvider p : providers) {
                if (p.families().contains(family)) {
                    return p.spacingChunks();
                }
            }
            return -1;
        }

        /**
         * Returns the candidate structure chunk in region {@code (regionX, regionZ)} for {@code family}.
         */
        public ChunkPos getPotentialChunkForRegion(StructureFamily family, int regionX, int regionZ) {
            for (StructureSetProvider p : providers) {
                if (p.families().contains(family)) {
                    return p.getPotentialChunkForRegion(regionX, regionZ);
                }
            }
            return null;
        }

        /**
         * Pre-populates thread-safe region caches for a single tile outside the Vulkan dispatch lock.
         */
        public void prewarmTileRegions(
                int tileMinX,
                int tileMinZ,
                int blockStep,
                int gridWidth,
                int enabledFamilyMask
        ) {
            prewarmBatchRegions(
                    new int[]{tileMinX}, new int[]{tileMinZ}, new int[]{blockStep},
                    gridWidth, 1, enabledFamilyMask, null);
        }

        /**
         * Collects only uncached {@code (provider, rx, rz)} region misses across an entire tile batch
         * (zero allocations on warm hits), deduplicates shared regions across adjacent tiles (e.g.
         * 5-tile zoom neighborhoods), and solves all cold misses in parallel on {@code executor}.
         */
        public void prewarmBatchRegions(
                int[] tileMinX,
                int[] tileMinZ,
                int[] blockStep,
                int gridWidth,
                int tileCount,
                int enabledFamilyMask,
                java.util.concurrent.Executor executor
        ) {
            if (enabledFamilyMask == 0 || tileCount <= 0) {
                return;
            }
            record ColdRegionTask(StructureSetProvider provider, int rx, int rz) {}
            List<ColdRegionTask> coldTasks = null;
            HashSet<Long> seenKeys = null;

            for (int pi = 0; pi < providers.size(); pi++) {
                StructureSetProvider provider = providers.get(pi);
                if ((provider.enableMask() & enabledFamilyMask) == 0) {
                    continue;
                }
                int maxStep = Math.min(MAX_STRUCTURE_BLOCK_STEP, provider.maxBlockStep());
                int spacing = provider.spacingChunks();
                int reach = provider.maxReachBlocks();
                if (seenKeys != null) {
                    seenKeys.clear();
                }

                for (int t = 0; t < tileCount; t++) {
                    int step = blockStep[t];
                    if (step > maxStep) {
                        continue;
                    }
                    int minX = tileMinX[t];
                    int minZ = tileMinZ[t];
                    int tileSpan = gridWidth * step;
                    int maxX = minX + tileSpan - 1;
                    int maxZ = minZ + tileSpan - 1;
                    int minRegX = Math.floorDiv(Math.floorDiv(minX - reach, 16), spacing);
                    int maxRegX = Math.floorDiv(Math.floorDiv(maxX + reach, 16), spacing);
                    int minRegZ = Math.floorDiv(Math.floorDiv(minZ - reach, 16), spacing);
                    int maxRegZ = Math.floorDiv(Math.floorDiv(maxZ + reach, 16), spacing);

                    for (int rz = minRegZ; rz <= maxRegZ; rz++) {
                        for (int rx = minRegX; rx <= maxRegX; rx++) {
                            if (provider.isRegionCached(rx, rz)) {
                                continue;
                            }
                            long key = (((long) rx) << 32) | (rz & 0xFFFFFFFFL);
                            if (seenKeys == null) {
                                seenKeys = new HashSet<>(16);
                            }
                            if (seenKeys.add(key)) {
                                if (coldTasks == null) {
                                    coldTasks = new ArrayList<>(16);
                                }
                                coldTasks.add(new ColdRegionTask(provider, rx, rz));
                            }
                        }
                    }
                }
            }

            if (coldTasks == null || coldTasks.isEmpty()) {
                return;
            }
            if (executor == null || coldTasks.size() == 1) {
                for (ColdRegionTask task : coldTasks) {
                    task.provider().getForRegion(task.rx(), task.rz());
                }
                return;
            }

            java.util.concurrent.CountDownLatch latch = new java.util.concurrent.CountDownLatch(coldTasks.size());
            for (ColdRegionTask task : coldTasks) {
                try {
                    executor.execute(() -> {
                        try {
                            task.provider().getForRegion(task.rx(), task.rz());
                        } finally {
                            latch.countDown();
                        }
                    });
                } catch (java.util.concurrent.RejectedExecutionException rejected) {
                    try {
                        task.provider().getForRegion(task.rx(), task.rz());
                    } finally {
                        latch.countDown();
                    }
                }
            }
            boolean interrupted = false;
            while (true) {
                try {
                    latch.await();
                    break;
                } catch (InterruptedException e) {
                    interrupted = true;
                }
            }
            if (interrupted) {
                Thread.currentThread().interrupt();
            }
        }

        /**
         * Populates the per-dispatch {@code structPieces} SSBO for a batch of tiles and writes
         * {@code (pieceStart & 0xFFFF) | ((pieceCount & 0xFFFF) << 16)} into {@code outTileMetaW[t]}.
         *
         * <p>Implements fast coarse rejection per provider and a priority-aware cap so dense
         * regions never overflow {@link #MAX_DISPATCH_PIECES}.
         */
        public int writeBatchPieces(
                IntBuffer pieceBuf,
                int[] tileOriginX,
                int[] tileOriginZ,
                int[] tileBlockStep,
                int gridWidth,
                int tileCount,
                int enabledFamilyMask,
                int[] outTileMetaW
        ) {
            if (enabledFamilyMask == 0 || pieceBuf == null) {
                Arrays.fill(outTileMetaW, 0, tileCount, 0);
                return 0;
            }

            int totalPieces = 0;
            List<PlacedLandmarkPiece> tileScratch = null;

            for (int t = 0; t < tileCount; t++) {
                int step = tileBlockStep[t];
                if (step > MAX_STRUCTURE_BLOCK_STEP) {
                    outTileMetaW[t] = 0;
                    continue;
                }

                int tileMinX = tileOriginX[t];
                int tileMinZ = tileOriginZ[t];
                int tileSpan = gridWidth * step;
                int tileMaxX = tileMinX + tileSpan - 1;
                int tileMaxZ = tileMinZ + tileSpan - 1;
                int remainingBudget = MAX_DISPATCH_PIECES - totalPieces;
                if (remainingBudget <= 0) {
                    outTileMetaW[t] = 0;
                    continue;
                }

                // Fair per-tile cap when many tiles in one batch contain dense villages
                int tilesLeft = tileCount - t;
                int perTileSoftCap = Math.max(64, remainingBudget / Math.max(1, tilesLeft));

                if (tileScratch == null) {
                    tileScratch = new ArrayList<>(64);
                } else {
                    tileScratch.clear();
                }

                for (int pi = 0; pi < providers.size(); pi++) {
                    StructureSetProvider provider = providers.get(pi);
                    if ((provider.enableMask() & enabledFamilyMask) == 0 || step > provider.maxBlockStep()) {
                        continue;
                    }
                    int spacing = provider.spacingChunks();
                    int reach = provider.maxReachBlocks();
                    int minRegX = Math.floorDiv(Math.floorDiv(tileMinX - reach, 16), spacing);
                    int maxRegX = Math.floorDiv(Math.floorDiv(tileMaxX + reach, 16), spacing);
                    int minRegZ = Math.floorDiv(Math.floorDiv(tileMinZ - reach, 16), spacing);
                    int maxRegZ = Math.floorDiv(Math.floorDiv(tileMaxZ + reach, 16), spacing);

                    for (int rz = minRegZ; rz <= maxRegZ; rz++) {
                        for (int rx = minRegX; rx <= maxRegX; rx++) {
                            List<PlacedLandmarkPiece> regionPieces = provider.getForRegion(rx, rz);
                            if (regionPieces.isEmpty()) {
                                continue;
                            }
                            for (int i = 0; i < regionPieces.size(); i++) {
                                PlacedLandmarkPiece p = regionPieces.get(i);
                                if ((p.family().enableBit & enabledFamilyMask) == 0) {
                                    continue;
                                }
                                BoundingBox bb = p.boundingBox();
                                if (bb.maxX() < tileMinX || bb.minX() > tileMaxX
                                        || bb.maxZ() < tileMinZ || bb.minZ() > tileMaxZ) {
                                    continue;
                                }
                                tileScratch.add(p);
                            }
                        }
                    }
                }

                if (tileScratch.isEmpty()) {
                    outTileMetaW[t] = 0;
                    continue;
                }

                int emitCount = tileScratch.size();
                int cap = Math.min(remainingBudget, perTileSoftCap);
                if (emitCount > cap) {
                    // Priority-first retention (large landmarks & buildings before village street strips)
                    tileScratch.sort((a, b) -> Integer.compare(b.priority(), a.priority()));
                    emitCount = cap;
                }
                // Order terrain-matching street pieces BEFORE rigid building pieces so houses always
                // draw cleanly on top of draped dirt_path/cobblestone streets where they meet.
                if (emitCount > 1) {
                    List<PlacedLandmarkPiece> sub = tileScratch.subList(0, emitCount);
                    sub.sort((a, b) -> Boolean.compare(b.terrainMatching(), a.terrainMatching()));
                }

                int tileStart = totalPieces;
                for (int i = 0; i < emitCount; i++) {
                    PlacedLandmarkPiece p = tileScratch.get(i);
                    BoundingBox bb = p.boundingBox();
                    int base = totalPieces * INTS_PER_PIECE;
                    int rotIdx = rotationToIndex(p.rotation());
                    int mirIdx = mirrorToIndex(p.mirror());
                    int flags = (p.templateId() & 0xFFF)
                            | ((rotIdx & 3) << 12)
                            | ((mirIdx & 3) << 14)
                            | (p.overwrite() ? (1 << 16) : 0)
                            | (p.terrainMatching() ? (1 << 17) : 0)
                            | ((p.foundationBlockId() & 0xFFF) << 18)
                            | ((p.foundationDepthCode() & 3) << 30);
                    pieceBuf.put(base, p.origin().getX());
                    pieceBuf.put(base + 1, p.origin().getY());
                    pieceBuf.put(base + 2, p.origin().getZ());
                    pieceBuf.put(base + 3, flags);
                    pieceBuf.put(base + 4, bb.minX());
                    pieceBuf.put(base + 5, bb.minZ());
                    pieceBuf.put(base + 6, bb.maxX());
                    pieceBuf.put(base + 7, bb.maxZ());
                    totalPieces++;
                }

                int tileCountPieces = totalPieces - tileStart;
                outTileMetaW[t] = (tileStart & 0xFFFF) | ((tileCountPieces & 0xFFFF) << 16);
            }
            return totalPieces;
        }
    }

    // ---------------------------------------------------------------------------------------------
    // StructureSet Providers (100% Thread-Safe, Region-Cached)
    // ---------------------------------------------------------------------------------------------

    private abstract static class StructureSetProvider {
        protected final Holder<StructureSet> structureSetHolder;
        protected final RandomSpreadStructurePlacement placement;
        protected final long worldSeed;
        protected final ChunkGeneratorStructureState structureState;
        private final ConcurrentHashMap<Long, List<PlacedLandmarkPiece>> regionCache = new ConcurrentHashMap<>();

        StructureSetProvider(
                Holder<StructureSet> structureSetHolder,
                RandomSpreadStructurePlacement placement,
                long worldSeed,
                ChunkGeneratorStructureState structureState
        ) {
            this.structureSetHolder = structureSetHolder;
            this.placement = placement;
            this.worldSeed = worldSeed;
            this.structureState = structureState;
        }

        abstract Set<StructureFamily> families();

        abstract int enableMask();

        abstract int maxReachBlocks();

        /** Maximum LOD blockStep at which this structure provider is evaluated (avoids sub-pixel CPU stalls on Detail 3-4). */
        int maxBlockStep() {
            return MAX_STRUCTURE_BLOCK_STEP;
        }

        int spacingChunks() {
            return placement.spacing();
        }

        ChunkPos getPotentialChunkForRegion(int regionX, int regionZ) {
            return placement.getPotentialStructureChunk(
                    worldSeed, regionX * placement.spacing(), regionZ * placement.spacing());
        }

        boolean isRegionCached(int regionX, int regionZ) {
            long key = (((long) regionX) << 32) | (regionZ & 0xFFFFFFFFL);
            return regionCache.containsKey(key);
        }

        List<PlacedLandmarkPiece> getForRegion(int regionX, int regionZ) {
            long key = (((long) regionX) << 32) | (regionZ & 0xFFFFFFFFL);
            List<PlacedLandmarkPiece> cached = regionCache.get(key);
            if (cached != null) {
                return cached;
            }
            if (regionCache.size() >= MAX_REGION_CACHE_ENTRIES) {
                // Evict ~25% of entries instead of wiping the entire cache (avoids sudden stutter cliffs)
                int toEvict = MAX_REGION_CACHE_ENTRIES >>> 2;
                int evicted = 0;
                for (Long k : regionCache.keySet()) {
                    if (evicted++ >= toEvict) break;
                    regionCache.remove(k);
                }
            }
            return regionCache.computeIfAbsent(key, k -> computeRegion(regionX, regionZ));
        }

        protected abstract List<PlacedLandmarkPiece> computeRegion(int regionX, int regionZ);
    }

    /** End Cities & End Ships — reuses our verified 100% thread-safe EndCityStructureCompiler solver. */
    private static final class EndCityProvider extends StructureSetProvider {
        private static final Set<StructureFamily> FAMILIES = EnumSet.of(StructureFamily.END_CITY);
        private final StructureTemplate[] templates;
        private final NoiseBiomeResolver biomeResolver;
        private final NoiseBasedChunkGenerator heightGen;
        private final LevelHeightAccessor heightAccessor;
        private final RandomState randomState;

        EndCityProvider(
                Holder<StructureSet> setHolder,
                RandomSpreadStructurePlacement placement,
                StructureTemplate[] templates,
                long worldSeed,
                NoiseBiomeResolver biomeResolver,
                NoiseBasedChunkGenerator heightGen,
                LevelHeightAccessor heightAccessor,
                RandomState randomState,
                ChunkGeneratorStructureState structureState
        ) {
            super(setHolder, placement, worldSeed, structureState);
            this.templates = templates;
            this.biomeResolver = biomeResolver;
            this.heightGen = heightGen;
            this.heightAccessor = heightAccessor;
            this.randomState = randomState;
        }

        @Override Set<StructureFamily> families() { return FAMILIES; }
        @Override int enableMask() { return MASK_END_LANDMARKS; }
        @Override int maxReachBlocks() { return 176; }

        @Override
        protected List<PlacedLandmarkPiece> computeRegion(int regionX, int regionZ) {
            ChunkPos chunkPos = getPotentialChunkForRegion(regionX, regionZ);
            int cx = chunkPos.x();
            int cz = chunkPos.z();
            if (structureSetHolder != null && !placement.isStructureChunk(structureState, cx, cz)) {
                return List.of();
            }
            int startX = chunkPos.getBlockX(7);
            int startZ = chunkPos.getBlockZ(7);

            Holder<Biome> biome = biomeResolver.getNoiseBiome(QuartPos.fromBlock(startX), 15, QuartPos.fromBlock(startZ));
            if (structureSetHolder != null && !structureSetHolder.value().structures().isEmpty()) {
                Structure st = structureSetHolder.value().structures().getFirst().structure().value();
                if (!matchesStructureBiomes(st, biome)) {
                    return List.of();
                }
            }

            WorldgenRandom random = new WorldgenRandom(new LegacyRandomSource(0L));
            random.setLargeFeatureSeed(worldSeed, cx, cz);
            Rotation rotation = Rotation.getRandom(random);

            int dx = 5, dz = 5;
            if (rotation == Rotation.CLOCKWISE_90) dx = -5;
            else if (rotation == Rotation.CLOCKWISE_180) { dx = -5; dz = -5; }
            else if (rotation == Rotation.COUNTERCLOCKWISE_90) dz = -5;

            int h0 = heightGen.getFirstOccupiedHeight(startX, startZ, Heightmap.Types.WORLD_SURFACE_WG, heightAccessor, randomState);
            int h1 = heightGen.getFirstOccupiedHeight(startX, startZ + dz, Heightmap.Types.WORLD_SURFACE_WG, heightAccessor, randomState);
            int h2 = heightGen.getFirstOccupiedHeight(startX + dx, startZ, Heightmap.Types.WORLD_SURFACE_WG, heightAccessor, randomState);
            int h3 = heightGen.getFirstOccupiedHeight(startX + dx, startZ + dz, Heightmap.Types.WORLD_SURFACE_WG, heightAccessor, randomState);
            int lowestY = Math.min(Math.min(h0, h1), Math.min(h2, h3));
            if (lowestY < 60) {
                return List.of();
            }

            List<EndCityStructureCompiler.PlacedPiece> raw = EndCityStructureCompiler.generatePiecesThreadSafe(
                    templates, new BlockPos(startX, lowestY, startZ), rotation, random);
            List<PlacedLandmarkPiece> out = new ArrayList<>(raw.size());
            for (var p : raw) {
                out.add(new PlacedLandmarkPiece(
                        StructureFamily.END_CITY,
                        p.templateId(),
                        p.origin(),
                        p.rotation(),
                        Mirror.NONE,
                        p.overwrite(),
                        p.boundingBox(),
                        0,
                        FOUNDATION_NONE,
                        StructureFamily.END_CITY.priority
                ));
            }
            return List.copyOf(out);
        }
    }

    /** Ocean Monuments — exact Deep Ocean + 29-block surrounding check + baked 58x23x58 prismarine atlas template. */
    private static final class OceanMonumentProvider extends StructureSetProvider {
        private static final Set<StructureFamily> FAMILIES = EnumSet.of(StructureFamily.OCEAN_MONUMENT);
        private final int monumentTplId;
        private final HolderLookup.Provider registryAccess;
        private final NoiseBasedChunkGenerator heightGen;
        private final BiomeSource biomeSource;
        private final NoiseBiomeResolver biomeResolver;
        private final RandomState randomState;
        private final StructureTemplateManager templateManager;
        private final LevelHeightAccessor heightAccessor;
        private final int foundationBlockId;

        OceanMonumentProvider(
                Holder<StructureSet> setHolder,
                RandomSpreadStructurePlacement placement,
                int monumentTplId,
                long worldSeed,
                HolderLookup.Provider registryAccess,
                NoiseBasedChunkGenerator heightGen,
                BiomeSource biomeSource,
                NoiseBiomeResolver biomeResolver,
                RandomState randomState,
                StructureTemplateManager templateManager,
                LevelHeightAccessor heightAccessor,
                ChunkGeneratorStructureState structureState,
                int foundationBlockId
        ) {
            super(setHolder, placement, worldSeed, structureState);
            this.monumentTplId = monumentTplId;
            this.registryAccess = registryAccess;
            this.heightGen = heightGen;
            this.biomeSource = biomeSource;
            this.biomeResolver = biomeResolver;
            this.randomState = randomState;
            this.templateManager = templateManager;
            this.heightAccessor = heightAccessor;
            this.foundationBlockId = foundationBlockId;
        }

        @Override Set<StructureFamily> families() { return FAMILIES; }
        @Override int enableMask() { return MASK_OVERWORLD_LANDMARKS; }
        @Override int maxReachBlocks() { return 64; }

        @Override
        protected List<PlacedLandmarkPiece> computeRegion(int regionX, int regionZ) {
            ChunkPos chunkPos = getPotentialChunkForRegion(regionX, regionZ);
            if (!placement.isStructureChunk(structureState, chunkPos.x(), chunkPos.z())) {
                return List.of();
            }
            Structure structure = structureSetHolder.value().structures().getFirst().structure().value();

            // 1. Fast center Deep Ocean check (rejects ~90% of regions in 1 biome lookup!)
            int centerX = chunkPos.getBlockX(9);
            int centerZ = chunkPos.getBlockZ(9);
            int seaLevel = heightGen.getSeaLevel();
            Holder<Biome> centerBiome = biomeResolver.getNoiseBiome(
                    QuartPos.fromBlock(centerX), QuartPos.fromBlock(seaLevel), QuartPos.fromBlock(centerZ));
            if (!matchesStructureBiomes(structure, centerBiome)) {
                return List.of();
            }

            // 2. Exact OceanMonumentStructure 29-block surrounding ocean/river biome check
            Set<Holder<Biome>> surrounding = biomeResolver.getBiomesWithin(centerX, seaLevel, centerZ, 29);
            for (Holder<Biome> b : surrounding) {
                if (!matchesBiomeTag(b, BiomeTags.REQUIRED_OCEAN_MONUMENT_SURROUNDING)) {
                    return List.of();
                }
            }

            // 3. Exact OceanMonumentStructure.createTopPiece coordinates & orientation
            WorldgenRandom rng = new WorldgenRandom(new LegacyRandomSource(0L));
            rng.setLargeFeatureSeed(worldSeed, chunkPos.x(), chunkPos.z());
            Direction dir = Direction.Plane.HORIZONTAL.getRandomDirection(rng);
            int minX = chunkPos.getMinBlockX() - 29;
            int minZ = chunkPos.getMinBlockZ() - 29;
            BoundingBox bb = new BoundingBox(minX, 39, minZ, minX + 57, 61, minZ + 57);
            PieceOrientation orient = ProceduralStructureBaker.orientFromBoundingBox(bb, dir);
            return List.of(new PlacedLandmarkPiece(
                    StructureFamily.OCEAN_MONUMENT,
                    monumentTplId,
                    orient.origin(),
                    orient.rotation(),
                    orient.mirror(),
                    true,
                    bb,
                    foundationBlockId,
                    FOUNDATION_MEDIUM,
                    StructureFamily.OCEAN_MONUMENT.priority
            ));
        }
    }

    /** Desert Pyramids & Jungle Temples — exact SinglePieceStructure placement + terrain grounding + baked templates. */
    private static final class ScatteredLandmarkProvider extends StructureSetProvider {
        private final StructureFamily family;
        private final Set<StructureFamily> familySet;
        private final int templateId;
        private final int width;
        private final int height;
        private final int depth;
        private final boolean groundToLowest;
        private final int foundationBlockId;
        private final int foundationDepthCode;
        private final HolderLookup.Provider registryAccess;
        private final NoiseBasedChunkGenerator heightGen;
        private final BiomeSource biomeSource;
        private final NoiseBiomeResolver biomeResolver;
        private final RandomState randomState;
        private final StructureTemplateManager templateManager;
        private final LevelHeightAccessor heightAccessor;

        ScatteredLandmarkProvider(
                StructureFamily family,
                Holder<StructureSet> setHolder,
                RandomSpreadStructurePlacement placement,
                int templateId,
                int width,
                int height,
                int depth,
                boolean groundToLowest,
                int foundationBlockId,
                int foundationDepthCode,
                long worldSeed,
                HolderLookup.Provider registryAccess,
                NoiseBasedChunkGenerator heightGen,
                BiomeSource biomeSource,
                NoiseBiomeResolver biomeResolver,
                RandomState randomState,
                StructureTemplateManager templateManager,
                LevelHeightAccessor heightAccessor,
                ChunkGeneratorStructureState structureState
        ) {
            super(setHolder, placement, worldSeed, structureState);
            this.family = family;
            this.familySet = EnumSet.of(family);
            this.templateId = templateId;
            this.width = width;
            this.height = height;
            this.depth = depth;
            this.groundToLowest = groundToLowest;
            this.foundationBlockId = foundationBlockId;
            this.foundationDepthCode = foundationDepthCode;
            this.registryAccess = registryAccess;
            this.heightGen = heightGen;
            this.biomeSource = biomeSource;
            this.biomeResolver = biomeResolver;
            this.randomState = randomState;
            this.templateManager = templateManager;
            this.heightAccessor = heightAccessor;
        }

        @Override Set<StructureFamily> families() { return familySet; }
        @Override int enableMask() { return family.enableBit; }
        @Override int maxReachBlocks() { return 48; }
        @Override int maxBlockStep() { return 4; } // Pyramids/Temples (12-21 blocks) are sub-pixel at Detail 3+

        @Override
        protected List<PlacedLandmarkPiece> computeRegion(int regionX, int regionZ) {
            ChunkPos chunkPos = getPotentialChunkForRegion(regionX, regionZ);
            if (!placement.isStructureChunk(structureState, chunkPos.x(), chunkPos.z())) {
                return List.of();
            }
            Structure structure = structureSetHolder.value().structures().getFirst().structure().value();

            // Fast 2D surface-biome pre-rejection using chunkSurfaceLevel (avoids 3D density column
            // march on ~90% of candidate regions while still avoiding underground cave biomes).
            int cx = chunkPos.getMiddleBlockX();
            int cz = chunkPos.getMiddleBlockZ();
            int surfY = fastApproxSurfaceY(heightGen, heightAccessor, randomState, cx, cz);
            Holder<Biome> centerBiome = biomeResolver.getNoiseBiome(
                    QuartPos.fromBlock(cx), QuartPos.fromBlock(surfY), QuartPos.fromBlock(cz));
            if (!matchesStructureBiomes(structure, centerBiome)) {
                return List.of();
            }

            Climate.Sampler sampler = randomState.createClimateSampler(SamplerContext.builder().enableCaches().build());
            Structure.GenerationContext ctx = new Structure.GenerationContext(
                    registryAccess, heightGen, biomeSource, sampler, randomState,
                    templateManager, worldSeed, chunkPos, heightAccessor, b -> matchesStructureBiomes(structure, b));
            Optional<Structure.GenerationStub> stubOpt = structure.findValidGenerationPoint(ctx);
            if (stubOpt.isEmpty()) {
                return List.of();
            }

            PiecesContainer container = stubOpt.get().getPiecesBuilder().build();
            if (container.pieces().isEmpty()) {
                return List.of();
            }
            StructurePiece piece = container.pieces().getFirst();
            BoundingBox rawBb = piece.getBoundingBox();

            // Ground cleanly onto terrain surface (mirrors ScatteredFeaturePiece.updateHeightPositionToLowest/AverageGroundHeight)
            int groundedY = computeGroundedY(rawBb);
            int dy = groundedY - rawBb.minY();
            BoundingBox finalBb = dy == 0 ? rawBb : rawBb.moved(0, dy, 0);

            PieceOrientation orient = ProceduralStructureBaker.orientFromBoundingBox(finalBb, piece.getOrientation());
            return List.of(new PlacedLandmarkPiece(
                    family,
                    templateId,
                    orient.origin(),
                    orient.rotation(),
                    orient.mirror(),
                    true,
                    finalBb,
                    foundationBlockId,
                    foundationDepthCode,
                    family.priority
            ));
        }

        private int computeGroundedY(BoundingBox bb) {
            int sea = heightGen.getSeaLevel();
            int minX = bb.minX();
            int maxX = bb.maxX();
            int minZ = bb.minZ();
            int maxZ = bb.maxZ();
            int midX = (minX + maxX) >> 1;
            int midZ = (minZ + maxZ) >> 1;

            int[] xs = {minX, midX, maxX};
            int[] zs = {minZ, midZ, maxZ};
            int lowest = Integer.MAX_VALUE;
            int sum = 0;
            int cnt = 0;
            for (int x : xs) {
                for (int z : zs) {
                    int h = heightGen.getFirstOccupiedHeight(x, z, Heightmap.Types.WORLD_SURFACE_WG, heightAccessor, randomState);
                    lowest = Math.min(lowest, h);
                    sum += h;
                    cnt++;
                }
            }
            if (groundToLowest) {
                // DesertPyramidPiece calls updateHeightPositionToLowestGroundHeight(-random.nextInt(3))
                return Math.max(sea - 1, lowest - 1);
            } else {
                // JungleTemplePiece calls updateAverageGroundHeight(0), averaging (firstOccupiedHeight + 1)
                return Math.max(sea - 1, (sum + cnt) / Math.max(1, cnt));
            }
        }
    }

    /** Woodland Mansions — exact thread-safe WoodlandMansionStructure + WoodlandMansionPieces + cobblestone skirts. */
    private static final class WoodlandMansionProvider extends StructureSetProvider {
        private static final Set<StructureFamily> FAMILIES = EnumSet.of(StructureFamily.WOODLAND_MANSION);
        private final Map<String, Integer> templateKeyToId;
        private final HolderLookup.Provider registryAccess;
        private final NoiseBasedChunkGenerator heightGen;
        private final BiomeSource biomeSource;
        private final NoiseBiomeResolver biomeResolver;
        private final RandomState randomState;
        private final StructureTemplateManager templateManager;
        private final LevelHeightAccessor heightAccessor;
        private final int foundationBlockId;

        WoodlandMansionProvider(
                Holder<StructureSet> setHolder,
                RandomSpreadStructurePlacement placement,
                Map<String, Integer> templateKeyToId,
                long worldSeed,
                HolderLookup.Provider registryAccess,
                NoiseBasedChunkGenerator heightGen,
                BiomeSource biomeSource,
                NoiseBiomeResolver biomeResolver,
                RandomState randomState,
                StructureTemplateManager templateManager,
                LevelHeightAccessor heightAccessor,
                ChunkGeneratorStructureState structureState,
                int foundationBlockId
        ) {
            super(setHolder, placement, worldSeed, structureState);
            this.templateKeyToId = templateKeyToId;
            this.registryAccess = registryAccess;
            this.heightGen = heightGen;
            this.biomeSource = biomeSource;
            this.biomeResolver = biomeResolver;
            this.randomState = randomState;
            this.templateManager = templateManager;
            this.heightAccessor = heightAccessor;
            this.foundationBlockId = foundationBlockId;
        }

        @Override Set<StructureFamily> families() { return FAMILIES; }
        @Override int enableMask() { return MASK_OVERWORLD_LANDMARKS; }
        @Override int maxReachBlocks() { return 128; }

        @Override
        protected List<PlacedLandmarkPiece> computeRegion(int regionX, int regionZ) {
            ChunkPos chunkPos = getPotentialChunkForRegion(regionX, regionZ);
            if (!placement.isStructureChunk(structureState, chunkPos.x(), chunkPos.z())) {
                return List.of();
            }
            Structure structure = structureSetHolder.value().structures().getFirst().structure().value();

            // Fast 2D Dark Forest pre-check via chunkSurfaceLevel (avoids 3D height march on rejects)
            int startX = chunkPos.getBlockX(7);
            int startZ = chunkPos.getBlockZ(7);
            int surfY = fastApproxSurfaceY(heightGen, heightAccessor, randomState, startX, startZ);
            Holder<Biome> centerBiome = biomeResolver.getNoiseBiome(
                    QuartPos.fromBlock(startX), QuartPos.fromBlock(surfY), QuartPos.fromBlock(startZ));
            if (!matchesStructureBiomes(structure, centerBiome)) {
                return List.of();
            }

            Climate.Sampler sampler = randomState.createClimateSampler(SamplerContext.builder().enableCaches().build());
            Structure.GenerationContext ctx = new Structure.GenerationContext(
                    registryAccess, heightGen, biomeSource, sampler, randomState,
                    templateManager, worldSeed, chunkPos, heightAccessor, b -> matchesStructureBiomes(structure, b));
            Optional<Structure.GenerationStub> stubOpt = structure.findValidGenerationPoint(ctx);
            if (stubOpt.isEmpty()) {
                return List.of();
            }

            PiecesContainer container = stubOpt.get().getPiecesBuilder().build();
            List<StructurePiece> rawPieces = container.pieces();
            if (rawPieces.isEmpty()) {
                return List.of();
            }

            int mansionMinY = Integer.MAX_VALUE;
            for (StructurePiece sp : rawPieces) {
                mansionMinY = Math.min(mansionMinY, sp.getBoundingBox().minY());
            }

            List<PlacedLandmarkPiece> out = new ArrayList<>(rawPieces.size());
            for (StructurePiece sp : rawPieces) {
                if (!(sp instanceof TemplateStructurePiece tsp)) {
                    continue;
                }
                String tplKey = resolveTemplateKey(tsp);
                Integer tid = templateKeyToId.get(tplKey);
                if (tid == null) {
                    continue;
                }
                BoundingBox bb = tsp.getBoundingBox();
                // Cobblestone foundation skirt on ground-floor mansion pieces (matches WoodlandMansionStructure.afterPlace)
                boolean isGroundFloor = bb.minY() <= mansionMinY + 2;
                out.add(new PlacedLandmarkPiece(
                        StructureFamily.WOODLAND_MANSION,
                        tid,
                        tsp.templatePosition(),
                        tsp.placeSettings().getRotation(),
                        tsp.placeSettings().getMirror(),
                        true,
                        bb,
                        isGroundFloor ? foundationBlockId : 0,
                        isGroundFloor ? FOUNDATION_MEDIUM : FOUNDATION_NONE,
                        StructureFamily.WOODLAND_MANSION.priority
                ));
            }
            return List.copyOf(out);
        }

        private static final Field TEMPLATE_NAME_FIELD = resolveTemplateNameField();

        private static Field resolveTemplateNameField() {
            try {
                Field f = TemplateStructurePiece.class.getDeclaredField("templateName");
                f.setAccessible(true);
                return f;
            } catch (Throwable ignored) {
                return null;
            }
        }

        private static String resolveTemplateKey(TemplateStructurePiece tsp) {
            if (tsp instanceof WoodlandMansionPieces.WoodlandMansionPiece && TEMPLATE_NAME_FIELD != null) {
                try {
                    String name = (String) TEMPLATE_NAME_FIELD.get(tsp);
                    if (name != null) {
                        return Identifier.withDefaultNamespace("woodland_mansion/" + name).toString();
                    }
                } catch (Throwable ignored) {
                }
            }
            return "";
        }
    }

    /**
     * Jigsaw StructureSet provider (Pillager Outposts and Villages), supporting exact weighted
     * multi-structure selection (Plains/Desert/Savanna/Snowy/Taiga villages), frequency reduction,
     * and exclusion zones (Pillager Outpost 10-chunk Village exclusion).
     */
    private static final class JigsawSetProvider extends StructureSetProvider {
        private final StructureFamily family;
        private final Set<StructureFamily> familySet;
        private final Map<String, Integer> templateKeyToId;
        private final int maxReach;
        private final boolean includeTerrainMatching;
        private final int defaultFoundationBlk;
        private final int altFoundationBlk;
        private final int dirtFoundationBlk;
        private final int foundationDepthCode;
        private final HolderLookup.Provider registryAccess;
        private final NoiseBasedChunkGenerator heightGen;
        private final BiomeSource biomeSource;
        private final NoiseBiomeResolver biomeResolver;
        private final RandomState randomState;
        private final StructureTemplateManager templateManager;
        private final LevelHeightAccessor heightAccessor;

        JigsawSetProvider(
                StructureFamily family,
                Holder<StructureSet> setHolder,
                RandomSpreadStructurePlacement placement,
                Map<String, Integer> templateKeyToId,
                int maxReach,
                boolean includeTerrainMatching,
                int defaultFoundationBlk,
                int altFoundationBlk,
                int foundationDepthCode,
                long worldSeed,
                HolderLookup.Provider registryAccess,
                NoiseBasedChunkGenerator heightGen,
                BiomeSource biomeSource,
                NoiseBiomeResolver biomeResolver,
                RandomState randomState,
                StructureTemplateManager templateManager,
                LevelHeightAccessor heightAccessor,
                ChunkGeneratorStructureState structureState
        ) {
            this(family, setHolder, placement, templateKeyToId, maxReach, includeTerrainMatching,
                    defaultFoundationBlk, altFoundationBlk, foundationDepthCode, worldSeed,
                    registryAccess, heightGen, biomeSource, biomeResolver, randomState,
                    templateManager, heightAccessor, structureState, defaultFoundationBlk);
        }

        JigsawSetProvider(
                StructureFamily family,
                Holder<StructureSet> setHolder,
                RandomSpreadStructurePlacement placement,
                Map<String, Integer> templateKeyToId,
                int maxReach,
                boolean includeTerrainMatching,
                int defaultFoundationBlk,
                int altFoundationBlk,
                int foundationDepthCode,
                long worldSeed,
                HolderLookup.Provider registryAccess,
                NoiseBasedChunkGenerator heightGen,
                BiomeSource biomeSource,
                NoiseBiomeResolver biomeResolver,
                RandomState randomState,
                StructureTemplateManager templateManager,
                LevelHeightAccessor heightAccessor,
                ChunkGeneratorStructureState structureState,
                int dirtFoundationBlk
        ) {
            super(setHolder, placement, worldSeed, structureState);
            this.family = family;
            this.familySet = EnumSet.of(family);
            this.templateKeyToId = templateKeyToId;
            this.maxReach = maxReach;
            this.includeTerrainMatching = includeTerrainMatching;
            this.defaultFoundationBlk = defaultFoundationBlk;
            this.altFoundationBlk = altFoundationBlk;
            this.dirtFoundationBlk = dirtFoundationBlk;
            this.foundationDepthCode = foundationDepthCode;
            this.registryAccess = registryAccess;
            this.heightGen = heightGen;
            this.biomeSource = biomeSource;
            this.biomeResolver = biomeResolver;
            this.randomState = randomState;
            this.templateManager = templateManager;
            this.heightAccessor = heightAccessor;
        }

        @Override Set<StructureFamily> families() { return familySet; }
        @Override int enableMask() { return family.enableBit; }
        @Override int maxReachBlocks() { return maxReach; }
        @Override int maxBlockStep() { return 4; } // Villages & Outposts are small and CPU-heavy across 1024x1024 Detail 4 tiles

        @Override
        protected List<PlacedLandmarkPiece> computeRegion(int regionX, int regionZ) {
            ChunkPos chunkPos = getPotentialChunkForRegion(regionX, regionZ);
            if (!placement.isStructureChunk(structureState, chunkPos.x(), chunkPos.z())) {
                return List.of();
            }

            List<StructureSet.StructureSelectionEntry> entries = structureSetHolder.value().structures();
            if (entries.isEmpty()) {
                return List.of();
            }

            // Fast 2D center biome rejection across all entries in the set (avoids 3D height march)
            int midX = chunkPos.getMiddleBlockX();
            int midZ = chunkPos.getMiddleBlockZ();
            int surfY = fastApproxSurfaceY(heightGen, heightAccessor, randomState, midX, midZ);
            Holder<Biome> centerBiome = biomeResolver.getNoiseBiome(
                    QuartPos.fromBlock(midX), QuartPos.fromBlock(surfY), QuartPos.fromBlock(midZ));
            boolean anyBiomeMatch = false;
            for (var e : entries) {
                if (matchesStructureBiomes(e.structure().value(), centerBiome)) {
                    anyBiomeMatch = true;
                    break;
                }
            }
            if (!anyBiomeMatch) {
                return List.of();
            }

            // Exact vanilla StructureSet.tryGenerateStartInChunk weighted selection
            Climate.Sampler sampler = randomState.createClimateSampler(SamplerContext.builder().enableCaches().build());
            PiecesContainer container = null;
            Holder<Structure> chosenStructure = null;

            if (entries.size() == 1) {
                chosenStructure = entries.getFirst().structure();
                container = tryGenerateJigsawPieces(chosenStructure.value(), chunkPos, sampler);
            } else {
                List<StructureSet.StructureSelectionEntry> pool = new ArrayList<>(entries);
                WorldgenRandom selRng = new WorldgenRandom(new LegacyRandomSource(0L));
                selRng.setLargeFeatureSeed(worldSeed, chunkPos.x(), chunkPos.z());
                int totalWeight = 0;
                for (var e : pool) totalWeight += e.weight();
                while (!pool.isEmpty() && totalWeight > 0) {
                    int roll = selRng.nextInt(totalWeight);
                    int idx = 0;
                    for (var e : pool) {
                        roll -= e.weight();
                        if (roll < 0) break;
                        idx++;
                    }
                    var picked = pool.get(idx);
                    // Preserve exact selRng draw sequence while skipping expensive Jigsaw placement for
                    // village variants whose biome doesn't match this chunk's surface biome!
                    PiecesContainer candidate = matchesStructureBiomes(picked.structure().value(), centerBiome)
                            ? tryGenerateJigsawPieces(picked.structure().value(), chunkPos, sampler)
                            : null;
                    if (candidate != null) {
                        chosenStructure = picked.structure();
                        container = candidate;
                        break;
                    }
                    pool.remove(idx);
                    totalWeight -= picked.weight();
                }
            }

            if (container == null || container.pieces().isEmpty()) {
                return List.of();
            }

            boolean isDesertVillage = chosenStructure != null
                    && chosenStructure.is(BuiltinStructures.VILLAGE_DESERT);
            boolean isSavannaVillage = chosenStructure != null
                    && chosenStructure.is(BuiltinStructures.VILLAGE_SAVANNA);
            int baseFoundation = isDesertVillage ? altFoundationBlk
                    : (isSavannaVillage ? dirtFoundationBlk : defaultFoundationBlk);

            return extractJigsawPieces(
                    container.pieces(), family, templateKeyToId, includeTerrainMatching,
                    baseFoundation, foundationDepthCode, heightGen, heightAccessor, randomState);
        }

        private PiecesContainer tryGenerateJigsawPieces(Structure structure, ChunkPos chunkPos, Climate.Sampler sampler) {
            Structure.GenerationContext ctx = new Structure.GenerationContext(
                    registryAccess, heightGen, biomeSource, sampler, randomState,
                    templateManager, worldSeed, chunkPos, heightAccessor, b -> matchesStructureBiomes(structure, b));
            Optional<Structure.GenerationStub> stubOpt = structure.findValidGenerationPoint(ctx);
            if (stubOpt.isEmpty()) {
                return null;
            }
            PiecesContainer c = stubOpt.get().getPiecesBuilder().build();
            return c.pieces().isEmpty() ? null : c;
        }
    }

    /**
     * Unified Nether Complexes provider ({@code BuiltinStructureSets.NETHER_COMPLEXES}):
     * runs exact vanilla weighted selection between Nether Fortress (weight 2) and Bastion Remnant (weight 3)
     * in each 27x27-chunk region, using our 100% thread-safe {@link NetherFortressLayoutSolver} for
     * Fortresses and thread-safe {@code JigsawStructure} for Bastion Remnants.
     */
    private static final class NetherComplexProvider extends StructureSetProvider {
        private static final Set<StructureFamily> FAMILIES =
                EnumSet.of(StructureFamily.NETHER_FORTRESS, StructureFamily.BASTION_REMNANT);
        private final EnumMap<FortressPieceKind, Integer> fortressTemplateIds;
        private final Map<String, Integer> templateKeyToId;
        private final HolderLookup.Provider registryAccess;
        private final NoiseBasedChunkGenerator heightGen;
        private final BiomeSource biomeSource;
        private final NoiseBiomeResolver biomeResolver;
        private final RandomState randomState;
        private final StructureTemplateManager templateManager;
        private final LevelHeightAccessor heightAccessor;
        private final int fortressFoundationBlk;
        private final int bastionFoundationBlk;

        NetherComplexProvider(
                Holder<StructureSet> setHolder,
                RandomSpreadStructurePlacement placement,
                EnumMap<FortressPieceKind, Integer> fortressTemplateIds,
                Map<String, Integer> templateKeyToId,
                long worldSeed,
                HolderLookup.Provider registryAccess,
                NoiseBasedChunkGenerator heightGen,
                BiomeSource biomeSource,
                NoiseBiomeResolver biomeResolver,
                RandomState randomState,
                StructureTemplateManager templateManager,
                LevelHeightAccessor heightAccessor,
                ChunkGeneratorStructureState structureState,
                int fortressFoundationBlk,
                int bastionFoundationBlk
        ) {
            super(setHolder, placement, worldSeed, structureState);
            this.fortressTemplateIds = fortressTemplateIds;
            this.templateKeyToId = templateKeyToId;
            this.registryAccess = registryAccess;
            this.heightGen = heightGen;
            this.biomeSource = biomeSource;
            this.biomeResolver = biomeResolver;
            this.randomState = randomState;
            this.templateManager = templateManager;
            this.heightAccessor = heightAccessor;
            this.fortressFoundationBlk = fortressFoundationBlk;
            this.bastionFoundationBlk = bastionFoundationBlk;
        }

        @Override Set<StructureFamily> families() { return FAMILIES; }
        @Override int enableMask() { return MASK_NETHER_LANDMARKS; }
        @Override int maxReachBlocks() { return 144; }

        @Override
        protected List<PlacedLandmarkPiece> computeRegion(int regionX, int regionZ) {
            ChunkPos chunkPos = getPotentialChunkForRegion(regionX, regionZ);
            if (!placement.isStructureChunk(structureState, chunkPos.x(), chunkPos.z())) {
                return List.of();
            }

            List<StructureSet.StructureSelectionEntry> entries = structureSetHolder.value().structures();
            if (entries.isEmpty()) {
                return List.of();
            }

            // Exact vanilla StructureSet.tryGenerateStartInChunk weighted selection (Fortress 2 : Bastion 3)
            List<StructureSet.StructureSelectionEntry> pool = new ArrayList<>(entries);
            WorldgenRandom selRng = new WorldgenRandom(new LegacyRandomSource(0L));
            selRng.setLargeFeatureSeed(worldSeed, chunkPos.x(), chunkPos.z());
            int totalWeight = 0;
            for (var e : pool) totalWeight += e.weight();

            Climate.Sampler sampler = randomState.createClimateSampler(SamplerContext.builder().enableCaches().build());
            while (!pool.isEmpty() && totalWeight > 0) {
                int roll = selRng.nextInt(totalWeight);
                int idx = 0;
                for (var e : pool) {
                    roll -= e.weight();
                    if (roll < 0) break;
                    idx++;
                }
                var picked = pool.get(idx);
                Holder<Structure> stHolder = picked.structure();
                Structure st = stHolder.value();

                List<PlacedLandmarkPiece> generated;
                if (st instanceof NetherFortressStructure || stHolder.is(BuiltinStructures.FORTRESS)) {
                    generated = generateFortress(st, chunkPos);
                } else {
                    generated = generateBastion(st, chunkPos, sampler);
                }
                if (generated != null && !generated.isEmpty()) {
                    return generated;
                }
                pool.remove(idx);
                totalWeight -= picked.weight();
            }
            return List.of();
        }

        private List<PlacedLandmarkPiece> generateFortress(Structure fortressStructure, ChunkPos chunkPos) {
            // Exact NetherFortressStructure biome check at (minX, 64, minZ)
            int bx = chunkPos.getMinBlockX();
            int bz = chunkPos.getMinBlockZ();
            Holder<Biome> biome = biomeResolver.getNoiseBiome(
                    QuartPos.fromBlock(bx), QuartPos.fromBlock(64), QuartPos.fromBlock(bz));
            if (!matchesStructureBiomes(fortressStructure, biome)) {
                return List.of();
            }

            WorldgenRandom rng = new WorldgenRandom(new LegacyRandomSource(0L));
            rng.setLargeFeatureSeed(worldSeed, chunkPos.x(), chunkPos.z());
            List<NetherFortressLayoutSolver.FortressPiece> pieces =
                    NetherFortressLayoutSolver.generateThreadSafe(chunkPos, rng);
            List<PlacedLandmarkPiece> out = new ArrayList<>(pieces.size());
            for (var fp : pieces) {
                Integer tid = fortressTemplateIds.get(fp.kind());
                if (tid == null) continue;
                PieceOrientation orient = ProceduralStructureBaker.orientFromBoundingBox(fp.boundingBox(), fp.orientation());
                // All vanilla Nether Fortress pieces invoke fillColumnDown to support their floors/arches
                out.add(new PlacedLandmarkPiece(
                        StructureFamily.NETHER_FORTRESS,
                        tid,
                        orient.origin(),
                        orient.rotation(),
                        orient.mirror(),
                        true,
                        fp.boundingBox(),
                        fortressFoundationBlk,
                        FOUNDATION_DEEP,
                        StructureFamily.NETHER_FORTRESS.priority
                ));
            }
            return List.copyOf(out);
        }

        private List<PlacedLandmarkPiece> generateBastion(Structure bastionStructure, ChunkPos chunkPos, Climate.Sampler sampler) {
            // Fast biome pre-check (Bastions skip Basalt Deltas!)
            int bx = chunkPos.getMinBlockX();
            int bz = chunkPos.getMinBlockZ();
            Holder<Biome> biome = biomeResolver.getNoiseBiome(
                    QuartPos.fromBlock(bx), QuartPos.fromBlock(33), QuartPos.fromBlock(bz));
            if (!matchesStructureBiomes(bastionStructure, biome)) {
                return List.of();
            }

            Structure.GenerationContext ctx = new Structure.GenerationContext(
                    registryAccess, heightGen, biomeSource, sampler, randomState,
                    templateManager, worldSeed, chunkPos, heightAccessor, b -> matchesStructureBiomes(bastionStructure, b));
            Optional<Structure.GenerationStub> stubOpt = bastionStructure.findValidGenerationPoint(ctx);
            if (stubOpt.isEmpty()) {
                return List.of();
            }
            PiecesContainer container = stubOpt.get().getPiecesBuilder().build();
            if (container.pieces().isEmpty()) {
                return List.of();
            }
            return extractJigsawPieces(
                    container.pieces(), StructureFamily.BASTION_REMNANT, templateKeyToId,
                    true, bastionFoundationBlk, FOUNDATION_MEDIUM,
                    heightGen, heightAccessor, randomState);
        }
    }

    private static int fastApproxSurfaceY(
            NoiseBasedChunkGenerator heightGen,
            LevelHeightAccessor heightAccessor,
            RandomState randomState,
            int x,
            int z
    ) {
        int sea = heightGen.getSeaLevel();
        int maxY = heightAccessor.getMaxY() - 4;
        var chunkSurf = heightGen.generatorSettings().value().noiseRouter().chunkSurfaceLevel();
        int approx = (int) Math.floor(randomState.sampleBlockValueUncached(chunkSurf, x, 0, z)) + 8;
        return Math.max(sea, Math.min(maxY, approx));
    }

    private static List<PlacedLandmarkPiece> extractJigsawPieces(
            List<StructurePiece> rawPieces,
            StructureFamily family,
            Map<String, Integer> templateKeyToId,
            boolean includeTerrainMatching,
            int foundationBlockId,
            int foundationDepthCode,
            NoiseBasedChunkGenerator heightGen,
            LevelHeightAccessor heightAccessor,
            RandomState randomState
    ) {
        List<PlacedLandmarkPiece> out = new ArrayList<>(rawPieces.size());
        for (StructurePiece sp : rawPieces) {
            if (!(sp instanceof PoolElementStructurePiece pep)) {
                continue;
            }
            StructurePoolElement elem = pep.getElement();
            boolean isTerrainMatching = elem.getProjection() == StructureTemplatePool.Projection.TERRAIN_MATCHING;
            if (isTerrainMatching && !includeTerrainMatching) {
                continue;
            }

            List<Identifier> tplIds = new ArrayList<>(2);
            collectSingleTemplateLocations(elem, tplIds);
            if (tplIds.isEmpty()) {
                continue;
            }

            BlockPos origin = pep.getPosition();
            BoundingBox bb = pep.getBoundingBox();
            if (isTerrainMatching && family != StructureFamily.BASTION_REMNANT) {
                // GPU shader drapes terrainMatching pieces directly onto terrainTop - 1, so fast
                // 2D chunkSurfaceLevel keeps bounding boxes aligned without 20-40 CPU 3D height marches per village!
                int cx = (bb.minX() + bb.maxX()) >> 1;
                int cz = (bb.minZ() + bb.maxZ()) >> 1;
                int surfY = fastApproxSurfaceY(heightGen, heightAccessor, randomState, cx, cz) - 8;
                int dy = (surfY - pep.getGroundLevelDelta()) - origin.getY();
                if (Math.abs(dy) <= 24) {
                    origin = origin.offset(0, dy, 0);
                    bb = bb.moved(0, dy, 0);
                }
            }

            Rotation rot = pep.getRotation();
            for (Identifier tplLoc : tplIds) {
                String key = tplLoc.toString();
                Integer tid = templateKeyToId.get(key);
                if (tid == null) {
                    continue;
                }
                // Give iconic towers/town centers higher priority than small accessory pieces & streets
                int prio = family.priority;
                String path = tplLoc.getPath();
                boolean isStreetDrape = isTerrainMatching
                        && (path.contains("/streets") || path.contains("/terminators"));
                if (path.contains("watchtower") || path.contains("town_centers") || path.contains("starting_pieces")) {
                    prio += 15;
                } else if (isStreetDrape) {
                    prio -= 10;
                }
                boolean isAirCarve = path.contains("air_base") || path.contains("big_air");
                int fBlk = (isAirCarve || isStreetDrape) ? 0 : foundationBlockId;
                int fDepth = fBlk != 0 ? foundationDepthCode : FOUNDATION_NONE;
                boolean overwritePiece = !path.contains("overgrown") && !isStreetDrape;
                out.add(new PlacedLandmarkPiece(
                        family,
                        tid,
                        origin,
                        rot,
                        Mirror.NONE,
                        overwritePiece,
                        bb,
                        fBlk,
                        fDepth,
                        prio,
                        isStreetDrape
                ));
            }
        }
        return List.copyOf(out);
    }

    private static void collectSingleTemplateLocations(StructurePoolElement elem, List<Identifier> out) {
        if (elem instanceof SinglePoolElement spe) {
            Identifier loc = spe.getTemplateLocation();
            if (loc != null) {
                out.add(loc);
            }
        } else if (elem instanceof ListPoolElement lpe) {
            for (StructurePoolElement child : lpe.getElements()) {
                collectSingleTemplateLocations(child, out);
            }
        }
    }

    // ---------------------------------------------------------------------------------------------
    // Template Pool Discovery & Unified 3D-Mipmapped Voxel Atlas Builder
    // ---------------------------------------------------------------------------------------------

    private static void registerPoolTemplates(
            HolderLookup.Provider lookup,
            AtlasBuilder atlas,
            String pathPrefix,
            boolean includeTerrainMatching
    ) {
        Optional<? extends HolderLookup<StructureTemplatePool>> poolLookupOpt = lookup.lookup(Registries.TEMPLATE_POOL);
        if (poolLookupOpt.isEmpty()) {
            return;
        }
        Set<Identifier> discovered = new LinkedHashSet<>();
        poolLookupOpt.get().listElements().forEach(holder -> {
            Identifier poolId = holder.key().identifier();
            if (!poolId.getPath().startsWith(pathPrefix)) {
                return;
            }
            if (shouldSkipPoolPath(poolId.getPath(), includeTerrainMatching)) {
                return;
            }
            for (Pair<StructurePoolElement, Integer> pair : holder.value().getTemplates()) {
                StructurePoolElement elem = pair.getFirst();
                if (!includeTerrainMatching && elem.getProjection() == StructureTemplatePool.Projection.TERRAIN_MATCHING) {
                    continue;
                }
                List<Identifier> locs = new ArrayList<>(2);
                collectSingleTemplateLocations(elem, locs);
                for (Identifier loc : locs) {
                    if (!shouldSkipTemplatePath(loc.getPath())) {
                        discovered.add(loc);
                    }
                }
            }
        });
        for (Identifier loc : discovered) {
            atlas.registerNbtTemplate(loc);
        }
    }

    private static boolean shouldSkipPoolPath(String poolPath, boolean includeTerrainMatching) {
        if (poolPath.contains("/villagers") || poolPath.contains("/animals")
                || poolPath.contains("/zombie") || poolPath.contains("/mobs")
                || poolPath.contains("iron_golem") || poolPath.contains("cats")
                || poolPath.contains("camel")) {
            return true;
        }
        if (!includeTerrainMatching && (poolPath.contains("/streets")
                || poolPath.contains("/terminators") || poolPath.contains("/decays"))) {
            return true;
        }
        return false;
    }

    private static boolean shouldSkipTemplatePath(String tplPath) {
        return tplPath.contains("/animals/")
                || tplPath.contains("/villagers/")
                || tplPath.contains("/zombie/")
                || tplPath.contains("/mobs/")
                || tplPath.contains("iron_golem")
                || tplPath.contains("cat_")
                || tplPath.contains("camel_spawn")
                || tplPath.equals("bastion/blocks/air")
                || tplPath.startsWith("village/decays/");
    }

    private static final class AtlasBuilder {
        private record TemplateEntry(int sx, int sy, int sz, int[] mip0) {}

        private final StructureTemplateManager templateManager;
        private final ToIntFunction<BlockState> blockInterner;
        private final Map<String, Integer> keyToId = new LinkedHashMap<>();
        private final List<TemplateEntry> entries = new ArrayList<>(128);
        private final Map<Block, Integer> fenceBaseIds = new LinkedHashMap<>();
        private final BitSet fluidBlockIds = new BitSet();
        private int maxBlockId = 255;

        AtlasBuilder(StructureTemplateManager templateManager, ToIntFunction<BlockState> blockInterner) {
            this.templateManager = templateManager;
            this.blockInterner = blockInterner;
            this.fluidBlockIds.set(MaterialRuleGlslCompiler.BLOCK_ID_FLUID);
        }

        int templateCount() {
            return entries.size();
        }

        int[] fenceBaseIdsArray() {
            int[] out = new int[fenceBaseIds.size()];
            int i = 0;
            for (int base : fenceBaseIds.values()) {
                out[i++] = base;
            }
            return out;
        }

        private int getOrRegisterConnectedFenceId(FenceBlock fence, int mask) {
            int m = mask & 0xF;
            Integer existingBase = fenceBaseIds.get(fence);
            if (existingBase != null) {
                return existingBase >= 0 ? (existingBase + m) : internBlockTracked(fenceStateForMask(fence, m));
            }
            int base = internBlockTracked(fenceStateForMask(fence, 0));
            boolean contiguous = true;
            for (int k = 1; k < 16; k++) {
                int id = internBlockTracked(fenceStateForMask(fence, k));
                if (id != base + k) {
                    contiguous = false;
                }
            }
            if (contiguous) {
                fenceBaseIds.put(fence, base);
                return base + m;
            }
            fenceBaseIds.put(fence, -1);
            return internBlockTracked(fenceStateForMask(fence, m));
        }

        private static BlockState fenceStateForMask(FenceBlock fence, int mask) {
            return fence.defaultBlockState()
                    .setValue(CrossCollisionBlock.NORTH, (mask & 1) != 0)
                    .setValue(CrossCollisionBlock.EAST, (mask & 2) != 0)
                    .setValue(CrossCollisionBlock.SOUTH, (mask & 4) != 0)
                    .setValue(CrossCollisionBlock.WEST, (mask & 8) != 0);
        }

        private static boolean shouldFenceConnectTo(BlockState neighbor) {
            if (neighbor == null || neighbor.isAir()) {
                return false;
            }
            if (neighbor.is(Blocks.STRUCTURE_BLOCK) || neighbor.is(Blocks.STRUCTURE_VOID)
                    || neighbor.is(Blocks.BARRIER) || neighbor.is(Blocks.JIGSAW)) {
                return false;
            }
            Block b = neighbor.getBlock();
            if (b instanceof FenceBlock || b instanceof FenceGateBlock || b instanceof WallBlock) {
                return true;
            }
            return neighbor.isSolidRender();
        }

        private static int computeFenceMask(BlockState[] rawGrid, int sx, int sy, int szz, int lx, int ly, int lz, BlockState self) {
            int mask = 0;
            if (self.hasProperty(CrossCollisionBlock.NORTH) && self.getValue(CrossCollisionBlock.NORTH)) mask |= 1;
            if (self.hasProperty(CrossCollisionBlock.EAST) && self.getValue(CrossCollisionBlock.EAST)) mask |= 2;
            if (self.hasProperty(CrossCollisionBlock.SOUTH) && self.getValue(CrossCollisionBlock.SOUTH)) mask |= 4;
            if (self.hasProperty(CrossCollisionBlock.WEST) && self.getValue(CrossCollisionBlock.WEST)) mask |= 8;
            if (lz > 0 && shouldFenceConnectTo(rawGrid[(ly * szz + (lz - 1)) * sx + lx])) mask |= 1;
            if (lx + 1 < sx && shouldFenceConnectTo(rawGrid[(ly * szz + lz) * sx + (lx + 1)])) mask |= 2;
            if (lz + 1 < szz && shouldFenceConnectTo(rawGrid[(ly * szz + (lz + 1)) * sx + lx])) mask |= 4;
            if (lx > 0 && shouldFenceConnectTo(rawGrid[(ly * szz + lz) * sx + (lx - 1)])) mask |= 8;
            return mask;
        }

        Map<String, Integer> keyToIdView() {
            return keyToId;
        }

        int registerBakedTemplate(String key, BakedVoxelTemplate baked) {
            Integer existing = keyToId.get(key);
            if (existing != null) {
                return existing;
            }
            int sx = baked.sizeX();
            int sy = baked.sizeY();
            int sz = baked.sizeZ();
            int[] mip0 = new int[sx * sy * sz];
            BlockState[] voxels = baked.voxels();
            for (int ly = 0; ly < sy; ly++) {
                for (int lz = 0; lz < sz; lz++) {
                    for (int lx = 0; lx < sx; lx++) {
                        int i = (ly * sz + lz) * sx + lx;
                        BlockState st = voxels[i];
                        if (st == null) {
                            mip0[i] = VOXEL_KEEP;
                        } else if (st.isAir()) {
                            mip0[i] = MaterialRuleGlslCompiler.BLOCK_ID_AIR;
                        } else if (st.getBlock() instanceof FenceBlock fence) {
                            int mask = computeFenceMask(voxels, sx, sy, sz, lx, ly, lz, st);
                            mip0[i] = getOrRegisterConnectedFenceId(fence, mask);
                        } else {
                            int id = internBlockTracked(st);
                            mip0[i] = id;
                        }
                    }
                }
            }
            int id = entries.size();
            entries.add(new TemplateEntry(sx, sy, sz, mip0));
            keyToId.put(key, id);
            return id;
        }

        int registerLoadedTemplate(String key, StructureTemplate tpl) {
            Integer existing = keyToId.get(key);
            if (existing != null) {
                return existing;
            }
            TemplateEntry entry = extractTemplateVoxels(tpl);
            if (entry == null) {
                return -1;
            }
            int id = entries.size();
            entries.add(entry);
            keyToId.put(key, id);
            return id;
        }

        int registerNbtTemplate(Identifier id) {
            String key = id.toString();
            Integer existing = keyToId.get(key);
            if (existing != null) {
                return existing;
            }
            StructureTemplate tpl = loadTemplate(id, templateManager);
            if (tpl == null) {
                return -1;
            }
            return registerLoadedTemplate(key, tpl);
        }

        private int internBlockTracked(BlockState canonical) {
            int id = blockInterner.applyAsInt(canonical);
            if (id > maxBlockId) {
                maxBlockId = id;
            }
            if (canonical != null && (canonical.is(Blocks.WATER) || canonical.is(Blocks.LAVA))) {
                fluidBlockIds.set(id);
            }
            return id;
        }

        private TemplateEntry extractTemplateVoxels(StructureTemplate tpl) {
            Vec3i sz = tpl.getSize();
            int sx = sz.getX();
            int sy = sz.getY();
            int szz = sz.getZ();
            if (sx <= 0 || sy <= 0 || szz <= 0 || sx > 255 || sy > 255 || szz > 255) {
                return null;
            }
            int[] mip0 = new int[sx * sy * szz];
            Arrays.fill(mip0, VOXEL_KEEP);

            List<StructureTemplate.Palette> palettes = getTemplatePalettes(tpl);
            if (palettes != null && !palettes.isEmpty()) {
                List<StructureTemplate.StructureBlockInfo> blocks = palettes.getFirst().blocks();
                BlockState[] rawGrid = new BlockState[sx * sy * szz];
                for (int i = 0; i < blocks.size(); i++) {
                    StructureTemplate.StructureBlockInfo info = blocks.get(i);
                    BlockPos bp = info.pos();
                    int lx = bp.getX();
                    int ly = bp.getY();
                    int lz = bp.getZ();
                    if (lx < 0 || lx >= sx || ly < 0 || ly >= sy || lz < 0 || lz >= szz) {
                        continue;
                    }
                    rawGrid[(ly * szz + lz) * sx + lx] = info.state();
                }
                for (int i = 0; i < blocks.size(); i++) {
                    StructureTemplate.StructureBlockInfo info = blocks.get(i);
                    BlockPos bp = info.pos();
                    int lx = bp.getX();
                    int ly = bp.getY();
                    int lz = bp.getZ();
                    if (lx < 0 || lx >= sx || ly < 0 || ly >= sy || lz < 0 || lz >= szz) {
                        continue;
                    }
                    int idx = (ly * szz + lz) * sx + lx;
                    BlockState state = info.state();
                    if (state.is(Blocks.STRUCTURE_BLOCK) || state.is(Blocks.STRUCTURE_VOID) || state.is(Blocks.BARRIER)) {
                        mip0[idx] = VOXEL_KEEP;
                    } else if (state.is(Blocks.JIGSAW)) {
                        mip0[idx] = resolveJigsawFinalState(info.nbt());
                    } else if (state.isAir()) {
                        mip0[idx] = MaterialRuleGlslCompiler.BLOCK_ID_AIR;
                    } else if (state.getBlock() instanceof FenceBlock fence) {
                        int mask = computeFenceMask(rawGrid, sx, sy, szz, lx, ly, lz, state);
                        mip0[idx] = getOrRegisterConnectedFenceId(fence, mask);
                    } else {
                        mip0[idx] = internBlockTracked(state.getBlock().defaultBlockState());
                    }
                }
            }
            return new TemplateEntry(sx, sy, szz, mip0);
        }

        private int resolveJigsawFinalState(CompoundTag nbt) {
            if (nbt == null) {
                return MaterialRuleGlslCompiler.BLOCK_ID_AIR;
            }
            String raw = nbt.getStringOr("final_state", "minecraft:air");
            int bracket = raw.indexOf('[');
            String blockName = bracket >= 0 ? raw.substring(0, bracket) : raw;
            if (blockName.isEmpty() || blockName.equals("minecraft:air") || blockName.equals("minecraft:cave_air")) {
                return MaterialRuleGlslCompiler.BLOCK_ID_AIR;
            }
            if (blockName.equals("minecraft:structure_void") || blockName.equals("minecraft:empty")) {
                return VOXEL_KEEP;
            }
            Identifier parsed = Identifier.tryParse(blockName);
            if (parsed == null) {
                return MaterialRuleGlslCompiler.BLOCK_ID_AIR;
            }
            Block block = BuiltInRegistries.BLOCK.getValue(parsed);
            if (block == Blocks.AIR || block == Blocks.CAVE_AIR) {
                return MaterialRuleGlslCompiler.BLOCK_ID_AIR;
            }
            if (block == Blocks.STRUCTURE_VOID || block == Blocks.STRUCTURE_BLOCK) {
                return VOXEL_KEEP;
            }
            if (block instanceof FenceBlock fence) {
                return getOrRegisterConnectedFenceId(fence, 0);
            }
            return internBlockTracked(block.defaultBlockState());
        }

        int[] build() {
            int count = entries.size();
            int headerInts = count * MIP_LEVELS * 2;
            int[] header = new int[headerInts];

            // Pre-estimate u16 voxel capacity to avoid repeated ArrayList resizing
            int estVoxels = 0;
            for (TemplateEntry e : entries) {
                estVoxels += e.mip0.length + (e.mip0.length >> 2) + 64;
            }
            short[] u16Buf = new short[Math.max(1024, estVoxels)];
            int u16Len = 0;

            int[] hist = new int[Math.max(512, maxBlockId + 64)];
            int[] touched = new int[512];

            for (int t = 0; t < count; t++) {
                TemplateEntry e = entries.get(t);
                int sx = e.sx, sy = e.sy, szz = e.sz;
                int[] mip0 = e.mip0;

                for (int mip = 0; mip < MIP_LEVELS; mip++) {
                    int step = 1 << mip;
                    int mx = (sx + step - 1) / step;
                    int my = (sy + step - 1) / step;
                    int mz = (szz + step - 1) / step;
                    int mipCells = mx * my * mz;

                    int hdrIdx = (t * MIP_LEVELS + mip) * 2;
                    header[hdrIdx] = (mx & 0xFF) | ((my & 0xFF) << 8) | ((mz & 0xFF) << 16);
                    header[hdrIdx + 1] = u16Len;

                    if (u16Len + mipCells > u16Buf.length) {
                        u16Buf = Arrays.copyOf(u16Buf, Math.max(u16Buf.length * 2, u16Len + mipCells + 4096));
                    }

                    if (mip == 0) {
                        for (int i = 0; i < mip0.length; i++) {
                            u16Buf[u16Len++] = (short) (mip0[i] & 0xFFFF);
                        }
                    } else {
                        // Solid-priority majority-vote downsampling so roofs/walls stay hole-free at Detail 1..4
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
                                    int bestSolidId = VOXEL_KEEP;
                                    int bestSolidScore = 0;
                                    int bestFluidId = VOXEL_KEEP;
                                    int bestFluidScore = 0;
                                    for (int ly = y0; ly < y1; ly++) {
                                        for (int lz = z0; lz < z1; lz++) {
                                            int row = (ly * szz + lz) * sx;
                                            for (int lx = x0; lx < x1; lx++) {
                                                int v = mip0[row + lx];
                                                if (v == VOXEL_KEEP || v == MaterialRuleGlslCompiler.BLOCK_ID_AIR) {
                                                    continue;
                                                }
                                                boolean isFluid = fluidBlockIds.get(v);
                                                if (v < hist.length) {
                                                    if (hist[v] == 0 && touchedCount < touched.length) {
                                                        touched[touchedCount++] = v;
                                                    }
                                                    int c = ++hist[v];
                                                    if (isFluid) {
                                                        if (c > bestFluidScore) {
                                                            bestFluidScore = c;
                                                            bestFluidId = v;
                                                        }
                                                    } else if (c > bestSolidScore) {
                                                        bestSolidScore = c;
                                                        bestSolidId = v;
                                                    }
                                                } else if (isFluid) {
                                                    if (bestFluidId == VOXEL_KEEP) {
                                                        bestFluidId = v;
                                                        bestFluidScore = 1;
                                                    }
                                                } else if (bestSolidId == VOXEL_KEEP) {
                                                    bestSolidId = v;
                                                    bestSolidScore = 1;
                                                }
                                            }
                                        }
                                    }
                                    for (int k = 0; k < touchedCount; k++) {
                                        hist[touched[k]] = 0;
                                    }
                                    int bestId = (bestSolidId != VOXEL_KEEP) ? bestSolidId : bestFluidId;
                                    u16Buf[u16Len++] = (short) (bestId & 0xFFFF);
                                }
                            }
                        }
                    }
                }
            }

            int voxelInts = (u16Len + 1) / 2;
            int[] out = new int[headerInts + voxelInts];
            System.arraycopy(header, 0, out, 0, headerInts);
            for (int i = 0; i < u16Len; i += 2) {
                int lo = u16Buf[i] & 0xFFFF;
                int hi = (i + 1 < u16Len) ? (u16Buf[i + 1] & 0xFFFF) : VOXEL_KEEP;
                out[headerInts + (i >> 1)] = lo | (hi << 16);
            }
            return out;
        }
    }

    private static StructureTemplate loadTemplate(Identifier id, StructureTemplateManager tm) {
        if (tm != null && tm != FALLBACK_TEMPLATE_MANAGER) {
            try {
                StructureTemplate loaded = tm.get(id).orElse(null);
                if (loaded != null && loaded.getSize().getX() > 0) {
                    return loaded;
                }
            } catch (Throwable ignored) {
            }
        }
        SoftReference<StructureTemplate> ref = CLASSPATH_TEMPLATE_CACHE.get(id);
        StructureTemplate cached = ref != null ? ref.get() : null;
        if (cached != null) {
            return cached;
        }
        StructureTemplate loaded = loadTemplateFromClasspath(id);
        if (loaded != null) {
            CLASSPATH_TEMPLATE_CACHE.put(id, new SoftReference<>(loaded));
        }
        return loaded;
    }

    private static StructureTemplate loadTemplateFromClasspath(Identifier id) {
        String resourcePath = "data/" + id.getNamespace() + "/structure/" + id.getPath() + ".nbt";
        InputStream is = openResource(StructureTemplate.class.getClassLoader(), resourcePath);
        if (is == null) is = openResource(LandmarkStructureCompiler.class.getClassLoader(), resourcePath);
        if (is == null) is = openResource(Thread.currentThread().getContextClassLoader(), resourcePath);
        if (is == null) {
            return null;
        }
        try (InputStream stream = is) {
            CompoundTag rawTag = NbtIo.readCompressed(stream, NbtAccounter.unlimitedHeap());
            int dataVersion = NbtUtils.getDataVersion(rawTag, 500);
            int currentVersion = SharedConstants.getCurrentVersion().dataVersion().version();
            CompoundTag fixedTag = rawTag;
            if (dataVersion < currentVersion) {
                try {
                    fixedTag = DataFixTypes.STRUCTURE.updateToCurrentVersion(
                            DataFixers.getDataFixer(), rawTag, dataVersion);
                } catch (Throwable ignored) {
                    fixedTag = rawTag;
                }
            }
            return StructureTemplate.load(BuiltInRegistries.BLOCK, fixedTag);
        } catch (Throwable t) {
            DhParallelismMod.LOGGER.warn("Failed to read structure template {}: {}", resourcePath, t.getMessage());
            return null;
        }
    }

    private static InputStream openResource(ClassLoader cl, String path) {
        return cl != null ? cl.getResourceAsStream(path) : null;
    }

    private static boolean hasNetherBiomes(BiomeTreeCompiler.CompiledBiomes compiledBiomes) {
        for (Holder<Biome> h : compiledBiomes.biomePalette()) {
            String path = h.unwrapKey().map(k -> k.identifier().getPath()).orElse("");
            if (path.equals("nether_wastes") || path.equals("crimson_forest")
                    || path.equals("warped_forest") || path.equals("soul_sand_valley")
                    || path.equals("basalt_deltas")) {
                return true;
            }
        }
        return false;
    }

    private static final ConcurrentHashMap<TagKey<Biome>, Set<Identifier>> CLASSPATH_BIOME_TAG_CACHE =
            new ConcurrentHashMap<>();

    private static boolean matchesStructureBiomes(Structure structure, Holder<Biome> biome) {
        if (structure == null || biome == null) {
            return false;
        }
        HolderSet<Biome> biomes = structure.biomes();
        try {
            return biomes.contains(biome);
        } catch (UnsupportedOperationException | IllegalStateException unbound) {
            Optional<TagKey<Biome>> tagOpt = biomes.unwrapKey();
            if (tagOpt.isPresent()) {
                return matchesBiomeTagClasspath(biome, tagOpt.get());
            }
            return false;
        }
    }

    private static boolean matchesBiomeTag(Holder<Biome> biome, TagKey<Biome> tag) {
        if (biome == null || tag == null) {
            return false;
        }
        try {
            if (biome.is(tag)) {
                return true;
            }
            // In VanillaRegistries.createWorldLookup(), Holder.Reference.tags is unbound (throws or empty);
            // check if the holder has ANY bound tags before concluding false.
            if (biome.tags().findAny().isPresent()) {
                return false;
            }
        } catch (UnsupportedOperationException | IllegalStateException ignored) {
        }
        return matchesBiomeTagClasspath(biome, tag);
    }

    private static boolean matchesBiomeTagClasspath(Holder<Biome> biome, TagKey<Biome> tag) {
        Optional<ResourceKey<Biome>> keyOpt = biome.unwrapKey();
        if (keyOpt.isEmpty()) {
            return false;
        }
        Set<Identifier> members = resolveBiomeTagFromClasspath(tag);
        return members.contains(keyOpt.get().identifier());
    }

    private static Set<Identifier> resolveBiomeTagFromClasspath(TagKey<Biome> tag) {
        Set<Identifier> cached = CLASSPATH_BIOME_TAG_CACHE.get(tag);
        if (cached != null) {
            return cached;
        }
        Set<Identifier> resolved = new HashSet<>();
        Set<Identifier> visitedTags = new HashSet<>();
        expandBiomeTagRecursive(tag.location(), resolved, visitedTags);
        Set<Identifier> immutable = Set.copyOf(resolved);
        CLASSPATH_BIOME_TAG_CACHE.putIfAbsent(tag, immutable);
        return immutable;
    }

    private static void expandBiomeTagRecursive(Identifier tagId, Set<Identifier> outBiomes, Set<Identifier> visitedTags) {
        if (!visitedTags.add(tagId)) {
            return;
        }
        String path = "data/" + tagId.getNamespace() + "/tags/worldgen/biome/" + tagId.getPath() + ".json";
        InputStream is = openResource(StructureTemplate.class.getClassLoader(), path);
        if (is == null) is = openResource(LandmarkStructureCompiler.class.getClassLoader(), path);
        if (is == null) is = openResource(Thread.currentThread().getContextClassLoader(), path);
        if (is == null) {
            return;
        }
        try (InputStream stream = is;
             java.io.InputStreamReader reader = new java.io.InputStreamReader(stream, java.nio.charset.StandardCharsets.UTF_8)) {
            JsonObject obj = JsonParser.parseReader(reader).getAsJsonObject();
            JsonArray values = obj.getAsJsonArray("values");
            if (values == null) {
                return;
            }
            for (JsonElement elem : values) {
                String val;
                if (elem.isJsonPrimitive()) {
                    val = elem.getAsString();
                } else if (elem.isJsonObject() && elem.getAsJsonObject().has("id")) {
                    val = elem.getAsJsonObject().get("id").getAsString();
                } else {
                    continue;
                }
                if (val.startsWith("#")) {
                    Identifier nested = Identifier.tryParse(val.substring(1));
                    if (nested != null) {
                        expandBiomeTagRecursive(nested, outBiomes, visitedTags);
                    }
                } else {
                    Identifier biomeId = Identifier.tryParse(val);
                    if (biomeId != null) {
                        outBiomes.add(biomeId);
                    }
                }
            }
        } catch (Throwable t) {
            DhParallelismMod.LOGGER.warn("Failed to parse biome tag {}: {}", path, t.getMessage());
        }
    }

    private static boolean hasAnyMatchingBiome(StructureSet set, BiomeSource biomeSource) {
        Set<Holder<Biome>> possible = biomeSource.possibleBiomes();
        for (var entry : set.structures()) {
            Structure st = entry.structure().value();
            for (Holder<Biome> b : possible) {
                if (matchesStructureBiomes(st, b)) {
                    return true;
                }
            }
        }
        return false;
    }

    private static RandomSpreadStructurePlacement extractRandomSpread(
            Holder<StructureSet> holder,
            RandomSpreadStructurePlacement fallback
    ) {
        if (holder != null && holder.value().placement() instanceof RandomSpreadStructurePlacement rssp) {
            return rssp;
        }
        return fallback;
    }

    private static int rotationToIndex(Rotation rot) {
        return switch (rot) {
            case NONE -> 0;
            case CLOCKWISE_90 -> 1;
            case CLOCKWISE_180 -> 2;
            case COUNTERCLOCKWISE_90 -> 3;
        };
    }

    private static int mirrorToIndex(Mirror mirror) {
        return switch (mirror) {
            case NONE -> 0;
            case LEFT_RIGHT -> 1;
            case FRONT_BACK -> 2;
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

    /** Minimal classpath-backed {@link ResourceManager} for multiplayer seed mode & headless tests. */
    private static final class ClasspathStructureResourceManager implements ResourceManager {
        @Override
        public Set<String> getNamespaces() {
            return Set.of("minecraft");
        }

        @Override
        public Optional<Resource> getResource(Identifier id) {
            String path = "data/" + id.getNamespace() + "/" + id.getPath();
            ClassLoader cl = StructureTemplate.class.getClassLoader();
            if (cl.getResource(path) == null) {
                return Optional.empty();
            }
            return Optional.of(new Resource(null, () -> {
                InputStream in = openResource(cl, path);
                if (in == null) throw new FileNotFoundException(path);
                return in;
            }));
        }

        @Override
        public InputStream open(Identifier id) throws IOException {
            String path = "data/" + id.getNamespace() + "/" + id.getPath();
            InputStream is = openResource(StructureTemplate.class.getClassLoader(), path);
            if (is == null) is = openResource(LandmarkStructureCompiler.class.getClassLoader(), path);
            if (is == null) is = openResource(Thread.currentThread().getContextClassLoader(), path);
            if (is == null) {
                throw new FileNotFoundException("Structure resource not found on classpath: " + path);
            }
            return is;
        }

        @Override public List<Resource> getResourceStack(Identifier id) { return getResource(id).map(List::of).orElse(List.of()); }
        @Override public Map<Identifier, Resource> listResources(String dir, Selector selector) { return Map.of(); }
        @Override public Map<Identifier, List<Resource>> listResourceStacks(String dir, Selector selector) { return Map.of(); }
        @Override public Stream<PackResources> listPacks() { return Stream.empty(); }
    }

    /**
     * Emits the unified GLSL 450 landmark voxel-atlas lookup, piece AABB gather (with exact
     * {@code Rotation + Mirror} inverse transform and base-voxel foundation skirt detection),
     * and vertical block resolver.
     *
     * <p>Requires {@code structAtlas} ({@code binding = 5}) and {@code structPieces} ({@code binding = 6}).
     * When {@code tilePieceCount == 0}, exits immediately with zero VRAM reads.
     */
    public static String emitGlslHelpers(int templateCount) {
        return emitGlslHelpers(templateCount, new int[0]);
    }

    public static String emitGlslHelpers(int templateCount, int[] fenceBaseIds) {
        int headerInts = templateCount * MIP_LEVELS * 2;
        StringBuilder rotFn = new StringBuilder();
        rotFn.append("uint ecRotateConnectedBlock(uint blk, int rot, int mirror) {\n");
        if (fenceBaseIds != null && fenceBaseIds.length > 0) {
            rotFn.append("    if (rot == 0 && mirror == 0) return blk;\n");
            for (int base : fenceBaseIds) {
                if (base < 0) continue;
                rotFn.append("    if (blk >= ").append(base).append("u && blk < ").append(base + 16).append("u) {\n");
                rotFn.append("        uint m = blk - ").append(base).append("u;\n");
                rotFn.append("        if (mirror == 1) m = (m & 10u) | ((m & 1u) << 2u) | ((m & 4u) >> 2u);\n");
                rotFn.append("        else if (mirror == 2) m = (m & 5u) | ((m & 2u) << 2u) | ((m & 8u) >> 2u);\n");
                rotFn.append("        if (rot != 0) m = ((m << uint(rot)) | (m >> uint(4 - rot))) & 15u;\n");
                rotFn.append("        return ").append(base).append("u + m;\n");
                rotFn.append("    }\n");
            }
        }
        rotFn.append("    return blk;\n");
        rotFn.append("}\n");

        return """
                // --- Unified GPU Landmark Structure Voxel Atlas & Per-Column Rasterizer (Detail 0..4) ---
                const int EC_MIP_LEVELS = %d;
                const int EC_HEADER_INTS = %d;
                const uint EC_VOXEL_KEEP = 0xFFFFu;
                const int EC_MAX_COL_PIECES = 16;

                struct EndCityColPiece {
                    // Compact 12-byte packed layout (4.3x smaller than 13-int struct -> dramatically lower local stack/register pressure):
                    // w0: [0..10] originY+512, [11..18] sizeY, [19..28] foundationBotY, [29..30] mip, [31] overwrite
                    // w1: colVoxelBase = voxelBase + lz * mx + lx
                    // w2: [0..15] sliceStride (mx * mz), [16..27] foundationBlk, [28..29] rot, [30..31] mirror
                    uint w0;
                    uint w1;
                    uint w2;
                };

                %s

                uint ecReadAtlasU16(uint u16Idx) {
                    uint word = structAtlas.data[uint(EC_HEADER_INTS) + (u16Idx >> 1u)];
                    return ((u16Idx & 1u) == 0u) ? (word & 0xFFFFu) : (word >> 16u);
                }

                ivec2 ecInverseTransformXZ(int dx, int dz, int rot, int mirror) {
                    ivec2 r;
                    if (rot == 1) r = ivec2(dz, -dx);       // CLOCKWISE_90
                    else if (rot == 2) r = ivec2(-dx, -dz); // CLOCKWISE_180
                    else if (rot == 3) r = ivec2(-dz, dx);  // COUNTERCLOCKWISE_90
                    else r = ivec2(dx, dz);                 // NONE
                    if (mirror == 1) r.y = -r.y;            // Mirror.LEFT_RIGHT
                    else if (mirror == 2) r.x = -r.x;       // Mirror.FRONT_BACK
                    return r;
                }

                int ecMipForBlockStep(int blockStep) {
                    if (blockStep <= 1) return 0;
                    if (blockStep <= 2) return 1;
                    if (blockStep <= 4) return 2;
                    return 3;
                }

                int ecFoundationDepthForCode(int code) {
                    if (code == 1) return 8;
                    if (code == 2) return 20;
                    if (code == 3) return 48;
                    return 0;
                }

                // Reuses dead s_cellAux[0..15] (512-piece bitmask) and s_cellAux[16] (summary + >512 overflow flag)
                // after Section 2 cell interpolation completes -> ZERO extra shared memory in Overworld!
                void ecCullWorkgroupPieces(
                    int wgOriginX, int wgOriginZ, int blockStep,
                    int tilePieceStart, int tilePieceCount, int localIdx
                ) {
                    if (localIdx < 17) {
                        s_cellAux[localIdx] = 0u;
                    }
                    barrier();
                    if (tilePieceCount <= 0 || blockStep > %d) {
                        return;
                    }
                    int wgMaxX = wgOriginX + 8 * blockStep - 1;
                    int wgMaxZ = wgOriginZ + 8 * blockStep - 1;
                    for (int i = localIdx; i < tilePieceCount; i += 64) {
                        ivec4 p1 = structPieces.data[(tilePieceStart + i) * 2 + 1];
                        if (wgMaxX < p1.x || wgOriginX > p1.z || wgMaxZ < p1.y || wgOriginZ > p1.w) {
                            continue;
                        }
                        if (i < 512) {
                            uint w = uint(i) >> 5u;
                            atomicOr(s_cellAux[w], 1u << (uint(i) & 31u));
                            atomicOr(s_cellAux[16], 1u << w);
                        } else {
                            atomicOr(s_cellAux[16], 0x10000u);
                        }
                    }
                    barrier();
                }

                int ecGatherColumnPieces(
                    int wx, int wz, int blockStep, int terrainTop, int tilePieceStart, int tilePieceCount,
                    out EndCityColPiece hitPieces[EC_MAX_COL_PIECES],
                    out int outMinY, out int outMaxY
                ) {
                    int count = 0;
                    outMinY = WORLD_HEIGHT;
                    outMaxY = 0;
                    uint nonEmpty = s_cellAux[16];
                    if (tilePieceCount <= 0 || blockStep > %d || nonEmpty == 0u) {
                        return 0;
                    }
                    bool useBitmask = ((nonEmpty & 0x10000u) == 0u);
                    uint remWords = useBitmask ? (nonEmpty & 0xFFFFu) : 0u;
                    uint curBits = 0u;
                    int curWordBase = 0;
                    int linearIdx = 0;

                    int colMaxX = wx + blockStep - 1;
                    int colMaxZ = wz + blockStep - 1;
                    int colMidX = wx + (blockStep >> 1);
                    int colMidZ = wz + (blockStep >> 1);
                    int mip = ecMipForBlockStep(blockStep);

                    while (true) {
                        int i;
                        if (useBitmask) {
                            while (curBits == 0u) {
                                if (remWords == 0u) {
                                    return count;
                                }
                                int w = findLSB(remWords);
                                remWords &= remWords - 1u;
                                curBits = s_cellAux[w];
                                curWordBase = w << 5;
                            }
                            int b = findLSB(curBits);
                            curBits &= curBits - 1u;
                            i = curWordBase | b;
                        } else {
                            if (linearIdx >= tilePieceCount) {
                                return count;
                            }
                            i = linearIdx++;
                        }
                        int pBase = (tilePieceStart + i) * 2;
                        ivec4 p0 = structPieces.data[pBase];
                        ivec4 p1 = structPieces.data[pBase + 1];
                        if (colMaxX < p1.x || wx > p1.z || colMaxZ < p1.y || wz > p1.w) {
                            continue;
                        }
                        int flags = p0.w;
                        int tplId = flags & 0xFFF;
                        int rot = (flags >> 12) & 3;
                        int mirror = (flags >> 14) & 3;
                        bool overwrite = ((flags & 0x10000) != 0);
                        bool terrainMatching = ((flags & 0x20000) != 0);
                        uint fBlkRaw = uint((flags >> 18) & 0xFFF);
                        int fDepthCode = (flags >> 30) & 3;

                        uint hdr0 = structAtlas.data[(tplId * EC_MIP_LEVELS + 0) * 2];
                        int sx0 = int(hdr0 & 0xFFu);
                        int sy0 = int((hdr0 >> 8u) & 0xFFu);
                        int sz0 = int((hdr0 >> 16u) & 0xFFu);

                        int pSpanX = p1.z - p1.x + 1;
                        int pSpanZ = p1.w - p1.y + 1;
                        if (blockStep > 1) {
                            if (pSpanX >= blockStep && (colMidX < p1.x || colMidX > p1.z)) {
                                continue;
                            }
                            if (pSpanZ >= blockStep && (colMidZ < p1.y || colMidZ > p1.w)) {
                                continue;
                            }
                        }
                        int sx = (blockStep == 1) ? wx : clamp(colMidX, p1.x, p1.z);
                        int sz = (blockStep == 1) ? wz : clamp(colMidZ, p1.y, p1.w);
                        ivec2 loc = ecInverseTransformXZ(sx - p0.x, sz - p0.z, rot, mirror);
                        if (loc.x < 0 || loc.x >= sx0 || loc.y < 0 || loc.y >= sz0) {
                            continue;
                        }

                        uint hdrM = structAtlas.data[(tplId * EC_MIP_LEVELS + mip) * 2];
                        uint voxBase = structAtlas.data[(tplId * EC_MIP_LEVELS + mip) * 2 + 1];
                        int mx = int(hdrM & 0xFFu);
                        int my = int((hdrM >> 8u) & 0xFFu);
                        int mz = int((hdrM >> 16u) & 0xFFu);

                        int clx = min(loc.x >> mip, mx - 1);
                        int clz = min(loc.y >> mip, mz - 1);
                        int originRelY = terrainMatching
                                ? ((ENABLE_FLUID && !FLUID_IS_LAVA && terrainTop < SEA_LEVEL_REL)
                                    ? max(0, SEA_LEVEL_REL - 1)
                                    : max(0, terrainTop - 1))
                                : (p0.y - MIN_Y);

                        // Check whether this column has a solid bottom voxel before enabling a foundation skirt
                        uint fBlk = 0u;
                        int fBotY = originRelY;
                        if (!terrainMatching && fBlkRaw != 0u && fDepthCode > 0 && originRelY > 0) {
                            uint baseVox = ecReadAtlasU16(voxBase + uint(clz * mx + clx));
                            bool solidBase = (baseVox != EC_VOXEL_KEEP && baseVox != BLOCK_AIR && baseVox != BLOCK_FLUID);
                            if (!solidBase && my > 1 && mip == 0) {
                                uint baseVox1 = ecReadAtlasU16(voxBase + uint((mz + clz) * mx + clx));
                                solidBase = (baseVox1 != EC_VOXEL_KEEP && baseVox1 != BLOCK_AIR && baseVox1 != BLOCK_FLUID);
                            }
                            if (solidBase) {
                                fBlk = fBlkRaw;
                                fBotY = max(0, originRelY - ecFoundationDepthForCode(fDepthCode));
                            }
                        }

                        if (count < EC_MAX_COL_PIECES) {
                            uint pw0 = (uint(originRelY + 512) & 0x7FFu)
                                    | ((uint(sy0) & 0xFFu) << 11u)
                                    | ((uint(max(0, fBotY)) & 0x3FFu) << 19u)
                                    | ((uint(mip) & 3u) << 29u)
                                    | (overwrite ? 0x80000000u : 0u);
                            uint pw1 = voxBase + uint(clz * mx + clx);
                            uint pw2 = (uint(mx * mz) & 0xFFFFu)
                                    | ((fBlk & 0xFFFu) << 16u)
                                    | ((uint(rot) & 3u) << 28u)
                                    | ((uint(mirror) & 3u) << 30u);
                            hitPieces[count] = EndCityColPiece(pw0, pw1, pw2);
                            outMinY = min(outMinY, fBotY);
                            outMaxY = max(outMaxY, originRelY + sy0);
                            count++;
                        }
                    }
                    return count;
                }

                uint ecEvalAtRelY(
                    int relY, uint baseBlk,
                    int hitCount, EndCityColPiece hitPieces[EC_MAX_COL_PIECES]
                ) {
                    uint blk = baseBlk;
                    for (int i = 0; i < hitCount; i++) {
                        uint w0 = hitPieces[i].w0;
                        int originY = int(w0 & 0x7FFu) - 512;
                        int sizeY = int((w0 >> 11u) & 0xFFu);
                        int ly = relY - originY;
                        if (ly >= 0 && ly < sizeY) {
                            int mip = int((w0 >> 29u) & 3u);
                            uint w2 = hitPieces[i].w2;
                            uint u16Idx = hitPieces[i].w1 + uint(ly >> mip) * (w2 & 0xFFFFu);
                            uint v = ecReadAtlasU16(u16Idx);
                            if (v != EC_VOXEL_KEEP) {
                                if (v != BLOCK_AIR || ((w0 & 0x80000000u) != 0u)) {
                                    blk = ecRotateConnectedBlock(v, int((w2 >> 28u) & 3u), int((w2 >> 30u) & 3u));
                                }
                            }
                        } else {
                            uint fBlk = (hitPieces[i].w2 >> 16u) & 0xFFFu;
                            int fBotY = int((w0 >> 19u) & 0x3FFu);
                            if (fBlk != 0u && relY < originY && relY >= fBotY) {
                                if (blk == BLOCK_AIR || blk == BLOCK_FLUID) {
                                    blk = fBlk;
                                }
                            }
                        }
                    }
                    return blk;
                }

                bool ecIsOccupiedAtWorld(int wx, int wy, int wz, int tilePieceStart, int tilePieceCount) {
                    if (tilePieceCount <= 0) {
                        return false;
                    }
                    for (int i = 0; i < tilePieceCount; i++) {
                        int pBase = (tilePieceStart + i) * 2;
                        ivec4 p0 = structPieces.data[pBase];
                        ivec4 p1 = structPieces.data[pBase + 1];
                        if (wx < p1.x || wx > p1.z || wz < p1.y || wz > p1.w) {
                            continue;
                        }
                        int tplId = p0.w & 0xFFF;
                        uint hdr0 = structAtlas.data[(tplId * EC_MIP_LEVELS + 0) * 2];
                        int sy0 = int((hdr0 >> 8u) & 0xFFu);
                        if (wy >= p0.y - 1 && wy <= p0.y + sy0) {
                            return true;
                        }
                    }
                    return false;
                }
                """.formatted(MIP_LEVELS, headerInts, rotFn.toString(), MAX_STRUCTURE_BLOCK_STEP, MAX_STRUCTURE_BLOCK_STEP);
    }
}
