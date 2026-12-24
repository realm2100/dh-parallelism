package com.dhparallelism.compiler;

import com.dhparallelism.DhParallelismMod;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.util.RandomSource;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.LevelHeightAccessor;
import net.minecraft.world.level.WorldGenLevel;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.Mirror;
import net.minecraft.world.level.block.Rotation;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.ChunkAccess;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.chunk.ProtoChunk;
import net.minecraft.world.level.chunk.UpgradeData;
import net.minecraft.world.ticks.ProtoChunkTicks;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.level.levelgen.LegacyRandomSource;
import net.minecraft.world.level.levelgen.structure.BoundingBox;
import net.minecraft.world.level.levelgen.structure.StructurePiece;
import net.minecraft.world.level.levelgen.structure.structures.DesertPyramidPiece;
import net.minecraft.world.level.levelgen.structure.structures.JungleTemplePiece;
import net.minecraft.world.level.levelgen.structure.structures.NetherFortressPieces;
import net.minecraft.world.level.levelgen.structure.structures.OceanMonumentPieces;
import net.minecraft.world.level.material.Fluids;

import java.lang.reflect.Proxy;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Compile-time voxel baker for vanilla Minecraft procedural Java {@link StructurePiece}s
 * (Ocean Monuments, Desert Pyramids, Jungle Temples, and all 14 Nether Fortress piece classes).
 *
 * <p>Each piece is instantiated ONCE with {@link Direction#SOUTH} (where {@code StructurePiece}'s
 * local {@code (x, y, z)} maps 1:1 to {@code (minX + x, minY + y, minZ + z)}), executed via its
 * real vanilla {@code postProcess(...)} into a lightweight in-memory {@link WorldGenLevel} capture
 * proxy, and cached as a compact immutable {@link BakedVoxelTemplate}. At runtime, all 4 horizontal
 * {@link Direction}s map losslessly onto the exact same GPU {@code (origin, Rotation, Mirror)}
 * transform used by {@code .nbt} templates—requiring zero structure-specific GLSL branching.
 */
public final class ProceduralStructureBaker {
    /** Canonical baked 3D voxel template ({@code null} entry = {@code VOXEL_KEEP}). */
    public record BakedVoxelTemplate(int sizeX, int sizeY, int sizeZ, BlockState[] voxels) {
        public int index(int lx, int ly, int lz) {
            return (ly * sizeZ + lz) * sizeX + lx;
        }
    }

    /** Exact GPU transform equivalent to Mojang's {@code StructurePiece.getWorldX/getWorldZ}. */
    public record PieceOrientation(BlockPos origin, Rotation rotation, Mirror mirror) {}

    public enum FortressPieceKind {
        BRIDGE_STRAIGHT("nether_fortress/bridge_straight", 5, 10, 19),
        BRIDGE_CROSSING("nether_fortress/bridge_crossing", 19, 10, 19),
        BRIDGE_END_FILLER("nether_fortress/bridge_end_filler", 5, 10, 8),
        ROOM_CROSSING("nether_fortress/room_crossing", 7, 9, 7),
        STAIRS_ROOM("nether_fortress/stairs_room", 7, 11, 7),
        MONSTER_THRONE("nether_fortress/monster_throne", 7, 8, 9),
        CASTLE_ENTRANCE("nether_fortress/castle_entrance", 13, 14, 13),
        CASTLE_STALK_ROOM("nether_fortress/castle_stalk_room", 13, 14, 13),
        CASTLE_SMALL_CORRIDOR("nether_fortress/castle_small_corridor", 5, 7, 5),
        CASTLE_SMALL_CORRIDOR_CROSSING("nether_fortress/castle_small_corridor_crossing", 5, 7, 5),
        CASTLE_SMALL_CORRIDOR_RIGHT_TURN("nether_fortress/castle_small_corridor_right_turn", 5, 7, 5),
        CASTLE_SMALL_CORRIDOR_LEFT_TURN("nether_fortress/castle_small_corridor_left_turn", 5, 7, 5),
        CASTLE_CORRIDOR_STAIRS("nether_fortress/castle_corridor_stairs", 5, 14, 10),
        CASTLE_CORRIDOR_T_BALCONY("nether_fortress/castle_corridor_t_balcony", 9, 7, 9);

        public final String key;
        public final int width;
        public final int height;
        public final int depth;

        FortressPieceKind(String key, int width, int height, int depth) {
            this.key = key;
            this.width = width;
            this.height = height;
            this.depth = depth;
        }
    }

    private static final ConcurrentHashMap<String, BakedVoxelTemplate> CACHE = new ConcurrentHashMap<>();
    private static final Object BAKE_LOCK = new Object();
    private static volatile ChunkAccess NO_OP_CHUNK;

    private static ChunkAccess getNoOpChunk() {
        ChunkAccess cached = NO_OP_CHUNK;
        if (cached != null) {
            return cached;
        }
        synchronized (BAKE_LOCK) {
            if (NO_OP_CHUNK == null) {
                NO_OP_CHUNK = new ProtoChunk(
                        ChunkPos.ZERO,
                        UpgradeData.EMPTY,
                        new LevelChunkSection[0],
                        new ProtoChunkTicks<>(),
                        new ProtoChunkTicks<>(),
                        LevelHeightAccessor.create(0, 0),
                        null,
                        null
                ) {
                    @Override
                    public void markPosForPostProcessing(BlockPos pos) {
                        // Intentional no-op during static template capture
                    }
                };
            }
            return NO_OP_CHUNK;
        }
    }

    private ProceduralStructureBaker() {}

    /**
     * Maps a {@link StructurePiece} {@link BoundingBox} + horizontal {@link Direction} onto the
     * exact {@code (origin, Rotation, Mirror)} used by our unified GPU {@code StructureTemplate}
     * inverse transform when the template was baked with {@link Direction#SOUTH}.
     *
     * <ul>
     *   <li>{@code SOUTH}: {@code (minX + x, minZ + z)} -> {@code origin=(minX,minY,minZ), NONE, NONE}</li>
     *   <li>{@code NORTH}: {@code (minX + x, maxZ - z)} -> {@code origin=(minX,minY,maxZ), NONE, LEFT_RIGHT}</li>
     *   <li>{@code WEST}:  {@code (maxX - z, minZ + x)} -> {@code origin=(maxX,minY,minZ), CW90, NONE}</li>
     *   <li>{@code EAST}:  {@code (minX + z, minZ + x)} -> {@code origin=(minX,minY,minZ), CW90, LEFT_RIGHT}</li>
     * </ul>
     */
    public static PieceOrientation orientFromBoundingBox(BoundingBox bb, Direction dir) {
        if (dir == null || dir == Direction.SOUTH) {
            return new PieceOrientation(new BlockPos(bb.minX(), bb.minY(), bb.minZ()), Rotation.NONE, Mirror.NONE);
        }
        return switch (dir) {
            case NORTH -> new PieceOrientation(
                    new BlockPos(bb.minX(), bb.minY(), bb.maxZ()), Rotation.NONE, Mirror.LEFT_RIGHT);
            case WEST -> new PieceOrientation(
                    new BlockPos(bb.maxX(), bb.minY(), bb.minZ()), Rotation.CLOCKWISE_90, Mirror.NONE);
            case EAST -> new PieceOrientation(
                    new BlockPos(bb.minX(), bb.minY(), bb.minZ()), Rotation.CLOCKWISE_90, Mirror.LEFT_RIGHT);
            default -> new PieceOrientation(
                    new BlockPos(bb.minX(), bb.minY(), bb.minZ()), Rotation.NONE, Mirror.NONE);
        };
    }

    public static BakedVoxelTemplate bakeOceanMonument() {
        return CACHE.computeIfAbsent("procedural/ocean_monument", k -> {
            synchronized (BAKE_LOCK) {
                RandomSource rng = new LegacyRandomSource(424242L);
                OceanMonumentPieces.MonumentBuilding building =
                        new OceanMonumentPieces.MonumentBuilding(rng, 0, 0, Direction.SOUTH);
                return captureMonumentBuilding(building, new LegacyRandomSource(1337L));
            }
        });
    }

    public static BakedVoxelTemplate bakeDesertPyramid() {
        return CACHE.computeIfAbsent("procedural/desert_pyramid", k -> {
            synchronized (BAKE_LOCK) {
                DesertPyramidPiece piece = createSouthFacingDesertPyramid();
                BoundingBox bb = piece.getBoundingBox();
                // Capture surface pyramid at Y=64..78 (ground height fixed to 64; cellar below minY is clipped cleanly)
                return capturePiece(piece, bb, 64, Blocks.AIR.defaultBlockState(), new LegacyRandomSource(0L));
            }
        });
    }

    public static BakedVoxelTemplate bakeJungleTemple() {
        return CACHE.computeIfAbsent("procedural/jungle_temple", k -> {
            synchronized (BAKE_LOCK) {
                JungleTemplePiece piece = createSouthFacingJungleTemple();
                BoundingBox bb = piece.getBoundingBox();
                return capturePiece(piece, bb, 64, Blocks.AIR.defaultBlockState(), new LegacyRandomSource(777L));
            }
        });
    }

    public static Map<FortressPieceKind, BakedVoxelTemplate> bakeAllNetherFortressPieces() {
        EnumMap<FortressPieceKind, BakedVoxelTemplate> out = new EnumMap<>(FortressPieceKind.class);
        for (FortressPieceKind kind : FortressPieceKind.values()) {
            out.put(kind, bakeNetherFortressPiece(kind));
        }
        return out;
    }

    public static BakedVoxelTemplate bakeNetherFortressPiece(FortressPieceKind kind) {
        return CACHE.computeIfAbsent("procedural/" + kind.key, k -> {
            synchronized (BAKE_LOCK) {
                BoundingBox bb = new BoundingBox(0, 64, 0, kind.width - 1, 64 + kind.height - 1, kind.depth - 1);
                RandomSource rng = new LegacyRandomSource(1000L + kind.ordinal() * 97L);
                StructurePiece piece = switch (kind) {
                    case BRIDGE_STRAIGHT -> new NetherFortressPieces.BridgeStraight(0, rng, bb, Direction.SOUTH);
                    case BRIDGE_CROSSING -> new NetherFortressPieces.BridgeCrossing(0, bb, Direction.SOUTH);
                    case BRIDGE_END_FILLER -> new NetherFortressPieces.BridgeEndFiller(0, rng, bb, Direction.SOUTH);
                    case ROOM_CROSSING -> new NetherFortressPieces.RoomCrossing(0, bb, Direction.SOUTH);
                    case STAIRS_ROOM -> new NetherFortressPieces.StairsRoom(0, bb, Direction.SOUTH);
                    case MONSTER_THRONE -> new NetherFortressPieces.MonsterThrone(0, bb, Direction.SOUTH);
                    case CASTLE_ENTRANCE -> new NetherFortressPieces.CastleEntrance(0, rng, bb, Direction.SOUTH);
                    case CASTLE_STALK_ROOM -> new NetherFortressPieces.CastleStalkRoom(0, bb, Direction.SOUTH);
                    case CASTLE_SMALL_CORRIDOR -> new NetherFortressPieces.CastleSmallCorridorPiece(0, bb, Direction.SOUTH);
                    case CASTLE_SMALL_CORRIDOR_CROSSING -> new NetherFortressPieces.CastleSmallCorridorCrossingPiece(0, bb, Direction.SOUTH);
                    case CASTLE_SMALL_CORRIDOR_RIGHT_TURN -> new NetherFortressPieces.CastleSmallCorridorRightTurnPiece(0, rng, bb, Direction.SOUTH);
                    case CASTLE_SMALL_CORRIDOR_LEFT_TURN -> new NetherFortressPieces.CastleSmallCorridorLeftTurnPiece(0, rng, bb, Direction.SOUTH);
                    case CASTLE_CORRIDOR_STAIRS -> new NetherFortressPieces.CastleCorridorStairsPiece(0, bb, Direction.SOUTH);
                    case CASTLE_CORRIDOR_T_BALCONY -> new NetherFortressPieces.CastleCorridorTBalconyPiece(0, bb, Direction.SOUTH);
                };
                return capturePiece(piece, bb, 64, Blocks.AIR.defaultBlockState(), new LegacyRandomSource(2026L + kind.ordinal()));
            }
        });
    }

    private static DesertPyramidPiece createSouthFacingDesertPyramid() {
        for (long seed = 0; seed < 1024; seed++) {
            DesertPyramidPiece p = new DesertPyramidPiece(new LegacyRandomSource(seed), 0, 0);
            if (p.getOrientation() == Direction.SOUTH) {
                return p;
            }
        }
        return new DesertPyramidPiece(new LegacyRandomSource(0L), 0, 0);
    }

    private static JungleTemplePiece createSouthFacingJungleTemple() {
        for (long seed = 0; seed < 1024; seed++) {
            JungleTemplePiece p = new JungleTemplePiece(new LegacyRandomSource(seed), 0, 0);
            if (p.getOrientation() == Direction.SOUTH) {
                return p;
            }
        }
        return new JungleTemplePiece(new LegacyRandomSource(0L), 0, 0);
    }

    /**
     * Captures a complete {@link OceanMonumentPieces.MonumentBuilding} (exterior pyramid, wings,
     * pillars, arches, AND all interior child rooms + penthouse sea-lantern dome) without letting
     * {@code spawnElder}'s null {@code ServerLevel} abort remaining child rooms.
     */
    @SuppressWarnings("unchecked")
    private static BakedVoxelTemplate captureMonumentBuilding(
            OceanMonumentPieces.MonumentBuilding building,
            RandomSource postRng
    ) {
        BoundingBox bb = building.getBoundingBox();
        int sx = bb.getXSpan(), sy = bb.getYSpan(), sz = bb.getZSpan();
        Map<BlockPos, BlockState> placed = new java.util.HashMap<>(sx * sy * sz / 2 + 64);
        WorldGenLevel proxy = createCaptureLevel(placed, 63, Blocks.WATER.defaultBlockState(), postRng);
        BoundingBox wideBox = new BoundingBox(
                bb.minX() - 4, -64, bb.minZ() - 4,
                bb.maxX() + 4, 319, bb.maxZ() + 4);

        List<StructurePiece> savedChildren = List.of();
        try {
            java.lang.reflect.Field f = OceanMonumentPieces.MonumentBuilding.class.getDeclaredField("childPieces");
            f.setAccessible(true);
            List<StructurePiece> children = (List<StructurePiece>) f.get(building);
            if (children != null && !children.isEmpty()) {
                savedChildren = new java.util.ArrayList<>(children);
                children.clear();
            }
        } catch (Throwable ignored) {
        }

        // 1. Capture entire monument exterior shell, pillars, entrance arches, roof & wings
        building.postProcess(proxy, null, null, postRng, wideBox, ChunkPos.ZERO, BlockPos.ZERO);

        // 2. Capture every interior room & penthouse dome individually (spawnElder is always the final call)
        for (StructurePiece child : savedChildren) {
            try {
                child.postProcess(proxy, null, null, postRng, wideBox, ChunkPos.ZERO, BlockPos.ZERO);
            } catch (NullPointerException ignored) {
                // Expected on the final spawnElder() line of Penthouse/WingRoom when ServerLevel is null
            } catch (Throwable t) {
                DhParallelismMod.LOGGER.warn("Non-fatal warning while baking monument room {}: {}",
                        child.getClass().getSimpleName(), t.getMessage());
            }
        }

        return packCapturedVoxels(building.getBoundingBox(), placed);
    }

    /**
     * Executes {@code piece.postProcess(...)} against a lightweight dynamic {@link WorldGenLevel}
     * proxy that records every placed block inside the piece's final bounding box.
     */
    private static BakedVoxelTemplate capturePiece(
            StructurePiece piece,
            BoundingBox initialBb,
            int groundHeight,
            BlockState defaultBackground,
            RandomSource postRng
    ) {
        int sx = initialBb.getXSpan();
        int sy = initialBb.getYSpan();
        int sz = initialBb.getZSpan();
        // Record into a generously padded map so even if updateAverageGroundHeight shifts minY slightly
        // during postProcess, we slice cleanly relative to piece.getBoundingBox() afterwards!
        Map<BlockPos, BlockState> placed = new java.util.HashMap<>(sx * sy * sz / 2 + 64);

        WorldGenLevel proxy = createCaptureLevel(placed, groundHeight, defaultBackground, postRng);
        try {
            BoundingBox wideBox = new BoundingBox(
                    initialBb.minX() - 4, -64, initialBb.minZ() - 4,
                    initialBb.maxX() + 4, 319, initialBb.maxZ() + 4
            );
            piece.postProcess(proxy, null, null, postRng, wideBox, ChunkPos.ZERO, BlockPos.ZERO);
        } catch (Throwable t) {
            DhParallelismMod.LOGGER.warn("Non-fatal warning while baking {}: {}",
                    piece.getClass().getSimpleName(), t.getMessage());
        }

        return packCapturedVoxels(piece.getBoundingBox(), placed);
    }

    private static BakedVoxelTemplate packCapturedVoxels(BoundingBox finalBb, Map<BlockPos, BlockState> placed) {
        int fx = finalBb.getXSpan();
        int fy = finalBb.getYSpan();
        int fz = finalBb.getZSpan();
        int minX = finalBb.minX();
        int minY = finalBb.minY();
        int minZ = finalBb.minZ();

        BlockState[] voxels = new BlockState[fx * fy * fz];
        for (Map.Entry<BlockPos, BlockState> entry : placed.entrySet()) {
            BlockPos pos = entry.getKey();
            int lx = pos.getX() - minX;
            int ly = pos.getY() - minY;
            int lz = pos.getZ() - minZ;
            if (lx < 0 || lx >= fx || ly < 0 || ly >= fy || lz < 0 || lz >= fz) {
                continue;
            }
            BlockState st = entry.getValue();
            if (st == null) {
                continue;
            }
            Block b = st.getBlock();
            if (b == Blocks.STRUCTURE_BLOCK || b == Blocks.STRUCTURE_VOID || b == Blocks.JIGSAW || b == Blocks.BARRIER) {
                continue;
            }
            voxels[(ly * fz + lz) * fx + lx] = st.isAir() ? Blocks.AIR.defaultBlockState() : b.defaultBlockState();
        }
        return new BakedVoxelTemplate(fx, fy, fz, voxels);
    }

    private static WorldGenLevel createCaptureLevel(
            Map<BlockPos, BlockState> placed,
            int groundHeight,
            BlockState defaultBackground,
            RandomSource rng
    ) {
        return (WorldGenLevel) Proxy.newProxyInstance(
                WorldGenLevel.class.getClassLoader(),
                new Class<?>[]{WorldGenLevel.class},
                (proxy, method, args) -> {
                    String name = method.getName();
                    return switch (name) {
                        case "setBlock" -> {
                            if (args != null && args.length >= 2
                                    && args[0] instanceof BlockPos bp
                                    && args[1] instanceof BlockState st) {
                                placed.put(bp.immutable(), st);
                                yield Boolean.TRUE;
                            }
                            yield Boolean.FALSE;
                        }
                        case "getBlockState" -> {
                            if (args != null && args.length >= 1 && args[0] instanceof BlockPos bp) {
                                BlockState existing = placed.get(bp);
                                yield existing != null ? existing : defaultBackground;
                            }
                            yield defaultBackground;
                        }
                        case "getFluidState" -> {
                            if (args != null && args.length >= 1 && args[0] instanceof BlockPos bp) {
                                BlockState existing = placed.get(bp);
                                if (existing != null) {
                                    yield existing.getFluidState();
                                }
                                yield defaultBackground.getFluidState();
                            }
                            yield Fluids.EMPTY.defaultFluidState();
                        }
                        case "getHeightmapPos" -> {
                            if (args != null && args.length >= 2 && args[1] instanceof BlockPos bp) {
                                yield new BlockPos(bp.getX(), groundHeight, bp.getZ());
                            }
                            yield new BlockPos(0, groundHeight, 0);
                        }
                        case "getHeight" -> {
                            if (args == null || args.length == 0) {
                                yield 384;
                            }
                            if (args[0] instanceof Heightmap.Types) {
                                if (method.getReturnType() == BlockPos.class && args.length >= 2 && args[1] instanceof BlockPos bp) {
                                    yield new BlockPos(bp.getX(), groundHeight, bp.getZ());
                                }
                                yield groundHeight;
                            }
                            yield groundHeight;
                        }
                        case "getMinY" -> -64;
                        case "getMaxY" -> 319;
                        case "getSeaLevel" -> 63;
                        case "isOutsideBuildHeight" -> {
                            if (args != null && args.length == 1) {
                                int y = args[0] instanceof BlockPos bp ? bp.getY() : ((Number) args[0]).intValue();
                                yield y < -64 || y > 319;
                            }
                            yield Boolean.FALSE;
                        }
                        case "ensureCanWrite" -> Boolean.TRUE;
                        case "isEmptyBlock" -> {
                            if (args != null && args.length >= 1 && args[0] instanceof BlockPos bp) {
                                BlockState existing = placed.get(bp);
                                yield existing != null ? existing.isAir() : defaultBackground.isAir();
                            }
                            yield Boolean.TRUE;
                        }
                        case "getRandom" -> rng;
                        case "getSeed" -> 12345L;
                        case "isClientSide" -> Boolean.FALSE;
                        case "getChunk" -> getNoOpChunk();
                        case "getBlockEntity" -> null;
                        case "addFreshEntity", "addFreshEntityWithPassengers" -> Boolean.FALSE;
                        case "scheduleTick" -> null;
                        case "getBlockTicks", "getFluidTicks" -> null;
                        default -> defaultReturnValue(method.getReturnType());
                    };
                }
        );
    }

    private static Object defaultReturnValue(Class<?> returnType) {
        if (!returnType.isPrimitive()) {
            return null;
        }
        if (returnType == boolean.class) return Boolean.FALSE;
        if (returnType == int.class) return 0;
        if (returnType == long.class) return 0L;
        if (returnType == float.class) return 0.0f;
        if (returnType == double.class) return 0.0d;
        if (returnType == short.class) return (short) 0;
        if (returnType == byte.class) return (byte) 0;
        if (returnType == char.class) return '\0';
        return null;
    }
}
