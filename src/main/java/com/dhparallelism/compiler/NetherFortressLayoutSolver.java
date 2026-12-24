package com.dhparallelism.compiler;

import com.dhparallelism.compiler.ProceduralStructureBaker.FortressPieceKind;
import net.minecraft.core.Direction;
import net.minecraft.util.RandomSource;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.levelgen.structure.BoundingBox;

import java.util.ArrayList;
import java.util.List;

/**
 * 100% thread-safe, exact port of Mojang's {@code NetherFortressStructure} +
 * {@code NetherFortressPieces} layout generator.
 *
 * <p>Mojang's vanilla {@code NetherFortressPieces$StartPiece} mutates shared static
 * {@code BRIDGE_PIECE_WEIGHTS} and {@code CASTLE_PIECE_WEIGHTS} {@code PieceWeight.placeCount}
 * fields across calls, which causes race conditions under concurrent multi-threaded evaluation.
 * This solver allocates fresh per-invocation weight tables and never touches Mojang's static state,
 * while producing piece-for-piece identical {@code (FortressPieceKind, BoundingBox, Direction)}
 * layouts (including exact {@code moveInsideHeights(48, 70)} vertical placement).
 */
public final class NetherFortressLayoutSolver {
    private static final int MAX_DEPTH = 30;
    private static final int LOWEST_Y_POSITION = 10;
    private static final int MAGIC_START_Y = 64;

    public record FortressPiece(
            FortressPieceKind kind,
            BoundingBox boundingBox,
            Direction orientation,
            int genDepth
    ) {}

    private static final class WeightEntry {
        final FortressPieceKind kind;
        final int weight;
        final int maxPlaceCount;
        final boolean allowInRow;
        int placeCount = 0;

        WeightEntry(FortressPieceKind kind, int weight, int maxPlaceCount, boolean allowInRow) {
            this.kind = kind;
            this.weight = weight;
            this.maxPlaceCount = maxPlaceCount;
            this.allowInRow = allowInRow;
        }

        boolean doPlace(int depth) {
            return maxPlaceCount == 0 || placeCount < maxPlaceCount;
        }

        boolean isValid() {
            return maxPlaceCount == 0 || placeCount < maxPlaceCount;
        }
    }

    private static final class MutablePiece {
        final FortressPieceKind kind;
        BoundingBox bb;
        final Direction orientation;
        final int genDepth;

        MutablePiece(FortressPieceKind kind, BoundingBox bb, Direction orientation, int genDepth) {
            this.kind = kind;
            this.bb = bb;
            this.orientation = orientation;
            this.genDepth = genDepth;
        }
    }

    private NetherFortressLayoutSolver() {}

    /**
     * Generates the exact list of Nether Fortress pieces for {@code chunkPos} using the supplied
     * {@code random} (already seeded via {@code random.setLargeFeatureSeed(worldSeed, cx, cz)}).
     */
    public static List<FortressPiece> generateThreadSafe(ChunkPos chunkPos, RandomSource random) {
        int startX = chunkPos.getBlockX(2);
        int startZ = chunkPos.getBlockZ(2);
        Direction startDir = Direction.Plane.HORIZONTAL.getRandomDirection(random);

        // StartPiece extends BridgeCrossing(startX, startZ, dir): 19x10x19 box at Y=64
        BoundingBox startBb = new BoundingBox(startX, MAGIC_START_Y, startZ, startX + 18, MAGIC_START_Y + 9, startZ + 18);
        MutablePiece startPiece = new MutablePiece(FortressPieceKind.BRIDGE_CROSSING, startBb, startDir, 0);

        List<WeightEntry> bridgeWeights = new ArrayList<>(6);
        bridgeWeights.add(new WeightEntry(FortressPieceKind.BRIDGE_STRAIGHT, 30, 0, true));
        bridgeWeights.add(new WeightEntry(FortressPieceKind.BRIDGE_CROSSING, 10, 4, false));
        bridgeWeights.add(new WeightEntry(FortressPieceKind.ROOM_CROSSING, 10, 4, false));
        bridgeWeights.add(new WeightEntry(FortressPieceKind.STAIRS_ROOM, 10, 3, false));
        bridgeWeights.add(new WeightEntry(FortressPieceKind.MONSTER_THRONE, 5, 2, false));
        bridgeWeights.add(new WeightEntry(FortressPieceKind.CASTLE_ENTRANCE, 5, 1, false));

        List<WeightEntry> castleWeights = new ArrayList<>(7);
        castleWeights.add(new WeightEntry(FortressPieceKind.CASTLE_SMALL_CORRIDOR, 25, 0, true));
        castleWeights.add(new WeightEntry(FortressPieceKind.CASTLE_SMALL_CORRIDOR_CROSSING, 15, 5, false));
        castleWeights.add(new WeightEntry(FortressPieceKind.CASTLE_SMALL_CORRIDOR_RIGHT_TURN, 5, 10, false));
        castleWeights.add(new WeightEntry(FortressPieceKind.CASTLE_SMALL_CORRIDOR_LEFT_TURN, 5, 10, false));
        castleWeights.add(new WeightEntry(FortressPieceKind.CASTLE_CORRIDOR_STAIRS, 10, 3, true));
        castleWeights.add(new WeightEntry(FortressPieceKind.CASTLE_CORRIDOR_T_BALCONY, 7, 2, false));
        castleWeights.add(new WeightEntry(FortressPieceKind.CASTLE_STALK_ROOM, 5, 2, false));

        SolverState state = new SolverState(startPiece, bridgeWeights, castleWeights);
        state.pieces.add(startPiece);
        state.addChildren(startPiece, random);

        while (!state.pendingChildren.isEmpty()) {
            int idx = random.nextInt(state.pendingChildren.size());
            MutablePiece next = state.pendingChildren.remove(idx);
            state.addChildren(next, random);
        }

        // Exact StructurePiecesBuilder.moveInsideHeights(random, 48, 70)
        int minX = Integer.MAX_VALUE, minY = Integer.MAX_VALUE, minZ = Integer.MAX_VALUE;
        int maxX = Integer.MIN_VALUE, maxY = Integer.MIN_VALUE, maxZ = Integer.MIN_VALUE;
        for (MutablePiece mp : state.pieces) {
            minX = Math.min(minX, mp.bb.minX());
            minY = Math.min(minY, mp.bb.minY());
            minZ = Math.min(minZ, mp.bb.minZ());
            maxX = Math.max(maxX, mp.bb.maxX());
            maxY = Math.max(maxY, mp.bb.maxY());
            maxZ = Math.max(maxZ, mp.bb.maxZ());
        }
        int totalYSpan = maxY - minY + 1;
        int range = (70 - 48 + 1) - totalYSpan;
        int targetMinY = (range > 1) ? (48 + random.nextInt(range)) : 48;
        int dy = targetMinY - minY;

        List<FortressPiece> result = new ArrayList<>(state.pieces.size());
        for (MutablePiece mp : state.pieces) {
            BoundingBox moved = dy == 0 ? mp.bb : mp.bb.moved(0, dy, 0);
            result.add(new FortressPiece(mp.kind, moved, mp.orientation, mp.genDepth));
        }
        return List.copyOf(result);
    }

    private static final class SolverState {
        final MutablePiece startPiece;
        final List<WeightEntry> availableBridgePieces;
        final List<WeightEntry> availableCastlePieces;
        final List<MutablePiece> pieces = new ArrayList<>(64);
        final List<MutablePiece> pendingChildren = new ArrayList<>(32);
        WeightEntry previousPiece = null;

        SolverState(
                MutablePiece startPiece,
                List<WeightEntry> availableBridgePieces,
                List<WeightEntry> availableCastlePieces
        ) {
            this.startPiece = startPiece;
            this.availableBridgePieces = availableBridgePieces;
            this.availableCastlePieces = availableCastlePieces;
        }

        void addChildren(MutablePiece piece, RandomSource random) {
            switch (piece.kind) {
                case BRIDGE_STRAIGHT -> generateChildForward(piece, random, 1, 3, false);
                case BRIDGE_CROSSING -> {
                    generateChildForward(piece, random, 8, 3, false);
                    generateChildLeft(piece, random, 3, 8, false);
                    generateChildRight(piece, random, 3, 8, false);
                }
                case ROOM_CROSSING -> {
                    generateChildForward(piece, random, 2, 0, false);
                    generateChildLeft(piece, random, 0, 2, false);
                    generateChildRight(piece, random, 0, 2, false);
                }
                case STAIRS_ROOM -> generateChildRight(piece, random, 6, 2, false);
                case CASTLE_ENTRANCE -> generateChildForward(piece, random, 5, 3, true);
                case CASTLE_STALK_ROOM -> {
                    generateChildForward(piece, random, 5, 3, true);
                    generateChildForward(piece, random, 5, 11, true);
                }
                case CASTLE_SMALL_CORRIDOR -> generateChildForward(piece, random, 1, 0, true);
                case CASTLE_SMALL_CORRIDOR_CROSSING -> {
                    generateChildForward(piece, random, 1, 0, true);
                    generateChildLeft(piece, random, 0, 1, true);
                    generateChildRight(piece, random, 0, 1, true);
                }
                case CASTLE_SMALL_CORRIDOR_RIGHT_TURN -> generateChildRight(piece, random, 0, 1, true);
                case CASTLE_SMALL_CORRIDOR_LEFT_TURN -> generateChildLeft(piece, random, 0, 1, true);
                case CASTLE_CORRIDOR_STAIRS -> generateChildForward(piece, random, 1, 0, true);
                case CASTLE_CORRIDOR_T_BALCONY -> {
                    int off = (piece.orientation == Direction.WEST || piece.orientation == Direction.NORTH) ? 5 : 1;
                    generateChildLeft(piece, random, 0, off, random.nextInt(8) > 0);
                    generateChildRight(piece, random, 0, off, random.nextInt(8) > 0);
                }
                case BRIDGE_END_FILLER, MONSTER_THRONE -> {
                    // Leaf pieces have no children
                }
            }
        }

        private int updatePieceWeight(List<WeightEntry> list) {
            boolean hasAnyRemaining = false;
            int total = 0;
            for (WeightEntry e : list) {
                if (e.maxPlaceCount > 0 && e.placeCount < e.maxPlaceCount) {
                    hasAnyRemaining = true;
                }
                total += e.weight;
            }
            return hasAnyRemaining ? total : -1;
        }

        private MutablePiece generatePiece(
                List<WeightEntry> weights,
                RandomSource random,
                int x, int y, int z,
                Direction dir,
                int depth
        ) {
            int totalWeight = updatePieceWeight(weights);
            boolean canPlace = totalWeight > 0 && depth <= MAX_DEPTH;
            int tries = 0;
            while (tries < 5 && canPlace) {
                tries++;
                int roll = random.nextInt(totalWeight);
                for (WeightEntry entry : weights) {
                    roll -= entry.weight;
                    if (roll < 0) {
                        if (!entry.doPlace(depth) || (entry == previousPiece && !entry.allowInRow)) {
                            break;
                        }
                        MutablePiece created = createPiece(entry.kind, random, x, y, z, dir, depth);
                        if (created != null) {
                            entry.placeCount++;
                            previousPiece = entry;
                            if (!entry.isValid()) {
                                weights.remove(entry);
                            }
                            return created;
                        }
                    }
                }
            }
            return createPiece(FortressPieceKind.BRIDGE_END_FILLER, random, x, y, z, dir, depth);
        }

        private MutablePiece generateAndAddPiece(
                RandomSource random,
                int x, int y, int z,
                Direction dir,
                int depth,
                boolean isCastle
        ) {
            if (Math.abs(x - startPiece.bb.minX()) > 112 || Math.abs(z - startPiece.bb.minZ()) > 112) {
                return createPiece(FortressPieceKind.BRIDGE_END_FILLER, random, x, y, z, dir, depth);
            }
            List<WeightEntry> weights = isCastle ? availableCastlePieces : availableBridgePieces;
            MutablePiece piece = generatePiece(weights, random, x, y, z, dir, depth + 1);
            if (piece != null) {
                pieces.add(piece);
                pendingChildren.add(piece);
            }
            return piece;
        }

        private void generateChildForward(MutablePiece p, RandomSource random, int xOff, int yOff, boolean isCastle) {
            Direction dir = p.orientation;
            if (dir == null) return;
            switch (dir) {
                case NORTH -> generateAndAddPiece(random, p.bb.minX() + xOff, p.bb.minY() + yOff, p.bb.minZ() - 1, dir, p.genDepth, isCastle);
                case SOUTH -> generateAndAddPiece(random, p.bb.minX() + xOff, p.bb.minY() + yOff, p.bb.maxZ() + 1, dir, p.genDepth, isCastle);
                case WEST  -> generateAndAddPiece(random, p.bb.minX() - 1, p.bb.minY() + yOff, p.bb.minZ() + xOff, dir, p.genDepth, isCastle);
                case EAST  -> generateAndAddPiece(random, p.bb.maxX() + 1, p.bb.minY() + yOff, p.bb.minZ() + xOff, dir, p.genDepth, isCastle);
                default -> {}
            }
        }

        private void generateChildLeft(MutablePiece p, RandomSource random, int yOff, int zOff, boolean isCastle) {
            Direction dir = p.orientation;
            if (dir == null) return;
            switch (dir) {
                case NORTH, SOUTH -> generateAndAddPiece(random, p.bb.minX() - 1, p.bb.minY() + yOff, p.bb.minZ() + zOff, Direction.WEST, p.genDepth, isCastle);
                case WEST, EAST   -> generateAndAddPiece(random, p.bb.minX() + zOff, p.bb.minY() + yOff, p.bb.minZ() - 1, Direction.NORTH, p.genDepth, isCastle);
                default -> {}
            }
        }

        private void generateChildRight(MutablePiece p, RandomSource random, int yOff, int zOff, boolean isCastle) {
            Direction dir = p.orientation;
            if (dir == null) return;
            switch (dir) {
                case NORTH, SOUTH -> generateAndAddPiece(random, p.bb.maxX() + 1, p.bb.minY() + yOff, p.bb.minZ() + zOff, Direction.EAST, p.genDepth, isCastle);
                case WEST, EAST   -> generateAndAddPiece(random, p.bb.minX() + zOff, p.bb.minY() + yOff, p.bb.maxZ() + 1, Direction.SOUTH, p.genDepth, isCastle);
                default -> {}
            }
        }

        private MutablePiece createPiece(
                FortressPieceKind kind,
                RandomSource random,
                int x, int y, int z,
                Direction dir,
                int depth
        ) {
            BoundingBox bb = switch (kind) {
                case BRIDGE_STRAIGHT                  -> BoundingBox.orientBox(x, y, z, -1, -3, 0, 5, 10, 19, dir);
                case BRIDGE_CROSSING                  -> BoundingBox.orientBox(x, y, z, -8, -3, 0, 19, 10, 19, dir);
                case BRIDGE_END_FILLER                -> BoundingBox.orientBox(x, y, z, -1, -3, 0, 5, 10, 8, dir);
                case ROOM_CROSSING                    -> BoundingBox.orientBox(x, y, z, -2, 0, 0, 7, 9, 7, dir);
                case STAIRS_ROOM                      -> BoundingBox.orientBox(x, y, z, -2, 0, 0, 7, 11, 7, dir);
                case MONSTER_THRONE                   -> BoundingBox.orientBox(x, y, z, -2, 0, 0, 7, 8, 9, dir);
                case CASTLE_ENTRANCE                  -> BoundingBox.orientBox(x, y, z, -5, -3, 0, 13, 14, 13, dir);
                case CASTLE_STALK_ROOM                -> BoundingBox.orientBox(x, y, z, -5, -3, 0, 13, 14, 13, dir);
                case CASTLE_SMALL_CORRIDOR            -> BoundingBox.orientBox(x, y, z, -1, 0, 0, 5, 7, 5, dir);
                case CASTLE_SMALL_CORRIDOR_CROSSING   -> BoundingBox.orientBox(x, y, z, -1, 0, 0, 5, 7, 5, dir);
                case CASTLE_SMALL_CORRIDOR_RIGHT_TURN -> BoundingBox.orientBox(x, y, z, -1, 0, 0, 5, 7, 5, dir);
                case CASTLE_SMALL_CORRIDOR_LEFT_TURN  -> BoundingBox.orientBox(x, y, z, -1, 0, 0, 5, 7, 5, dir);
                case CASTLE_CORRIDOR_STAIRS           -> BoundingBox.orientBox(x, y, z, -1, -7, 0, 5, 14, 10, dir);
                case CASTLE_CORRIDOR_T_BALCONY        -> BoundingBox.orientBox(x, y, z, -3, 0, 0, 9, 7, 9, dir);
            };
            if (bb.minY() <= LOWEST_Y_POSITION || hasCollision(bb)) {
                return null;
            }
            // Match exact vanilla constructor RNG consumption so subsequent piece rolls stay 100% locked!
            switch (kind) {
                case BRIDGE_END_FILLER -> random.nextInt(); // selfSeed
                case CASTLE_SMALL_CORRIDOR_RIGHT_TURN, CASTLE_SMALL_CORRIDOR_LEFT_TURN -> random.nextInt(3); // isNeedingChest
                default -> {}
            }
            return new MutablePiece(kind, bb, dir, depth);
        }

        private boolean hasCollision(BoundingBox bb) {
            for (int i = 0; i < pieces.size(); i++) {
                if (pieces.get(i).bb.intersects(bb)) {
                    return true;
                }
            }
            return false;
        }
    }
}
