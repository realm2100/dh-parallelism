package com.dhparallelism.compiler;

import net.minecraft.core.Holder;
import net.minecraft.core.Vec3i;
import net.minecraft.util.CubicSpline;
import net.minecraft.util.RandomSource;
import net.minecraft.world.level.levelgen.NoiseRouter;
import net.minecraft.world.level.levelgen.RandomState;
import net.minecraft.world.level.levelgen.VerticalAnchor;
import net.minecraft.world.level.levelgen.densityfunction.DensityFunction;
import net.minecraft.world.level.levelgen.densityfunction.DensityFunctions;
import net.minecraft.world.level.levelgen.densityfunction.TilingMode;
import net.minecraft.world.level.levelgen.densityfunction.TracyProfiledFunction;
import net.minecraft.world.level.levelgen.densityfunction.generator.ConstantFunction;
import net.minecraft.world.level.levelgen.densityfunction.generator.DistanceToPointFunction;
import net.minecraft.world.level.levelgen.densityfunction.generator.EndIslandFunction;
import net.minecraft.world.level.levelgen.densityfunction.generator.GradientFunction;
import net.minecraft.world.level.levelgen.densityfunction.generator.NoiseFunction;
import net.minecraft.world.level.levelgen.densityfunction.generator.ShiftNoiseFunction;
import net.minecraft.world.level.levelgen.densityfunction.generator.SimpleDensityFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.BlendDensityFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.CacheFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.ClampFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.DomainWarpFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.FindTopSurfaceFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.IntervalSelectFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.LerpFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.PowFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.RangeChoiceFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.RoundFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.SliceFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.SplineFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.UnaryFunction;
import net.minecraft.world.level.levelgen.densityfunction.op.upscale.UpscaleFunction;
import net.minecraft.world.level.levelgen.synth.BlendedNoise;
import net.minecraft.world.level.levelgen.synth.Noise;
import net.minecraft.world.level.levelgen.synth.NormalNoise;
import net.minecraft.world.level.levelgen.synth.SimplexNoise;

import java.util.*;

/**
 * Compiles Minecraft 26.4's live NoiseRouter DensityFunction DAG into compact, high-speed GLSL 450
 * with:
 *  - Data-driven noise stack loops (no unrolled octave code bloat -> instant Shaderc compilation)
 *  - Deduplicated CubicSpline helper functions (eliminates exponential spline inlining)
 *  - Common Subexpression Elimination (CSE)
 *  - Automatic 2D-to-column hoisting via DensityFunction.domainAxes()
 */
public final class DensityGlslCompiler {
    public record CompiledRouter(
            String helpersGlsl,
            String column2DStructGlsl,
            String evalColumn2DGlsl,
            String evalFinalDensityGlsl,
            String evalCellCoreGlsl,
            String evalCellAuxGlsl,
            String evalDepthGlsl,
            int cellSizeX,
            int cellSizeY,
            int cellSizeZ,
            boolean hasCellAux,
            int col2DFieldCount,
            boolean hasEndIsland,
            int endIslandOctaveIndex
    ) {
        public boolean hasCellGrid() {
            return cellSizeX > 1 && cellSizeY > 1 && cellSizeZ > 1;
        }
    }

    private record CellGridPlan(
            int cellX,
            int cellY,
            int cellZ,
            DensityFunction coreFn,
            DensityFunction auxFn
    ) {}

    private final DensityFunction.CompileContext compileContext;
    private final VerticalAnchor.Context verticalAnchors;
    private final NoiseLayerTable noiseTable;

    private final StringBuilder helpers = new StringBuilder();
    private final StringBuilder col2DBody = new StringBuilder();
    private final List<String> col2DFields = new ArrayList<>();

    // CSE caches
    private final Map<DensityFunction, String> cache2DLocal = new IdentityHashMap<>();
    private final Map<DensityFunction, String> cache2DStructField = new IdentityHashMap<>();
    private final Map<NoiseKey, NoiseLayerTable.NoiseStackRef> noiseStackCache = new HashMap<>();
    private final Map<BlendedNoise, BlendedRefs> blendedCache = new IdentityHashMap<>();
    private final Map<CubicSpline<?>, CompiledSplineFn> splineFnCache = new IdentityHashMap<>();

    private int varCounter = 0;
    private int funcCounter = 0;
    private boolean hasEndIsland = false;
    private int endIslandOctaveIndex = -1;

    private record NoiseKey(Holder<NormalNoise> holder, double xzScale, double yScale, NoiseLayerTable.AxisMapping mapping) {}

    private record BlendedRefs(
            NoiseLayerTable.NoiseStackRef minRef,
            NoiseLayerTable.NoiseStackRef maxRef,
            NoiseLayerTable.NoiseStackRef mainRef
    ) {}

    private record CompiledSplineFn(String fnName, int tableRootOffset, List<DensityFunction> coordFunctions) {}

    public DensityGlslCompiler(RandomState randomState, NoiseLayerTable noiseTable) {
        this.compileContext = NoiseReflector.getCompileContext(randomState);
        this.verticalAnchors = randomState.verticalAnchors();
        this.noiseTable = noiseTable;
    }

    public CompiledRouter compile(NoiseRouter router) {
        // 1. Compile the 2D router climate & preliminary surface outputs into Column2D
        String tempField = emitIntoCol2DField(router.temperature());
        String vegField = emitIntoCol2DField(router.vegetation());
        String contField = emitIntoCol2DField(router.continents());
        String erosField = emitIntoCol2DField(router.erosion());
        String ridgeField = emitIntoCol2DField(router.ridges());
        String prelimField = emitIntoCol2DField(router.chunkSurfaceLevel());

        // 2. Detect top-level INTERPOLATE_LINEAR cell grid (Overworld/Nether 4x8x4, End 8x4x8) for exact
        //    shared-memory trilinear interpolation at 1-block precision (matching Mojang's NoiseChunk!)
        CellGridPlan cellPlan = extractCellGridPlan(router.finalDensity());

        // 3. Compile 3D cell core/aux (or fallback finalDensity) & depth (hoisting 2D-only sub-DAGs into Column2D!)
        StringBuilder finalDensityBody = new StringBuilder();
        String finalExpr = null;
        StringBuilder cellCoreSb = new StringBuilder();
        StringBuilder cellAuxSb = new StringBuilder();
        int cellX = 0, cellY = 0, cellZ = 0;
        boolean hasCellAux = false;
        if (cellPlan != null) {
            cellX = cellPlan.cellX();
            cellY = cellPlan.cellY();
            cellZ = cellPlan.cellZ();
            StringBuilder coreBody = new StringBuilder();
            String coreExpr = compileExpr3D(cellPlan.coreFn(), "lx", "y", "lz", "wx", "wy", "wz",
                    true, coreBody, new IdentityHashMap<>());
            cellCoreSb.append("float evalCellCore3D(float lx, float y, float lz, int wx, int wy, int wz, Column2D c) {\n");
            cellCoreSb.append(coreBody);
            cellCoreSb.append("    return ").append(coreExpr).append(";\n");
            cellCoreSb.append("}\n");

            if (cellPlan.auxFn() != null) {
                hasCellAux = true;
                StringBuilder auxBody = new StringBuilder();
                String auxExpr = compileExpr3D(cellPlan.auxFn(), "lx", "y", "lz", "wx", "wy", "wz",
                        true, auxBody, new IdentityHashMap<>());
                cellAuxSb.append("float evalCellAux3D(float lx, float y, float lz, int wx, int wy, int wz, Column2D c) {\n");
                cellAuxSb.append(auxBody);
                cellAuxSb.append("    return ").append(auxExpr).append(";\n");
                cellAuxSb.append("}\n");
            } else {
                cellAuxSb.append("float evalCellAux3D(float lx, float y, float lz, int wx, int wy, int wz, Column2D c) { return 1.0; }\n");
            }
        } else {
            Map<DensityFunction, String> local3D = new IdentityHashMap<>();
            finalExpr = compileExpr3D(router.finalDensity(), "lx", "y", "lz", "wx", "wy", "wz",
                    true, finalDensityBody, local3D);
            cellCoreSb.append("float evalCellCore3D(float lx, float y, float lz, int wx, int wy, int wz, Column2D c) {\n");
            cellCoreSb.append(finalDensityBody);
            cellCoreSb.append("    return ").append(finalExpr).append(";\n");
            cellCoreSb.append("}\n");
            cellAuxSb.append("float evalCellAux3D(float lx, float y, float lz, int wx, int wy, int wz, Column2D c) { return 1.0; }\n");
        }

        StringBuilder depthBody = new StringBuilder();
        Map<DensityFunction, String> depthLocal3D = new IdentityHashMap<>();
        String depthExpr = compileExpr3D(router.depth(), "lx", "y", "lz", "wx", "wy", "wz",
                true, depthBody, depthLocal3D);

        // 4. Emit Column2D struct
        StringBuilder structSb = new StringBuilder();
        structSb.append("struct Column2D {\n");
        structSb.append("    float temperature;\n");
        structSb.append("    float vegetation;\n");
        structSb.append("    float continents;\n");
        structSb.append("    float erosion;\n");
        structSb.append("    float ridges;\n");
        structSb.append("    float prelimSurface;\n");
        for (String field : col2DFields) {
            structSb.append("    float ").append(field).append(";\n");
        }
        structSb.append("};\n");

        // 5. Emit evalColumn2D
        StringBuilder eval2DSb = new StringBuilder();
        eval2DSb.append("Column2D evalColumn2D(float lx, float lz, int wx, int wz) {\n");
        eval2DSb.append("    Column2D c;\n");
        eval2DSb.append(col2DBody);
        eval2DSb.append("    c.temperature = ").append(tempField).append(";\n");
        eval2DSb.append("    c.vegetation = ").append(vegField).append(";\n");
        eval2DSb.append("    c.continents = ").append(contField).append(";\n");
        eval2DSb.append("    c.erosion = ").append(erosField).append(";\n");
        eval2DSb.append("    c.ridges = ").append(ridgeField).append(";\n");
        eval2DSb.append("    c.prelimSurface = ").append(prelimField).append(";\n");
        eval2DSb.append("    return c;\n");
        eval2DSb.append("}\n");

        // 6. Emit evalFinalDensity3D (delegates to evalCellCore3D + evalCellAux3D when cellPlan is active
        //    to avoid duplicating the entire 3D density AST in SPIR-V and cutting compile time in half!)
        StringBuilder evalFinalSb = new StringBuilder();
        evalFinalSb.append("float evalFinalDensity3D(float lx, float y, float lz, int wx, int wy, int wz, Column2D c) {\n");
        if (cellPlan != null) {
            evalFinalSb.append("    float core = evalCellCore3D(lx, y, lz, wx, wy, wz, c);\n");
            if (hasCellAux) {
                evalFinalSb.append("    if (core <= 0.0) return core;\n");
                evalFinalSb.append("    return min(core, evalCellAux3D(lx, y, lz, wx, wy, wz, c));\n");
            } else {
                evalFinalSb.append("    return core;\n");
            }
        } else {
            evalFinalSb.append(finalDensityBody);
            evalFinalSb.append("    return ").append(finalExpr).append(";\n");
        }
        evalFinalSb.append("}\n");

        // 7. Emit evalDepth3D
        StringBuilder evalDepthSb = new StringBuilder();
        evalDepthSb.append("float evalDepth3D(float lx, float y, float lz, int wx, int wy, int wz, Column2D c) {\n");
        evalDepthSb.append(depthBody);
        evalDepthSb.append("    return ").append(depthExpr).append(";\n");
        evalDepthSb.append("}\n");

        return new CompiledRouter(
                helpers.toString(),
                structSb.toString(),
                eval2DSb.toString(),
                evalFinalSb.toString(),
                cellCoreSb.toString(),
                cellAuxSb.toString(),
                evalDepthSb.toString(),
                cellX,
                cellY,
                cellZ,
                hasCellAux,
                col2DFields.size(),
                hasEndIsland,
                endIslandOctaveIndex
        );
    }

    private static CellGridPlan extractCellGridPlan(DensityFunction rawFinal) {
        DensityFunction fn = stripZeroAdditions(unwrap(rawFinal));

        // Direct squeeze(upscale(...)) or upscale(...) — Nether, End, custom dimensions
        UpscaleFunction direct = extractSqueezedOrDirectLinearUpscale(fn);
        if (direct != null) {
            return new CellGridPlan(direct.x().cellSize(), direct.y().cellSize(), direct.z().cellSize(), direct.input(), null);
        }

        // min(squeeze(upscale(...)), auxFn) — Overworld (main terrain + noodle caves)
        if (fn instanceof BinaryFunction bf && bf.type() == BinaryFunction.Type.MIN) {
            UpscaleFunction leftUf = extractSqueezedOrDirectLinearUpscale(bf.left());
            if (leftUf != null) {
                return new CellGridPlan(leftUf.x().cellSize(), leftUf.y().cellSize(), leftUf.z().cellSize(), leftUf.input(), bf.right());
            }
            UpscaleFunction rightUf = extractSqueezedOrDirectLinearUpscale(bf.right());
            if (rightUf != null) {
                return new CellGridPlan(rightUf.x().cellSize(), rightUf.y().cellSize(), rightUf.z().cellSize(), rightUf.input(), bf.left());
            }
        }
        return null;
    }

    private static DensityFunction stripZeroAdditions(DensityFunction fn) {
        while (fn instanceof BinaryFunction bf && bf.type() == BinaryFunction.Type.ADD) {
            if (isAlwaysZero(bf.right())) {
                fn = unwrap(bf.left());
            } else if (isAlwaysZero(bf.left())) {
                fn = unwrap(bf.right());
            } else {
                break;
            }
        }
        return fn;
    }

    private static boolean isAlwaysZero(DensityFunction rawFn) {
        DensityFunction fn = unwrap(rawFn);
        if (fn instanceof ConstantFunction cf && cf.value() == 0.0f) {
            return true;
        }
        return fn instanceof SimpleDensityFunction sdf
                && (sdf == SimpleDensityFunction.BEARDIFIER || sdf == SimpleDensityFunction.BLEND_OFFSET);
    }

    private static UpscaleFunction extractSqueezedOrDirectLinearUpscale(DensityFunction rawFn) {
        DensityFunction fn = stripZeroAdditions(unwrap(rawFn));
        if (fn instanceof UnaryFunction uf && uf.type() == UnaryFunction.Type.SQUEEZE) {
            fn = unwrap(uf.input());
        }
        if (fn instanceof UpscaleFunction up
                && up.x().mode() == UpscaleFunction.Mode.INTERPOLATE_LINEAR
                && up.y().mode() == UpscaleFunction.Mode.INTERPOLATE_LINEAR
                && up.z().mode() == UpscaleFunction.Mode.INTERPOLATE_LINEAR) {
            int cx = up.x().cellSize();
            int cy = up.y().cellSize();
            int cz = up.z().cellSize();
            if (cx == cz && (cx == 4 || cx == 8) && (cy == 4 || cy == 8)) {
                return up;
            }
        }
        return null;
    }

    private String emitIntoCol2DField(DensityFunction rawFn) {
        DensityFunction fn = unwrap(rawFn);
        if ((fn.domainAxes() & DensityFunction.AXIS_Y) != 0) {
            return compileExpr3D(fn, "lx", "0.0", "lz", "wx", "0", "wz", false, col2DBody, new IdentityHashMap<>());
        }
        return compileExpr2D(fn);
    }

    private String hoist2DToStruct(DensityFunction fn) {
        String existingField = cache2DStructField.get(fn);
        if (existingField != null) {
            return "c." + existingField;
        }
        String localVal = compileExpr2D(fn);
        if (isTrivialLiteral(localVal)) {
            return localVal;
        }
        String fieldName = "h_" + col2DFields.size();
        col2DFields.add(fieldName);
        col2DBody.append("    c.").append(fieldName).append(" = ").append(localVal).append(";\n");
        cache2DStructField.put(fn, fieldName);
        return "c." + fieldName;
    }

    private String compileExpr2D(DensityFunction rawFn) {
        DensityFunction fn = unwrap(rawFn);
        String cached = cache2DLocal.get(fn);
        if (cached != null) {
            return cached;
        }
        String expr = compileExpr3D(fn, "lx", "0.0", "lz", "wx", "0", "wz", false, col2DBody, cache2DLocal);
        cache2DLocal.put(fn, expr);
        return expr;
    }

    private String compileExpr3D(
            DensityFunction rawFn,
            String lx, String y, String lz,
            String wx, String wy, String wz,
            boolean canHoist2D,
            StringBuilder out,
            Map<DensityFunction, String> localCache
    ) {
        DensityFunction fn = unwrap(rawFn);

        if (fn instanceof ConstantFunction cf) {
            return fmtFloat(cf.value());
        }
        if (fn instanceof SimpleDensityFunction sdf) {
            return switch (sdf) {
                case BLEND_ALPHA -> "1.0";
                case BLEND_OFFSET, BEARDIFIER -> "0.0";
            };
        }

        if (canHoist2D && (fn.domainAxes() & DensityFunction.AXIS_Y) == 0) {
            return hoist2DToStruct(fn);
        }

        String cached = localCache.get(fn);
        if (cached != null) {
            return cached;
        }

        String result;
        if (fn instanceof UpscaleFunction uf) {
            if (uf.x().mode() == UpscaleFunction.Mode.NEAREST_NEIGHBOR
                    && uf.y().mode() == UpscaleFunction.Mode.NEAREST_NEIGHBOR
                    && uf.z().mode() == UpscaleFunction.Mode.NEAREST_NEIGHBOR) {
                int cx = uf.x().cellSize();
                int cy = uf.y().cellSize();
                int cz = uf.z().cellSize();
                String nwx = (cx > 1) ? "(floorDiv(" + wx + ", " + cx + ") * " + cx + ")" : wx;
                String nwy = (cy > 1) ? "(floorDiv(" + wy + ", " + cy + ") * " + cy + ")" : wy;
                String nwz = (cz > 1) ? "(floorDiv(" + wz + ", " + cz + ") * " + cz + ")" : wz;
                String nlx = (cx > 1) ? bindVar(out, "float(" + nwx + " - g_originX)") : lx;
                String ny = (cy > 1) ? bindVar(out, "float(" + nwy + ")") : y;
                String nlz = (cz > 1) ? bindVar(out, "float(" + nwz + " - g_originZ)") : lz;
                result = compileExpr3D(uf.input(), nlx, ny, nlz, nwx, nwy, nwz, false, out, new IdentityHashMap<>());
            } else {
                result = compileExpr3D(uf.input(), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
            }
        } else if (fn instanceof NoiseFunction nf) {
            result = compileNoiseFunction(nf, lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
        } else if (fn instanceof ShiftNoiseFunction.Shift shift) {
            NoiseLayerTable.NoiseStackRef ref = getOrRegisterNoise(shift.offsetNoise(), 0.25, 0.25, NoiseLayerTable.AxisMapping.XYZ);
            result = bindVar(out, "(" + ref.glslFuncName() + "(" + ref.firstOctaveIndex() + ", " + ref.octaveCount()
                    + ", " + lx + ", " + y + ", " + lz + ") * 4.0)");
        } else if (fn instanceof ShiftNoiseFunction.ShiftA shiftA) {
            NoiseLayerTable.NoiseStackRef ref = getOrRegisterNoise(shiftA.offsetNoise(), 0.25, 0.0, NoiseLayerTable.AxisMapping.XZ0);
            result = bindVar(out, "(" + ref.glslFuncName() + "(" + ref.firstOctaveIndex() + ", " + ref.octaveCount()
                    + ", " + lx + ", 0.0, " + lz + ") * 4.0)");
        } else if (fn instanceof ShiftNoiseFunction.ShiftB shiftB) {
            NoiseLayerTable.NoiseStackRef ref = getOrRegisterNoise(shiftB.offsetNoise(), 0.25, 0.0, NoiseLayerTable.AxisMapping.ZX0);
            result = bindVar(out, "(" + ref.glslFuncName() + "(" + ref.firstOctaveIndex() + ", " + ref.octaveCount()
                    + ", " + lz + ", " + lx + ", 0.0) * 4.0)");
        } else if (fn instanceof BlendedNoise bn) {
            BlendedRefs refs = getOrRegisterBlended(bn);
            result = bindVar(out, "evalBlended("
                    + refs.minRef.firstOctaveIndex() + ", " + refs.minRef.octaveCount() + ", "
                    + refs.maxRef.firstOctaveIndex() + ", " + refs.maxRef.octaveCount() + ", "
                    + refs.mainRef.firstOctaveIndex() + ", " + refs.mainRef.octaveCount() + ", "
                    + lx + ", " + y + ", " + lz + ")");
        } else if (fn instanceof EndIslandFunction) {
            if (!hasEndIsland) {
                RandomSource rand = compileContext.createEndIslandRandom();
                rand.consumeCount(17292);
                SimplexNoise simplex = new SimplexNoise(rand, true);
                endIslandOctaveIndex = noiseTable.registerSimplex(simplex);
                hasEndIsland = true;
            }
            result = bindVar(out, "evalEndIsland(" + wx + ", " + wz + ")");
        } else if (fn instanceof GradientFunction gf) {
            result = compileGradient(gf, wx, wy, wz, out);
        } else if (fn instanceof DistanceToPointFunction dpf) {
            result = compileDistanceToPoint(dpf, wx, wy, wz, out);
        } else if (fn instanceof BinaryFunction bf) {
            String a = compileExpr3D(bf.left(), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
            String b = compileExpr3D(bf.right(), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
            String expr = switch (bf.type()) {
                case ADD -> "(" + a + " + " + b + ")";
                case SUB -> "(" + a + " - " + b + ")";
                case MUL -> "(" + a + " * " + b + ")";
                case DIV -> "(" + a + " / " + b + ")";
                case MIN -> "min(" + a + ", " + b + ")";
                case MAX -> "max(" + a + ", " + b + ")";
            };
            result = bindVar(out, expr);
        } else if (fn instanceof UnaryFunction uf) {
            String a = compileExpr3D(uf.input(), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
            String expr = switch (uf.type()) {
                case ABS -> "abs(" + a + ")";
                case SQUARE -> "(" + a + " * " + a + ")";
                case CUBE -> "(" + a + " * " + a + " * " + a + ")";
                case SQRT -> "sqrt(max(" + a + ", 0.0))";
                case HALF_NEGATIVE -> "(" + a + " > 0.0 ? " + a + " : " + a + " * 0.5)";
                case QUARTER_NEGATIVE -> "(" + a + " > 0.0 ? " + a + " : " + a + " * 0.25)";
                case RECIPROCAL -> "(1.0 / " + a + ")";
                case NEGATE -> "(-" + a + ")";
                case SQUEEZE -> "dfSqueeze(" + a + ")";
                case LOG -> "log(max(" + a + ", 1e-30))";
                case SIGN -> "sign(" + a + ")";
            };
            result = bindVar(out, expr);
        } else if (fn instanceof ClampFunction cf) {
            String a = compileExpr3D(cf.input(), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
            result = bindVar(out, "clamp(" + a + ", " + fmtFloat(cf.min()) + ", " + fmtFloat(cf.max()) + ")");
        } else if (fn instanceof LerpFunction lf) {
            String alpha = compileExpr3D(lf.alpha(), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
            String first = compileExpr3D(lf.first(), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
            String second = compileExpr3D(lf.second(), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
            result = bindVar(out, "mix(" + first + ", " + second + ", " + alpha + ")");
        } else if (fn instanceof PowFunction pf) {
            String base = compileExpr3D(pf.base(), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
            String exp = compileExpr3D(pf.exponent(), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
            // Guard against GLSL pow(0.0, <=0.0) / pow(<0.0, y) undefined behavior (NaN/Inf on GPU)
            result = bindVar(out, "(" + base + " > 0.0 ? pow(" + base + ", " + exp + ") : (" + exp + " == 0.0 ? 1.0 : 0.0))");
        } else if (fn instanceof RangeChoiceFunction rc) {
            String inp = compileExpr3D(rc.input(), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
            String v = nextVar();
            out.append("    float ").append(v).append(";\n");
            out.append("    if (").append(inp).append(" >= ").append(fmtFloat(rc.minInclusive()))
                    .append(" && ").append(inp).append(" < ").append(fmtFloat(rc.maxExclusive())).append(") {\n");
            StringBuilder inBranch = new StringBuilder();
            String inVal = compileExpr3D(rc.whenInRange(), lx, y, lz, wx, wy, wz, canHoist2D, inBranch, new IdentityHashMap<>(localCache));
            appendIndented(out, inBranch);
            out.append("        ").append(v).append(" = ").append(inVal).append(";\n");
            out.append("    } else {\n");
            StringBuilder outBranch = new StringBuilder();
            String outVal = compileExpr3D(rc.whenOutOfRange(), lx, y, lz, wx, wy, wz, canHoist2D, outBranch, new IdentityHashMap<>(localCache));
            appendIndented(out, outBranch);
            out.append("        ").append(v).append(" = ").append(outVal).append(";\n");
            out.append("    }\n");
            result = v;
        } else if (fn instanceof IntervalSelectFunction isf) {
            int count = isf.functions().size();
            if (count == 1) {
                result = compileExpr3D(isf.functions().get(0), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
            } else {
                String inp = compileExpr3D(isf.input(), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
                String v = nextVar();
                out.append("    float ").append(v).append(";\n");
                for (int i = 0; i < count; i++) {
                    if (i == 0) {
                        out.append("    if (").append(inp).append(" < ").append(fmtFloat(isf.thresholds().getFloat(0))).append(") {\n");
                    } else if (i < count - 1) {
                        out.append("    } else if (").append(inp).append(" < ").append(fmtFloat(isf.thresholds().getFloat(i))).append(") {\n");
                    } else {
                        out.append("    } else {\n");
                    }
                    StringBuilder br = new StringBuilder();
                    String val = compileExpr3D(isf.functions().get(i), lx, y, lz, wx, wy, wz, canHoist2D, br, new IdentityHashMap<>(localCache));
                    appendIndented(out, br);
                    out.append("        ").append(v).append(" = ").append(val).append(";\n");
                }
                out.append("    }\n");
                result = v;
            }
        } else if (fn instanceof RoundFunction rf) {
            String inp = compileExpr3D(rf.input(), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
            String mult = compileExpr3D(rf.multiple(), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
            String scaled = "(" + inp + " / " + mult + ")";
            String rounded = switch (rf.type()) {
                case FLOOR -> "floor(" + scaled + ")";
                case CEIL -> "ceil(" + scaled + ")";
                case ROUND -> "floor(" + scaled + " + 0.5)";
                case TRUNCATE -> "trunc(" + scaled + ")";
            };
            result = bindVar(out, "(" + rounded + " * " + mult + ")");
        } else if (fn instanceof SplineFunction sf) {
            result = compileSplineCall(sf.spline(), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
        } else if (fn instanceof DomainWarpFunction dw) {
            // Exact MC 26.4 DomainWarpFunction$Sampler: truncates offsets to int before adding to block coords
            String dx = compileExpr3D(dw.offsetX(), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
            String dy = compileExpr3D(dw.offsetY(), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
            String dz = compileExpr3D(dw.offsetZ(), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
            String idx = "iw_" + (varCounter++);
            String idy = "iw_" + (varCounter++);
            String idz = "iw_" + (varCounter++);
            out.append("    int ").append(idx).append(" = int(").append(dx).append(");\n");
            out.append("    int ").append(idy).append(" = int(").append(dy).append(");\n");
            out.append("    int ").append(idz).append(" = int(").append(dz).append(");\n");
            String nlx = bindVar(out, "(" + lx + " + float(" + idx + "))");
            String ny = bindVar(out, "(" + y + " + float(" + idy + "))");
            String nlz = bindVar(out, "(" + lz + " + float(" + idz + "))");
            String nwx = "(" + wx + " + " + idx + ")";
            String nwy = "(" + wy + " + " + idy + ")";
            String nwz = "(" + wz + " + " + idz + ")";
            result = compileExpr3D(dw.input(), nlx, ny, nlz, nwx, nwy, nwz, false, out, new IdentityHashMap<>());
        } else if (fn instanceof SliceFunction sf) {
            int coord = sf.coordinate();
            String nlx = lx, ny = y, nlz = lz, nwx = wx, nwy = wy, nwz = wz;
            switch (sf.axis()) {
                case X -> {
                    nlx = "float(" + coord + " - g_originX)";
                    nwx = Integer.toString(coord);
                }
                case Y -> {
                    ny = fmtFloat(coord);
                    nwy = Integer.toString(coord);
                }
                case Z -> {
                    nlz = "float(" + coord + " - g_originZ)";
                    nwz = Integer.toString(coord);
                }
            }
            result = compileExpr3D(sf.input(), nlx, ny, nlz, nwx, nwy, nwz, false, out, new IdentityHashMap<>());
        } else if (fn instanceof FindTopSurfaceFunction fts) {
            result = compileFindTopSurface(fts, lx, lz, wx, wz, out, localCache);
        } else {
            throw new UnsupportedOperationException(
                    "Unsupported Minecraft 26.4 DensityFunction node: " + fn.getClass().getName());
        }

        localCache.put(fn, result);
        return result;
    }

    /**
     * Compiles a CubicSpline tree into a compact data-driven flat SSBO table inside {@link NoiseLayerTable}
     * (eliminating ~120 KB of exponentially-inlined GLSL spline functions for ~5-10x faster cold shader compilation!).
     * Falls back to deduplicated GLSL helpers only if a custom datapack spline exceeds 4 coordinates or depth 7.
     */
    private String compileSplineCall(
            CubicSpline<SplineFunction.Coordinate> spline,
            String lx, String y, String lz,
            String wx, String wy, String wz,
            boolean canHoist2D,
            StringBuilder out,
            Map<DensityFunction, String> localCache
    ) {
        if (spline instanceof CubicSpline.Constant<SplineFunction.Coordinate> c) {
            return fmtFloat(c.value());
        }

        CompiledSplineFn compiled = getOrCompileSplineFn(spline);
        if (compiled.tableRootOffset >= 0) {
            String[] args = {"0.0", "0.0", "0.0", "0.0"};
            for (int i = 0; i < compiled.coordFunctions.size(); i++) {
                args[i] = compileExpr3D(
                        compiled.coordFunctions.get(i), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
            }
            return bindVar(out, "evalSpline(" + compiled.tableRootOffset + ", "
                    + args[0] + ", " + args[1] + ", " + args[2] + ", " + args[3] + ")");
        }

        StringBuilder call = new StringBuilder();
        call.append(compiled.fnName).append("(");
        for (int i = 0; i < compiled.coordFunctions.size(); i++) {
            if (i > 0) call.append(", ");
            String arg = compileExpr3D(
                    compiled.coordFunctions.get(i), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
            call.append(arg);
        }
        call.append(")");
        return bindVar(out, call.toString());
    }

    private CompiledSplineFn getOrCompileSplineFn(CubicSpline<SplineFunction.Coordinate> spline) {
        CompiledSplineFn existing = splineFnCache.get(spline);
        if (existing != null) {
            return existing;
        }

        // Collect all unique unwrapped coordinate DensityFunctions referenced anywhere in this spline subtree
        List<DensityFunction> coords = new ArrayList<>();
        Map<DensityFunction, Integer> coordToArg = new IdentityHashMap<>();
        int maxDepth = collectSplineCoordsAndDepth(spline, coords, coordToArg);

        if (coords.size() <= 4 && maxDepth <= 7) {
            Map<CubicSpline<?>, Integer> nodeOffsets = new IdentityHashMap<>();
            int rootOff = emitSplineTableNode(spline, coordToArg, nodeOffsets);
            CompiledSplineFn res = new CompiledSplineFn(null, rootOff, coords);
            splineFnCache.put(spline, res);
            return res;
        }

        String fnName = emitSplineHelper(spline, coords, coordToArg);
        CompiledSplineFn res = new CompiledSplineFn(fnName, -1, coords);
        splineFnCache.put(spline, res);
        return res;
    }

    private static int collectSplineCoordsAndDepth(
            CubicSpline<SplineFunction.Coordinate> spline,
            List<DensityFunction> coords,
            Map<DensityFunction, Integer> coordToArg
    ) {
        if (spline instanceof CubicSpline.Multipoint<SplineFunction.Coordinate> mp) {
            DensityFunction cf = unwrap(mp.coordinate().function());
            if (!coordToArg.containsKey(cf)) {
                coordToArg.put(cf, coords.size());
                coords.add(cf);
            }
            int childMax = 0;
            for (CubicSpline<SplineFunction.Coordinate> child : mp.values()) {
                int d = collectSplineCoordsAndDepth(child, coords, coordToArg);
                if (d > childMax) {
                    childMax = d;
                }
            }
            return 1 + childMax;
        }
        return 0;
    }

    private int emitSplineTableNode(
            CubicSpline<SplineFunction.Coordinate> spline,
            Map<DensityFunction, Integer> coordToArg,
            Map<CubicSpline<?>, Integer> nodeOffsets
    ) {
        Integer existing = nodeOffsets.get(spline);
        if (existing != null) {
            return existing;
        }
        CubicSpline.Multipoint<SplineFunction.Coordinate> mp = (CubicSpline.Multipoint<SplineFunction.Coordinate>) spline;
        DensityFunction cf = unwrap(mp.coordinate().function());
        int coordIdx = coordToArg.get(cf);
        List<CubicSpline<SplineFunction.Coordinate>> vals = mp.values();
        float[] locs = mp.locations();
        float[] derivs = mp.derivatives();
        int n = vals.size();

        int[] childOffsets = new int[n];
        float[] constVals = new float[n];
        for (int i = 0; i < n; i++) {
            CubicSpline<SplineFunction.Coordinate> child = vals.get(i);
            if (child instanceof CubicSpline.Constant<SplineFunction.Coordinate> c) {
                childOffsets[i] = -1;
                constVals[i] = c.value();
            } else {
                childOffsets[i] = emitSplineTableNode(child, coordToArg, nodeOffsets);
                constVals[i] = 0.0f;
            }
        }

        int relOff = noiseTable.allocateSplineInts(2 + n * 4);
        noiseTable.setSplineInt(relOff, coordIdx);
        noiseTable.setSplineInt(relOff + 1, n);
        for (int i = 0; i < n; i++) {
            int pt = relOff + 2 + i * 4;
            noiseTable.setSplineInt(pt, Float.floatToRawIntBits(locs[i]));
            noiseTable.setSplineInt(pt + 1, Float.floatToRawIntBits(derivs[i]));
            noiseTable.setSplineInt(pt + 2, childOffsets[i]);
            noiseTable.setSplineInt(pt + 3, Float.floatToRawIntBits(constVals[i]));
        }
        nodeOffsets.put(spline, relOff);
        return relOff;
    }

    private String emitSplineHelper(
            CubicSpline<SplineFunction.Coordinate> spline,
            List<DensityFunction> coords,
            Map<DensityFunction, Integer> coordToArg
    ) {
        if (spline instanceof CubicSpline.Constant<SplineFunction.Coordinate> c) {
            return fmtFloat(c.value());
        }

        CompiledSplineFn existing = splineFnCache.get(spline);
        if (existing != null && existing.coordFunctions.equals(coords)) {
            return existing.fnName;
        }

        CubicSpline.Multipoint<SplineFunction.Coordinate> mp = (CubicSpline.Multipoint<SplineFunction.Coordinate>) spline;
        DensityFunction cf = unwrap(mp.coordinate().function());
        int argIdx = coordToArg.get(cf);
        String pVar = "p" + argIdx;

        // First recursively emit helper functions for any non-constant children so each child is emitted ONCE
        List<CubicSpline<SplineFunction.Coordinate>> vals = mp.values();
        int n = vals.size();
        String[] childExprs = new String[n];
        StringBuilder argPass = new StringBuilder();
        for (int i = 0; i < coords.size(); i++) {
            if (i > 0) argPass.append(", ");
            argPass.append("p").append(i);
        }

        for (int i = 0; i < n; i++) {
            CubicSpline<SplineFunction.Coordinate> child = vals.get(i);
            if (child instanceof CubicSpline.Constant<SplineFunction.Coordinate> c) {
                childExprs[i] = fmtFloat(c.value());
            } else {
                String childFn = emitSplineHelper(child, coords, coordToArg);
                childExprs[i] = childFn + "(" + argPass + ")";
            }
        }

        String fnName = "eval_spline_" + (funcCounter++);
        float[] locs = mp.locations();
        float[] derivs = mp.derivatives();

        helpers.append("float ").append(fnName).append("(");
        for (int i = 0; i < coords.size(); i++) {
            if (i > 0) helpers.append(", ");
            helpers.append("float p").append(i);
        }
        helpers.append(") {\n");

        if (n == 1) {
            helpers.append("    return ").append(childExprs[0]).append(";\n");
            helpers.append("}\n");
            return fnName;
        }

        // Left boundary
        helpers.append("    if (").append(pVar).append(" <= ").append(fmtFloat(locs[0])).append(") {\n");
        if (derivs[0] == 0.0f) {
            helpers.append("        return ").append(childExprs[0]).append(";\n");
        } else {
            helpers.append("        return ").append(childExprs[0]).append(" + ").append(fmtFloat(derivs[0]))
                    .append(" * (").append(pVar).append(" - ").append(fmtFloat(locs[0])).append(");\n");
        }
        helpers.append("    }\n");

        // Interior segments
        for (int i = 0; i < n - 1; i++) {
            float l0 = locs[i];
            float l1 = locs[i + 1];
            float dl = l1 - l0;
            helpers.append("    if (").append(pVar).append(" < ").append(fmtFloat(l1)).append(") {\n");
            helpers.append("        float v0 = ").append(childExprs[i]).append(";\n");
            helpers.append("        float v1 = ").append(childExprs[i + 1]).append(";\n");
            helpers.append("        float t = (").append(pVar).append(" - ").append(fmtFloat(l0))
                    .append(") / ").append(fmtFloat(dl)).append(";\n");
            helpers.append("        return hermiteSpline(v0, v1, ")
                    .append(fmtFloat(derivs[i] * dl)).append(", ")
                    .append(fmtFloat(derivs[i + 1] * dl)).append(", t);\n");
            helpers.append("    }\n");
        }

        // Right boundary
        if (derivs[n - 1] == 0.0f) {
            helpers.append("    return ").append(childExprs[n - 1]).append(";\n");
        } else {
            helpers.append("    return ").append(childExprs[n - 1]).append(" + ").append(fmtFloat(derivs[n - 1]))
                    .append(" * (").append(pVar).append(" - ").append(fmtFloat(locs[n - 1])).append(");\n");
        }
        helpers.append("}\n");

        splineFnCache.put(spline, new CompiledSplineFn(fnName, -1, coords));
        return fnName;
    }

    private String compileNoiseFunction(
            NoiseFunction nf,
            String lx, String y, String lz,
            String wx, String wy, String wz,
            boolean canHoist2D,
            StringBuilder out,
            Map<DensityFunction, String> localCache
    ) {
        String sx = isZeroConst(nf.shiftX()) ? null
                : compileExpr3D(nf.shiftX(), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
        String sy = isZeroConst(nf.shiftY()) ? null
                : compileExpr3D(nf.shiftY(), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);
        String sz = isZeroConst(nf.shiftZ()) ? null
                : compileExpr3D(nf.shiftZ(), lx, y, lz, wx, wy, wz, canHoist2D, out, localCache);

        // Vanilla NoiseFunction$ShiftedXzSampler / ShiftedXyzSampler evaluates:
        //   noise.get(blockX * xzScale + shiftX, blockY * yScale + shiftY, blockZ * xzScale + shiftZ)
        // Since evalNoiseStack multiplies its (px, py, pz) arguments by (xzScale, yScale, xzScale),
        // shift values MUST be scaled by (1 / xzScale) and (1 / yScale) so shiftX/Z are NOT shrunk 4x!
        double invXz = (nf.xzScale() != 0.0) ? (1.0 / nf.xzScale()) : 1.0;
        double invY = (nf.yScale() != 0.0) ? (1.0 / nf.yScale()) : 1.0;
        String px = (sx == null) ? lx
                : (Math.abs(invXz - 1.0) < 1e-6 ? "(" + lx + " + " + sx + ")"
                : "(" + lx + " + (" + sx + ") * " + fmtFloat((float) invXz) + ")");
        String py = (nf.yScale() == 0.0 && sy == null) ? "0.0"
                : ((nf.yScale() == 0.0) ? sy
                : ((sy == null) ? y
                : (Math.abs(invY - 1.0) < 1e-6 ? "(" + y + " + " + sy + ")"
                : "(" + y + " + (" + sy + ") * " + fmtFloat((float) invY) + ")")));
        String pz = (sz == null) ? lz
                : (Math.abs(invXz - 1.0) < 1e-6 ? "(" + lz + " + " + sz + ")"
                : "(" + lz + " + (" + sz + ") * " + fmtFloat((float) invXz) + ")");

        NoiseLayerTable.AxisMapping mapping = (nf.yScale() == 0.0 && sy == null)
                ? NoiseLayerTable.AxisMapping.XZ0
                : NoiseLayerTable.AxisMapping.XYZ;
        double effectiveYScale = (nf.yScale() == 0.0 && sy != null) ? 1.0 : nf.yScale();
        NoiseLayerTable.NoiseStackRef ref = getOrRegisterNoise(nf.noise(), nf.xzScale(), effectiveYScale, mapping);
        return bindVar(out, ref.glslFuncName() + "(" + ref.firstOctaveIndex() + ", " + ref.octaveCount()
                + ", " + px + ", " + py + ", " + pz + ")");
    }

    private String compileGradient(GradientFunction gf, String wx, String wy, String wz, StringBuilder out) {
        int fromC = gf.fromCoordinate().resolve(compileContext);
        int toC = gf.toCoordinate().resolve(compileContext);
        float fromV = gf.fromValue();
        float toV = gf.toValue();

        String coord = switch (gf.axis()) {
            case X -> wx;
            case Y -> wy;
            case Z -> wz;
        };

        int range = toC - fromC;
        if (range == 0) {
            toC = fromC + 1;
            range = 1;
        }

        if (gf.tiling() == TilingMode.CLAMP_TO_EDGE) {
            int minC = Math.min(fromC, toC);
            int maxC = Math.max(fromC, toC);
            float slope = (toV - fromV) / (float) range;
            return bindVar(out, "(" + fmtFloat(fromV) + " + float(clamp(" + coord + ", " + minC + ", " + maxC + ") - "
                    + fromC + ") * " + fmtFloat(slope) + ")");
        } else if (gf.tiling() == TilingMode.REPEAT) {
            int absR = Math.abs(range);
            if (range > 0) {
                float slope = (toV - fromV) / (float) range;
                return bindVar(out, "(" + fmtFloat(fromV) + " + float(imod(" + coord + " - " + fromC + ", " + absR
                        + ")) * " + fmtFloat(slope) + ")");
            } else {
                // Signed negative range: vanilla floorMod(coord - fromC, range) wraps in (range, 0]
                float slope = (toV - fromV) / (float) absR;
                return bindVar(out, "(" + fmtFloat(fromV) + " + float(imod(" + fromC + " - " + coord + ", " + absR
                        + ")) * " + fmtFloat(slope) + ")");
            }
        } else {
            int absR = Math.abs(range);
            int period = 2 * absR;
            String m = bindVar(out, "float(imod(" + coord + " - " + fromC + ", " + period + "))");
            String folded = "(" + m + " <= " + fmtFloat(absR) + " ? " + m + " : " + fmtFloat(period) + " - " + m + ")";
            return bindVar(out, "mix(" + fmtFloat(fromV) + ", " + fmtFloat(toV) + ", " + folded + " / " + fmtFloat(absR) + ")");
        }
    }

    private String compileDistanceToPoint(DistanceToPointFunction dpf, String wx, String wy, String wz, StringBuilder out) {
        Vec3i p = dpf.point();
        String dx = "float(" + wx + " - " + p.getX() + ")";
        String dy = "float(" + wy + " - " + p.getY() + ")";
        String dz = "float(" + wz + " - " + p.getZ() + ")";
        String expr = switch (dpf.metric()) {
            case EUCLIDEAN -> "sqrt(" + dx + "*" + dx + " + " + dy + "*" + dy + " + " + dz + "*" + dz + ")";
            case EUCLIDEAN_SQUARED -> "(" + dx + "*" + dx + " + " + dy + "*" + dy + " + " + dz + "*" + dz + ")";
            case MANHATTAN -> "(abs(" + dx + ") + abs(" + dy + ") + abs(" + dz + "))";
            case CHEBYSHEV -> "max(max(abs(" + dx + "), abs(" + dy + ")), abs(" + dz + "))";
        };
        return bindVar(out, expr);
    }

    private void precompile2DDeps(
            DensityFunction rawFn,
            String lx, String lz, String wx, String wz,
            StringBuilder out,
            Map<DensityFunction, String> localCache,
            Set<DensityFunction> visited
    ) {
        if (rawFn == null) return;
        DensityFunction fn = unwrap(rawFn);
        if (!visited.add(fn) || localCache.containsKey(fn)) {
            return;
        }
        if ((fn.domainAxes() & DensityFunction.AXIS_Y) == 0) {
            compileExpr3D(fn, lx, "0.0", lz, wx, "0", wz, false, out, localCache);
            return;
        }
        if (fn instanceof UnaryFunction uf) {
            precompile2DDeps(uf.input(), lx, lz, wx, wz, out, localCache, visited);
        } else if (fn instanceof BinaryFunction bf) {
            precompile2DDeps(bf.left(), lx, lz, wx, wz, out, localCache, visited);
            precompile2DDeps(bf.right(), lx, lz, wx, wz, out, localCache, visited);
        } else if (fn instanceof ClampFunction cf) {
            precompile2DDeps(cf.input(), lx, lz, wx, wz, out, localCache, visited);
        } else if (fn instanceof PowFunction pf) {
            precompile2DDeps(pf.base(), lx, lz, wx, wz, out, localCache, visited);
        } else if (fn instanceof IntervalSelectFunction isf) {
            precompile2DDeps(isf.input(), lx, lz, wx, wz, out, localCache, visited);
            for (DensityFunction child : isf.functions()) {
                precompile2DDeps(child, lx, lz, wx, wz, out, localCache, visited);
            }
        } else if (fn instanceof UpscaleFunction up) {
            precompile2DDeps(up.input(), lx, lz, wx, wz, out, localCache, visited);
        } else if (fn instanceof SplineFunction sf) {
            precompileSpline2DDeps(sf.spline(), lx, lz, wx, wz, out, localCache, visited);
        }
    }

    private void precompileSpline2DDeps(
            CubicSpline<SplineFunction.Coordinate> spline,
            String lx, String lz, String wx, String wz,
            StringBuilder out,
            Map<DensityFunction, String> localCache,
            Set<DensityFunction> visited
    ) {
        if (spline instanceof CubicSpline.Multipoint<SplineFunction.Coordinate> mp) {
            precompile2DDeps(mp.coordinate().function(), lx, lz, wx, wz, out, localCache, visited);
            for (CubicSpline<SplineFunction.Coordinate> child : mp.values()) {
                precompileSpline2DDeps(child, lx, lz, wx, wz, out, localCache, visited);
            }
        }
    }

    private String compileFindTopSurface(
            FindTopSurfaceFunction fts,
            String lx, String lz, String wx, String wz,
            StringBuilder out,
            Map<DensityFunction, String> localCache
    ) {
        String upperExpr = compileExpr3D(fts.upperBound(), lx, "0.0", lz, wx, "0", wz, false, out, localCache);
        int lower = fts.lowerBound();
        int step = Math.max(1, fts.cellHeight());

        // Pre-compile any 2D-only sub-DAGs of fts.density() OUTSIDE the Y loop into localCache!
        precompile2DDeps(fts.density(), lx, lz, wx, wz, out, localCache, Collections.newSetFromMap(new IdentityHashMap<>()));

        // Compile inner density directly inside the loop body so it reuses all hoisted 2D locals!
        String resVar = nextVar();
        String topVar = nextVar();
        String iyVar = "iy_" + (varCounter++);
        out.append("    float ").append(resVar).append(" = ").append(fmtFloat(lower)).append(";\n");
        out.append("    int ").append(topVar).append(" = int(floor(").append(upperExpr).append(" / ")
                .append(fmtFloat(step)).append(")) * ").append(step).append(";\n");
        out.append("    for (int ").append(iyVar).append(" = ").append(topVar)
                .append("; ").append(iyVar).append(" >= ").append(lower)
                .append("; ").append(iyVar).append(" -= ").append(step).append(") {\n");

        StringBuilder loopBody = new StringBuilder();
        Map<DensityFunction, String> loopCache = new IdentityHashMap<>(localCache);
        String dExpr = compileExpr3D(fts.density(), lx, "float(" + iyVar + ")", lz, wx, iyVar, wz, false, loopBody, loopCache);
        appendIndented(out, loopBody);
        out.append("        if (").append(dExpr).append(" > 0.0) {\n");
        out.append("            ").append(resVar).append(" = float(").append(iyVar).append(");\n");
        out.append("            break;\n");
        out.append("        }\n");
        out.append("    }\n");
        return resVar;
    }

    private NoiseLayerTable.NoiseStackRef getOrRegisterNoise(
            Holder<NormalNoise> holder,
            double xzScale,
            double yScale,
            NoiseLayerTable.AxisMapping mapping
    ) {
        NoiseKey key = new NoiseKey(holder, xzScale, yScale, mapping);
        NoiseLayerTable.NoiseStackRef existing = noiseStackCache.get(key);
        if (existing != null) {
            return existing;
        }
        Noise noise = compileContext.createNoiseSampler(holder);
        NoiseLayerTable.NoiseStackRef ref = noiseTable.registerNoise(noise, xzScale, yScale, mapping);
        noiseStackCache.put(key, ref);
        return ref;
    }

    private BlendedRefs getOrRegisterBlended(BlendedNoise bn) {
        BlendedRefs existing = blendedCache.get(bn);
        if (existing != null) {
            return existing;
        }
        RandomSource rand = compileContext.createRandom(BlendedNoise.NOISE_SEED);
        BlendedNoise.FbmSet fbm = bn.createFbmSet(rand);
        double xzMult = 684.412 * bn.xzScale();
        double yMult = 684.412 * bn.yScale();

        NoiseLayerTable.NoiseStackRef minRef = noiseTable.registerNoise(fbm.minLimitNoise(), xzMult, yMult);
        NoiseLayerTable.NoiseStackRef maxRef = noiseTable.registerNoise(fbm.maxLimitNoise(), xzMult, yMult);
        NoiseLayerTable.NoiseStackRef mainRef = noiseTable.registerNoise(
                fbm.mainNoise(), xzMult / bn.xzFactor(), yMult / bn.yFactor());

        BlendedRefs refs = new BlendedRefs(minRef, maxRef, mainRef);
        blendedCache.put(bn, refs);
        return refs;
    }

    public static DensityFunction unwrap(DensityFunction fn) {
        while (true) {
            if (fn instanceof DensityFunctions.HolderHolder hh) {
                fn = hh.function().value();
            } else if (fn instanceof CacheFunction cf) {
                fn = cf.input();
            } else if (fn instanceof BlendDensityFunction bdf) {
                fn = bdf.input();
            } else if (fn instanceof TracyProfiledFunction tpf) {
                fn = tpf.function();
            } else {
                return fn;
            }
        }
    }

    private static boolean isZeroConst(DensityFunction fn) {
        DensityFunction u = unwrap(fn);
        return u instanceof ConstantFunction cf && cf.value() == 0.0f;
    }

    private static boolean isTrivialLiteral(String expr) {
        return !expr.isEmpty() && (Character.isDigit(expr.charAt(0)) || expr.charAt(0) == '-');
    }

    private String nextVar() {
        return "v" + (varCounter++);
    }

    private String bindVar(StringBuilder out, String expr) {
        String v = nextVar();
        out.append("    float ").append(v).append(" = ").append(expr).append(";\n");
        return v;
    }

    private static void appendIndented(StringBuilder dst, StringBuilder src) {
        for (String line : src.toString().split("\n")) {
            if (!line.isEmpty()) {
                dst.append("    ").append(line).append("\n");
            }
        }
    }

    public static String fmtFloat(float f) {
        if (Float.isNaN(f) || Float.isInfinite(f)) {
            return "0.0";
        }
        String s = String.format(Locale.ROOT, "%.8g", f);
        if (!s.contains(".") && !s.contains("e") && !s.contains("E")) {
            s += ".0";
        }
        return s;
    }
}
