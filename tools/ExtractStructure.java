import java.lang.reflect.Field;
import java.lang.reflect.InvocationHandler;
import java.lang.reflect.Proxy;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.function.Function;
import net.minecraft.SharedConstants;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.IntTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.NbtIo;
import net.minecraft.nbt.NbtUtils;
import net.minecraft.server.Bootstrap;
import net.minecraft.util.RandomSource;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.LevelHeightAccessor;
import net.minecraft.world.level.WorldGenLevel;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.ProtoChunk;
import net.minecraft.world.level.chunk.UpgradeData;
import net.minecraft.world.level.levelgen.structure.BoundingBox;
import net.minecraft.world.level.levelgen.structure.ScatteredFeaturePiece;
import net.minecraft.world.level.levelgen.structure.structures.DesertPyramidPiece;
import net.minecraft.world.level.levelgen.structure.structures.JungleTemplePiece;
import net.minecraft.world.level.levelgen.structure.structures.SwampHutPiece;

/**
 * Writes the structures that the game builds in code as template files. This runs that
 * code in an empty world and records the blocks. See tools/extract_structures.sh.
 *
 * Arguments: output folder, and optionally the direction they face. The default, south,
 * is the one in which the game neither turns nor mirrors them.
 */
public class ExtractStructure {
    static final int GROUND = 64;
    static final Map<String, Function<RandomSource, ScatteredFeaturePiece>> PIECES = Map.of(
        "desert_pyramid", random -> new DesertPyramidPiece(random, 0, 0),
        "jungle_temple", random -> new JungleTemplePiece(random, 0, 0),
        "swamp_hut", random -> new SwampHutPiece(random, 0, 0));

    public static void main(String[] args) throws Exception {
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        Direction facing = args.length > 1 ? Direction.byName(args[1]) : Direction.SOUTH;
        for (String name : PIECES.keySet()) {
            extract(name, facing, Path.of(args[0], name, name + ".nbt"));
        }
    }

    static void extract(String name, Direction facing, Path output) throws Exception {
        // Fences ask their chunk to connect them later. This one is empty and ignores it.
        ProtoChunk chunk = new ProtoChunk(
            new ChunkPos(0, 0), UpgradeData.EMPTY, LevelHeightAccessor.create(0, 0), null, null);
        Map<BlockPos, BlockState> world = new TreeMap<>();
        InvocationHandler handler = (proxy, method, a) -> switch (method.getName()) {
            case "setBlock" -> {
                BlockState state = (BlockState) a[1];
                // The temple gets its moss at random, so a pattern here would mislead.
                if (state.is(Blocks.MOSSY_COBBLESTONE)) state = Blocks.COBBLESTONE.defaultBlockState();
                world.put(((BlockPos) a[0]).immutable(), state);
                yield true;
            }
            case "getBlockState" -> {
                BlockPos pos = (BlockPos) a[0];
                BlockState ground = (pos.getY() < GROUND ? Blocks.SAND : Blocks.AIR).defaultBlockState();
                yield world.getOrDefault(pos, ground);
            }
            case "getFluidState" -> Blocks.AIR.defaultBlockState().getFluidState();
            case "getHeightmapPos" -> ((BlockPos) a[1]).atY(GROUND);
            case "getChunk" -> chunk;
            case "getMinY" -> -64;
            case "getMaxY" -> 319;
            case "getRandom" -> RandomSource.create(0);
            case "getSeed" -> 0L;
            case "getBlockEntity" -> null; // chests stay empty
            default -> throw new UnsupportedOperationException(method.toString());
        };
        WorldGenLevel level = (WorldGenLevel) Proxy.newProxyInstance(
            WorldGenLevel.class.getClassLoader(), new Class<?>[] {WorldGenLevel.class}, handler);

        // The direction is drawn at random and decides the box, so draw until it is right.
        ScatteredFeaturePiece piece;
        long seed = 0;
        do {
            piece = PIECES.get(name).apply(RandomSource.create(seed++));
        } while (piece.getOrientation() != facing);
        if (piece instanceof SwampHutPiece) {
            // Otherwise it spawns a witch and a cat, which needs a real world.
            for (String field : List.of("spawnedWitch", "spawnedCat")) {
                Field spawned = SwampHutPiece.class.getDeclaredField(field);
                spawned.setAccessible(true);
                spawned.setBoolean(piece, true);
            }
        }
        BoundingBox everywhere = new BoundingBox(-100, -64, -100, 100, 319, 100);
        piece.postProcess(level, null, null, RandomSource.create(0), everywhere, new ChunkPos(0, 0), BlockPos.ZERO);

        // What lies below the floor is out of sight, or depends on the ground.
        int floor = piece.getBoundingBox().minY();
        world.keySet().removeIf(pos -> pos.getY() < floor);

        List<BlockState> palette = new ArrayList<>();
        ListTag blocks = new ListTag();
        int[] size = new int[3];
        for (var entry : world.entrySet()) {
            BlockPos pos = entry.getKey();
            if (!palette.contains(entry.getValue())) palette.add(entry.getValue());
            int[] at = {pos.getX(), pos.getY() - floor, pos.getZ()};
            for (int i = 0; i < 3; i++) {
                if (at[i] < 0) throw new IllegalStateException("block outside the box: " + pos);
                size[i] = Math.max(size[i], at[i] + 1);
            }
            CompoundTag block = new CompoundTag();
            block.put("pos", numbers(at));
            block.putInt("state", palette.indexOf(entry.getValue()));
            blocks.add(block);
        }
        ListTag states = new ListTag();
        for (BlockState state : palette) states.add(NbtUtils.writeBlockState(state));
        CompoundTag root = new CompoundTag();
        root.put("size", numbers(size));
        root.put("palette", states);
        root.put("blocks", blocks);

        Files.createDirectories(output.toAbsolutePath().getParent());
        NbtIo.writeCompressed(root, output);
        System.out.println(name + ": " + blocks.size() + " blocks, size " + size[0] + "x" + size[1] + "x" + size[2]);
    }

    static ListTag numbers(int[] values) {
        ListTag list = new ListTag();
        for (int value : values) list.add(IntTag.valueOf(value));
        return list;
    }
}
