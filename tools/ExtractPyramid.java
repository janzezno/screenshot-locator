import java.lang.reflect.InvocationHandler;
import java.lang.reflect.Proxy;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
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
import net.minecraft.world.level.WorldGenLevel;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.levelgen.structure.BoundingBox;
import net.minecraft.world.level.levelgen.structure.structures.DesertPyramidPiece;

/**
 * Writes the desert pyramid as a template file. The game builds it in code, so this
 * runs that code in an empty world and records the blocks. See tools/extract_pyramid.sh.
 *
 * Arguments: output file, and optionally the direction it faces. The default, south, is
 * the one in which the game neither turns nor mirrors it.
 */
public class ExtractPyramid {
    static final int GROUND = 64;

    public static void main(String[] args) throws Exception {
        SharedConstants.tryDetectVersion();
        Bootstrap.bootStrap();
        Direction facing = args.length > 1 ? Direction.byName(args[1]) : Direction.SOUTH;

        Map<BlockPos, BlockState> world = new TreeMap<>();
        InvocationHandler handler = (proxy, method, a) -> switch (method.getName()) {
            case "setBlock" -> {
                world.put(((BlockPos) a[0]).immutable(), (BlockState) a[1]);
                yield true;
            }
            case "getBlockState" -> {
                BlockPos pos = (BlockPos) a[0];
                BlockState ground = (pos.getY() < GROUND ? Blocks.SAND : Blocks.AIR).defaultBlockState();
                yield world.getOrDefault(pos, ground);
            }
            case "getFluidState" -> Blocks.AIR.defaultBlockState().getFluidState();
            case "getHeightmapPos" -> ((BlockPos) a[1]).atY(GROUND);
            case "getMinY" -> -64;
            case "getMaxY" -> 319;
            case "getRandom" -> RandomSource.create(0);
            case "getSeed" -> 0L;
            case "getBlockEntity" -> null; // chests stay empty
            default -> throw new UnsupportedOperationException(method.toString());
        };
        WorldGenLevel level = (WorldGenLevel) Proxy.newProxyInstance(
            WorldGenLevel.class.getClassLoader(), new Class<?>[] {WorldGenLevel.class}, handler);

        DesertPyramidPiece piece = new DesertPyramidPiece(RandomSource.create(0), 0, 0);
        piece.setOrientation(facing); // it is square, so its box stays the same
        BoundingBox everywhere = new BoundingBox(-100, -64, -100, 100, 319, 100);
        piece.postProcess(level, null, null, RandomSource.create(0), everywhere, new ChunkPos(0, 0), BlockPos.ZERO);

        // What lies below the floor is out of sight, and partly random.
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

        Path output = Path.of(args[0]);
        Files.createDirectories(output.toAbsolutePath().getParent());
        NbtIo.writeCompressed(root, output);
        System.out.println(blocks.size() + " blocks, size " + size[0] + "x" + size[1] + "x" + size[2]);
    }

    static ListTag numbers(int[] values) {
        ListTag list = new ListTag();
        for (int value : values) list.add(IntTag.valueOf(value));
        return list;
    }
}
