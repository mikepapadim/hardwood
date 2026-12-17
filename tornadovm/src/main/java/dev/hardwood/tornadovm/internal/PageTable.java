/*
 *  SPDX-License-Identifier: Apache-2.0
 *
 *  Copyright The original authors
 *
 *  Licensed under the Apache Software License version 2.0, available at http://www.apache.org/licenses/LICENSE-2.0
 */
package dev.hardwood.tornadovm.internal;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.Executor;

import dev.hardwood.internal.reader.batch.Dictionary;
import dev.hardwood.internal.scan.StagedChunk;
import dev.hardwood.internal.scan.StagedPage;
import dev.hardwood.metadata.CompressionCodec;
import dev.hardwood.metadata.Encoding;
import dev.hardwood.metadata.PhysicalType;
import dev.hardwood.reader.ParquetReadException;
import dev.hardwood.schema.ColumnSchema;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.arrays.LongArray;

import static dev.hardwood.tornadovm.internal.DeviceKernels.PAGE_INTS;
import static dev.hardwood.tornadovm.internal.DeviceKernels.RUN_INTS;

/// The staged chunks of one row group laid out for [DeviceKernels]: what each page and run takes
/// is worked out on the host first ([#of]), so the device buffers can be sized before anything
/// is written to them ([#write]).
public final class PageTable {

    /// Bytes past each id section, so the kernels' five-byte window never reads past it.
    private static final int ID_PADDING = 8;

    private static final ValueLayout.OfInt INT = ValueLayout.JAVA_INT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfLong LONG = ValueLayout.JAVA_LONG_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfFloat FLOAT = ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(ByteOrder.LITTLE_ENDIAN);
    private static final ValueLayout.OfDouble DOUBLE = ValueLayout.JAVA_DOUBLE_UNALIGNED
            .withOrder(ByteOrder.LITTLE_ENDIAN);

    private final List<ColumnLayout> columns;
    private final long hostBytes;
    private final long dataBytes;
    private final int pageCount;
    private final int runInts;
    private final int hostRunInts;
    private final int vmapInts;
    private final int rows;
    private final int compressedPages;
    private final long compressedBytes;
    private final CompressionCodec codec;

    private PageTable(List<ColumnLayout> columns, long hostBytes, long dataBytes, int pageCount, int runInts, int hostRunInts,
                      int vmapInts, int rows, int compressedPages, long compressedBytes, CompressionCodec codec) {
        this.columns = columns;
        this.hostBytes = hostBytes;
        this.dataBytes = dataBytes;
        this.pageCount = pageCount;
        this.runInts = runInts;
        this.hostRunInts = hostRunInts;
        this.vmapInts = vmapInts;
        this.rows = rows;
        this.compressedPages = compressedPages;
        this.compressedBytes = compressedBytes;
        this.codec = codec;
    }

    /// Whether the device decodes `column`: a fixed-width flat column whose pages are all `PLAIN`
    /// or dictionary ids.
    public static boolean decodesOnDevice(StagedChunk chunk) {
        PhysicalType type = chunk.column().type();
        if (type != PhysicalType.INT32 && type != PhysicalType.INT64 && type != PhysicalType.FLOAT
                && type != PhysicalType.DOUBLE) {
            return false;
        }
        for (StagedPage page : chunk.pages()) {
            if (page.encoding() != Encoding.PLAIN && !isDictionary(page.encoding())) {
                return false;
            }
        }
        return true;
    }

    /// Lays out `chunks`, the staged chunks of one row group the device decodes.
    ///
    /// @throws ParquetReadException if a page's ids are malformed or name no dictionary entry
    public static PageTable of(List<StagedChunk> chunks) {
        return ofRowGroups(List.of(chunks));
    }

    /// Lays out the staged chunks of consecutive row groups as one table: a column's pages run
    /// through every row group in order, each row group's rows after the previous one's, and each
    /// chunk keeps its own dictionary.
    ///
    /// @param rowGroups per row group, its staged chunks in column order
    /// @throws ParquetReadException if a page's ids are malformed or name no dictionary entry, or a
    ///         row group's columns disagree on its rows
    public static PageTable ofRowGroups(List<List<StagedChunk>> rowGroups) {
        int columnCount = rowGroups.get(0).size();
        long[] bases = new long[rowGroups.size()];
        long rows = 0;
        for (int g = 0; g < rowGroups.size(); g++) {
            List<StagedChunk> group = rowGroups.get(g);
            if (group.size() != columnCount) {
                throw new IllegalArgumentException("Row group " + g + " has " + group.size() + " columns, not "
                        + columnCount);
            }
            long groupRows = -1;
            for (StagedChunk chunk : group) {
                if (!decodesOnDevice(chunk)) {
                    throw new IllegalArgumentException("Column '" + chunk.column().fieldPath()
                            + "' is not decoded on the device");
                }
                if (groupRows >= 0 && chunk.rows() != groupRows) {
                    throw new ParquetReadException("Column '" + chunk.column().fieldPath() + "' has " + chunk.rows()
                            + " rows, not the " + groupRows + " of the row group's other columns");
                }
                groupRows = chunk.rows();
            }
            bases[g] = rows;
            rows += Math.max(groupRows, 0);
        }
        List<ColumnLayout> columns = new ArrayList<>(columnCount);
        long host = 0;
        long device = 0;
        int pages = 0;
        int runs = 0;
        int deviceRuns = 0;
        int vmap = 0;
        for (int c = 0; c < columnCount; c++) {
            ColumnLayout column = new ColumnLayout(pages);
            for (int g = 0; g < rowGroups.size(); g++) {
                column.add(rowGroups.get(g).get(c), bases[g], host, device, runs, deviceRuns, vmap);
                host = column.hostEnd;
                device = column.deviceEnd;
                runs = column.runEnd;
                deviceRuns = column.deviceRunEnd;
                vmap = column.vmapEnd;
            }
            columns.add(column);
            pages += column.pages.size();
        }
        // the pages the device decompresses follow the host's bytes in `data`, back to back
        long base = align8(host);
        int compressedPages = 0;
        long compressedBytes = 0;
        CompressionCodec codec = null;
        for (ColumnLayout column : columns) {
            for (PageLayout page : column.pages) {
                if (page.page().compressed()) {
                    int[] descriptor = page.descriptor();
                    descriptor[DeviceKernels.P_VALUES] = Math.toIntExact(base + descriptor[DeviceKernels.P_VALUES]);
                    descriptor[DeviceKernels.P_END] = Math.toIntExact(base + descriptor[DeviceKernels.P_END]);
                    // the device's run slots follow the host's runs
                    descriptor[DeviceKernels.P_RUN_START] += runs / RUN_INTS;
                    page.compressedAt[0] = compressedBytes;
                    page.compressedAt[1] = compressedPages;
                    compressedBytes += page.page().values().limit();
                    compressedPages++;
                    if (codec != null && codec != page.page().codec()) {
                        throw new IllegalArgumentException("Pages compressed with " + codec + " and "
                                + page.page().codec() + " in one row group");
                    }
                    codec = page.page().codec();
                }
            }
        }
        return new PageTable(columns, host, base + device + ID_PADDING, pages, Math.addExact(runs, deviceRuns), runs,
                vmap, Math.toIntExact(rows),
                compressedPages, compressedBytes, codec);
    }

    /// The bytes of `data` the host writes: the dictionaries and the pages staged decompressed.
    public long hostBytes() {
        return hostBytes;
    }

    /// The pages whose value sections the device decompresses.
    public int compressedPages() {
        return compressedPages;
    }

    /// The compressed bytes of those pages, back to back.
    public long compressedBytes() {
        return compressedBytes;
    }

    /// The codec of those pages, `null` without any.
    public CompressionCodec codec() {
        return codec;
    }

    public long dataBytes() {
        return dataBytes;
    }

    public int pageCount() {
        return pageCount;
    }

    public int runInts() {
        return runInts;
    }

    /// The run ints the host writes: the runs of the pages it decompressed. The device's run slots
    /// follow them.
    public int hostRunInts() {
        return hostRunInts;
    }

    public int vmapInts() {
        return vmapInts;
    }

    public int rows() {
        return rows;
    }

    /// The first page of column `index` in `pages`.
    public int firstPage(int index) {
        return columns.get(index).firstPage;
    }

    /// The pages of column `index`.
    public int pageCount(int index) {
        return columns.get(index).pages.size();
    }

    /// Whether column `index` holds a null in this row group.
    public boolean hasNulls(int index) {
        return columns.get(index).hasNulls;
    }

    /// Writes the layout into device buffers at least as large as it needs, one column per task of
    /// `executor`, and waits for them. The columns write disjoint ranges of each buffer.
    public void write(ByteArray host, ByteArray compressed, LongArray compressedOffsets, LongArray plainOffsets,
                      IntArray pages, IntArray runs, IntArray vmap, Executor executor) {
        MemorySegment hostSegment = host.getSegment();
        MemorySegment compressedSegment = compressed.getSegment();
        MemorySegment pageSegment = pages.getSegment();
        MemorySegment runSegment = runs.getSegment();
        MemorySegment vmapSegment = vmap.getSegment();
        CompletableFuture<?>[] writes = new CompletableFuture<?>[columns.size()];
        for (int i = 0; i < writes.length; i++) {
            ColumnLayout column = columns.get(i);
            writes[i] = CompletableFuture.runAsync(() -> column.write(hostSegment, compressedSegment, pageSegment,
                    runSegment, vmapSegment), executor);
        }
        for (ColumnLayout column : columns) {
            for (PageLayout page : column.pages) {
                if (page.page().compressed()) {
                    int k = Math.toIntExact(page.compressedAt[1]);
                    compressedOffsets.set(k, page.compressedAt[0]);
                    compressedOffsets.set(k + 1, page.compressedAt[0] + page.page().values().limit());
                    plainOffsets.set(k, page.descriptor()[DeviceKernels.P_VALUES]);
                    plainOffsets.set(k + 1, page.descriptor()[DeviceKernels.P_END]);
                }
            }
        }
        try {
            CompletableFuture.allOf(writes).join();
        }
        catch (CompletionException e) {
            if (e.getCause() instanceof RuntimeException runtime) {
                throw runtime;
            }
            throw e;
        }
    }

    private static boolean isDictionary(Encoding encoding) {
        return encoding == Encoding.RLE_DICTIONARY || encoding == Encoding.PLAIN_DICTIONARY;
    }

    private static int width(PhysicalType type) {
        return type == PhysicalType.INT64 || type == PhysicalType.DOUBLE ? 8 : 4;
    }

    private static long align8(long n) {
        return (n + 7) & ~7L;
    }

    /// One page as it lands in the buffers. A page the device decompresses keeps, in
    /// `compressedAt`, its offset in the compressed buffer and its index among those pages.
    private record PageLayout(StagedPage page, int[] descriptor, int[] runs, int[] vmap, long valueBytesAt,
                              long[] compressedAt) {
    }

    /// A chunk of a column and where its dictionary lands in the host's bytes.
    private record ChunkPart(StagedChunk chunk, long dictionaryAt) {
    }

    /// One column's dictionaries and pages, over one or more row groups, as they land in the buffers.
    private static final class ColumnLayout {

        final int firstPage;
        final List<ChunkPart> parts = new ArrayList<>();
        final List<PageLayout> pages = new ArrayList<>();
        boolean hasNulls;
        long hostEnd;
        long deviceEnd;
        int runEnd;
        int deviceRunEnd;
        int vmapEnd;

        private ColumnLayout(int firstPage) {
            this.firstPage = firstPage;
        }

        /// Lays out `chunk`, whose rows start at `base`: its dictionary and the pages staged
        /// decompressed from `hostAt` in the host's bytes, the pages the device decompresses from
        /// `deviceAt` in its own, back to back.
        void add(StagedChunk chunk, long base, long hostAt, long deviceAt, int runAt, int deviceRunAt, int vmapAt) {
            ColumnLayout layout = this;
            ColumnSchema column = chunk.column();
            int width = width(column.type());
            Dictionary dictionary = chunk.dictionary();
            int dictionarySize = dictionary == null ? 0 : dictionary.size();
            parts.add(new ChunkPart(chunk, hostAt));
            long at = align8(hostAt + (long) dictionarySize * width);
            long device = deviceAt;
            int runs = runAt;
            int deviceRuns = deviceRunAt;
            int vmap = vmapAt;
            for (StagedPage page : chunk.pages()) {
                int[] descriptor = new int[PAGE_INTS];
                descriptor[DeviceKernels.P_FIRST_ROW] = Math.toIntExact(base + page.firstRow());
                descriptor[DeviceKernels.P_ROWS] = page.numValues();
                descriptor[DeviceKernels.P_DICTIONARY] = Math.toIntExact(hostAt);
                descriptor[DeviceKernels.P_DICTIONARY_SIZE] = dictionarySize;
                descriptor[DeviceKernels.P_VMAP] = -1;
                if (page.compressed()) {
                    // decompressed and, for ids, parsed on the device: offsets relative to the device's bytes
                    descriptor[DeviceKernels.P_VALUES] = Math.toIntExact(device);
                    descriptor[DeviceKernels.P_END] = Math.toIntExact(device + page.plainSize());
                    descriptor[DeviceKernels.P_PARSE] = 1;
                    descriptor[DeviceKernels.P_LEVELS] = page.levelsFirst() ? 1 : 0;
                    descriptor[DeviceKernels.P_WIDTH] = width;
                    if (page.encoding() == Encoding.PLAIN) {
                        if ((long) page.nonNull() * width > page.plainSize()) {
                            throw new ParquetReadException("PLAIN page of column '" + column.fieldPath() + "' holds "
                                    + page.plainSize() + " bytes, fewer than its " + page.nonNull() + " values take");
                        }
                    }
                    else {
                        int capacity = page.nonNull() / 8 + 2;
                        descriptor[DeviceKernels.P_ENCODING] = 1;
                        descriptor[DeviceKernels.P_RUN_START] = deviceRuns / RUN_INTS;
                        descriptor[DeviceKernels.P_RUN_CAPACITY] = capacity;
                        deviceRuns = Math.addExact(deviceRuns, Math.multiplyExact(capacity, RUN_INTS));
                    }
                    layout.pages.add(new PageLayout(page, descriptor, new int[0], null, -1, new long[2]));
                    device += page.plainSize();
                    continue;
                }
                int sectionBytes = page.values().limit();
                descriptor[DeviceKernels.P_END] = Math.toIntExact(at + sectionBytes);
                int[] pageRuns = new int[0];
                if (page.encoding() == Encoding.PLAIN) {
                    if ((long) page.nonNull() * width > sectionBytes) {
                        throw new ParquetReadException("PLAIN page of column '" + column.fieldPath() + "' holds "
                                + sectionBytes + " bytes, fewer than its " + page.nonNull() + " values take");
                    }
                    descriptor[DeviceKernels.P_ENCODING] = 0;
                    descriptor[DeviceKernels.P_VALUES] = Math.toIntExact(at);
                }
                else {
                    if (dictionary == null) {
                        throw new ParquetReadException("Dictionary-encoded page of column '" + column.fieldPath()
                                + "' has no dictionary page before it");
                    }
                    int bitWidth = page.nonNull() == 0 && sectionBytes == 0 ? 0 : page.values().get(0) & 0xFF;
                    pageRuns = IdRuns.parse(page.values(), bitWidth, page.nonNull(), dictionarySize,
                            column.fieldPath().toString());
                    descriptor[DeviceKernels.P_ENCODING] = 1;
                    descriptor[DeviceKernels.P_VALUES] = Math.toIntExact(at + 1);
                    descriptor[DeviceKernels.P_BIT_WIDTH] = bitWidth;
                    // a bit-packed run's slot holds its offset within the ids; make it absolute
                    for (int r = 0; r < pageRuns.length; r += RUN_INTS) {
                        if (pageRuns[r + 2] == 1) {
                            pageRuns[r + 3] = Math.toIntExact(at + 1 + pageRuns[r + 3]);
                        }
                    }
                }
                descriptor[DeviceKernels.P_RUN_START] = runs / RUN_INTS;
                descriptor[DeviceKernels.P_RUN_COUNT] = pageRuns.length / RUN_INTS;
                runs = Math.addExact(runs, pageRuns.length);
                int[] pageVmap = null;
                if (page.hasNulls()) {
                    pageVmap = valueMap(page, column.maxDefinitionLevel());
                    descriptor[DeviceKernels.P_VMAP] = vmap;
                    vmap = Math.addExact(vmap, pageVmap.length);
                    layout.hasNulls = true;
                }
                layout.pages.add(new PageLayout(page, descriptor, pageRuns, pageVmap, at, null));
                at = align8(at + sectionBytes + ID_PADDING);
            }
            layout.hostEnd = at;
            layout.deviceEnd = device;
            layout.runEnd = runs;
            layout.deviceRunEnd = deviceRuns;
            layout.vmapEnd = vmap;
        }

        /// For each row of `page`, the index of its value, -1 for a null.
        private static int[] valueMap(StagedPage page, int maxDefinitionLevel) {
            int[] levels = page.definitionLevels();
            int[] map = new int[page.numValues()];
            int value = 0;
            for (int row = 0; row < map.length; row++) {
                map[row] = levels[row] == maxDefinitionLevel ? value++ : -1;
            }
            return map;
        }

        void write(MemorySegment host, MemorySegment compressed, MemorySegment pageSegment, MemorySegment runSegment,
                   MemorySegment vmapSegment) {
            for (ChunkPart part : parts) {
                writeDictionary(host, part.chunk(), part.dictionaryAt());
            }
            int pageIndex = firstPage;
            for (PageLayout page : pages) {
                ByteBuffer values = page.page().values();
                MemorySegment source = MemorySegment.ofBuffer(values.duplicate().position(0));
                if (page.page().compressed()) {
                    MemorySegment.copy(source, 0, compressed, page.compressedAt()[0], values.limit());
                }
                else {
                    MemorySegment.copy(source, 0, host, page.valueBytesAt(), values.limit());
                }
                MemorySegment.copy(page.descriptor(), 0, pageSegment, ValueLayout.JAVA_INT,
                        (long) pageIndex * PAGE_INTS * Integer.BYTES, PAGE_INTS);
                // a page the device decompresses has no host runs: its slots follow the host's
                if (page.runs().length > 0) {
                    int runStart = page.descriptor()[DeviceKernels.P_RUN_START];
                    MemorySegment.copy(page.runs(), 0, runSegment, ValueLayout.JAVA_INT,
                            (long) runStart * RUN_INTS * Integer.BYTES, page.runs().length);
                }
                if (page.vmap() != null) {
                    MemorySegment.copy(page.vmap(), 0, vmapSegment, ValueLayout.JAVA_INT,
                            (long) page.descriptor()[DeviceKernels.P_VMAP] * Integer.BYTES, page.vmap().length);
                }
                pageIndex++;
            }
        }

        private static void writeDictionary(MemorySegment data, StagedChunk chunk, long dictionaryAt) {
            Dictionary dictionary = chunk.dictionary();
            if (dictionary == null) {
                return;
            }
            switch (dictionary) {
                case Dictionary.IntDictionary ints ->
                        MemorySegment.copy(ints.values(), 0, data, INT, dictionaryAt, ints.values().length);
                case Dictionary.LongDictionary longs ->
                        MemorySegment.copy(longs.values(), 0, data, LONG, dictionaryAt, longs.values().length);
                case Dictionary.FloatDictionary floats ->
                        MemorySegment.copy(floats.values(), 0, data, FLOAT, dictionaryAt, floats.values().length);
                case Dictionary.DoubleDictionary doubles ->
                        MemorySegment.copy(doubles.values(), 0, data, DOUBLE, dictionaryAt, doubles.values().length);
                default -> throw new IllegalStateException("Column '" + chunk.column().fieldPath()
                        + "' has a dictionary of " + dictionary.getClass().getSimpleName()
                        + ", not one of fixed-width values");
            }
        }
    }

    @Override
    public String toString() {
        return "PageTable[rows=" + rows + ", columns=" + columns.size() + ", pages=" + pageCount + ", dataBytes="
                + dataBytes + ", runInts=" + runInts + ", vmapInts=" + vmapInts + "]";
    }
}
