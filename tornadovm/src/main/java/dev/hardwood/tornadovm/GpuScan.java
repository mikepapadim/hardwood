/*
 *  SPDX-License-Identifier: Apache-2.0
 *
 *  Copyright The original authors
 *
 *  Licensed under the Apache Software License version 2.0, available at http://www.apache.org/licenses/LICENSE-2.0
 */
package dev.hardwood.tornadovm;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import dev.hardwood.Experimental;
import dev.hardwood.HardwoodContext;
import dev.hardwood.InputFile;
import dev.hardwood.internal.HardwoodContextImpl;
import dev.hardwood.internal.reader.plan.FileMetadataCache;
import dev.hardwood.internal.scan.ChunkStager;
import dev.hardwood.internal.scan.DecodedChunk;
import dev.hardwood.internal.scan.ScanPlan;
import dev.hardwood.internal.scan.ScanPlanner;
import dev.hardwood.internal.scan.StagedChunk;
import dev.hardwood.metadata.CompressionCodec;
import dev.hardwood.reader.FilterPredicate;
import dev.hardwood.schema.ColumnSchema;
import dev.hardwood.tornadovm.internal.DecodeGraph;
import dev.hardwood.tornadovm.internal.DeviceParseException;
import dev.hardwood.tornadovm.internal.GpuRowGroupsEvent;
import dev.hardwood.tornadovm.internal.PageTable;
import dev.hardwood.tornadovm.internal.QueryExtension;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.common.TornadoDevice;
import uk.ac.manchester.tornado.api.enums.TornadoVMBackendType;
import uk.ac.manchester.tornado.nvcomp.provider.NvCompLibraryProvider;

/// A scan of flat fixed-width columns of Parquet files that decodes each row group on a TornadoVM
/// device. Hardwood plans the scan, drops the row groups the filter's statistics rule out, reads
/// the column chunks, decompresses their pages and decodes their levels on the context's pool;
/// the device decodes the values. A column the device does not decode (an encoding other than
/// `PLAIN` or dictionary, or [GpuScanOptions.Decoder#HOST]) is decoded on the host.
///
/// The rows of a row group the scan keeps are not filtered: a filter only drops row groups.
///
/// ```java
/// try (HardwoodContext context = HardwoodContext.create();
///      GpuScan scan = GpuScan.open(context, List.of(InputFile.of(path)), List.of("fare", "tip"), null,
///              GpuScanOptions.defaults())) {
///     while (scan.next()) {
///         DeviceTable table = scan.table();
///         double[] fares = table.column("fare").doubles();
///     }
/// }
/// ```
///
/// **This API is [Experimental]:** the shape may change in future releases.
@Experimental
public final class GpuScan implements AutoCloseable {

    private final HardwoodContextImpl context;
    private final List<InputFile> files;
    private final FileMetadataCache metadata;
    private final ScanPlan plan;
    private final GpuScanOptions options;
    /// The codecs the device decompresses, where TornadoVM's nvCOMP library is installed.
    private static final Set<CompressionCodec> DEVICE_CODECS = NvCompLibraryProvider.isAvailable()
            ? Set.of(CompressionCodec.ZSTD, CompressionCodec.SNAPPY)
            : Set.of();

    /// The codecs this scan's pages are decompressed on the device in: [#DEVICE_CODECS] for a scan
    /// of at least [GpuScanOptions#deviceDecompressionMinBytes] decompressed, none otherwise.
    private final Set<CompressionCodec> deviceCodecs;

    private final DecodeGraph graph;
    /// Whether the scan closes `graph`: not when it borrows one a prepared query keeps.
    private final boolean ownsGraph;
    /// Whether consecutive row groups are decoded together: a query's tables are its own, so with
    /// device decompression it takes row groups up to [#BATCH_BYTES] decompressed at a time.
    private final boolean batches;
    private static final long BATCH_BYTES = 1536L * 1024 * 1024;
    private final ExecutorService staging = Executors.newVirtualThreadPerTaskExecutor();
    /// The row groups being staged ahead of the one decoded, in plan order
    private final ArrayDeque<CompletableFuture<Staged>> ahead = new ArrayDeque<>();
    /// How many row groups are staged ahead: enough chunks to keep every thread of the pool busy
    private final int depth;
    /// The next row group to start staging
    private int nextStaged;
    private int next;
    private DeviceTable table;
    private boolean closed;

    private GpuScan(HardwoodContextImpl context, List<InputFile> files, FileMetadataCache metadata, ScanPlan plan,
                    GpuScanOptions options, DecodeGraph.Extension extension) {
        this(context, files, metadata, plan, options, extension, null);
    }

    private GpuScan(HardwoodContextImpl context, List<InputFile> files, FileMetadataCache metadata, ScanPlan plan,
                    GpuScanOptions options, DecodeGraph.Extension extension, DecodeGraph borrowed) {
        this.context = context;
        this.files = files;
        this.metadata = metadata;
        this.plan = plan;
        this.options = options;
        this.depth = Math.max(1, (context.threads() + plan.columns().size() - 1) / plan.columns().size());
        List<ColumnSchema> deviceColumns = deviceColumns(plan);
        this.deviceCodecs = decompressesOnDevice(options) && plainBytes(plan) >= options.deviceDecompressionMinBytes()
                ? DEVICE_CODECS
                : Set.of();
        this.batches = extension != null && !deviceCodecs.isEmpty();
        this.ownsGraph = borrowed == null;
        this.graph = borrowed != null ? borrowed : graphFor(context, plan, options, extension);
    }

    /// Opens a scan of `columns` over `files`, which it closes when it is closed.
    ///
    /// @param filter drops the row groups whose statistics rule it out, `null` for none
    /// @throws IllegalArgumentException if a column is missing, nested, or projected twice
    public static GpuScan open(HardwoodContext context, List<? extends InputFile> files, List<String> columns,
                               FilterPredicate filter, GpuScanOptions options) throws IOException {
        Objects.requireNonNull(context, "context");
        Objects.requireNonNull(options, "options");
        if (options.decoder() == GpuScanOptions.Decoder.CUDF) {
            throw new IllegalArgumentException("A GpuScan decodes with AUTO, KERNELS or HOST; CUDF serves GpuAggregation");
        }
        HardwoodContextImpl impl = (HardwoodContextImpl) context;
        List<InputFile> inputs = List.copyOf(files);
        FileMetadataCache metadata = new FileMetadataCache(inputs, impl);
        try {
            ScanPlan plan = ScanPlanner.plan(impl, metadata, columns, filter);
            return new GpuScan(impl, inputs, metadata, plan, options, null);
        }
        catch (IOException | RuntimeException e) {
            closeQuietly(metadata, inputs, e);
            throw e;
        }
    }

    /// A scan of `plan` whose decode graph computes a query ([QueryExtension]) on every row group
    /// decoded on the device. The scan takes over `metadata` and `files`.
    static GpuScan withQuery(HardwoodContextImpl context, List<InputFile> files, FileMetadataCache metadata,
                             ScanPlan plan, GpuScanOptions options, QueryExtension query) {
        return new GpuScan(context, files, metadata, plan, options, query);
    }

    /// A scan computing `query`, run on `graph` ([#graphFor]), which it leaves open: a prepared
    /// query keeps its device buffers and plan from one run to the next.
    static GpuScan withQuery(HardwoodContextImpl context, List<InputFile> files, FileMetadataCache metadata,
                             ScanPlan plan, GpuScanOptions options, QueryExtension query, DecodeGraph graph) {
        return new GpuScan(context, files, metadata, plan, options, query, graph);
    }

    /// The decode graph a scan of `plan` runs on, `null` when no column is decoded on the device.
    static DecodeGraph graphFor(HardwoodContextImpl context, ScanPlan plan, GpuScanOptions options,
                                DecodeGraph.Extension extension) {
        List<ColumnSchema> deviceColumns = deviceColumns(plan, options);
        return deviceColumns.isEmpty() ? null : new DecodeGraph(deviceColumns, options.device(),
                task -> context.execute(buffers -> task.run()), extension, decompressesOnDevice(options));
    }

    /// Closes `metadata` and `files`, throwing the first failure with the later ones suppressed.
    static void close(FileMetadataCache metadata, List<InputFile> files) throws IOException {
        closeQuietly(metadata, files, null);
    }

    /// Closes `metadata` and `files`, adding any failure to `primary`'s suppressed ones.
    static void closeAfterFailure(FileMetadataCache metadata, List<InputFile> files, Throwable primary) {
        try {
            closeQuietly(metadata, files, primary);
        }
        catch (IOException e) {
            primary.addSuppressed(e);
        }
    }

    /// The rows the scan reads.
    public long rows() {
        return plan.rows();
    }

    /// Moves to the next row group and decodes it.
    ///
    /// @return `false` once every row group has been read
    /// @throws IOException if reading a file of the scan fails
    public boolean next() throws IOException {
        requireOpen();
        if (next >= plan.units().size()) {
            table = null;
            return false;
        }
        while (nextStaged < plan.units().size() && nextStaged <= next + depth) {
            ScanPlan.Unit unit = plan.units().get(nextStaged++);
            ahead.add(CompletableFuture.supplyAsync(() -> stageUnchecked(unit), staging));
        }
        Staged staged = join(ahead.poll());
        next++;
        if (batches && onDevice(staged)) {
            List<Staged> batch = new ArrayList<>();
            batch.add(staged);
            long bytes = plainBytes(staged.unit());
            long rows = staged.unit().rowGroup().numRows();
            while (!ahead.isEmpty()) {
                if (nextStaged < plan.units().size()) {
                    ScanPlan.Unit unit = plan.units().get(nextStaged++);
                    ahead.add(CompletableFuture.supplyAsync(() -> stageUnchecked(unit), staging));
                }
                Staged following = join(ahead.peek());
                long more = plainBytes(following.unit());
                if (!onDevice(following) || following.unit().fileIndex() != staged.unit().fileIndex()
                        || bytes + more > BATCH_BYTES || rows + following.unit().rowGroup().numRows() > Integer.MAX_VALUE) {
                    break;
                }
                ahead.poll();
                next++;
                batch.add(following);
                bytes += more;
                rows += following.unit().rowGroup().numRows();
            }
            table = decodeOnDeviceOrHost(batch, Math.toIntExact(rows));
            return true;
        }
        try {
            table = decode(staged);
        }
        catch (DeviceParseException e) {
            table = decode(stage(staged.unit(), Set.of()));
        }
        return true;
    }

    /// Decodes `batch` with its pages decompressed on the device, or, when a page cannot be set up
    /// there ([DeviceParseException]), again with every page decompressed on the host.
    private DeviceTable decodeOnDeviceOrHost(List<Staged> batch, int rows) throws IOException {
        try {
            return decodeOnDevice(batch, rows);
        }
        catch (DeviceParseException e) {
            List<Staged> restaged = new ArrayList<>(batch.size());
            for (Staged staged : batch) {
                restaged.add(stage(staged.unit(), Set.of()));
            }
            return decodeOnDevice(restaged, rows);
        }
    }

    /// The decompressed bytes of `unit`'s projected column chunks, from the footer.
    private long plainBytes(ScanPlan.Unit unit) {
        long bytes = 0;
        for (int ordinal : unit.columnOrdinals()) {
            bytes += unit.rowGroup().columns().get(ordinal).metaData().totalUncompressedSize();
        }
        return bytes;
    }

    /// Whether the device decodes every device column of `staged`.
    private boolean onDevice(Staged staged) {
        return graph != null && staged.device().size() == deviceColumns(plan).size();
    }

    /// Decodes consecutive row groups of one file on the device with one execution of the graph:
    /// their pages are decompressed in one batch, which is what keeps nvCOMP's decompressors busy.
    private DeviceTable decodeOnDevice(List<Staged> batch, int rows) {
        List<List<StagedChunk>> chunks = new ArrayList<>(batch.size());
        for (Staged staged : batch) {
            chunks.add(staged.device());
        }
        PageTable table = PageTable.ofRowGroups(chunks);
        GpuRowGroupsEvent event = new GpuRowGroupsEvent();
        event.begin();
        graph.decode(table);
        List<DeviceColumn> columns = new ArrayList<>(plan.columns().size());
        int deviceIndex = 0;
        for (ColumnSchema column : plan.columns()) {
            columns.add(new DeviceColumn(column, rows, graph, deviceIndex, table.hasNulls(deviceIndex)));
            deviceIndex++;
        }
        ScanPlan.Unit first = batch.get(0).unit();
        event.file = first.file().name();
        event.firstRowGroup = first.rowGroupIndex();
        event.rowGroups = batch.size();
        event.rows = rows;
        event.decoder = GpuRowGroupsEvent.DECODER_KERNELS;
        event.deviceDecompressedPages = table.compressedPages();
        event.commit();
        return new DeviceTable(rows, columns);
    }

    /// The row group [#next()] moved to.
    ///
    /// @throws IllegalStateException before the first [#next()] or after the last
    public DeviceTable table() {
        if (table == null) {
            throw new IllegalStateException("No row group: call next() first");
        }
        return table;
    }

    @Override
    public void close() throws IOException {
        if (closed) {
            return;
        }
        closed = true;
        staging.shutdownNow();
        if (graph != null && ownsGraph) {
            graph.close();
        }
        closeQuietly(metadata, files, null);
    }

    /// A row group whose device columns are staged and whose host columns are decoded.
    private record Staged(ScanPlan.Unit unit, List<StagedChunk> device, DecodedChunk[] host) {
    }

    /// [#stage] for a staging task, whose `IOException` [#join] unwraps.
    private Staged stageUnchecked(ScanPlan.Unit unit) {
        try {
            return stage(unit);
        }
        catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private Staged stage(ScanPlan.Unit unit) throws IOException {
        return stage(unit, deviceCodecs);
    }

    /// Whether pages can be decompressed on the scan's device: nvCOMP is installed and the device
    /// is a CUDA one.
    private static boolean decompressesOnDevice(GpuScanOptions options) {
        TornadoDevice device = options.device() != null ? options.device() : TornadoExecutionPlan.getDefaultDevice();
        return !DEVICE_CODECS.isEmpty() && device.getTornadoVMBackend() == TornadoVMBackendType.CUDA;
    }

    /// The decompressed bytes of the projected column chunks of every row group `plan` reads.
    private static long plainBytes(ScanPlan plan) {
        long bytes = 0;
        for (ScanPlan.Unit unit : plan.units()) {
            for (int ordinal : unit.columnOrdinals()) {
                bytes += unit.rowGroup().columns().get(ordinal).metaData().totalUncompressedSize();
            }
        }
        return bytes;
    }

    /// Stages `unit`, leaving compressed the pages of `deviceCodecs` the device decompresses.
    private Staged stage(ScanPlan.Unit unit, Set<CompressionCodec> deviceCodecs) throws IOException {
        List<StagedChunk> chunks = options.decoder() == GpuScanOptions.Decoder.HOST
                ? List.of()
                : ChunkStager.stage(context, plan, unit, deviceCodecs);
        DecodedChunk[] host = new DecodedChunk[plan.columns().size()];
        List<StagedChunk> device = new ArrayList<>();
        for (int i = 0; i < plan.columns().size(); i++) {
            if (onDevice(plan.columns().get(i)) && PageTable.decodesOnDevice(chunks.get(i))) {
                device.add(chunks.get(i));
            }
            else {
                host[i] = ChunkStager.decode(context, plan, unit, i);
            }
        }
        return new Staged(unit, device, host);
    }

    private DeviceTable decode(Staged staged) throws IOException {
        int rows = Math.toIntExact(staged.unit().rowGroup().numRows());
        List<ColumnSchema> deviceColumns = deviceColumns(plan);
        // a column the device decodes in one row group may need the host in another (its
        // encoding changes); its slot in the graph is then filled with no pages
        PageTable table = !deviceColumns.isEmpty() && staged.device().size() == deviceColumns.size()
                ? PageTable.of(staged.device())
                : null;
        GpuRowGroupsEvent event = new GpuRowGroupsEvent();
        event.begin();
        if (table != null) {
            graph.decode(table);
        }
        List<DeviceColumn> columns = new ArrayList<>(plan.columns().size());
        int deviceIndex = 0;
        for (int i = 0; i < plan.columns().size(); i++) {
            ColumnSchema column = plan.columns().get(i);
            DecodedChunk host = staged.host()[i];
            if (host == null && table != null) {
                columns.add(new DeviceColumn(column, rows, graph, deviceIndex, table.hasNulls(deviceIndex)));
            }
            else {
                if (host == null) {
                    host = ChunkStager.decode(context, plan, staged.unit(), i);
                }
                columns.add(new DeviceColumn(column, rows, host.values(), host.validity()));
            }
            if (onDevice(column)) {
                deviceIndex++;
            }
        }
        event.file = staged.unit().file().name();
        event.firstRowGroup = staged.unit().rowGroupIndex();
        event.rowGroups = 1;
        event.rows = rows;
        event.decoder = table != null ? GpuRowGroupsEvent.DECODER_KERNELS : GpuRowGroupsEvent.DECODER_HOST;
        event.deviceDecompressedPages = table != null ? table.compressedPages() : 0;
        event.commit();
        return new DeviceTable(rows, columns);
    }

    private boolean onDevice(ColumnSchema column) {
        return onDevice(column, options);
    }

    private static boolean onDevice(ColumnSchema column, GpuScanOptions options) {
        return (options.decoder() == GpuScanOptions.Decoder.AUTO || options.decoder() == GpuScanOptions.Decoder.KERNELS)
                && DeviceTypes.decodable(column);
    }

    private List<ColumnSchema> deviceColumns(ScanPlan scanPlan) {
        return deviceColumns(scanPlan, options);
    }

    private static List<ColumnSchema> deviceColumns(ScanPlan scanPlan, GpuScanOptions options) {
        List<ColumnSchema> columns = new ArrayList<>();
        for (ColumnSchema column : scanPlan.columns()) {
            if (onDevice(column, options)) {
                columns.add(column);
            }
        }
        return columns;
    }

    private void requireOpen() {
        if (closed) {
            throw new IllegalStateException("The scan is closed");
        }
    }

    private static Staged join(CompletableFuture<Staged> future) throws IOException {
        try {
            return future.join();
        }
        catch (CompletionException e) {
            if (e.getCause() instanceof UncheckedIOException io) {
                throw io.getCause();
            }
            if (e.getCause() instanceof RuntimeException runtime) {
                throw runtime;
            }
            if (e.getCause() instanceof Error error) {
                throw error;
            }
            throw e;
        }
    }

    private static void closeQuietly(FileMetadataCache metadata, List<InputFile> files, Throwable primary)
            throws IOException {
        IOException failure = null;
        metadata.close();
        for (InputFile file : files) {
            try {
                file.close();
            }
            catch (IOException e) {
                if (primary != null) {
                    primary.addSuppressed(e);
                }
                else if (failure == null) {
                    failure = e;
                }
                else {
                    failure.addSuppressed(e);
                }
            }
        }
        if (failure != null) {
            throw failure;
        }
    }
}
