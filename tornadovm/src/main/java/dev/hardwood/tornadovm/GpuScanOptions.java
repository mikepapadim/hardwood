/*
 *  SPDX-License-Identifier: Apache-2.0
 *
 *  Copyright The original authors
 *
 *  Licensed under the Apache Software License version 2.0, available at http://www.apache.org/licenses/LICENSE-2.0
 */
package dev.hardwood.tornadovm;

import java.util.Objects;

import dev.hardwood.Experimental;
import uk.ac.manchester.tornado.api.common.TornadoDevice;

/// Where a [GpuScan] or a [GpuAggregation] decodes its columns, and on which device.
///
/// **This API is [Experimental]:** the shape may change in future releases.
@Experimental
public final class GpuScanOptions {

    /// The decompressed bytes from which a scan's pages are decompressed on the device: below it
    /// nvCOMP's fixed cost per batch outweighs what the host's cores save.
    static final long DEVICE_DECOMPRESSION_MIN_BYTES = 512L * 1024 * 1024;

    private static final GpuScanOptions DEFAULTS = new GpuScanOptions(null, Decoder.AUTO,
            DEVICE_DECOMPRESSION_MIN_BYTES);

    private final TornadoDevice device;
    private final Decoder decoder;
    private final long deviceDecompressionMinBytes;

    private GpuScanOptions(TornadoDevice device, Decoder decoder, long deviceDecompressionMinBytes) {
        this.device = device;
        this.decoder = Objects.requireNonNull(decoder, "decoder");
        this.deviceDecompressionMinBytes = deviceDecompressionMinBytes;
    }

    /// The device to decode on, `null` for TornadoVM's default device.
    public TornadoDevice device() {
        return device;
    }

    /// Where the columns are decoded.
    public Decoder decoder() {
        return decoder;
    }

    /// Where a scan decodes its columns.
    public enum Decoder {

        /// For a [GpuScan], [#KERNELS]. For a [GpuAggregation], [#CUDF] where cuDF reads every
        /// column of the files, and [#KERNELS] otherwise.
        AUTO,

        /// Hardwood stages each row group and TornadoVM kernels decode it on the device; a column
        /// the kernels cannot decode is decoded on the host. A large scan's ZSTD and Snappy pages
        /// are decompressed on the device as well, where TornadoVM's nvCOMP library is installed.
        KERNELS,

        /// cuDF reads the row groups Hardwood keeps, decompressing and decoding them on the device
        /// (a [GpuAggregation] of local files with TornadoVM's cuDF library).
        CUDF,

        /// On the host only, as Hardwood's own readers decode them.
        HOST
    }

    /// TornadoVM's default device, decoding with [Decoder#AUTO].
    public static GpuScanOptions defaults() {
        return DEFAULTS;
    }

    /// These options, decoding on `device`.
    public GpuScanOptions withDevice(TornadoDevice device) {
        return new GpuScanOptions(device, decoder, deviceDecompressionMinBytes);
    }

    /// These options, decoding with `decoder`.
    public GpuScanOptions withDecoder(Decoder decoder) {
        return new GpuScanOptions(device, decoder, deviceDecompressionMinBytes);
    }

    /// The decompressed bytes of a scan's projected column chunks from which its pages are
    /// decompressed on the device.
    long deviceDecompressionMinBytes() {
        return deviceDecompressionMinBytes;
    }

    /// These options, decompressing on the device from `bytes` (0: always, where nvCOMP is
    /// installed); for tests of small files.
    GpuScanOptions withDeviceDecompressionMinBytes(long bytes) {
        if (bytes < 0) {
            throw new IllegalArgumentException("A byte threshold of " + bytes + " is negative");
        }
        return new GpuScanOptions(device, decoder, bytes);
    }
}
