/*
 *  SPDX-License-Identifier: Apache-2.0
 *
 *  Copyright The original authors
 *
 *  Licensed under the Apache Software License version 2.0, available at http://www.apache.org/licenses/LICENSE-2.0
 */
package dev.hardwood.tornadovm.internal;

import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.DoubleArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.arrays.LongArray;

/// Device decode of the flat fixed-width columns of a row group, one thread per row. The host has
/// staged the pages ([PageTable]): their value sections and the chunks' dictionaries are in
/// `data`, and they are described by:
///
/// - `pages`, [#PAGE_INTS] ints a page: first row of the row group, rows, encoding (0 `PLAIN`, 1
///   dictionary ids), byte offset of the values or ids, byte offset of the chunk's dictionary
///   values, bit width of the ids, first run and run count in `runs`, offset of the page's value
///   map in `vmap` (-1 when the page holds no null), and the dictionary's entry count.
/// - `runs`, [#RUN_INTS] ints a run of RLE / bit-packed hybrid ids: index of its first value,
///   values, kind (0 RLE, 1 bit-packed) and the RLE id or the byte offset of the packed ids.
/// - `vmap`: for a page with nulls, the value index of each row, -1 for a null.
/// - `meta`, [#META_INTS] ints a column: rows, first page, page count, value width in bytes, and
///   whether to write validity.
///
/// A null row is written as zero, and as 0 in `valid`. A dictionary id outside the dictionary is
/// never followed: the row is written as zero and `errors[0]` is set to 1 + the row.
public final class DeviceKernels {

    public static final int PAGE_INTS = 15;
    public static final int RUN_INTS = 4;
    public static final int META_INTS = 5;

    static final int P_FIRST_ROW = 0;
    static final int P_ROWS = 1;
    static final int P_ENCODING = 2;
    static final int P_VALUES = 3;
    static final int P_DICTIONARY = 4;
    static final int P_BIT_WIDTH = 5;
    static final int P_RUN_START = 6;
    static final int P_RUN_COUNT = 7;
    static final int P_VMAP = 8;
    static final int P_DICTIONARY_SIZE = 9;
    /// 1 for a page decompressed on the device, which [#parsePages] sets up: finds its values and,
    /// for ids, reads its bit width and runs into its run slots; 0 otherwise.
    static final int P_PARSE = 10;
    static final int P_RUN_CAPACITY = 11;
    /// The byte offset where the page's value section ends.
    static final int P_END = 12;
    /// 1 when the decompressed section begins with the definition levels, after their 4-byte length.
    static final int P_LEVELS = 13;
    /// The value width in bytes, for a `PLAIN` page's bounds.
    static final int P_WIDTH = 14;

    static final int M_ROWS = 0;
    static final int M_FIRST_PAGE = 1;
    static final int M_PAGE_COUNT = 2;
    static final int M_WIDTH = 3;
    static final int M_VALIDITY = 4;

    private DeviceKernels() {
    }

    /// `width` (4 or 8) little-endian bytes at `offset`.
    static long rawAt(ByteArray data, int offset, int width) {
        long v = 0;
        for (int b = width - 1; b >= 0; b--) {
            v = (v << 8) | (data.get(offset + b) & 0xFFL);
        }
        return v;
    }

    /// The last page of `[first, first + count)` whose first row is at most `row`.
    static int findPage(IntArray pages, int first, int count, int row) {
        int lo = 0;
        int hi = count - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >>> 1;
            if (pages.get((first + mid) * PAGE_INTS + P_FIRST_ROW) <= row) {
                lo = mid;
            }
            else {
                hi = mid - 1;
            }
        }
        return first + lo;
    }

    /// The dictionary id of value `vi` of a page, from its runs.
    static int dictionaryId(ByteArray data, IntArray runs, int runStart, int runCount, int bitWidth, int vi) {
        int lo = 0;
        int hi = runCount - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >>> 1;
            if (runs.get((runStart + mid) * RUN_INTS) <= vi) {
                lo = mid;
            }
            else {
                hi = mid - 1;
            }
        }
        int r = (runStart + lo) * RUN_INTS;
        int id = runs.get(r + 3);
        if (runs.get(r + 2) == 1) {
            id = 0;
            if (bitWidth > 0) {
                long bit = (long) (vi - runs.get(r)) * bitWidth;
                int byteOffset = runs.get(r + 3) + (int) (bit >>> 3);
                long window = 0;
                for (int b = 4; b >= 0; b--) {
                    window = (window << 8) | (data.get(byteOffset + b) & 0xFFL);
                }
                id = (int) ((window >>> (bit & 7)) & ((1L << bitWidth) - 1));
            }
        }
        return id;
    }

    /// The raw bits of `row`'s value, 0 for a null, or -1 in `errors` for an id outside the
    /// dictionary. Returns the bits; `present` is reported through `valid` by the caller.
    static long bitsOf(ByteArray data, IntArray pages, IntArray runs, IntArray vmap, IntArray meta, int row,
                       IntArray errors) {
        int page = findPage(pages, meta.get(M_FIRST_PAGE), meta.get(M_PAGE_COUNT), row);
        int p = page * PAGE_INTS;
        int vi = row - pages.get(p + P_FIRST_ROW);
        int vmapOffset = pages.get(p + P_VMAP);
        if (vmapOffset >= 0) {
            vi = vmap.get(vmapOffset + vi);
        }
        long bits = 0;
        int width = meta.get(M_WIDTH);
        if (vi >= 0) {
            if (pages.get(p + P_ENCODING) == 0) {
                bits = rawAt(data, pages.get(p + P_VALUES) + vi * width, width);
            }
            else {
                int id = dictionaryId(data, runs, pages.get(p + P_RUN_START), pages.get(p + P_RUN_COUNT),
                        pages.get(p + P_BIT_WIDTH), vi);
                if (id >= pages.get(p + P_DICTIONARY_SIZE)) {
                    errors.set(0, row + 1);
                }
                else {
                    bits = rawAt(data, pages.get(p + P_DICTIONARY) + id * width, width);
                }
            }
        }
        return bits;
    }

    /// Whether `row` holds a value.
    static boolean present(IntArray pages, IntArray vmap, IntArray meta, int row) {
        int page = findPage(pages, meta.get(M_FIRST_PAGE), meta.get(M_PAGE_COUNT), row);
        int p = page * PAGE_INTS;
        int vmapOffset = pages.get(p + P_VMAP);
        return vmapOffset < 0 || vmap.get(vmapOffset + row - pages.get(p + P_FIRST_ROW)) >= 0;
    }

    static void writeValidity(IntArray pages, IntArray vmap, IntArray meta, int row, ByteArray valid) {
        if (meta.get(M_VALIDITY) == 1) {
            valid.set(row, (byte) (present(pages, vmap, meta, row) ? 1 : 0));
        }
    }

    /// Copies the first `sizes[0]` bytes of `host`, the dictionaries and the pages staged
    /// decompressed, into `data`, where the pages the device decompresses follow them; and the first
    /// `sizes[2]` ints of `hostRuns`, those pages' runs, into `runs`, where the device's run slots
    /// follow them.
    public static void copyHost(KernelContext kc, ByteArray host, IntArray hostRuns, IntArray sizes, ByteArray data,
                                IntArray runs) {
        int i = kc.globalIdx;
        if (i < sizes.get(0)) {
            data.set(i, host.get(i));
        }
        if (i < sizes.get(2)) {
            runs.set(i, hostRuns.get(i));
        }
    }

    /// One thread a page, `sizes[1]` pages: for a dictionary page decompressed on the device
    /// ([#P_PARSE]), reads the bit width at its value offset and the RLE / bit-packed run headers
    /// after it into its run slots, as the host does for a page it decompresses. A page whose runs
    /// do not fit its slots, or that ends before its values do, sets `errors[0]` to minus one
    /// minus the page.
    public static void parsePages(KernelContext kc, ByteArray data, IntArray pages, IntArray runs, IntArray sizes,
                                  IntArray errors) {
        int page = kc.globalIdx;
        if (page < sizes.get(1)) {
            int p = page * PAGE_INTS;
            if (pages.get(p + P_PARSE) == 1) {
                int pos = pages.get(p + P_VALUES);
                int end = pages.get(p + P_END);
                int values = pages.get(p + P_ROWS);
                int runStart = pages.get(p + P_RUN_START);
                int capacity = pages.get(p + P_RUN_CAPACITY);
                int bad = 0;
                int filled = 0;
                int n = 0;
                int bitWidth = 0;
                if (pages.get(p + P_LEVELS) == 1) {
                    if (pos + 4 > end) {
                        bad = 1;
                    }
                    else {
                        long levels = rawAt(data, pos, 4);
                        if (levels > end - pos - 4) {
                            bad = 1;
                        }
                        else {
                            pos = pos + 4 + (int) levels;
                        }
                    }
                }
                if (bad == 1) {
                    filled = values;
                }
                else if (pages.get(p + P_ENCODING) == 0) {
                    pages.set(p + P_VALUES, pos);
                    bad = (long) values * pages.get(p + P_WIDTH) > (long) (end - pos) ? 1 : 0;
                    filled = values;
                }
                else if (pos >= end) {
                    bad = values > 0 ? 1 : 0;
                }
                else {
                    bitWidth = data.get(pos) & 0xFF;
                    pos = pos + 1;
                    pages.set(p + P_VALUES, pos);
                    bad = bitWidth > 32 ? 1 : 0;
                }
                int valueBytes = (bitWidth + 7) / 8;
                while (filled < values && bad == 0) {
                    long header = 0;
                    int shift = 0;
                    int more = 1;
                    while (more == 1) {
                        if (pos >= end) {
                            bad = 1;
                            more = 0;
                        }
                        else {
                            int x = data.get(pos) & 0xFF;
                            pos = pos + 1;
                            header = header | ((long) (x & 0x7F) << shift);
                            shift = shift + 7;
                            more = (x & 0x80) != 0 && shift < 35 ? 1 : 0;
                        }
                    }
                    if (bad == 0 && n >= capacity) {
                        bad = 1;
                    }
                    if (bad == 0) {
                        int r = (runStart + n) * RUN_INTS;
                        if ((header & 1L) == 0L) {
                            int count = (int) Math.min(header >>> 1, (long) (values - filled));
                            if (count <= 0 || valueBytes > end - pos) {
                                bad = 1;
                            }
                            else {
                                int id = 0;
                                for (int b = 0; b < valueBytes; b++) {
                                    id = id | ((data.get(pos + b) & 0xFF) << (8 * b));
                                }
                                pos = pos + valueBytes;
                                runs.set(r, filled);
                                runs.set(r + 1, count);
                                runs.set(r + 2, 0);
                                runs.set(r + 3, id);
                                filled = filled + count;
                            }
                        }
                        else {
                            long groups = header >>> 1;
                            int count = (int) Math.min(groups * 8, (long) (values - filled));
                            if (count <= 0 || groups * bitWidth > (long) (end - pos)) {
                                bad = 1;
                            }
                            else {
                                runs.set(r, filled);
                                runs.set(r + 1, count);
                                runs.set(r + 2, 1);
                                runs.set(r + 3, pos);
                                pos = pos + (int) (groups * bitWidth);
                                filled = filled + count;
                            }
                        }
                        n = n + 1;
                    }
                }
                if (pages.get(p + P_ENCODING) != 0) {
                    pages.set(p + P_BIT_WIDTH, bitWidth);
                    pages.set(p + P_RUN_COUNT, n);
                }
                if (bad == 1) {
                    errors.set(0, -1 - page);
                }
            }
        }
    }

    public static void decodeInts(KernelContext kc, ByteArray data, IntArray pages, IntArray runs, IntArray vmap,
                                  IntArray meta, IntArray errors, IntArray out, ByteArray valid) {
        int row = kc.globalIdx;
        if (row < meta.get(M_ROWS)) {
            out.set(row, (int) bitsOf(data, pages, runs, vmap, meta, row, errors));
            writeValidity(pages, vmap, meta, row, valid);
        }
    }

    public static void decodeLongs(KernelContext kc, ByteArray data, IntArray pages, IntArray runs, IntArray vmap,
                                   IntArray meta, IntArray errors, LongArray out, ByteArray valid) {
        int row = kc.globalIdx;
        if (row < meta.get(M_ROWS)) {
            out.set(row, bitsOf(data, pages, runs, vmap, meta, row, errors));
            writeValidity(pages, vmap, meta, row, valid);
        }
    }

    public static void decodeFloats(KernelContext kc, ByteArray data, IntArray pages, IntArray runs, IntArray vmap,
                                    IntArray meta, IntArray errors, FloatArray out, ByteArray valid) {
        int row = kc.globalIdx;
        if (row < meta.get(M_ROWS)) {
            out.set(row, Float.intBitsToFloat((int) bitsOf(data, pages, runs, vmap, meta, row, errors)));
            writeValidity(pages, vmap, meta, row, valid);
        }
    }

    public static void decodeDoubles(KernelContext kc, ByteArray data, IntArray pages, IntArray runs, IntArray vmap,
                                     IntArray meta, IntArray errors, DoubleArray out, ByteArray valid) {
        int row = kc.globalIdx;
        if (row < meta.get(M_ROWS)) {
            out.set(row, Double.longBitsToDouble(bitsOf(data, pages, runs, vmap, meta, row, errors)));
            writeValidity(pages, vmap, meta, row, valid);
        }
    }
}
