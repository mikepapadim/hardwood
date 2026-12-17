/*
 *  SPDX-License-Identifier: Apache-2.0
 *
 *  Copyright The original authors
 *
 *  Licensed under the Apache Software License version 2.0, available at http://www.apache.org/licenses/LICENSE-2.0
 */
package dev.hardwood.internal.scan;

import java.nio.ByteBuffer;

import dev.hardwood.metadata.CompressionCodec;
import dev.hardwood.metadata.Encoding;

/// A flat data page of a staged column chunk: its definition levels decoded and its value section,
/// its values still in their encoding. The section is decompressed unless the page was staged for
/// a decoder that decompresses it itself (see [ChunkStager]).
///
/// @param firstRow the chunk row of the page's first value
/// @param numValues the values the page holds, nulls included; a flat page's rows
/// @param nonNull the values that are not null
/// @param definitionLevels one level per value, `null` for a required column
/// @param encoding the encoding of the value section
/// @param values the value section from position 0 to its limit, compressed with `codec`; once
///        decompressed little-endian, and for a dictionary encoding the bit-width byte followed by
///        the RLE / bit-packed hybrid ids
/// @param codec the codec `values` is compressed with, [CompressionCodec#UNCOMPRESSED] once
///        decompressed
/// @param plainSize the bytes of the value section decompressed
/// @param levelsFirst whether the section, decompressed, begins with the page's definition levels
///        (RLE, after their 4-byte length), all at the column's maximum, before its values: a v1
///        page of a column chunk without nulls, staged compressed
public record StagedPage(long firstRow, int numValues, int nonNull, int[] definitionLevels, Encoding encoding,
                         ByteBuffer values, CompressionCodec codec, int plainSize, boolean levelsFirst) {

    /// A page whose value section is decompressed.
    public StagedPage(long firstRow, int numValues, int nonNull, int[] definitionLevels, Encoding encoding,
                      ByteBuffer values) {
        this(firstRow, numValues, nonNull, definitionLevels, encoding, values, CompressionCodec.UNCOMPRESSED,
                values.limit(), false);
    }

    /// Whether the value section is still compressed.
    public boolean compressed() {
        return codec != CompressionCodec.UNCOMPRESSED;
    }

    /// Whether the page holds a null.
    public boolean hasNulls() {
        return nonNull != numValues;
    }
}
