/*
 *  SPDX-License-Identifier: Apache-2.0
 *
 *  Copyright The original authors
 *
 *  Licensed under the Apache Software License version 2.0, available at http://www.apache.org/licenses/LICENSE-2.0
 */
package dev.hardwood.tornadovm.internal;

/// A page the device decompressed could not be set up on the device: its ids take more runs than
/// the slots reserved for them, or its sections end early. Either may be a valid page the host
/// decodes, so the row groups are decoded again with their pages decompressed on the host, which
/// reports a malformed page as a [dev.hardwood.reader.ParquetReadException].
public final class DeviceParseException extends RuntimeException {

    private final int page;

    public DeviceParseException(int page) {
        super("Page " + page + " of the decoded row groups could not be set up on the device", null, false, false);
        this.page = page;
    }

    /// The page, in the order of the decoded table's pages.
    public int page() {
        return page;
    }
}
