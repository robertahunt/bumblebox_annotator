//! Thresholding and border following for one adaptive-threshold pass.
//!
//! The borders are the ones cv2.findContours(image, RETR_LIST, CHAIN_APPROX_NONE) returns: the
//! same starting pixel, the same direction round, every pixel listed. The rules are those of the
//! border follower OpenCV has used since its C interface (Suzuki and Abe, 1985), which
//! OpenCV 4.13 still reproduces: where a border starts, which neighbour is tried first, and how
//! followed pixels are marked. OpenCV is distributed under the Apache 2 licence
//! (https://github.com/opencv/opencv). scripts/test_aruco_fast.py compares the two border by
//! border.
//!
//! Two things are different, neither of which changes a border:
//!
//!  * The image is also kept one bit per pixel. A border can only start where a row changes
//!    between background and foreground, so the scan reads the bits 64 pixels at a time, and
//!    each step along a border finds the next pixel from the eight neighbours' bits in a table
//!    instead of testing them one by one. Marks go in the byte image, as in OpenCV; they never
//!    turn a pixel on or off, so the bits stay true.
//!  * The detector only uses borders whose length is inside its perimeter limits, about 1 in
//!    100 on a bee. The others are followed (they have to be, to mark their pixels) but their
//!    points are not stored.

/// Mark for a border pixel whose right-hand neighbour is outside (OpenCV: nbd | -128).
const RIGHT_MARK: i8 = (2u8 | 0x80u8) as i8;
/// Mark for any other followed border pixel (OpenCV: nbd).
const BORDER_MARK: i8 = 2;

// Direction s: 0 = right, then counter-clockwise on screen (1 = up-right, 2 = up, ... 7 = down-right).
const CODE_DX: [i32; 8] = [1, 1, 0, -1, -1, -1, 0, 1];
const CODE_DY: [i32; 8] = [0, -1, -1, -1, 0, 1, 1, 1];

/// For the nine bits of a 3 x 3 neighbourhood (row above in bits 0-2, own row in bits 3-5, row
/// below in bits 6-8, left to right), the eight neighbours as one bit per direction.
const NEIGHBOURS: [u8; 512] = neighbour_table();

const fn neighbour_table() -> [u8; 512] {
    let mut table = [0u8; 512];
    let mut i = 0;
    while i < 512 {
        let (above, own, below) = (i & 7, (i >> 3) & 7, (i >> 6) & 7);
        let mut m = 0;
        m |= (own >> 2) & 1; // right
        m |= ((above >> 2) & 1) << 1; // up-right
        m |= ((above >> 1) & 1) << 2; // up
        m |= (above & 1) << 3; // up-left
        m |= (own & 1) << 4; // left
        m |= (below & 1) << 5; // down-left
        m |= ((below >> 1) & 1) << 6; // down
        m |= ((below >> 2) & 1) << 7; // down-right
        table[i] = m as u8;
        i += 1;
    }
    table
}

/// A thresholded image with one empty pixel all round, as bytes (for marks) and as bits.
pub struct Binary {
    w: usize,
    h: usize,
    /// Pixels per stored row: a multiple of 64, at least w + 2. Columns past w + 1 stay empty.
    pw: usize,
    /// Bytes per row of bits.
    bw: usize,
    img: Vec<i8>,
    bits: Vec<u8>,
    /// For a pixel's nine neighbourhood bits and the direction it was reached from (low three
    /// bits of the index): where the border goes next. See `step_table`.
    steps: Vec<i32>,
    /// The pixels of the border being followed, as indices into `img`.
    trail: Vec<u32>,
}

/// One border step for every neighbourhood and arrival direction. An entry holds the move to the
/// next pixel as a change of index (bits 8 and up), whether the pixel's right-hand neighbour was
/// passed and found empty (bit 7), and the direction the next pixel is reached from (bits 0-2).
fn step_table(pw: usize) -> Vec<i32> {
    let mut table = vec![0i32; 4096];
    for (index, entry) in table.iter_mut().enumerate() {
        let around = NEIGHBOURS[index >> 3];
        if around == 0 {
            continue; // never looked up: a followed pixel has the pixel it came from beside it
        }
        let s_end = (index & 7) as u32;
        // The next neighbour, counter-clockwise from the one after where the border came from.
        let turned = around.rotate_right((s_end + 1) & 7) as u32;
        let s = (s_end + 1 + turned.trailing_zeros()) & 7;
        let passed_right = s.wrapping_sub(1) < s_end;
        let delta = CODE_DX[s as usize] + CODE_DY[s as usize] * pw as i32;
        *entry = (delta << 8) | ((passed_right as i32) << 7) | ((s as i32 + 4) & 7);
    }
    table
}

impl Binary {
    pub fn new(w: usize, h: usize) -> Self {
        let pw = (w + 2 + 63) / 64 * 64;
        let bw = pw / 8;
        assert!(pw * (h + 2) < (1 << 22), "image too large");
        Binary { w, h, pw, bw, img: vec![0; pw * (h + 2)], bits: vec![0; bw * (h + 2) + 8], steps: step_table(pw),
                 trail: Vec::new() }
    }

    /// Sets the image to 1 where cv2.adaptiveThreshold(..., THRESH_BINARY_INV, ...) gives 255,
    /// that is where src - mean <= -idelta, with `mean` the box-filter mean of the pass's window.
    pub fn binarize(&mut self, src: &[u8], mean: &[u8], idelta: i32) {
        let (w, pw) = (self.w, self.pw);
        for y in 0..self.h {
            let s = &src[y * w..(y + 1) * w];
            let m = &mean[y * w..(y + 1) * w];
            let o = &mut self.img[(y + 1) * pw + 1..(y + 1) * pw + 1 + w];
            // src - mean <= -idelta, written so that every step fits a byte
            if idelta >= 256 {
                o.fill(0);
            } else if idelta > 0 {
                let d = idelta as u8;
                for ((o, &s), &m) in o.iter_mut().zip(s).zip(m) {
                    *o = (m.saturating_sub(s) >= d) as i8;
                }
            } else if idelta > -256 {
                let d = (-idelta) as u8;
                for ((o, &s), &m) in o.iter_mut().zip(s).zip(m) {
                    *o = (s.saturating_sub(m) <= d) as i8;
                }
            } else {
                o.fill(1);
            }
        }
        self.pack();
    }

    /// Sets the image from bytes (non-zero = set), `w` per row.
    pub fn load(&mut self, binary: &[u8]) {
        let (w, pw) = (self.w, self.pw);
        for y in 0..self.h {
            let o = &mut self.img[(y + 1) * pw + 1..(y + 1) * pw + 1 + w];
            for (o, &b) in o.iter_mut().zip(&binary[y * w..(y + 1) * w]) {
                *o = (b != 0) as i8;
            }
        }
        self.pack();
    }

    /// Row `y` of the image as 0/1 bytes (only meaningful before any border is followed).
    pub fn row(&self, y: usize) -> &[i8] {
        &self.img[(y + 1) * self.pw + 1..(y + 1) * self.pw + 1 + self.w]
    }

    fn pack(&mut self) {
        let (pw, bw) = (self.pw, self.bw);
        for y in 1..=self.h {
            let row = &self.img[y * pw..(y + 1) * pw];
            let out = &mut self.bits[y * bw..(y + 1) * bw];
            for (o, c) in out.iter_mut().zip(row.chunks_exact(8)) {
                // the lowest bit of each of the eight bytes, gathered into one byte
                let v = u64::from_le_bytes([c[0] as u8, c[1] as u8, c[2] as u8, c[3] as u8, c[4] as u8, c[5] as u8,
                                            c[6] as u8, c[7] as u8]);
                *o = (v.wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8;
            }
        }
    }

    /// The nine bits round pixel `i` (an index into `img`, which is also its bit's number):
    /// the row above in bits 0-2, its own row in bits 3-5, the row below in bits 6-8.
    #[inline(always)]
    fn nine(&self, i: usize) -> usize {
        let left = i - 1;
        let (byte, shift) = (left >> 3, (left & 7) as u32);
        let bw = self.bw;
        // Each read is four bytes starting inside the image's bits, which have eight spare
        // bytes after the last row. A row is a whole number of bytes, so the same shift serves
        // all three rows.
        let read = |at: usize| -> usize {
            let p = unsafe { self.bits.as_ptr().add(at) as *const u32 };
            ((u32::from_le(unsafe { std::ptr::read_unaligned(p) }) >> shift) & 7) as usize
        };
        read(byte - bw) | read(byte) << 3 | read(byte + bw) << 6
    }

    /// Follows one border from the pixel at index `i0`, marking it, and returns how many points
    /// it has. The first `keep` are left in `self.trail`.
    #[inline]
    fn follow(&mut self, i0: usize, is_hole: bool, keep: usize) -> usize {
        self.trail.clear();
        // The first neighbour, looked for clockwise from the side the scan came from.
        let s_first: u32 = if is_hole { 0 } else { 4 };
        let around = (NEIGHBOURS[self.nine(i0)].rotate_left((8 - s_first) & 7) & 0xFE) as u32;
        if around == 0 {
            // a single pixel
            self.img[i0] = RIGHT_MARK;
            if keep > 0 {
                self.trail.push(i0 as u32);
            }
            return 1;
        }
        let s = (31 - around.leading_zeros() + s_first) & 7;
        let i1 = (i0 as i32 + CODE_DX[s as usize] + CODE_DY[s as usize] * self.pw as i32) as usize;
        let mut i = i0;
        let mut from = s as usize;
        let mut count = 0usize;
        loop {
            let step = self.steps[self.nine(i) << 3 | from];
            let seen = self.img[i];
            self.img[i] = if step & 0x80 != 0 { RIGHT_MARK } else if seen == 1 { BORDER_MARK } else { seen };
            if count < keep {
                self.trail.push(i as u32);
            }
            count += 1;
            let next = (i as i32 + (step >> 8)) as usize;
            if next == i0 && i == i1 {
                break;
            }
            i = next;
            from = (step & 7) as usize;
        }
        count
    }

    /// Follows every border, in the order a row-by-row scan meets them, and calls
    /// `found(points)` for each whose point count is within [min_len, max_len]. The image is
    /// left marked. cv2.findContours returns the same borders in the opposite order (last met
    /// first).
    pub fn follow_all<F: FnMut(&[[i32; 2]])>(&mut self, min_len: usize, max_len: usize, pts: &mut Vec<[i32; 2]>,
                                              mut found: F) {
        let (pw, bw, w) = (self.pw, self.bw, self.w);
        // one more than the limit is enough to know a border is too long
        let keep = max_len.saturating_add(1);
        for y in 1..=self.h {
            let mut carry = 0u64;
            for k in 0..pw / 64 {
                let p = unsafe { self.bits.as_ptr().add(y * bw + k * 8) as *const u64 };
                let word = u64::from_le(unsafe { std::ptr::read_unaligned(p) });
                // a bit for each pixel that differs from the pixel on its left
                let mut changes = word ^ ((word << 1) | carry);
                carry = word >> 63;
                while changes != 0 {
                    let x = k * 64 + changes.trailing_zeros() as usize;
                    changes &= changes - 1;
                    if x > w {
                        break; // the empty edge on the right: OpenCV's scan stops before it
                    }
                    let i = y * pw + x;
                    let prev = self.img[i - 1];
                    let (x0, is_hole) = if prev == 0 {
                        if self.img[i] != 1 {
                            continue; // already on a border
                        }
                        (x, false)
                    } else if prev > 0 {
                        // foreground with background to its right, not yet marked on that side
                        (x - 1, true)
                    } else {
                        continue;
                    };
                    let n = self.follow(y * pw + x0, is_hole, keep);
                    if n >= min_len && n <= max_len {
                        pts.clear();
                        pts.extend(self.trail.iter().map(|&at| {
                            [(at as usize % pw) as i32 - 1, (at as usize / pw) as i32 - 1]
                        }));
                        found(pts);
                    }
                }
            }
        }
    }
}
